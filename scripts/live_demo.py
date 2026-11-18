"""Live, step-by-step rPPG demo: one window per processing stage.

Run it from the repo root (or anywhere):

    python scripts/live_demo.py                  # a small window asks: camera or video file
    python scripts/live_demo.py --source 0       # camera number 0, no question
    python scripts/live_demo.py --source clip.mp4

Windows (all text on screen is Polish, code and comments are English):
    1  face + the 478 MediaPipe landmarks (yellow = landmarks used to build the skin regions),
       frames per second and face brightness (both tell you if there is enough light)
    2  the three skin regions (forehead, left cheek, right cheek) and how many pixels each has
    3  mean green value of every region over the last window_s seconds
    4  FFT of every region BEFORE the filter
    5  Butterworth band-pass: signal before, signal after, and what was cut out
    6  FFT of every region AFTER the filter + the chosen peak = heart rate

Keys: SPACE = pause / resume, Q or Esc = quit.

Everything numerical is done by the existing rppg package (roi, timeseries, groundtruth),
so this script only collects data and draws pictures.

Note: the demo plots the raw (gamma-encoded) green mean, 0-255, because it is easier to
read on screen. The notebooks use the linear-light version; both give the same pulse.

Windows 3-6 (the plots) are matplotlib figures rendered off-screen and shown through
cv2.imshow, same as the notebooks - no custom plotting code to learn here. Windows 1-2
(the video + overlays) are drawn directly with OpenCV, since they annotate camera frames.

matplotlib needs ~0.5 s to draw windows 3-6, so they are drawn in a separate process
(see plot_worker). Drawn in the main loop, they would slow the camera down to ~2 fps, and a
pulse sampled 2 times per second cannot be measured (Nyquist: 2 Hz sampling -> max 1 Hz = 60 BPM).
A thread is not enough: because of Python's GIL it still made the camera stutter (~19 fps,
gaps up to 150 ms). A process has its own GIL, so the camera keeps its full ~30 fps.
"""
import argparse
import multiprocessing
import subprocess
import sys
import time
from collections import deque
from functools import lru_cache
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # render off-screen; we show figures via cv2.imshow
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import detrend

ROOT = Path(__file__).resolve().parents[1]      # repo root, so "import rppg" works from anywhere
sys.path.insert(0, str(ROOT))

from rppg import roi                                     # noqa: E402
from rppg.config import Config                           # noqa: E402
from rppg.groundtruth import bandpass, hr_spectral       # noqa: E402
from rppg.timeseries import resample_uniform             # noqa: E402

# --- Settings ---------------------------------------------------------------
MODEL_PATH = Path.home() / ".cache" / "heartbeat" / "face_landmarker.task"   # downloaded once (~4 MB)
VIDEO_W = 640                 # width of the two video windows
PLOT_W, PLOT_H = 640, 410     # size of the plot windows (window 6 is taller)
PLOT6_H = 460
TITLE_BAR_H = 40              # height of the title bar the desktop adds to every window (GNOME: 37 px)
ANALYSIS_EVERY_S = 0.25       # recompute spectra at most this often (source time); in practice the
                              # plot process limits it to ~2 times per second
FACE_LOST_RESET_S = 1.0       # forget collected data if the face is gone this long
SPEC_MAX_BPM = 240            # right edge of the spectrum plots
FFT_LENGTH = 2 ** 14           # zero-padding of the FFT (same as groundtruth.hr_spectral)
AGREE_BPM = 60 / Config().window_s   # regions "agree" if their peaks are at most this far apart: 7.5 BPM =
                                     # the FFT resolution of an 8 s window (1/8 Hz); closer peaks cannot be told apart

# Colours are BGR (OpenCV order) - used for windows 1-2, which draw on camera frames.
ROI_COLORS = {"forehead": (60, 160, 255), "left_cheek": (255, 200, 60), "right_cheek": (200, 90, 255)}
ROI_LABELS = {"forehead": "czoło", "left_cheek": "policzek L", "right_cheek": "policzek P"}  # L/P as seen in the image
LIME, WHITE, GREY, RED = (80, 230, 120), (240, 240, 240), (150, 150, 150), (90, 90, 255)
YELLOW = (0, 215, 255)

# Lighting check shown in window 1. In dim light the camera lengthens the exposure and drops from
# 30 to 15 or 10 frames/s; below ~12 frames/s the gaps get close to cfg.max_gap_s (100 ms).
FPS_GOOD, FPS_MIN = 18, 12            # processed frames per second: green from 18, red below 12
FACE_TOO_DARK, FACE_TOO_BRIGHT = 70, 210   # mean skin brightness (0-255) of the three regions
CLIPPED_MAX = 0.05                    # more than 5 % over/under-exposed skin pixels = too bright


def _bgr_to_hex(bgr):
    """BGR 0-255 (OpenCV) -> '#rrggbb' (matplotlib), so windows 1-2 and 3-6 share one colour set."""
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


# Same colours as above, for the matplotlib plots in windows 3-6 (which use a light background).
ROI_COLORS_MPL = {name: _bgr_to_hex(c) for name, c in ROI_COLORS.items()}
LIME_MPL, GREY_MPL, RED_MPL, BAND_MPL = _bgr_to_hex(LIME), _bgr_to_hex(GREY), _bgr_to_hex(RED), "#3c78b4"
PLOT_DPI = 100


# --- Text drawing (OpenCV fonts cannot draw Polish letters, Pillow can) ------
FONT_NAMES = ["DejaVuSans.ttf", "LiberationSans-Regular.ttf", "NotoSans-Regular.ttf", "Arial.ttf"]


@lru_cache(maxsize=None)
def get_font(size):
    for name in FONT_NAMES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


class Canvas:
    """A BGR image plus a queue of texts. Shapes are drawn with OpenCV right away,
    texts are collected and drawn in one Pillow pass in render() (much faster)."""

    def __init__(self, img):
        self.img = img
        self.texts = []

    def text(self, xy, text, size=14, color=WHITE, anchor="lt", outline=False):
        self.texts.append((xy, text, size, color, anchor, outline))

    def render(self):
        if not self.texts:
            return self.img
        pil = Image.fromarray(cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        for xy, text, size, color, anchor, outline in self.texts:
            kw = {"stroke_width": 2, "stroke_fill": (0, 0, 0)} if outline else {}
            draw.text(xy, text, font=get_font(size), fill=color[::-1], anchor=anchor, **kw)
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def fig_to_bgr(fig):
    """Render a matplotlib figure off-screen to a BGR image array, for cv2.imshow."""
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    plt.close(fig)
    return bgr


def new_figure(width_px, height_px, title):
    fig = plt.figure(figsize=(width_px / PLOT_DPI, height_px / PLOT_DPI), dpi=PLOT_DPI)
    fig.suptitle(title, fontsize=12)
    return fig


def waiting_fig(fig, analyzer, cfg):
    """'Collecting data' placeholder with a progress bar, shown until a full window exists."""
    span = analyzer.span() if analyzer is not None else 0.0
    ax = fig.add_axes([0.1, 0.35, 0.8, 0.3])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.5, 0.85, "Zbieram dane…", ha="center", va="center", fontsize=15, transform=ax.transAxes)
    ax.text(0.5, 0.55, f"{min(span, cfg.window_s):.1f} / {cfg.window_s:.0f} s",
            ha="center", va="center", fontsize=10, color="gray", transform=ax.transAxes)
    ax.barh(0.1, 1.0, height=0.12, color="0.85")
    ax.barh(0.1, min(span / cfg.window_s, 1.0), height=0.12, color=LIME_MPL)
    return fig_to_bgr(fig)


# --- Signal processing -------------------------------------------------------
def spectrum(signal, sample_rate_hz, max_bpm=SPEC_MAX_BPM):
    """Amplitude spectrum, same maths as groundtruth.hr_spectral (so the peaks are in the same place).

    Returns (bpm_axis, amplitude). 1 Hz = 60 BPM. The FFT is scaled by 2 / sum(window), so the
    height of a peak is the amplitude of that rhythm in the signal's own units - here green levels
    (0-255): a pulse that moves the green mean up and down by 0.3 shows up as a peak of height ~0.3."""
    signal = detrend(np.asarray(signal, float))
    window = np.hanning(len(signal))
    amplitude = np.abs(np.fft.rfft(signal * window, n=FFT_LENGTH)) * 2 / window.sum()
    bpm_axis = np.fft.rfftfreq(FFT_LENGTH, d=1.0 / sample_rate_hz) * 60.0
    keep = bpm_axis <= max_bpm
    return bpm_axis[keep], amplitude[keep]


def band_peak(bpm_axis, magnitude, low_bpm, high_bpm):
    """(BPM of the highest peak inside the band, how many times higher it is than the band's median)."""
    inside = (bpm_axis >= low_bpm) & (bpm_axis <= high_bpm)
    i = int(np.argmax(magnitude[inside]))
    return float(bpm_axis[inside][i]), float(magnitude[inside][i] / max(np.median(magnitude[inside]), 1e-12))


class Analyzer:
    """Collects (time, green mean of every ROI) and runs the whole signal chain on the last window."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.time_s = deque()
        self.green_trace = deque()

    def reset(self):
        self.time_s.clear()
        self.green_trace.clear()

    def add(self, time_s, green3):
        self.time_s.append(float(time_s))
        self.green_trace.append(np.asarray(green3, float))
        while self.time_s[-1] - self.time_s[0] > self.cfg.window_s + 1.0:      # keep one spare second
            self.time_s.popleft()
            self.green_trace.popleft()

    def span(self):
        return self.time_s[-1] - self.time_s[0] if len(self.time_s) >= 2 else 0.0

    def recent(self):
        """Raw samples of the last window_s seconds: (time, (N, 3) green means) or (None, None)."""
        if len(self.time_s) < 2:
            return None, None
        time_s, green_trace = np.asarray(self.time_s), np.asarray(self.green_trace)
        keep = time_s >= time_s[-1] - self.cfg.window_s
        return time_s[keep], green_trace[keep]

    def analyze(self):
        """Returns a dict with every intermediate result, or None until a full window is collected."""
        cfg = self.cfg
        if self.span() < cfg.window_s:
            return None
        time_s, green_trace = np.asarray(self.time_s), np.asarray(self.green_trace)
        # Step 5 of the pipeline: irregular camera timestamps -> even 30 Hz grid (cubic spline)
        resampled_time_s, resampled_green, valid, _ = resample_uniform(
            time_s, green_trace, cfg.sample_rate_hz, "spline", cfg.max_gap_s)
        n_samples = int(round(cfg.window_s * cfg.sample_rate_hz))
        if len(resampled_time_s) < n_samples:
            return None
        window_time_s = resampled_time_s[-n_samples:]
        raw = resampled_green[-n_samples:]
        valid = valid[-n_samples:]
        low_cutoff_hz, high_cutoff_hz = cfg.heart_rate_min_bpm / 60, cfg.heart_rate_max_bpm / 60

        detrended = detrend(raw, axis=0)                                   # remove the slow drift line
        filtered = np.stack([bandpass(detrended[:, i], cfg.sample_rate_hz, low_cutoff_hz, high_cutoff_hz)
                             for i in range(raw.shape[1])], axis=1)
        mean_detrended, mean_filtered = detrended.mean(axis=1), filtered.mean(axis=1)   # average of the 3 regions

        spectra_before = [spectrum(detrended[:, i], cfg.sample_rate_hz) for i in range(raw.shape[1])]
        spectra_after = [spectrum(filtered[:, i], cfg.sample_rate_hz) for i in range(raw.shape[1])]
        mean_spectrum = spectrum(mean_filtered, cfg.sample_rate_hz)
        roi_peak_bpm_list = [band_peak(bpm_axis, magnitude, cfg.heart_rate_min_bpm, cfg.heart_rate_max_bpm)[0]
                            for bpm_axis, magnitude in spectra_after]
        _, peak_prominence_ratio = band_peak(*mean_spectrum, cfg.heart_rate_min_bpm, cfg.heart_rate_max_bpm)
        return {
            "time_s": window_time_s - window_time_s[-1], "raw": raw, "detrended": detrended, "filtered": filtered,
            "mean_detrended": mean_detrended, "mean_filtered": mean_filtered,
            "spectra_before": spectra_before, "spectra_after": spectra_after, "mean_spectrum": mean_spectrum,
            "roi_peak_bpm_list": roi_peak_bpm_list, "peak_prominence_ratio": peak_prominence_ratio,
            "heart_rate_bpm": hr_spectral(mean_filtered, cfg.sample_rate_hz, cfg.heart_rate_min_bpm,
                                          cfg.heart_rate_max_bpm),
            "valid_fraction": float(valid.mean()),
        }


# --- Drawing the six windows -------------------------------------------------
def build_green_window(analyzer, cfg):
    fig, axes = plt.subplots(len(roi.ROI_NAMES), 1, figsize=(PLOT_W / PLOT_DPI, PLOT_H / PLOT_DPI), dpi=PLOT_DPI)
    fig.suptitle("3 · Zielony kanał w czasie", fontsize=12)
    fig.text(0.5, 0.92, "jasność zielonego kanału uśredniona po pikselach obszaru "
                        f"(0 = czarny, 255 = maks.), ostatnie {cfg.window_s:.0f} s",
             ha="center", fontsize=8, color="gray")
    time_s, green_trace = analyzer.recent()
    if time_s is None:
        for ax in axes:
            ax.axis("off")
        axes[len(axes) // 2].text(0.5, 0.5, "czekam na twarz…", ha="center", va="center",
                                  fontsize=14, color="gray", transform=axes[len(axes) // 2].transAxes)
        return fig_to_bgr(fig)
    relative_time_s = time_s - time_s[-1]
    for i, (ax, name) in enumerate(zip(axes, roi.ROI_NAMES)):
        ax.plot(relative_time_s, green_trace[:, i], color=ROI_COLORS_MPL[name], lw=1.8)
        ax.set_ylabel(f"{ROI_LABELS[name]}\nzieleń 0–255", color=ROI_COLORS_MPL[name], fontsize=8)
        ax.set_xlim(-cfg.window_s, 0)
    axes[-1].set_xlabel("czas [s] (0 = teraz)", fontsize=9)
    fig.subplots_adjust(left=0.15, top=0.85, bottom=0.12, hspace=0.5)
    return fig_to_bgr(fig)


def build_spectra_before_window(analysis, analyzer, cfg):
    fig = new_figure(PLOT_W, PLOT_H, "4 · Widmo FFT przed filtrem")
    fig.text(0.5, 0.92, "FFT rozkłada sygnał na rytmy; wysokość = o ile poziomów (0–255) zieleń waha się w tym rytmie",
             ha="center", fontsize=8, color="gray")
    if analysis is None:
        return waiting_fig(fig, analyzer, cfg)
    ax = fig.add_axes([0.14, 0.32, 0.82, 0.5])
    ax.set_ylabel("amplituda wahań\n[poziomy 0–255]", fontsize=9)
    ax.axvspan(cfg.heart_rate_min_bpm, cfg.heart_rate_max_bpm, color=BAND_MPL, alpha=0.2,
              label=f"pasmo {cfg.heart_rate_min_bpm:.0f}–{cfg.heart_rate_max_bpm:.0f} BPM")
    for name, (bpm_axis, magnitude) in zip(roi.ROI_NAMES, analysis["spectra_before"]):
        ax.plot(bpm_axis, magnitude, color=ROI_COLORS_MPL[name], lw=1.5, label=ROI_LABELS[name])
    ax.set_xlim(0, SPEC_MAX_BPM)
    ax.set_xlabel("częstotliwość w BPM (uderzenia na minutę = Hz × 60)", fontsize=9)
    ax.legend(loc="upper right", fontsize=7)
    fig.text(0.05, 0.16, f"Niebieskie tło = pasmo {cfg.heart_rate_min_bpm:.0f}–{cfg.heart_rate_max_bpm:.0f} BPM, "
                        "które filtr przepuści.", fontsize=9)
    fig.text(0.05, 0.08, "Wszystko poza tłem (dryf światła, szum) zostanie wycięte.", fontsize=9)
    return fig_to_bgr(fig)


def build_filter_window(analysis, analyzer, cfg):
    fig = new_figure(PLOT_W, PLOT_H, f"5 · Filtr Butterwortha {cfg.heart_rate_min_bpm / 60:.1f}"
                                     f"–{cfg.heart_rate_max_bpm / 60:.1f} Hz: przed i po")
    fig.text(0.5, 0.92, "o ile zieleń odbiega od swojego trendu (średnia z trzech obszarów, skala 0–255)",
             ha="center", fontsize=8, color="gray")
    if analysis is None:
        return waiting_fig(fig, analyzer, cfg)
    top = fig.add_axes([0.14, 0.56, 0.82, 0.3])
    bot = fig.add_axes([0.14, 0.3, 0.82, 0.18])
    top.set_ylabel("odchylenie\n[poziomy 0–255]", fontsize=8)
    bot.set_ylabel("wycięte\n[poziomy]", fontsize=8)
    time_s = analysis["time_s"]
    top.plot(time_s, analysis["mean_detrended"], color=GREY_MPL, lw=1, label="przed filtrem")
    top.plot(time_s, analysis["mean_filtered"], color=LIME_MPL, lw=2, label="po filtrze (czysty puls)")
    top.set_xlim(-cfg.window_s, 0)
    top.legend(loc="upper right", fontsize=7)
    removed = analysis["mean_detrended"] - analysis["mean_filtered"]
    bot.plot(time_s, removed, color=RED_MPL, lw=1, label="to, co filtr wyciął")
    bot.set_xlim(-cfg.window_s, 0)
    bot.set_xlabel("czas [s] (0 = teraz)", fontsize=9)
    bot.legend(loc="upper right", fontsize=7)
    fig.text(0.05, 0.12, "Szary minus zielony = czerwony: wolne zmiany światła i szybki szum.", fontsize=9)
    return fig_to_bgr(fig)


def build_spectra_after_window(analysis, analyzer, cfg):
    fig = new_figure(PLOT_W, PLOT6_H, "6 · Widmo FFT po filtrze i wynik")
    if analysis is None:
        return waiting_fig(fig, analyzer, cfg)
    heart_rate_bpm = analysis["heart_rate_bpm"]
    fig.text(0.98, 0.95, f"{heart_rate_bpm:.0f} BPM", ha="right", va="top",
             fontsize=24, color=LIME_MPL, fontweight="bold")
    ax = fig.add_axes([0.14, 0.42, 0.82, 0.42])
    ax.set_ylabel("amplituda wahań\n[poziomy 0–255]", fontsize=9)
    ax.axvspan(cfg.heart_rate_min_bpm, cfg.heart_rate_max_bpm, color=BAND_MPL, alpha=0.2)
    for name, (bpm_axis, magnitude), peak in zip(roi.ROI_NAMES, analysis["spectra_after"],
                                                 analysis["roi_peak_bpm_list"]):
        ax.plot(bpm_axis, magnitude, color=ROI_COLORS_MPL[name], lw=1, label=ROI_LABELS[name])
        ax.plot(peak, np.interp(peak, bpm_axis, magnitude), "o", color=ROI_COLORS_MPL[name])
    ax.plot(*analysis["mean_spectrum"], color="black", lw=2, label="średnia z trzech")
    ax.axvline(heart_rate_bpm, color=LIME_MPL, lw=1.5)
    ax.set_xlim(0, SPEC_MAX_BPM)
    ax.set_xlabel("częstotliwość w BPM", fontsize=9)
    ax.legend(loc="upper right", fontsize=7)
    roi_peak_bpm_list = analysis["roi_peak_bpm_list"]
    peaks_agree = max(roi_peak_bpm_list) - min(roi_peak_bpm_list) <= AGREE_BPM
    lines = [
        f"Tętno = częstotliwość najwyższego szczytu w paśmie "
        f"{cfg.heart_rate_min_bpm:.0f}–{cfg.heart_rate_max_bpm:.0f} BPM.",
        f"Ten szczyt jest {analysis['peak_prominence_ratio']:.1f}× wyższy niż typowy poziom w paśmie.",
        "Szczyty obszarów: " + " · ".join(
            f"{ROI_LABELS[n]} {v:.0f}" for n, v in zip(roi.ROI_NAMES, roi_peak_bpm_list))
        + (f" — zgodne (rozrzut ≤ {AGREE_BPM:g} BPM)" if peaks_agree else " — NIEZGODNE, wynik niepewny"),
    ]
    if analysis["valid_fraction"] < 0.9:
        lines.append(f"Uwaga: tylko {analysis['valid_fraction'] * 100:.0f}% próbek zmierzonych "
                     "(reszta dorysowana).")
    for i, line_text in enumerate(lines):
        color = "red" if "NIEZGODNE" in line_text or line_text.startswith("Uwaga") else "black"
        fig.text(0.05, 0.15 - i * 0.045, line_text, fontsize=9, color=color)
    return fig_to_bgr(fig)


def draw_camera_info(cv, fps, face_brightness, clipped_fraction, is_camera):
    """Frames per second and face brightness, under the title of window 1. Both depend on the light:
    more light = shorter exposure = the camera can deliver more frames per second."""
    if fps > 0:
        if not is_camera:
            text, color = f"{fps:.0f} kl./s (odtwarzanie nagrania)", WHITE
        elif fps >= FPS_GOOD:
            text, color = f"{fps:.0f} kl./s", LIME
        elif fps >= FPS_MIN:
            text, color = f"{fps:.0f} kl./s · więcej światła = więcej klatek", YELLOW
        else:
            text, color = f"{fps:.0f} kl./s · za mało klatek, pomiar niepewny", RED
        cv.text((12, 56), text, 15, color, outline=True)

    if face_brightness is None:
        return
    if np.isfinite(clipped_fraction) and clipped_fraction > CLIPPED_MAX:
        text, color = f"{clipped_fraction:.0%} skóry prześwietlone · za jasno", RED
    elif not np.isfinite(face_brightness):
        return
    elif face_brightness > FACE_TOO_BRIGHT:
        text, color = f"jasność twarzy {face_brightness:.0f}/255 · za jasno", RED
    elif face_brightness < FACE_TOO_DARK:
        text, color = f"jasność twarzy {face_brightness:.0f}/255 · za ciemno", RED
    else:
        text, color = f"jasność twarzy {face_brightness:.0f}/255", LIME
    cv.text((12, 78), text, 14, color, outline=True)


def build_landmarks_window(frame_bgr, landmarks_px, used_landmark_indices, status,
                           fps, face_brightness, clipped_fraction, is_camera):
    """Window 1: the face with all 478 landmarks (the ones used for the regions are yellow),
    plus frames per second and face brightness."""
    scale = VIDEO_W / frame_bgr.shape[1]
    img = cv2.resize(frame_bgr, (VIDEO_W, int(round(frame_bgr.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    cv = Canvas(img)
    if landmarks_px is None:
        cv.text((12, 10), "1 · brak twarzy w kadrze", 18, RED, outline=True)
    else:
        scaled_points = np.round(landmarks_px * scale).astype(int)
        for i, (x, y) in enumerate(scaled_points):
            if i in used_landmark_indices:
                cv2.circle(img, (x, y), 3, (0, 255, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(img, (x, y), 1, (0, 200, 0), -1, cv2.LINE_AA)
        cv.text((12, 10), "1 · twarz i punkty MediaPipe", 18, WHITE, outline=True)
        cv.text((12, 34), f"{len(landmarks_px)} punktów, żółte = z nich budujemy obszary", 13,
               (0, 255, 255), outline=True)
    draw_camera_info(cv, fps, face_brightness, clipped_fraction, is_camera)
    cv.text((12, img.shape[0] - 8), status, 12, WHITE, "lb", outline=True)
    return cv.render()


def build_roi_window(frame_bgr, roi_shapes, pixel_counts):
    """Window 2: the three skin regions filled in, with their pixel counts."""
    frame_height_px, frame_width_px = frame_bgr.shape[:2]
    scale = VIDEO_W / frame_width_px
    img = cv2.resize(frame_bgr, (VIDEO_W, int(round(frame_height_px * scale))), interpolation=cv2.INTER_AREA)
    cv = Canvas(img)
    if roi_shapes is None:
        cv.text((12, 10), "2 · brak twarzy w kadrze", 18, RED, outline=True)
        return cv.render()
    overlay = img.copy()
    scaled_shapes = {k: np.round(v.astype(np.float32) * scale).astype(np.int32) for k, v in roi_shapes.items()}
    for name, shape in scaled_shapes.items():
        cv2.fillPoly(overlay, [shape], ROI_COLORS[name])
    img[:] = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)
    for name, shape in scaled_shapes.items():
        cv2.polylines(img, [shape], True, ROI_COLORS[name], 2, cv2.LINE_AA)
    cv.text((12, 10), "2 · obszary skóry", 18, WHITE, outline=True)
    cv.text((12, 34), "z każdego liczymy średnie R, G, B (każdy piksel w środku)", 13, WHITE, outline=True)
    for i, name in enumerate(roi.ROI_NAMES):
        cx, cy = scaled_shapes[name].reshape(-1, 2).mean(axis=0)
        cv.text((int(cx), int(cy) - 8), ROI_LABELS[name], 12, WHITE, "mm", outline=True)
        cv.text((int(cx), int(cy) + 8), f"{int(pixel_counts[i])} px", 12, WHITE, "mm", outline=True)
    return cv.render()


def build_plot_windows(analysis, analyzer, cfg):
    """Windows 3-6 as a list of BGR images, in the same order as WINDOWS[2:]."""
    return [build_green_window(analyzer, cfg), build_spectra_before_window(analysis, analyzer, cfg),
            build_filter_window(analysis, analyzer, cfg), build_spectra_after_window(analysis, analyzer, cfg)]


# --- Plot process ------------------------------------------------------------
def plot_worker(conn, cfg):
    """Runs in a separate process: receive (analyzer, analysis), send back the 4 plot images.

    The main loop sends a new job only after it got the previous result, so the two sides
    simply take turns on one pipe and never wait for each other."""
    try:
        while (job := conn.recv()) is not None:
            analyzer, analysis = job
            conn.send(build_plot_windows(analysis, analyzer, cfg))
    except (EOFError, KeyboardInterrupt):      # main process closed the pipe, or Ctrl+C in the terminal
        pass


# --- Source selection --------------------------------------------------------
def choose_source():
    """Small window: camera (with a camera number) or a video file. Returns int, path string, or None."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        print("tkinter is not installed (sudo apt install python3-tk) - using camera 0.\n"
              "Or pass the source yourself: python scripts/live_demo.py --source clip.mp4")
        return 0
    result = {"value": None}
    root = tk.Tk()
    root.title("rPPG – wybierz źródło obrazu")
    root.resizable(False, False)
    tk.Label(root, text="Skąd brać obraz?", font=("TkDefaultFont", 12, "bold")).pack(padx=24, pady=(16, 8))
    row = tk.Frame(root)
    row.pack(padx=24, pady=4)
    tk.Label(row, text="Numer kamerki:").pack(side="left")
    cam_var = tk.StringVar(value="0")
    tk.Spinbox(row, from_=0, to=9, width=3, textvariable=cam_var).pack(side="left", padx=6)

    def use_camera():
        result["value"] = int(cam_var.get() or 0)
        root.destroy()

    def use_file():
        path = filedialog.askopenfilename(
            title="Wybierz plik wideo",
            filetypes=[("Wideo", "*.mp4 *.avi *.mov *.mkv"), ("Wszystkie pliki", "*.*")])
        if path:
            result["value"] = path
            root.destroy()

    tk.Button(root, text="Kamerka", width=24, command=use_camera).pack(padx=24, pady=(8, 4))
    tk.Button(root, text="Plik wideo…", width=24, command=use_file).pack(padx=24, pady=(4, 16))
    root.mainloop()
    return result["value"]


def open_source(source):
    cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        allow_dynamic_frame_rate(source)
    return cap


def allow_dynamic_frame_rate(camera_number):
    """Let the camera drop frames in dim light (its usual auto-exposure behaviour), on purpose:
    this demo shows what happens WITHOUT forcing 30 frames/s; live_demo2.py forces them.
    The setting stays in the camera after a program ends, so it is set here explicitly - otherwise
    running live_demo2.py first would quietly give this demo 30 frames/s as well.
    Same as "v4l2-ctl -c exposure_dynamic_framerate=1"; cameras without the setting are left alone."""
    import fcntl
    import struct
    VIDIOC_S_CTRL = 0xC008561C                    # "set a camera setting" request of the V4L2 driver
    EXPOSURE_DYNAMIC_FRAMERATE = 0x009A0903       # the setting's id (V4L2_CID_EXPOSURE_AUTO_PRIORITY)
    try:
        with open(f"/dev/video{camera_number}", "rb+", buffering=0) as device:
            fcntl.ioctl(device, VIDIOC_S_CTRL, bytearray(struct.pack("Ii", EXPOSURE_DYNAMIC_FRAMERATE, 1)))
        print("Camera: dynamic frame rate on - in dim light the frame rate may drop.")
    except (OSError, ImportError) as error:     # not Linux, or the camera has no such setting
        print(f"Camera: could not change dynamic frame rate ({error}).")


# --- Main loop ---------------------------------------------------------------
WINDOWS = [   # (title, column, row) - ASCII titles, because window titles are also the lookup keys
    ("1 twarz + punkty", 0, 0), ("2 obszary skory", 1, 0), ("3 zielen w czasie", 2, 0),
    ("4 FFT przed filtrem", 0, 1), ("5 Butterworth przed-po", 1, 1), ("6 FFT po filtrze + BPM", 2, 1),
]


def screen_work_area():
    """(x, y, width, height) of the free part of the screen, i.e. without the top bar and the dock.
    Asked from the X server; if that does not work, a 1920x1080 screen is assumed."""
    try:
        out = subprocess.run(["xprop", "-root", "_NET_WORKAREA"], capture_output=True, text=True, timeout=2).stdout
        x, y, width, height = (int(v) for v in out.split("=")[1].split(",")[:4])
        return x, y, width, height
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return 0, 40, 1920, 1040


def window_grid():
    """Lays WINDOWS out as an equal grid (3 columns x 2 rows) over the free part of the screen.
    Returns {title: top-left corner of its window} and the largest image that fits in one cell."""
    x0, y0, width, height = screen_work_area()
    cell_w = width // (1 + max(col for _, col, _ in WINDOWS))
    cell_h = height // (1 + max(row for _, _, row in WINDOWS))
    corners = {title: (x0 + col * cell_w, y0 + row * cell_h) for title, col, row in WINDOWS}
    return corners, (cell_w, cell_h - TITLE_BAR_H)


def fit_image(img, max_size):
    """Shrinks the image (never enlarges it) so its window fits in one grid cell."""
    max_w, max_h = max_size
    scale = min(1.0, max_w / img.shape[1], max_h / img.shape[0])
    if scale == 1.0:
        return img
    new_size = (int(img.shape[1] * scale), int(img.shape[0] * scale))
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser(description="Live step-by-step rPPG demo")
    parser.add_argument("--source", help="camera number (e.g. 0) or path to a video file; omit to get a chooser window")
    args = parser.parse_args()

    source = args.source
    if source is None:
        source = choose_source()
    elif source.isdigit():
        source = int(source)
    if source is None:
        print("No source chosen, exiting.")
        return
    is_file = not isinstance(source, int)

    try:
        import mediapipe as mp
    except ImportError:
        sys.exit("mediapipe is not installed for this Python. Try: pip install mediapipe")

    cfg = Config()
    print("Checking the face-landmark model (downloaded once, ~4 MB)...")
    roi.ensure_model(str(MODEL_PATH), cfg.model_url)
    landmarker = roi.create_landmarker(str(MODEL_PATH))
    cap = open_source(source)
    if not cap.isOpened():
        sys.exit(f"Cannot open the source: {source!r}")
    sample_rate_hz = cap.get(cv2.CAP_PROP_FPS) if is_file else 0.0
    sample_rate_hz = sample_rate_hz if sample_rate_hz and sample_rate_hz > 1 else 30.0

    lut = roi.srgb_to_linear_lut()
    used_landmark_indices = {i for indices in roi.ROI_LANDMARKS.values() for i in indices}
    analyzer = Analyzer(cfg)

    window_corners, cell_size = window_grid()
    for title, _, _ in WINDOWS:
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)    # GUI_NORMAL = no Qt toolbar

    shown = {}                      # last image per window, so paused windows keep their picture
    playback_start_time_s, frame_index, last_frame_timestamp_ms = time.monotonic(), 0, -1
    last_analysis_time_s, analysis, face_lost_since = -1e9, None, None
    paused = ended = False
    landmarks_px = roi_shapes = pixel_counts = None
    face_brightness = clipped_fraction = None
    fps, fps_frames, fps_since = 0.0, 0, time.monotonic()      # frames processed per second
    status = "SPACJA = pauza · Q = wyjście"

    blank = np.zeros((480, VIDEO_W, 3), np.uint8)                   # until the first frame arrives
    shown[WINDOWS[0][0]] = build_landmarks_window(blank, None, used_landmark_indices, status,
                                                  0.0, None, None, is_camera=not is_file)
    shown[WINDOWS[1][0]] = build_roi_window(blank, None, None)
    for (title, _, _), img in zip(WINDOWS[2:], build_plot_windows(None, analyzer, cfg)):
        shown[title] = img          # "waiting" plots, drawn once here before the plot process takes over

    # Show every window once, give the desktop a moment to open them, and only then move them into
    # the grid: a window moved before it is on screen gets placed wherever the desktop likes.
    for title, _, _ in WINDOWS:
        cv2.imshow(title, fit_image(shown[title], cell_size))
    for _ in range(10):
        cv2.waitKey(20)
    for title, _, _ in WINDOWS:
        cv2.moveWindow(title, *window_corners[title])

    plot_conn, worker_conn = multiprocessing.Pipe()
    plotter = multiprocessing.Process(target=plot_worker, args=(worker_conn, cfg), daemon=True)
    plotter.start()
    plotter_busy = False            # True while the plot process is drawing and we wait for its images

    try:
        while True:
            if paused and not is_file:
                cap.read()          # camera keeps running; drop frames so we do not resume on a stale one
            elif not paused and not ended:
                ok, frame_bgr = cap.read()
                if not ok:
                    if is_file:
                        ended, status = True, "koniec nagrania · Q = wyjście"
                    else:
                        print("Camera returned no frame, exiting.")
                        break
                else:
                    time_s = frame_index / sample_rate_hz if is_file else time.monotonic() - playback_start_time_s
                    frame_index += 1
                    fps_frames += 1
                    if time.monotonic() - fps_since >= 1.0:
                        fps = fps_frames / (time.monotonic() - fps_since)
                        fps_frames, fps_since = 0, time.monotonic()
                    frame_height_px, frame_width_px = frame_bgr.shape[:2]
                    frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                    frame_timestamp_ms = max(int(round(time_s * 1000)), last_frame_timestamp_ms + 1)
                    last_frame_timestamp_ms = frame_timestamp_ms      # MediaPipe needs strictly rising times
                    result = landmarker.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb), frame_timestamp_ms)

                    if result.face_landmarks:
                        landmarks_px = np.array([(p.x * frame_width_px, p.y * frame_height_px)
                                                 for p in result.face_landmarks[0]], np.float32)
                        roi_shapes = roi.roi_polygons(landmarks_px, cfg.roi_shrink)
                        mean_raw, _, pixel_counts, clipped_per_roi = roi.roi_stats(
                            frame_rgb, roi_shapes, lut, cfg.clip_low, cfg.clip_high)
                        face_brightness = (float(np.nanmean(mean_raw)) if np.isfinite(mean_raw).any()
                                           else float("nan"))                # mean R, G, B of the skin
                        clipped_fraction = (float(np.nanmean(clipped_per_roi))
                                            if np.isfinite(clipped_per_roi).any() else float("nan"))
                        if np.all(np.isfinite(mean_raw[:, 1])):
                            analyzer.add(time_s, mean_raw[:, 1])          # green channel of the 3 regions
                        face_lost_since = None
                    else:
                        landmarks_px = roi_shapes = face_brightness = clipped_fraction = None
                        face_lost_since = time_s if face_lost_since is None else face_lost_since
                        if time_s - face_lost_since > FACE_LOST_RESET_S:
                            analyzer.reset()
                            analysis = None

                    shown[WINDOWS[0][0]] = build_landmarks_window(
                        frame_bgr, landmarks_px, used_landmark_indices, status,
                        fps, face_brightness, clipped_fraction, is_camera=not is_file)
                    shown[WINDOWS[1][0]] = build_roi_window(frame_bgr, roi_shapes, pixel_counts)
                    if not plotter_busy and time_s - last_analysis_time_s >= ANALYSIS_EVERY_S:
                        last_analysis_time_s = time_s
                        analysis = analyzer.analyze()
                        plot_conn.send((analyzer, analysis))     # pickled right here = a snapshot of now
                        plotter_busy = True
                    if is_file:                                              # play a file at its natural speed
                        wait = (playback_start_time_s + time_s) - time.monotonic()
                        if wait > 0:
                            time.sleep(min(wait, 0.05))

            if plotter_busy and plot_conn.poll():               # new plots ready? (never waits)
                for (title, _, _), img in zip(WINDOWS[2:], plot_conn.recv()):
                    shown[title] = img
                plotter_busy = False

            for title, _, _ in WINDOWS:
                cv2.imshow(title, fit_image(shown[title], cell_size))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
                fps_frames, fps_since = 0, time.monotonic()   # do not count the pause as slow frames
    finally:
        plotter.terminate()
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
