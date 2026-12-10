"""EVM and heart rate from the back or the side of the head (no face needed).

    python scripts/live_evm_head.py --view tyl                     # camera 0, mark the head with the mouse
    python scripts/live_evm_head.py --view bok --source clip.mp4
    python scripts/live_evm_head.py --view tyl --source clip.mp4 --box 200,75,240,260 \\
           --record evm_tyl.mp4 --summary evm_tyl.png --no-window   # render to files, no window

live_evm.py needs MediaPipe's face mesh, which fails on a profile and has nothing to find on the back
of a head. This demo follows the head itself (rppg/head.py) and measures the pulse two ways:

    ruch   the head jolts ~0.1-0.5 px with every heartbeat (ballistocardiography): ~150 points on
           the hair / ear / jaw are tracked (optical flow), their up-down paths band-passed, PCA
           finds the shared rhythm. From the back this is the main signal.
    kolor  the visible skin (neck and ears from the back; cheek, temple, ear and jaw from the side),
           found by a skin-colour rule around the tracked head, POS method. From the side this is
           usually the clearer one.

The clearer of the two gives the heart rate (both agree -> averaged).

One window, three parts:
    left    the camera picture: tracked head (ellipse), tracked points, skin found (green outline)
    right   the same picture with the pulse amplified (EVM, rppg/evm.py): the skin blushes and pales
            with every beat (colour x80), the head visibly nods (motion x20); band centred on the
            measured heart rate
    bottom  both pulse signals of the last 8 s (ruch, kolor), how clear each one is, and the result

--summary saves a picture for reports: the EVM frame at the top and at the bottom of a beat, where
the two differ (= where the pulse shows), both signals and their spectra.

Keys: SPACE pause, T mode, C blush / true colours, + / - gain, R mark the head again, S save the
summary picture now, Q or Esc quit.
"""
import argparse
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR.parent))   # "import rppg"
sys.path.insert(0, str(SCRIPTS_DIR))          # "import live_demo2": video source, text drawing

from live_demo2 import (FpsCounter, VideoSource, choose_source_in_window, put_text,       # noqa: E402
                        GREY, LIME, RED, WHITE, YELLOW, HEART_RATE_MIN_BPM, HEART_RATE_MAX_BPM, KEY_ESC)
from rppg.evm import StreamingColorMagnifier, StreamingMotionMagnifier                  # noqa: E402
from rppg.head import MIN_QUALITY, VIEWS, WINDOW_S, HeadPulse, feather, head_ellipse_mask   # noqa: E402

# =============================================================================
# Settings (EVM ones as in live_evm.py)
# =============================================================================
COLOR_GAIN = 80.0
MOTION_GAIN = 20.0
MODES = ["kolor + ruch", "kolor", "ruch"]
BLUSH = True
MAX_COLOR_BOOST = 0.1
PYRAMID_LEVELS = 4
BAND_HALF_WIDTH_HZ = 0.25      # band = heart rate +- 15 BPM once the estimate is clear
BAND_MOVE_BPM = 6.0
ANALYSIS_EVERY_S = 0.5
MOTION_FADE = (0.15, 0.40)     # head speed in head widths per second: full boost below, none above
SKIN_FEATHER_PX = 4.0          # soft edge of the skin mask for colour EVM
PANEL_W, PANEL_H = 640, 480
WAVE_H = 200
SUMMARY_FRAMES = 60            # the last 2 s of frames are kept for the summary picture
WINDOW_TITLE = "EVM - tyl i bok glowy"   # ASCII: OpenCV uses it as the window's name
SIGNAL_COLORS = {"ruch": (255, 190, 80), "kolor": (90, 90, 255)}   # BGR: blue-ish motion, red colour


def main():
    args = parse_args()
    source = args.source if args.source is not None else choose_source_in_window()
    if source is None:
        print("No source chosen, exiting.")
        return
    video = VideoSource(source)
    if args.no_window:
        video.wait_until_due = lambda time_s: None
    first_bgr, first_s = read_first_frame(video)
    scale = (PANEL_W / first_bgr.shape[1], PANEL_H / first_bgr.shape[0])
    first_bgr = cv2.resize(first_bgr, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
    if args.box:
        box = tuple(v * s for v, s in zip(args.box, scale * 2))
    elif args.no_window:
        sys.exit("--no-window needs --box x,y,w,h (where the head is in the first frame)")
    else:
        box = select_head(first_bgr, args.view)
    if box is None:
        print("No head marked, exiting.")
        return

    demo = HeadEvm(video, args.view, box, first_bgr, first_s, args.color_gain, args.motion_gain,
                   MODES.index(args.mode))
    writer = None
    try:
        while True:
            frame_bgr, time_s = video.read()
            if video.camera_failed or (video.ended and args.no_window):
                break
            if frame_bgr is not None:
                demo.process(cv2.resize(frame_bgr, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA), time_s)
                if args.record:
                    writer = writer or open_writer(args.record, demo.picture, video)
                    writer.write(demo.picture)
                video.wait_until_due(time_s)
            if args.no_window:
                continue
            cv2.imshow(WINDOW_TITLE, demo.picture)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("r") and demo.last_frame is not None:
                new_box = select_head(demo.last_frame, args.view)
                if new_box is not None:
                    demo.restart(new_box)
            elif key == ord("s"):
                save_summary(demo, args.summary or "evm_head_summary.png")
            elif not demo.handle_key(key):
                break
    finally:
        if writer is not None:
            writer.release()
            print(f"Saved: {args.record}")
        if args.summary:
            save_summary(demo, args.summary)
        if demo.estimate is not None:
            e = demo.estimate
            print(f"Heart rate: {e.heart_rate_bpm:.1f} BPM from {e.source} (quality {e.quality:.2f}, "
                  f"{'clear' if e.is_clear else 'NOT clear'})")
        video.close()
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="EVM and heart rate from the back or the side of the head")
    parser.add_argument("--source", type=lambda s: int(s) if s.isdigit() else s,
                        help="camera number (e.g. 0) or a video file; omit to get a chooser window")
    parser.add_argument("--view", choices=sorted(VIEWS), default="tyl",
                        help="tyl = back of the head, bok = side (profile), przod = face")
    parser.add_argument("--box", type=lambda s: tuple(float(v) for v in s.split(",")),
                        help="x,y,w,h of the head in the first frame (video pixels); omit to mark it with the mouse")
    parser.add_argument("--mode", choices=MODES, default=MODES[0])
    parser.add_argument("--color-gain", type=float, default=COLOR_GAIN)
    parser.add_argument("--motion-gain", type=float, default=MOTION_GAIN)
    parser.add_argument("--record", help="also save the window to this .mp4 file")
    parser.add_argument("--summary", help="save a summary picture (.png) at the end")
    parser.add_argument("--no-window", action="store_true", help="no window, only --record / --summary")
    args = parser.parse_args()
    if args.box is not None and len(args.box) != 4:
        parser.error("--box needs four numbers: x,y,w,h")
    if args.no_window and not (args.record or args.summary):
        parser.error("--no-window needs --record or --summary")
    return args


def read_first_frame(video):
    for _ in range(100):                   # a camera may give a few empty frames at the start
        frame_bgr, time_s = video.read()
        if frame_bgr is not None:
            return frame_bgr, time_s
    sys.exit("The source gives no frames.")


def select_head(frame_bgr, view):
    """Mark the head with the mouse (OpenCV's selectROI). Returns (x, y, w, h) or None."""
    picture = frame_bgr.copy()
    put_text(picture, f"Zaznacz {VIEWS[view].label} myszka, potem ENTER (C = anuluj)", (12, 10), 0.55, WHITE)
    x, y, w, h = cv2.selectROI(WINDOW_TITLE, picture, showCrosshair=False)
    return (x, y, w, h) if w > 10 and h > 10 else None


def open_writer(path, picture, video):
    fps = 30.0 if video.is_camera else video.file_fps
    height_px, width_px = picture.shape[:2]
    return cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width_px, height_px))


# =============================================================================
# The demo
# =============================================================================
class HeadEvm:
    def __init__(self, video, view, box, first_bgr, first_s, color_gain, motion_gain, mode_index=0):
        self.video = video
        self.view = view
        self.color_gain = color_gain
        self.motion_gain = motion_gain
        self.mode_index = mode_index
        self.blush = BLUSH
        self.fps = FpsCounter()
        self.sample_rate_hz = 30.0 if video.is_camera else video.file_fps
        wide_band = (HEART_RATE_MIN_BPM / 60, HEART_RATE_MAX_BPM / 60)
        self.magnifier = StreamingColorMagnifier(self.sample_rate_hz, *wide_band, levels=PYRAMID_LEVELS)
        self.motion_magnifier = StreamingMotionMagnifier(self.sample_rate_hz, *wide_band, levels=PYRAMID_LEVELS)
        self.motion_weight = 1.0
        self.last_frame = first_bgr
        self.recent = deque(maxlen=SUMMARY_FRAMES)     # (time_s, original bgr, magnified bgr, colour pulse)
        self.picture = np.zeros((PANEL_H + WAVE_H, 2 * PANEL_W, 3), np.uint8)
        self.first_s = first_s
        self.restart(box, first_bgr, first_s)

    def restart(self, box, frame_bgr=None, time_s=None):
        frame_bgr = self.last_frame if frame_bgr is None else frame_bgr
        time_s = self.video_time_s if time_s is None else time_s
        self.pulse = HeadPulse(self.view, box, cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), time_s)
        self.estimate = None
        self.last_analysis_s = -1e9
        self.video_time_s = time_s

    # --- every frame ---------------------------------------------------------
    def process(self, frame_bgr, time_s):
        self.fps.count_frame()
        self.last_frame = frame_bgr
        self.video_time_s = time_s
        frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

        # 1. follow the head, find the skin, every 0.5 s: heart rate from motion + colour
        self.pulse.update(frame_rgb, time_s)
        if time_s - self.last_analysis_s >= ANALYSIS_EVERY_S:
            self.last_analysis_s = time_s
            self.estimate = self.pulse.analyze()
            self.update_band()

        # 2. how much boost: none while the head moves on purpose
        low, high = MOTION_FADE
        target = float(np.clip((high - self.pulse.tracker.speed) / (high - low), 0.0, 1.0))
        self.motion_weight += 0.2 * (target - self.motion_weight)

        # 3. EVM: colour on the skin, motion on the head, both filters see every frame
        frame = frame_rgb.astype(np.float32) / 255.0
        mode = MODES[self.mode_index]
        skin = feather(self.pulse.skin, SKIN_FEATHER_PX)
        color_gain = self.color_gain * self.motion_weight if "kolor" in mode else 0.0
        magnified, pulse_layer = self.magnifier.magnify(frame, color_gain, skin, self.blush, MAX_COLOR_BOOST)
        motion_gain = self.motion_gain * self.motion_weight if "ruch" in mode else 0.0
        motion = self.motion_magnifier.motion_layer(frame, motion_gain)
        motion *= head_ellipse_mask(self.pulse.tracker.box, frame.shape)
        magnified = np.clip(magnified + motion[:, :, None], 0.0, 1.0)
        magnified_bgr = cv2.cvtColor((magnified * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        small_skin = cv2.resize(skin, (pulse_layer.shape[1], pulse_layer.shape[0]), interpolation=cv2.INTER_AREA)
        skin_pulse = float((pulse_layer[:, :, 1] * small_skin).sum() / max(small_skin.sum(), 1e-6))
        self.recent.append((time_s, frame_bgr, magnified_bgr, -skin_pulse))      # green down = more blood
        self.picture = self.draw(frame_bgr, magnified_bgr)

    def update_band(self):
        if self.estimate is None or not self.estimate.is_clear:
            return
        heart_rate_hz = self.estimate.heart_rate_bpm / 60
        low_hz, high_hz = self.magnifier.band_hz
        is_wide = high_hz - low_hz > 2 * BAND_HALF_WIDTH_HZ + 1e-6
        if is_wide or abs(heart_rate_hz - (low_hz + high_hz) / 2) * 60 > BAND_MOVE_BPM:
            band = (max(0.5, heart_rate_hz - BAND_HALF_WIDTH_HZ), heart_rate_hz + BAND_HALF_WIDTH_HZ)
            self.magnifier.set_band(self.sample_rate_hz, *band)
            self.motion_magnifier.set_band(self.sample_rate_hz, *band)

    def handle_key(self, key):
        if key in (ord("q"), KEY_ESC):
            return False
        if key == ord(" "):
            self.video.paused = not self.video.paused
            self.fps.restart()
        elif key == ord("c"):
            self.blush = not self.blush
        elif key == ord("t"):
            self.mode_index = (self.mode_index + 1) % len(MODES)
        elif key in (ord("+"), ord("=")):
            self.color_gain *= 1.25
            self.motion_gain *= 1.25
        elif key == ord("-"):
            self.color_gain /= 1.25
            self.motion_gain /= 1.25
        return True

    # --- drawing -------------------------------------------------------------
    def draw(self, frame_bgr, magnified_bgr):
        left = frame_bgr.copy()
        x, y, w, h = self.pulse.tracker.box
        cv2.ellipse(left, (int(x + w / 2), int(y + h / 2)), (int(w / 2), int(h / 2)), 0, 0, 360, YELLOW, 1, cv2.LINE_AA)
        for point in self.pulse.tracker.points():
            cv2.circle(left, (int(point[0]), int(point[1])), 1, SIGNAL_COLORS["ruch"], -1)
        contours, _ = cv2.findContours(self.pulse.skin.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(left, contours, -1, LIME, 1, cv2.LINE_AA)
        put_text(left, f"oryginał · {VIEWS[self.view].label}", (12, 10), 0.7, WHITE)
        put_text(left, "żółty = śledzona głowa, kropki = punkty ruchu, zielony = skóra", (12, 38), 0.45, WHITE)
        if self.fps.value > 0:
            put_text(left, f"{self.fps.value:.0f} kl./s", (12, 60), 0.45, LIME if self.fps.value >= 18 else YELLOW)

        right = magnified_bgr.copy()
        mode = MODES[self.mode_index]
        gains = []
        if "kolor" in mode:
            gains.append(f"kolor x{self.color_gain * self.motion_weight:.0f}")
        if "ruch" in mode:
            gains.append(f"ruch x{self.motion_gain * self.motion_weight:.0f}")
        low_hz, high_hz = self.magnifier.band_hz
        put_text(right, "EVM: " + ", ".join(gains), (12, 10), 0.7, WHITE)
        put_text(right, f"pasmo {low_hz * 60:.0f}-{high_hz * 60:.0f} BPM", (12, 38), 0.45, WHITE)
        if self.motion_weight < 0.5:
            put_text(right, "ruch głowy - wzmocnienie wyciszone", (12, 60), 0.5, YELLOW)
        elif len(self.pulse.tracker.tracks) < 20:
            put_text(right, "głowa zgubiona - R = zaznacz ponownie", (12, 60), 0.5, RED)
        return np.vstack([np.hstack([left, right]), self.draw_wave()])

    def draw_wave(self):
        strip = np.full((WAVE_H, 2 * PANEL_W, 3), 24, np.uint8)
        x0, x1 = 20, 2 * PANEL_W - 330
        rows = {"ruch": (34, 104), "kolor": (120, 190)}
        put_text(strip, f"puls z wideo, ostatnie {WINDOW_S:.0f} s (filtr 42-180 BPM)", (x0, 8), 0.45, GREY)
        estimate = self.estimate
        for name, (y0, y1) in rows.items():
            cv2.rectangle(strip, (x0, y0), (x1, y1), (60, 60, 60), 1)
            signal = None if estimate is None else (estimate.motion if name == "ruch" else estimate.colour)
            label = {"ruch": "ruch głowy (PCA punktów)", "kolor": "kolor skóry (POS)"}[name]
            if signal is None:
                put_text(strip, f"{label}: brak sygnału", (x0 + 8, y0 + 6), 0.42, GREY)
                continue
            values = np.clip(signal.waveform / 2.5, -1, 1)
            xs = x1 - (signal.time_s[-1] - signal.time_s) / WINDOW_S * (x1 - x0)
            ys = (y0 + y1) / 2 - values * (y1 - y0) / 2 * 0.9
            chosen = name in estimate.source
            color = SIGNAL_COLORS[name] if signal.quality >= MIN_QUALITY else GREY
            cv2.polylines(strip, [np.stack([xs, ys], 1).round().astype(np.int32)], False, color, 2 if chosen else 1,
                          cv2.LINE_AA)
            put_text(strip, f"{label}: {signal.heart_rate_bpm:.0f} BPM, jakość {signal.quality:.2f}"
                            f"{' - wybrany' if chosen else ''}", (x0 + 8, y0 + 6), 0.42, WHITE if chosen else GREY)

        result_x = x1 + 30
        if estimate is None:
            seconds = self.pulse.seconds_collected()
            put_text(strip, "zbieram sygnał...", (result_x, 50), 0.6, GREY)
            put_text(strip, f"{seconds:.0f} / {WINDOW_S + 1:.0f} s", (result_x, 85), 0.6, GREY)
        else:
            color = SIGNAL_COLORS["kolor"] if estimate.is_clear else GREY
            put_text(strip, f"{estimate.heart_rate_bpm:.0f} BPM", (result_x, 34), 1.6, color)
            put_text(strip, f"źródło: {estimate.source}" if estimate.is_clear else "pik słaby - wynik niepewny",
                     (result_x, 96), 0.5, GREY if estimate.is_clear else YELLOW)
            put_text(strip, f"jakość {estimate.quality:.2f} (pewny od {MIN_QUALITY:.2f})", (result_x, 122), 0.45, GREY)
        put_text(strip, "SPACJA pauza · T tryb · C kolor · +/- wzmocnienie · R zaznacz głowę · S zapisz podsumowanie · Q wyjście",
                 (x0, WAVE_H - 3), 0.4, GREY, anchor="bottom-left")
        return strip


# =============================================================================
# Summary picture
# =============================================================================
def save_summary(demo, path):
    """Picture for reports: EVM at the top and at the bottom of a beat, their difference, both signals
    and their spectra. Needs the analysis to have run (>= 9 s of video)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    estimate = demo.estimate
    if estimate is None or len(demo.recent) < 10:
        print("Summary not saved: not enough video yet (needs ~9 s).")
        return
    pulse_values = np.array([item[3] for item in demo.recent])
    top, bottom = demo.recent[int(np.argmax(pulse_values))], demo.recent[int(np.argmin(pulse_values))]
    difference = np.abs(top[2].astype(np.float32) - bottom[2].astype(np.float32)).mean(axis=2)

    fig = plt.figure(figsize=(16, 7.6), dpi=120)
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.22, wspace=0.08)
    panels = [(top[1], "oryginał"), (top[2], "EVM: szczyt uderzenia"), (bottom[2], "EVM: między uderzeniami")]
    for column, (image_bgr, title) in enumerate(panels):
        axis = fig.add_subplot(grid[0, column])
        axis.imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        axis.set_title(title)
        axis.axis("off")
    axis = fig.add_subplot(grid[0, 3])
    axis.imshow(difference, cmap="magma", vmin=0, vmax=max(np.percentile(difference, 99.5), 1))
    axis.set_title("gdzie widać puls (różnica)")
    axis.axis("off")

    colors = {"ruch": "#3d8bd9", "kolor": "#c8243a"}
    signals = [s for s in (estimate.motion, estimate.colour) if s is not None]
    wave_axis = fig.add_subplot(grid[1, :2])
    spectrum_axis = fig.add_subplot(grid[1, 2:])
    for offset, signal in enumerate(signals):
        chosen = signal.name in estimate.source
        label = f"{signal.name}: {signal.heart_rate_bpm:.0f} BPM, jakość {signal.quality:.2f}"
        wave_axis.plot(signal.time_s, signal.waveform + 4 * offset, color=colors[signal.name], lw=2 if chosen else 1,
                       label=label)
        spectrum_axis.plot(signal.bpm_axis, signal.spectrum, color=colors[signal.name], lw=2 if chosen else 1,
                           label=label)
    wave_axis.set_xlabel("czas [s]")
    wave_axis.set_yticks([])
    wave_axis.set_title("sygnał pulsu (po filtrze 42-180 BPM)")
    wave_axis.legend(loc="upper left", fontsize=9)
    spectrum_axis.axvspan(HEART_RATE_MIN_BPM, HEART_RATE_MAX_BPM, color="#e3f1e8", zorder=0)
    spectrum_axis.axvline(estimate.heart_rate_bpm, color="#16202a", ls="--", lw=1)
    spectrum_axis.set_xlim(0, 240)
    spectrum_axis.set_xlabel("BPM")
    spectrum_axis.set_yticks([])
    spectrum_axis.set_title("widmo (FFT)")
    spectrum_axis.legend(loc="upper right", fontsize=9)
    fig.suptitle(f"{VIEWS[demo.view].label}: {estimate.heart_rate_bpm:.0f} BPM ze źródła „{estimate.source}”"
                 f"{'' if estimate.is_clear else ' (NIEPEWNE)'}", fontsize=16, fontweight="bold")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
