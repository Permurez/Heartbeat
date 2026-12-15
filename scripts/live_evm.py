"""Live Eulerian Video Magnification: watch the pulse colour your face and move your head.

    python scripts/live_evm.py                         # a small window asks: camera or video file
    python scripts/live_evm.py --source 0              # camera number 0
    python scripts/live_evm.py --source clip.mp4 --record evm.mp4    # also save what is shown
    python scripts/live_evm.py --source clip.mp4 --record evm.mp4 --no-window   # render only, fast

One window, three parts:
    left    the camera picture + the skin mask (where the boost is allowed)
    right   the same picture with the pulse amplified (EVM), in one of three modes (key T):
              kolor + ruch   both of the below (default)
              kolor          colour x80: the face flushes and pales with every heartbeat
                             (shown as a red blush; key C switches to the pulse's true colours)
              ruch           motion x20: the tiny nod of the head with every heartbeat (blood
                             pumped up the neck arteries) becomes a visible sway
    bottom  the pulse layer averaged over the face, last 8 s (= the "heartbeat line"), the heart
            rate (GREEN colour, live_demo2.py), and - for comparison - a head-motion pulse (the
            same ballistocardiography as the back/side of the head, rppg/head.py) measured but
            NOT trusted: on the full UBFC-rPPG set it turned out to be noise, not a real second
            signal (see rppg/evaluate.py and notebooks/03_presentation.ipynb, section 9) - shown
            anyway, because that is itself worth seeing

What happens to every frame (rppg/evm.py):

    colour  frame -> blurred + shrunk 16x (Gaussian pyramid) -> every small pixel through a
            band-pass around the heart rate -> enlarged back -> x gain -> only on skin -> added
    motion  brightness -> Laplacian pyramid (edges of different sizes) -> every pixel of every
            level through the same band-pass -> x gain per level -> summed -> only on the head -> added

Why it is more than a pretty picture:
  * the EVM band follows the heart rate measured live (rPPG), so it amplifies YOUR pulse, not a
    fixed guess: once the estimate is steady, the band narrows to HR +- 15 BPM;
  * the boost is limited to the skin (MediaPipe face mesh), so the background noise stays dark;
  * head motion fades the boost out, because colour EVM turns motion into flashing edges;
    "ruch" on screen tells you that the picture is not trustworthy right now.

Keys: SPACE pause, T mode, C blush / true colours, + / - gain, B auto band on/off, M mask on/off, Q or Esc quit.
"""
import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR.parent))   # "import rppg"
sys.path.insert(0, str(SCRIPTS_DIR))          # "import live_demo2": face detector, video source, rPPG analysis

from live_demo2 import (FaceDetector, FpsCounter, GreenSignal, VideoSource, analyze,   # noqa: E402
                        choose_source_in_window, measure_skin, put_text,
                        GREY, LIME, RED, WHITE, YELLOW, HEART_RATE_MIN_BPM, HEART_RATE_MAX_BPM, KEY_ESC)
from rppg import head, roi                                                            # noqa: E402
from rppg.evm import StreamingColorMagnifier, StreamingMotionMagnifier                 # noqa: E402
from rppg.timeseries import resample_uniform                                          # noqa: E402

# =============================================================================
# Settings
# =============================================================================
COLOR_GAIN = 80.0            # how many times the pulse colour change is amplified (keys + / -)
MOTION_GAIN = 20.0           # how many times the pulse motion is amplified (keys + / -)
MODES = ["kolor + ruch", "kolor", "ruch"]   # key T cycles through them
BLUSH = True                    # show the pulse as blush / pale (key C); False = its true colours
                                # (dark-magenta <-> pale-green), see StreamingColorMagnifier.magnify
MAX_COLOR_BOOST = 0.1           # soft limit of the colour boost: 25 of 255 levels (see StreamingColorMagnifier)
PYRAMID_LEVELS = 4           # 640x480 -> 40x30: blur strong enough to kill pixel noise, keep the pulse
BAND_HALF_WIDTH_HZ = 0.25    # auto band = heart rate +- 0.25 Hz (+- 15 BPM), as in the offline demo
BAND_MOVE_BPM = 6.0          # re-centre the band only if the heart rate moved more than this
                             # (every re-design restarts the filter, so the picture settles again ~1 s)
MIN_PEAK_PROMINENCE = 3.0    # trust the heart rate for the band only if its peak is 3x the band median
ANALYSIS_EVERY_S = 0.5       # how often the rPPG heart rate is recomputed
MOTION_FADE = (0.15, 0.40)   # face speed in face widths per second: full boost below, none above
MASK_MARGIN = 0.04           # mask margins (face edge, eyes, mouth) as a share of the face width
MASK_FEATHER = 0.03          # soft mask edge, same unit: a hard edge would show as a ring around the face
HEAD_MARGIN = 0.35           # motion mask = face grown by this share of its width (hair, ears, jaw line:
                             # the edges whose motion we want to see), feathered by half of it
WAVE_SECONDS = 8.0           # length of the heartbeat line at the bottom
PANEL_W, PANEL_H = 640, 480  # each video panel
WAVE_H = 170                 # height of the bottom strip
WINDOW_TITLE = "EVM na zywo"   # ASCII: OpenCV also uses it as the window's name

LEFT_EYE = [33, 133, 160, 159, 158, 144, 145, 153]      # MediaPipe face-mesh points around the eyes
RIGHT_EYE = [362, 263, 387, 386, 385, 373, 374, 380]    # and the mouth: blinking and talking are
MOUTH = [61, 291, 0, 17, 39, 269, 181, 405]             # motion, so they are left out of the mask
FACE_LOST_RESET_S = 1.0     # same rule as live_demo2.GreenSignal: forget the buffer if the face is gone this long


# =============================================================================
# An independent (not colour-based) heart rate: head motion
# =============================================================================
class MotionSignal:
    """y position of rppg.roi.MOTION_LANDMARKS, frame after frame, over the last head.WINDOW_S + 1 s.

    MediaPipe already gives the same point id in every frame, so (unlike rppg.head's optical-flow
    tracker for the back/side of the head) no re-tracking is needed: analyze() just resamples the
    buffer onto an even grid and hands it to rppg.head.motion_pulse_from_paths."""

    def __init__(self):
        self.time_s = deque()
        self.y = deque()               # per frame: (len(roi.MOTION_LANDMARKS),)
        self.face_lost_since_s = None

    def add(self, time_s, landmarks_px):
        if landmarks_px is None:
            if self.face_lost_since_s is None:
                self.face_lost_since_s = time_s
            if time_s - self.face_lost_since_s > FACE_LOST_RESET_S:
                self.clear()
            return
        self.face_lost_since_s = None
        self.time_s.append(float(time_s))
        self.y.append(landmarks_px[roi.MOTION_LANDMARKS, 1])
        while self.time_s[-1] - self.time_s[0] > head.WINDOW_S + 1.0:
            self.time_s.popleft()
            self.y.popleft()

    def clear(self):
        self.time_s.clear()
        self.y.clear()

    def seconds_collected(self):
        return self.time_s[-1] - self.time_s[0] if len(self.time_s) >= 2 else 0.0

    def analyze(self):
        """head.SignalResult from the last head.WINDOW_S seconds, or None (not enough data, or
        fewer than 8 landmarks survived - see rppg.head.motion_pulse_from_paths)."""
        if self.seconds_collected() < head.WINDOW_S:
            return None
        time_s = np.asarray(self.time_s)
        grid_s = np.arange(time_s[-1] - head.WINDOW_S, time_s[-1] + 1e-9, 1.0 / head.SAMPLE_RATE_HZ)
        _, y_even, _, _ = resample_uniform(time_s, np.asarray(self.y), head.SAMPLE_RATE_HZ, "linear",
                                           0.2, time_grid_s=grid_s)
        return head.motion_pulse_from_paths(y_even, head.SAMPLE_RATE_HZ)


def main():
    args = parse_args()
    source = args.source if args.source is not None else choose_source_in_window()
    if source is None:
        print("No source chosen, exiting.")
        return
    face_detector = FaceDetector()
    video = VideoSource(source)
    if args.no_window:
        video.wait_until_due = lambda time_s: None    # render a file as fast as possible
    demo = LiveEvm(video, args.color_gain, args.motion_gain, MODES.index(args.mode))
    writer = None
    try:
        while True:
            frame_bgr, time_s = video.read()
            if video.camera_failed or (video.ended and args.no_window):
                break
            if frame_bgr is not None:
                demo.process(frame_bgr, time_s, face_detector)
                if args.record:
                    writer = writer or open_writer(args.record, demo.picture, video)
                    writer.write(demo.picture)
                video.wait_until_due(time_s)
            if args.no_window:
                continue
            cv2.imshow(WINDOW_TITLE, demo.picture)
            if not demo.handle_key(cv2.waitKey(1) & 0xFF):
                break
    finally:
        if writer is not None:
            writer.release()
            print(f"Saved: {args.record}")
        video.close()
        face_detector.close()
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="Live Eulerian Video Magnification of the pulse")
    parser.add_argument("--source", type=lambda s: int(s) if s.isdigit() else s,
                        help="camera number (e.g. 0) or a video file; omit to get a chooser window")
    parser.add_argument("--mode", choices=MODES, default=MODES[0], help="what to amplify (key T on screen)")
    parser.add_argument("--color-gain", type=float, default=COLOR_GAIN, help=f"default {COLOR_GAIN:.0f}")
    parser.add_argument("--motion-gain", type=float, default=MOTION_GAIN, help=f"default {MOTION_GAIN:.0f}")
    parser.add_argument("--record", help="also save the window to this .mp4 file")
    parser.add_argument("--no-window", action="store_true", help="no window, only --record (for files)")
    args = parser.parse_args()
    if args.no_window and not args.record:
        parser.error("--no-window needs --record")
    return args


def open_writer(path, picture, video):
    fps = 30.0 if video.is_camera else video.file_fps
    height_px, width_px = picture.shape[:2]
    return cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width_px, height_px))


# =============================================================================
# The demo: state that lives from frame to frame
# =============================================================================
class LiveEvm:
    def __init__(self, video, color_gain, motion_gain, mode_index=0):
        self.video = video
        self.color_gain = color_gain
        self.motion_gain = motion_gain
        self.mode_index = mode_index
        self.auto_band = True
        self.use_mask = True
        self.blush = BLUSH
        self.fps = FpsCounter()
        self.sample_rate_hz = 30.0 if video.is_camera else video.file_fps
        wide_band = (HEART_RATE_MIN_BPM / 60, HEART_RATE_MAX_BPM / 60)       # 0.7-3 Hz until we know the HR
        self.magnifier = StreamingColorMagnifier(self.sample_rate_hz, *wide_band, levels=PYRAMID_LEVELS)
        self.motion_magnifier = StreamingMotionMagnifier(self.sample_rate_hz, *wide_band, levels=PYRAMID_LEVELS)
        self.signal = GreenSignal()                 # rPPG: green of 3 skin regions, last 9 s
        self.motion_signal = MotionSignal()         # independent check: head motion, last 9 s
        self.analysis = None
        self.motion_result = None                   # head.SignalResult or None (shown, not trusted - see update_fusion)
        self.colour_result = None                   # head.SignalResult or None
        self.fused = None                           # == self.colour_result once available
        self.last_analysis_s = -1e9
        self.wave = deque()                         # (time_s, mean pulse layer over the face)
        self.previous_face = None                   # (time_s, centre_px, face_width_px) for the motion check
        self.motion_weight = 1.0                    # 1 = full boost, 0 = boost faded out by motion
        self.picture = np.zeros((PANEL_H + WAVE_H, 2 * PANEL_W, 3), np.uint8)

    # --- every frame ---------------------------------------------------------
    def process(self, frame_bgr, time_s, face_detector):
        self.fps.count_frame()
        frame_bgr = cv2.resize(frame_bgr, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
        frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        landmarks_px = face_detector.find_landmarks(frame_rgb, time_s)

        # 1. rPPG heart rate (unchanged pipeline), now and then -> where to put the EVM band
        self.signal.add(time_s, measure_skin(frame_rgb, landmarks_px) if landmarks_px is not None else None)
        self.motion_signal.add(time_s, landmarks_px)
        if time_s - self.last_analysis_s >= ANALYSIS_EVERY_S:
            self.last_analysis_s = time_s
            self.analysis = analyze(self.signal)
            self.update_band()
            self.update_fusion()

        # 2. where the boost is allowed, and how much of it (motion)
        skin_mask = face_mask(landmarks_px, frame_bgr.shape[:2]) if landmarks_px is not None else None
        self.update_motion(landmarks_px, time_s)

        # 3. EVM: both magnifiers see every frame (their filters need an unbroken stream), the
        #    mode decides which boosts are shown; only on skin / head, and only while the head is still
        frame = frame_rgb.astype(np.float32) / 255.0
        mode = MODES[self.mode_index]
        mask = skin_mask if (self.use_mask and skin_mask is not None) else None
        color_gain = self.color_gain * self.motion_weight if "kolor" in mode else 0.0
        magnified, pulse = self.magnifier.magnify(frame, color_gain, mask, self.blush, MAX_COLOR_BOOST)
        # Motion is measured on the ORIGINAL frame: the colour boost would otherwise look like motion
        motion_mask = (head_mask(landmarks_px, frame_bgr.shape[:2])
                       if (self.use_mask and landmarks_px is not None) else None)
        motion_gain = self.motion_gain * self.motion_weight if "ruch" in mode else 0.0
        motion = self.motion_magnifier.motion_layer(frame, motion_gain)
        if motion_mask is not None:
            motion *= motion_mask
        magnified = np.clip(magnified + motion[:, :, None], 0.0, 1.0)
        if skin_mask is not None:
            small_mask = cv2.resize(skin_mask, (pulse.shape[1], pulse.shape[0]), interpolation=cv2.INTER_AREA)
            self.add_wave_sample(time_s, float((pulse[:, :, 1] * small_mask).sum() / max(small_mask.sum(), 1e-6)))

        magnified_bgr = cv2.cvtColor((magnified * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        self.picture = self.draw(frame_bgr, magnified_bgr, skin_mask)

    def update_band(self):
        """Centre the EVM band on the measured heart rate once the estimate is clear."""
        if not self.auto_band or self.analysis is None or self.analysis.peak_prominence < MIN_PEAK_PROMINENCE:
            return
        heart_rate_hz = self.analysis.heart_rate_bpm / 60
        low_hz, high_hz = self.magnifier.band_hz
        is_wide = high_hz - low_hz > 2 * BAND_HALF_WIDTH_HZ + 1e-6
        if is_wide or abs(heart_rate_hz - (low_hz + high_hz) / 2) * 60 > BAND_MOVE_BPM:
            self.set_band(max(0.5, heart_rate_hz - BAND_HALF_WIDTH_HZ), heart_rate_hz + BAND_HALF_WIDTH_HZ)

    def update_fusion(self):
        """Colour (GREEN) and head motion, measured and scored the same way (head.pulse_quality).

        Measured on the full UBFC-rPPG set (rppg/evaluate.py, notebooks/03_presentation.ipynb
        section 9): unlike the back/side of the head (rppg.head, optical flow on real texture),
        this motion signal - MediaPipe's *semantic* landmark predictions - does not carry a
        usable heart rate: pearsonr(motion, reference) ~ 0 over 2362 windows, and a higher
        head.pulse_quality score does not mean a more correct one (confidently-wrong beats
        correctly-uncertain). So it is shown (ruch, for transparency - this is a real, if
        negative, finding) but never allowed to override colour: self.fused is colour-only."""
        self.motion_result = self.motion_signal.analyze()
        self.colour_result = None
        if self.analysis is not None:
            colour_bpm, colour_quality, _, _ = head.pulse_quality(self.analysis.mean_filtered, head.SAMPLE_RATE_HZ)
            self.colour_result = head.SignalResult("kolor", None, None, None, None,
                                                   colour_bpm, colour_quality, "GREEN")
        self.fused = self.colour_result

    def set_band(self, low_hz, high_hz):
        self.magnifier.set_band(self.sample_rate_hz, low_hz, high_hz)
        self.motion_magnifier.set_band(self.sample_rate_hz, low_hz, high_hz)

    def update_motion(self, landmarks_px, time_s):
        """Face speed (face widths per second) -> how much of the boost is shown. Smoothed, so the
        boost fades in and out instead of blinking."""
        target = 0.0
        if landmarks_px is not None:
            centre_px = landmarks_px.mean(axis=0)
            face_width_px = max(float(np.ptp(landmarks_px[:, 0])), 1.0)
            if self.previous_face is not None:
                previous_s, previous_centre, _ = self.previous_face
                dt_s = max(time_s - previous_s, 1e-3)
                speed = np.linalg.norm(centre_px - previous_centre) / face_width_px / dt_s
                low, high = MOTION_FADE
                target = float(np.clip((high - speed) / (high - low), 0.0, 1.0))
            self.previous_face = (time_s, centre_px, face_width_px)
        else:
            self.previous_face = None
        self.motion_weight += 0.2 * (target - self.motion_weight)     # ~5 frames to follow

    def add_wave_sample(self, time_s, value):
        self.wave.append((time_s, value))
        while self.wave and time_s - self.wave[0][0] > WAVE_SECONDS:
            self.wave.popleft()

    def handle_key(self, key):
        """False = quit."""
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
        elif key == ord("m"):
            self.use_mask = not self.use_mask
        elif key == ord("b"):
            self.auto_band = not self.auto_band
            if not self.auto_band:          # back to the wide band
                self.set_band(HEART_RATE_MIN_BPM / 60, HEART_RATE_MAX_BPM / 60)
        return True

    # --- drawing -------------------------------------------------------------
    def draw(self, frame_bgr, magnified_bgr, skin_mask):
        left = frame_bgr.copy()
        if skin_mask is not None:
            contours, _ = cv2.findContours((skin_mask > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(left, contours, -1, LIME, 1, cv2.LINE_AA)
        put_text(left, "oryginał", (12, 10), 0.7, WHITE)
        put_text(left, "zielony kontur = skóra (tu wzmacniamy kolor)", (12, 38), 0.45, WHITE)
        if self.fps.value > 0:
            put_text(left, f"{self.fps.value:.0f} kl./s", (12, 60), 0.45, LIME if self.fps.value >= 18 else YELLOW)

        right = magnified_bgr
        low_hz, high_hz = self.magnifier.band_hz
        mode = MODES[self.mode_index]
        gains = []
        if "kolor" in mode:
            gains.append(f"kolor x{self.color_gain * self.motion_weight:.0f}")
        if "ruch" in mode:
            gains.append(f"ruch x{self.motion_gain * self.motion_weight:.0f}")
        put_text(right, "EVM: " + ", ".join(gains), (12, 10), 0.7, WHITE)
        put_text(right, f"pasmo {low_hz * 60:.0f}-{high_hz * 60:.0f} BPM"
                        f"{' (auto)' if self.auto_band else ''}", (12, 38), 0.45, WHITE)
        if skin_mask is None:
            put_text(right, "brak twarzy w kadrze", (12, 60), 0.5, RED)
        elif self.motion_weight < 0.5:
            put_text(right, "ruch - wzmocnienie wyciszone", (12, 60), 0.5, YELLOW)

        strip = self.draw_wave()
        return np.vstack([np.hstack([left, right]), strip])

    def draw_wave(self):
        strip = np.full((WAVE_H, 2 * PANEL_W, 3), 24, np.uint8)
        plot_x0, plot_x1, plot_y0, plot_y1 = 20, 2 * PANEL_W - 300, 30, WAVE_H - 24
        put_text(strip, "puls z wideo (średnia warstwa EVM na skórze, ostatnie 8 s)", (plot_x0, 8), 0.45, GREY)
        cv2.rectangle(strip, (plot_x0, plot_y0), (plot_x1, plot_y1), (60, 60, 60), 1)
        if len(self.wave) > 2:
            times = np.array([t for t, _ in self.wave])
            values = np.array([v for _, v in self.wave])
            scale = max(np.percentile(np.abs(values), 98), 1e-6)     # robust to the odd spike
            x = plot_x1 - (times[-1] - times) / WAVE_SECONDS * (plot_x1 - plot_x0)
            y = (plot_y0 + plot_y1) / 2 - np.clip(values / scale, -1, 1) * (plot_y1 - plot_y0) / 2 * 0.9
            points = np.stack([x, y], axis=1).round().astype(np.int32)
            cv2.polylines(strip, [points], False, (90, 90, 255), 2, cv2.LINE_AA)

        result_x = plot_x1 + 30
        if self.fused is None:
            seconds = self.signal.seconds_collected()
            put_text(strip, "zbieram sygnał...", (result_x, 50), 0.6, GREY)
            put_text(strip, f"{seconds:.0f} / 8 s", (result_x, 85), 0.6, GREY)
        else:
            clear = self.fused.quality >= head.MIN_QUALITY
            put_text(strip, f"{self.fused.heart_rate_bpm:.0f} BPM", (result_x, 40), 1.6, (90, 90, 255) if clear else GREY)
            put_text(strip, "tętno z kamery (rPPG, metoda GREEN)" if clear else "pik słaby - wynik niepewny",
                     (result_x, 70), 0.4, GREY if clear else YELLOW)
            ruch = (f"ruch (nieużywany*): {self.motion_result.heart_rate_bpm:.0f} BPM"
                   if self.motion_result else "ruch: za mało śledzonych punktów")
            put_text(strip, ruch, (result_x, 95), 0.4, GREY)
            put_text(strip, "*zmierzone na UBFC-rPPG: szum punktów MediaPipe, nie bije się z pulsem",
                     (result_x, 118), 0.35, GREY)
        put_text(strip, "SPACJA pauza · T tryb · C kolor rumieńca/prawdziwy · +/- wzmocnienie · B pasmo · M maska · Q wyjście",
                 (plot_x0, WAVE_H - 3), 0.4, GREY, anchor="bottom-left")
        return strip


def face_mask(landmarks_px, shape):
    """Soft (0-1) mask of the face skin: the face outline minus eyes and mouth, with feathered
    edges. Margins scale with the face, so a face far from the camera is not eaten away."""
    height_px, width_px = shape
    face_width_px = max(float(np.ptp(landmarks_px[:, 0])), 1.0)
    margin_px = max(int(face_width_px * MASK_MARGIN), 1)
    mask = np.zeros((height_px, width_px), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(landmarks_px).astype(np.int32)), 255)
    mask = cv2.erode(mask, np.ones((margin_px, margin_px), np.uint8))   # step in from hair and background
    for part in (LEFT_EYE, RIGHT_EYE, MOUTH):
        hull = cv2.convexHull(np.round(landmarks_px[part]).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 0)
        cv2.polylines(mask, [hull], True, 0, margin_px)                  # a margin around eyes and mouth
    return cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), max(face_width_px * MASK_FEATHER, 1.0))


def head_mask(landmarks_px, shape):
    """Soft (0-1) mask of the whole head for motion EVM: the face grown outwards, so the edges
    that show the motion best (jaw, hair line, ears against the background) are inside it, while
    the rest of the room is left alone (amplified camera noise there would only distract)."""
    height_px, width_px = shape
    face_width_px = max(float(np.ptp(landmarks_px[:, 0])), 1.0)
    grow_px = max(int(face_width_px * HEAD_MARGIN), 1)
    mask = np.zeros((height_px, width_px), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(landmarks_px).astype(np.int32)), 255)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1, 2 * grow_px + 1)))
    return cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), max(grow_px / 2, 1.0))


if __name__ == "__main__":
    main()
