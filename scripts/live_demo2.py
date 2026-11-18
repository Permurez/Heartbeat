"""Live, step-by-step rPPG demo: one window per processing stage.

Does exactly what live_demo.py does, but is written to be read from top to bottom:
main() comes first and lists the six steps of the program, and every function below it
appears in the order the program uses it. Low-level drawing helpers are at the very end.

Run it from the repo root (or anywhere):

    python scripts/live_demo2.py                  # a small window asks: camera or video file
    python scripts/live_demo2.py --source 0       # camera number 0, no question
    python scripts/live_demo2.py --source clip.mp4

What happens to every frame:

    frame -> 478 face points (MediaPipe) -> 3 skin regions -> mean green of each region
          -> kept for the last 8 s -> even 30 Hz time grid -> slow drift removed
          -> band-pass 42-180 BPM -> FFT -> highest peak = heart rate

One window per stage (all text on screen is Polish, code and comments are English):
    1  the three skin regions (forehead, left cheek, right cheek) and how many pixels each has,
       frames per second and face brightness (both tell you if there is enough light)
    2  mean green value of every region over the last 8 s
    3  FFT of every region BEFORE the filter
    4  Butterworth band-pass: signal before, signal after, and what was cut out
    5  FFT of every region AFTER the filter + the chosen peak = heart rate

Keys: SPACE = pause / resume, Q or Esc = quit.

All the maths is done by the rppg package (roi, timeseries, groundtruth) - the same code
the notebooks use - so this script only collects data and draws pictures.
"""
import argparse
import multiprocessing
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # matplotlib draws into memory; the pictures are shown with cv2.imshow
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np
from scipy.signal import detrend

REPO_ROOT = Path(__file__).resolve().parents[1]      # so "import rppg" works from any folder
sys.path.insert(0, str(REPO_ROOT))

from rppg import roi                                     # noqa: E402
from rppg.config import Config                           # noqa: E402
from rppg.groundtruth import bandpass, hr_spectral       # noqa: E402
from rppg.timeseries import resample_uniform             # noqa: E402


# =============================================================================
# Settings
# =============================================================================
# Measurement settings are shared with the notebooks (rppg/config.py), so the demo measures
# exactly the way they do. The ones the demo needs are given their own names here.
_shared = Config()
WINDOW_S = _shared.window_s                         # 8 s of signal per heart-rate estimate
SAMPLE_RATE_HZ = _shared.sample_rate_hz             # 30 Hz: the even time grid the signal is resampled onto
MAX_GAP_S = _shared.max_gap_s                       # 0.1 s: samples inside a longer gap count as guessed
HEART_RATE_MIN_BPM = _shared.heart_rate_min_bpm     # 42 BPM = 0.7 Hz  } the band the filter lets through
HEART_RATE_MAX_BPM = _shared.heart_rate_max_bpm     # 180 BPM = 3.0 Hz }
ROI_SHRINK = _shared.roi_shrink                     # regions shrunk to 85 %, away from eyes, nose and hair
CLIP_LOW, CLIP_HIGH = _shared.clip_low, _shared.clip_high   # pixels <= 5 or >= 250 are left out of the means
MODEL_URL = _shared.model_url                       # MediaPipe face model (~4 MB)

# Demo-only settings
MODEL_PATH = Path.home() / ".cache" / "heartbeat" / "face_landmarker.task"   # the model is downloaded here once
ANALYSIS_EVERY_S = 0.25      # recompute the heart rate at most this often (source time); in practice
                             # the plot process limits it to ~2 times per second
FACE_LOST_RESET_S = 1.0      # forget the collected signal if the face is gone this long
SPEC_MAX_BPM = 240           # right edge of the spectrum plots
FFT_LENGTH = 2 ** 14         # zero-padding of the FFT (same as groundtruth.hr_spectral)
AGREE_BPM = 60 / WINDOW_S    # the regions "agree" if their peaks are at most this far apart: 7.5 BPM =
                             # the FFT resolution of an 8 s window (1/8 Hz); closer peaks cannot be told apart
GREEN = 1                    # index of the green channel in (R, G, B)
SRGB_TO_LINEAR = roi.srgb_to_linear_lut()   # roi.roi_stats needs it; the demo itself uses the raw 0-255 values

# Lighting check in window 1. In dim light the camera lengthens the exposure and drops from 30 to
# 15 or 10 frames/s; below ~12 frames/s the gaps between frames get close to MAX_GAP_S.
FPS_GOOD, FPS_MIN = 18, 12                  # frames/s: green from 18, red below 12
FACE_TOO_DARK, FACE_TOO_BRIGHT = 70, 210    # mean skin brightness (0-255) of the three regions
CLIPPED_MAX = 0.05                          # more than 5 % clipped skin pixels = warning

# The five windows: number -> title. ASCII only, because the title is also OpenCV's name for the window.
WINDOW_TITLES = {
    1: "1 obszary skory",        2: "2 zielen w czasie",      3: "3 FFT przed filtrem",
    4: "4 Butterworth przed-po", 5: "5 FFT po filtrze + BPM",
}
GRID_COLUMNS, GRID_ROWS = 3, 2              # windows 1-3 in the top row, 4-5 in the bottom row
TITLE_BAR_H = 40                            # the title bar the desktop adds to every window (GNOME: 37 px)
VIDEO_W = 640                               # width of window 1
PLOT_W, PLOT_H = 640, 410                   # size of windows 2-4
RESULT_H = 460                              # window 5 is taller: the result text goes under the plot
PLOT_DPI = 100
STATUS_TEXT = "SPACJA = pauza · Q = wyjście"   # bottom line of window 1
KEY_ESC = 27

# Colours. OpenCV (window 1, drawn on the camera frame) wants (B, G, R); matplotlib (windows 2-5)
# wants "#rrggbb". Both are made from the same values, so a region has one colour everywhere.
ROI_LABELS = {"forehead": "czoło", "left_cheek": "policzek L", "right_cheek": "policzek P"}  # L/P as seen in the image
ROI_COLORS = {"forehead": (60, 160, 255), "left_cheek": (255, 200, 60), "right_cheek": (200, 90, 255)}
LIME, WHITE, GREY, RED, YELLOW = (80, 230, 120), (240, 240, 240), (150, 150, 150), (90, 90, 255), (0, 215, 255)


def bgr_to_hex(bgr):
    """(B, G, R) 0-255 -> '#rrggbb'."""
    blue, green, red = bgr
    return f"#{red:02x}{green:02x}{blue:02x}"


ROI_COLORS_MPL = {name: bgr_to_hex(color) for name, color in ROI_COLORS.items()}
LIME_MPL, GREY_MPL, RED_MPL = bgr_to_hex(LIME), bgr_to_hex(GREY), bgr_to_hex(RED)
BAND_MPL = "#3c78b4"                        # background of the heart-rate band in windows 3 and 5


# =============================================================================
# main(): the whole program in six steps
# =============================================================================
def main():
    source = get_source()                  # 1. camera number or video file
    if source is None:
        print("No source chosen, exiting.")
        return
    face_detector = FaceDetector()         # 2. MediaPipe model that finds 478 points on a face
    video = VideoSource(source)            # 3. open the camera or the file
    windows = Windows()                    # 4. five windows in a 3 x 2 grid, with placeholder pictures
    plotter = PlotProcess()                # 5. second process that draws windows 2-5
    try:
        run_main_loop(video, face_detector, windows, plotter)   # 6. frame after frame, until Q / Esc
    finally:                               # always clean up, also after an error or Ctrl+C
        plotter.stop()
        video.close()
        face_detector.close()
        cv2.destroyAllWindows()


# =============================================================================
# Step 1: where the video comes from
# =============================================================================
def get_source():
    """Camera number (int) or video file path (str), taken from --source or, without it, from
    a small chooser window. None if the chooser was closed without a choice."""
    parser = argparse.ArgumentParser(description="Live step-by-step rPPG demo")
    parser.add_argument("--source", help="camera number (e.g. 0) or path to a video file; "
                                         "omit to get a chooser window")
    source = parser.parse_args().source
    if source is None:
        return choose_source_in_window()
    return int(source) if source.isdigit() else source


def choose_source_in_window():
    """Small window: 'Kamerka' (with a camera number) or 'Plik wideo…'. Returns int, path or None."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        print("tkinter is not installed (sudo apt install python3-tk) - using camera 0.\n"
              "Or pass the source yourself: python scripts/live_demo2.py --source clip.mp4")
        return 0

    chosen = None
    root = tk.Tk()
    root.title("rPPG – wybierz źródło obrazu")
    root.resizable(False, False)
    tk.Label(root, text="Skąd brać obraz?", font=("TkDefaultFont", 12, "bold")).pack(padx=24, pady=(16, 8))
    row = tk.Frame(root)
    row.pack(padx=24, pady=4)
    tk.Label(row, text="Numer kamerki:").pack(side="left")
    camera_number = tk.StringVar(value="0")
    tk.Spinbox(row, from_=0, to=9, width=3, textvariable=camera_number).pack(side="left", padx=6)

    def use_camera():                      # "Kamerka" button
        nonlocal chosen
        chosen = int(camera_number.get() or 0)
        root.destroy()                     # closing the window ends root.mainloop() below

    def use_file():                        # "Plik wideo…" button
        nonlocal chosen
        path = filedialog.askopenfilename(
            title="Wybierz plik wideo",
            filetypes=[("Wideo", "*.mp4 *.avi *.mov *.mkv"), ("Wszystkie pliki", "*.*")])
        if path:                           # empty = the file dialog was cancelled, keep the window open
            chosen = path
            root.destroy()

    tk.Button(root, text="Kamerka", width=24, command=use_camera).pack(padx=24, pady=(8, 4))
    tk.Button(root, text="Plik wideo…", width=24, command=use_file).pack(padx=24, pady=(4, 16))
    root.mainloop()                        # waits here until a button closes the window (or the user does)
    return chosen


# =============================================================================
# Step 2: the face detector
# =============================================================================
class FaceDetector:
    """MediaPipe Face Landmarker: finds 478 points on the face in a frame.

    It runs in VIDEO mode: it follows the face from frame to frame instead of searching the
    whole picture every time (faster and steadier), so every frame needs a time stamp."""

    def __init__(self):
        try:
            import mediapipe
        except ImportError:
            sys.exit("mediapipe is not installed for this Python. Try: pip install mediapipe")
        self.mediapipe = mediapipe
        print("Checking the face-landmark model (downloaded once, ~4 MB)...")
        roi.ensure_model(str(MODEL_PATH), MODEL_URL)          # downloads only if the file is missing
        self.landmarker = roi.create_landmarker(str(MODEL_PATH))
        self.last_timestamp_ms = -1

    def find_landmarks(self, frame_rgb, time_s):
        """(478, 2) array of point positions in pixels, or None if there is no face in the frame."""
        # VIDEO mode needs time stamps in whole milliseconds that always go up
        timestamp_ms = max(int(round(time_s * 1000)), self.last_timestamp_ms + 1)
        self.last_timestamp_ms = timestamp_ms
        image = self.mediapipe.Image(image_format=self.mediapipe.ImageFormat.SRGB, data=frame_rgb)
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        if not result.face_landmarks:
            return None
        # MediaPipe gives positions as fractions of the picture (0-1); multiply to get pixels
        height_px, width_px = frame_rgb.shape[:2]
        return np.array([(point.x * width_px, point.y * height_px) for point in result.face_landmarks[0]],
                        np.float32)

    def close(self):
        self.landmarker.close()


# =============================================================================
# Step 3: the camera or video file
# =============================================================================
class VideoSource:
    """The camera or a video file. read() gives the next frame and its time in seconds."""

    def __init__(self, source):
        self.is_camera = isinstance(source, int)
        self.capture = cv2.VideoCapture(source)                # a number opens a camera, a path opens a file
        if self.is_camera:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)    # ask for 640 x 480: fewer pixels = faster
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.capture.set(cv2.CAP_PROP_FPS, 30)             # ask for the full 30 frames/s
        if not self.capture.isOpened():
            sys.exit(f"Cannot open the source: {source!r}")
        if self.is_camera:
            keep_full_frame_rate(source)
        file_fps = 0.0 if self.is_camera else self.capture.get(cv2.CAP_PROP_FPS)
        self.file_fps = file_fps if file_fps and file_fps > 1 else 30.0     # some files report 0
        self.start_s = time.monotonic()
        self.frame_index = 0
        self.paused = False
        self.ended = False             # a file has no more frames
        self.camera_failed = False     # the camera stopped delivering frames

    def read(self):
        """(frame_bgr, time_s), or (None, None) while paused, after the end of a file, or when the
        camera stops delivering frames (then camera_failed becomes True)."""
        if self.paused:
            if self.is_camera:
                self.capture.read()    # the camera keeps filming: drop the frame, so we do not resume on a stale one
            return None, None
        if self.ended:
            return None, None

        ok, frame_bgr = self.capture.read()
        if not ok:
            if self.is_camera:
                self.camera_failed = True
            else:
                self.ended = True
            return None, None

        if self.is_camera:
            time_s = time.monotonic() - self.start_s     # real time: camera frames come at uneven intervals
        else:
            time_s = self.frame_index / self.file_fps    # position in the recording: even steps
        self.frame_index += 1
        return frame_bgr, time_s

    def wait_until_due(self, time_s):
        """A file is decoded faster than real time: wait until this frame is due, so the file plays
        at its natural speed. At most 50 ms at a time, so the windows keep reacting. A camera never waits."""
        if self.is_camera:
            return
        wait_s = (self.start_s + time_s) - time.monotonic()
        if wait_s > 0:
            time.sleep(min(wait_s, 0.05))

    def close(self):
        self.capture.release()


def keep_full_frame_rate(camera_number):
    """Forbid the camera to drop frames in dim light. Frames per second matter more to us than a
    bright picture: the pulse is measured from samples, and fewer samples = a worse measurement.

    With "Exposure, Dynamic Framerate" on, auto-exposure may make one frame last longer than 1/30 s
    (e.g. 100 ms in a dim room = 10 frames/s). Switched off, auto-exposure still works, but only up
    to 1/30 s per frame: in the dark the picture gets darker (or noisier), the frame rate stays.
    OpenCV has no setting for this, so the Linux camera driver (V4L2) is asked directly - the same
    as "v4l2-ctl -c exposure_dynamic_framerate=0". Cameras without this setting are left as they are."""
    import fcntl
    import struct
    VIDIOC_S_CTRL = 0xC008561C                    # "set a camera setting" request of the V4L2 driver
    EXPOSURE_DYNAMIC_FRAMERATE = 0x009A0903       # the setting's id (V4L2_CID_EXPOSURE_AUTO_PRIORITY)
    try:
        with open(f"/dev/video{camera_number}", "rb+", buffering=0) as device:
            fcntl.ioctl(device, VIDIOC_S_CTRL, bytearray(struct.pack("Ii", EXPOSURE_DYNAMIC_FRAMERATE, 0)))
        print("Camera: dynamic frame rate off - exposure can no longer lower the frame rate.")
    except (OSError, ImportError) as error:     # not Linux, or the camera has no such setting
        print(f"Camera: could not switch off dynamic frame rate ({error}); the frame rate may drop in dim light.")


# =============================================================================
# Step 4: the six windows
# =============================================================================
class Windows:
    """The five windows on screen.

    Showing a picture (cv2.imshow) makes the desktop repaint the window, and that is slow:
    repainting every window on every pass of the loop held the demo at ~19 frames/s. So a window
    is repainted only when it got a new picture: window 1 with every frame, windows 2-5 when the
    plot process sends new plots (~2 times per second). The others keep showing their last picture."""

    def __init__(self):
        blank_frame = np.zeros((480, VIDEO_W, 3), np.uint8)       # until the first frame arrives
        self.images = {
            1: draw_regions_window(blank_frame, face=None, fps=0.0, is_camera=True),  # fps 0 = no frames/s line yet
            **draw_plot_windows(GreenSignal(), analysis=None),     # 2-5: "waiting for data"
        }
        self.changed = set(WINDOW_TITLES)  # windows with a new picture, not repainted yet
        corners, self.max_image_size = grid_layout()
        for title in WINDOW_TITLES.values():
            cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)   # GUI_NORMAL = no Qt toolbar

        # Show every window once, give the desktop a moment to open them, and only then move them into
        # the grid: a window moved before it is on screen gets placed wherever the desktop likes.
        self.show()
        for _ in range(10):
            cv2.waitKey(20)
        for number, title in WINDOW_TITLES.items():
            cv2.moveWindow(title, *corners[number])

    def set_image(self, number, image):
        self.images[number] = image
        self.changed.add(number)

    def show(self):
        """Repaint the windows that got a new picture since the last call."""
        for number in sorted(self.changed):
            cv2.imshow(WINDOW_TITLES[number], shrink_to_fit(self.images[number], self.max_image_size))
        self.changed.clear()


def grid_layout():
    """Top-left corner of every window, {number: (x, y)}, and the largest picture that fits in one cell."""
    x0, y0, width_px, height_px = screen_work_area()
    cell_w, cell_h = width_px // GRID_COLUMNS, height_px // GRID_ROWS
    corners = {}
    for number in WINDOW_TITLES:
        column, row = (number - 1) % GRID_COLUMNS, (number - 1) // GRID_COLUMNS
        corners[number] = (x0 + column * cell_w, y0 + row * cell_h)
    return corners, (cell_w, cell_h - TITLE_BAR_H)


def screen_work_area():
    """(x, y, width, height) of the free part of the screen, i.e. without the top bar and the dock.
    Asked from the X server; if that does not work, a 1920 x 1080 screen is assumed."""
    try:
        out = subprocess.run(["xprop", "-root", "_NET_WORKAREA"], capture_output=True, text=True, timeout=2).stdout
        x, y, width, height = (int(v) for v in out.split("=")[1].split(",")[:4])
        return x, y, width, height
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return 0, 40, 1920, 1040


def shrink_to_fit(image, max_size):
    """The picture made smaller (never larger) so its window fits in one grid cell."""
    max_w, max_h = max_size
    scale = min(1.0, max_w / image.shape[1], max_h / image.shape[0])
    if scale == 1.0:
        return image
    new_size = (int(image.shape[1] * scale), int(image.shape[0] * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


# =============================================================================
# Step 5: the second process that draws windows 2-5
# =============================================================================
class PlotProcess:
    """Draws windows 2-5 in a second process.

    Why: matplotlib needs ~0.5 s to draw them. Drawn in the main loop, they would slow the camera
    down to ~2 frames/s, and a pulse sampled 2 times per second cannot be measured (Nyquist:
    2 Hz sampling -> max 1 Hz = 60 BPM). A thread is not enough: because of Python's GIL it still
    made the camera stutter (~19 fps, gaps up to 150 ms). A process has its own GIL, so the camera
    keeps its full ~30 fps.

    The two processes take turns on one pipe: a new job is sent only after the previous plots
    came back, so neither side ever waits for the other."""

    def __init__(self):
        self.connection, worker_connection = multiprocessing.Pipe()
        self.process = multiprocessing.Process(target=plot_worker, args=(worker_connection,), daemon=True)
        self.process.start()
        self.busy = False              # True while the worker draws and we wait for its pictures
        self.last_start_s = -1e9       # source time of the last job; "long ago", so the first one starts at once

    def is_ready(self, time_s):
        """True if the previous plots are done and ANALYSIS_EVERY_S has passed since they were started."""
        return not self.busy and time_s - self.last_start_s >= ANALYSIS_EVERY_S

    def start(self, signal, analysis, time_s):
        self.connection.send((signal, analysis))     # copied (pickled) right here = a snapshot of this moment
        self.busy = True
        self.last_start_s = time_s

    def finished_plots(self):
        """{2: picture, 3: ..., 4: ..., 5: ...} if the worker has finished, else None. Never waits."""
        if not self.busy or not self.connection.poll():
            return None
        self.busy = False
        return self.connection.recv()

    def stop(self):
        self.process.terminate()


def plot_worker(connection):
    """Runs in the second process, until it is stopped: receive (signal, analysis), send back windows 2-5."""
    try:
        while True:
            signal, analysis = connection.recv()
            connection.send(draw_plot_windows(signal, analysis))
    except (EOFError, KeyboardInterrupt):      # the main process closed the pipe, or Ctrl+C in the terminal
        pass


# =============================================================================
# Step 6: the main loop
# =============================================================================
def run_main_loop(video, face_detector, windows, plotter):
    """One pass per frame: measure the face, update window 1, now and then start new plots for
    windows 2-5, repaint the windows that changed, react to keys."""
    signal = GreenSignal()             # green mean of the 3 regions over the last ~9 s
    fps = FpsCounter()

    while True:
        frame_bgr, time_s = video.read()            # (None, None) while paused or after the end of a file
        if video.camera_failed:
            print("Camera returned no frame, exiting.")
            return

        if frame_bgr is not None:
            fps.count_frame()
            frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))  # MediaPipe and roi want RGB
            landmarks_px = face_detector.find_landmarks(frame_rgb, time_s)               # None = no face
            face = measure_skin(frame_rgb, landmarks_px) if landmarks_px is not None else None
            signal.add(time_s, face)

            windows.set_image(1, draw_regions_window(frame_bgr, face, fps.value, video.is_camera))
            if plotter.is_ready(time_s):
                plotter.start(signal, analyze(signal), time_s)
            video.wait_until_due(time_s)

        new_plots = plotter.finished_plots()        # windows 2-5, if the plot process is done
        if new_plots is not None:
            for number, image in new_plots.items():
                windows.set_image(number, image)

        windows.show()
        key = cv2.waitKey(1) & 0xFF                  # also gives OpenCV the moment to repaint the windows
        if key in (ord("q"), KEY_ESC):
            return
        if key == ord(" "):
            video.paused = not video.paused
            fps.restart()                            # do not count the pause as slow frames


class FpsCounter:
    """Frames processed per second, recomputed once a second (shown in window 1)."""

    def __init__(self):
        self.value = 0.0               # 0 = not measured yet
        self.restart()

    def restart(self):
        self.frames = 0
        self.since_s = time.monotonic()

    def count_frame(self):
        self.frames += 1
        elapsed_s = time.monotonic() - self.since_s
        if elapsed_s >= 1.0:
            self.value = self.frames / elapsed_s
            self.restart()


# =============================================================================
# Every frame: skin regions -> their mean colour
# =============================================================================
@dataclass
class Face:
    """What one frame tells us about the face."""
    roi_shapes: dict               # region name -> polygon (OpenCV int32 points)
    pixel_counts: np.ndarray       # (3,) usable pixels per region
    green_per_roi: np.ndarray      # (3,) mean green per region, 0-255 (NaN = no usable pixels)
    brightness: float              # mean R, G, B of the three regions, 0-255
    clipped_fraction: float        # share of skin pixels too dark (<= 5) or too bright (>= 250)


def measure_skin(frame_rgb, landmarks_px):
    """478 face points -> 3 skin regions (forehead, left cheek, right cheek) -> their mean colour."""
    roi_shapes = roi.roi_polygons(landmarks_px, ROI_SHRINK)
    # mean_rgb: (3 regions, 3 channels) mean R, G, B of every region, clipped pixels left out.
    # The second result (the same in linear light) is not used by the demo.
    mean_rgb, _, pixel_counts, clipped_per_roi = roi.roi_stats(
        frame_rgb, roi_shapes, SRGB_TO_LINEAR, CLIP_LOW, CLIP_HIGH)
    return Face(roi_shapes=roi_shapes, pixel_counts=pixel_counts,
                green_per_roi=mean_rgb[:, GREEN],
                brightness=mean_ignoring_nan(mean_rgb),
                clipped_fraction=mean_ignoring_nan(clipped_per_roi))


# =============================================================================
# Every frame: the green signal of the last few seconds
# =============================================================================
class GreenSignal:
    """The green mean of the three skin regions, frame after frame, over the last WINDOW_S + 1 s.

    Green, because blood (haemoglobin) absorbs green light the most, so the pulse changes the green
    channel the most. The raw camera values (0-255) are used because they are easy to read on screen;
    the notebooks use the linear-light version - both give the same pulse."""

    def __init__(self):
        self.time_s = deque()
        self.green = deque()               # per frame: [forehead, left cheek, right cheek]
        self.face_lost_since_s = None

    def add(self, time_s, face):
        """Store one frame. face=None means no face was found in it."""
        if face is None:
            if self.face_lost_since_s is None:
                self.face_lost_since_s = time_s
            if time_s - self.face_lost_since_s > FACE_LOST_RESET_S:
                self.clear()               # otherwise the spline would invent a signal across the gap
            return

        self.face_lost_since_s = None
        if np.all(np.isfinite(face.green_per_roi)):        # NaN = a region had no usable pixels
            self.time_s.append(float(time_s))
            self.green.append(np.asarray(face.green_per_roi, float))
            while self.time_s[-1] - self.time_s[0] > WINDOW_S + 1.0:   # one spare second for the spline's edge
                self.time_s.popleft()
                self.green.popleft()

    def clear(self):
        self.time_s.clear()
        self.green.clear()

    def seconds_collected(self):
        return self.time_s[-1] - self.time_s[0] if len(self.time_s) >= 2 else 0.0

    def all_samples(self):
        """(time_s (N,), green (N, 3)) as arrays."""
        return np.asarray(self.time_s), np.asarray(self.green)

    def last_window(self):
        """Raw samples of the last WINDOW_S seconds, or (None, None) with fewer than 2 samples."""
        if len(self.time_s) < 2:
            return None, None
        time_s, green = self.all_samples()
        keep = time_s >= time_s[-1] - WINDOW_S
        return time_s[keep], green[keep]


# =============================================================================
# Every ~0.5 s: green signal -> heart rate
# =============================================================================
@dataclass
class Analysis:
    """Every intermediate result of one heart-rate estimate (the last WINDOW_S seconds)."""
    time_s: np.ndarray             # 240 even times from -8 s to 0 (0 = now)
    mean_detrended: np.ndarray     # average of the 3 regions, drift removed (before the filter)
    mean_filtered: np.ndarray      # the same after the band-pass filter
    spectra_before: list           # per region: (bpm_axis, amplitude) before the filter
    spectra_after: list            # per region: (bpm_axis, amplitude) after the filter
    mean_spectrum: tuple           # (bpm_axis, amplitude) of mean_filtered
    peak_bpm_per_roi: list         # BPM of the highest peak of every region
    peak_prominence: float         # how many times the mean spectrum's peak is higher than the band's median
    heart_rate_bpm: float          # the result
    measured_fraction: float       # share of samples that were measured, not guessed across a gap


def analyze(signal):
    """The whole signal chain on the last WINDOW_S seconds. None until that much is collected."""
    if signal.seconds_collected() < WINDOW_S:
        return None
    time_s, green = signal.all_samples()

    # 1. Camera frames come at uneven intervals, but the filter and the FFT need even ones:
    #    a smooth curve (cubic spline) is drawn through the samples and read every 1/30 s.
    even_time_s, even_green, is_measured, _ = resample_uniform(
        time_s, green, SAMPLE_RATE_HZ, "spline", MAX_GAP_S)
    n_samples = int(round(WINDOW_S * SAMPLE_RATE_HZ))            # 8 s x 30 Hz = 240
    if len(even_time_s) < n_samples:
        return None
    even_time_s, even_green, is_measured = even_time_s[-n_samples:], even_green[-n_samples:], is_measured[-n_samples:]

    # 2. Remove the slow drift (a straight line per region), 3. keep only 0.7-3 Hz (42-180 BPM)
    detrended = detrend(even_green, axis=0)
    low_hz, high_hz = HEART_RATE_MIN_BPM / 60, HEART_RATE_MAX_BPM / 60
    filtered = np.stack([bandpass(region, SAMPLE_RATE_HZ, low_hz, high_hz) for region in detrended.T], axis=1)
    mean_detrended, mean_filtered = detrended.mean(axis=1), filtered.mean(axis=1)

    # 4. Spectra, 5. the highest peak in the band = heart rate
    spectra_after = [spectrum(region) for region in filtered.T]
    mean_spectrum = spectrum(mean_filtered)
    _, peak_prominence = band_peak(*mean_spectrum)
    return Analysis(
        time_s=even_time_s - even_time_s[-1],
        mean_detrended=mean_detrended,
        mean_filtered=mean_filtered,
        spectra_before=[spectrum(region) for region in detrended.T],
        spectra_after=spectra_after,
        mean_spectrum=mean_spectrum,
        peak_bpm_per_roi=[band_peak(bpm_axis, amplitude)[0] for bpm_axis, amplitude in spectra_after],
        peak_prominence=peak_prominence,
        heart_rate_bpm=hr_spectral(mean_filtered, SAMPLE_RATE_HZ, HEART_RATE_MIN_BPM, HEART_RATE_MAX_BPM),
        measured_fraction=float(is_measured.mean()),
    )


def spectrum(signal):
    """Amplitude spectrum of a 30 Hz signal: (bpm_axis, amplitude), up to SPEC_MAX_BPM.
    Same maths as groundtruth.hr_spectral, so the peaks are in the same place. 1 Hz = 60 BPM.

        detrend         remove the straight-line drift
        hanning         fade both ends to zero, so cutting the signal at 8 s creates no fake rhythms
        n=FFT_LENGTH    pad with zeros: no new information, but the spectrum is sampled every ~0.1 BPM
                        instead of every 7.5 BPM (= 1 / 8 s), so the peak can be read precisely
        * 2 / sum       scale so a peak's height = how far the green mean swings in that rhythm
                        (a pulse moving the green mean up and down by 0.3 gives a peak of ~0.3)
    """
    signal = detrend(np.asarray(signal, float))
    window = np.hanning(len(signal))
    amplitude = np.abs(np.fft.rfft(signal * window, n=FFT_LENGTH)) * 2 / window.sum()
    bpm_axis = np.fft.rfftfreq(FFT_LENGTH, d=1.0 / SAMPLE_RATE_HZ) * 60.0
    keep = bpm_axis <= SPEC_MAX_BPM
    return bpm_axis[keep], amplitude[keep]


def band_peak(bpm_axis, amplitude):
    """(BPM of the highest peak inside the heart-rate band, how many times higher it is than the
    band's median). A peak 5x above the rest is a clear pulse, 1.5x is probably noise."""
    inside = (bpm_axis >= HEART_RATE_MIN_BPM) & (bpm_axis <= HEART_RATE_MAX_BPM)
    i = int(np.argmax(amplitude[inside]))
    return float(bpm_axis[inside][i]), float(amplitude[inside][i] / max(np.median(amplitude[inside]), 1e-12))


# =============================================================================
# Window 1: drawn on the camera frame with OpenCV, every frame, in the main process
# =============================================================================
def draw_regions_window(frame_bgr, face, fps, is_camera):
    """Window 1: the three skin regions, see-through coloured, with their pixel counts,
    plus frames per second and face brightness."""
    image, scale = resize_to_video_width(frame_bgr)
    if face is None:
        put_text(image, "1 · brak twarzy w kadrze", (12, 10), 0.6, RED)
    else:
        shapes = {name: np.round(shape.astype(np.float32) * scale).astype(np.int32)   # scaled like the frame
                  for name, shape in face.roi_shapes.items()}
        overlay = image.copy()
        for name, shape in shapes.items():
            cv2.fillPoly(overlay, [shape], ROI_COLORS[name])
        image = cv2.addWeighted(overlay, 0.4, image, 0.6, 0)   # 40 % colour + 60 % frame = see-through regions
        for name, shape in shapes.items():
            cv2.polylines(image, [shape], True, ROI_COLORS[name], 2, cv2.LINE_AA)

        put_text(image, "1 · obszary skóry", (12, 10), 0.6, WHITE)
        put_text(image, "z każdego liczymy średnie R, G, B (każdy piksel w środku)", (12, 34), 0.45, WHITE)
        for i, name in enumerate(roi.ROI_NAMES):
            centre_x, centre_y = shapes[name].reshape(-1, 2).mean(axis=0)    # average of the corners
            put_text(image, ROI_LABELS[name], (int(centre_x), int(centre_y) - 8), 0.4, WHITE, anchor="middle")
            put_text(image, f"{int(face.pixel_counts[i])} px", (int(centre_x), int(centre_y) + 8), 0.4, WHITE,
                     anchor="middle")
    draw_camera_info(image, fps, face, is_camera)
    put_text(image, STATUS_TEXT, (12, image.shape[0] - 8), 0.45, WHITE, anchor="bottom-left")
    return image


def draw_camera_info(image, fps, face, is_camera):
    """Two lines under the title of window 1: frames per second and face brightness. Both depend on
    the light: more light = shorter exposure = the camera can deliver more frames per second."""
    if fps > 0:                                    # 0 = not measured yet (first second)
        if not is_camera:
            text, color = f"{fps:.0f} kl./s (odtwarzanie nagrania)", WHITE
        elif fps >= FPS_GOOD:
            text, color = f"{fps:.0f} kl./s", LIME
        elif fps >= FPS_MIN:
            text, color = f"{fps:.0f} kl./s · więcej światła = więcej klatek", YELLOW
        else:
            text, color = f"{fps:.0f} kl./s · za mało klatek, pomiar niepewny", RED
        put_text(image, text, (12, 56), 0.5, color)

    if face is None:
        return
    if np.isfinite(face.clipped_fraction) and face.clipped_fraction > CLIPPED_MAX:
        text, color = f"{face.clipped_fraction:.0%} skóry prześwietlone · za jasno", RED
    elif not np.isfinite(face.brightness):
        return
    elif face.brightness > FACE_TOO_BRIGHT:
        text, color = f"jasność twarzy {face.brightness:.0f}/255 · za jasno", RED
    elif face.brightness < FACE_TOO_DARK:
        text, color = f"jasność twarzy {face.brightness:.0f}/255 · za ciemno", RED
    else:
        text, color = f"jasność twarzy {face.brightness:.0f}/255", LIME
    put_text(image, text, (12, 78), 0.5, color)


def resize_to_video_width(frame_bgr):
    """The frame scaled to VIDEO_W pixels wide, and the scale used (points must be scaled the same way)."""
    scale = VIDEO_W / frame_bgr.shape[1]
    height_px = int(round(frame_bgr.shape[0] * scale))
    return cv2.resize(frame_bgr, (VIDEO_W, height_px), interpolation=cv2.INTER_AREA), scale


# =============================================================================
# Windows 2-5: matplotlib plots, drawn in the plot process
# =============================================================================
def draw_plot_windows(signal, analysis):
    """Windows 2-5 as {window number: picture}. analysis=None draws "waiting for data" placeholders."""
    return {2: draw_green_window(signal),
            3: draw_spectra_before_window(signal, analysis),
            4: draw_filter_window(signal, analysis),
            5: draw_result_window(signal, analysis)}


def draw_green_window(signal):
    """Window 2: the raw green mean of every region over the last 8 s (0 = now).
    Shown from the first frame on: it does not wait for a full 8 s."""
    fig, axes = plt.subplots(len(roi.ROI_NAMES), 1, figsize=(PLOT_W / PLOT_DPI, PLOT_H / PLOT_DPI), dpi=PLOT_DPI)
    fig.suptitle("2 · Zielony kanał w czasie", fontsize=12)
    fig.text(0.5, 0.92, "jasność zielonego kanału uśredniona po pikselach obszaru "
                        f"(0 = czarny, 255 = maks.), ostatnie {WINDOW_S:.0f} s",
             ha="center", fontsize=8, color="gray")
    time_s, green = signal.last_window()
    if time_s is None:
        for ax in axes:
            ax.axis("off")
        middle = axes[len(axes) // 2]
        middle.text(0.5, 0.5, "czekam na twarz…", ha="center", va="center",
                    fontsize=14, color="gray", transform=middle.transAxes)
        return figure_to_image(fig)

    seconds_ago = time_s - time_s[-1]
    for ax, name, region_green in zip(axes, roi.ROI_NAMES, green.T):
        ax.plot(seconds_ago, region_green, color=ROI_COLORS_MPL[name], lw=1.8)
        ax.set_ylabel(f"{ROI_LABELS[name]}\nzieleń 0–255", color=ROI_COLORS_MPL[name], fontsize=8)
        ax.set_xlim(-WINDOW_S, 0)
    axes[-1].set_xlabel("czas [s] (0 = teraz)", fontsize=9)
    fig.subplots_adjust(left=0.15, top=0.85, bottom=0.12, hspace=0.5)
    return figure_to_image(fig)


def draw_spectra_before_window(signal, analysis):
    """Window 3: the spectrum of every region before the filter; blue = the band the filter keeps."""
    fig = new_figure(PLOT_W, PLOT_H, "3 · Widmo FFT przed filtrem")
    fig.text(0.5, 0.92, "FFT rozkłada sygnał na rytmy; wysokość = o ile poziomów (0–255) zieleń waha się w tym rytmie",
             ha="center", fontsize=8, color="gray")
    if analysis is None:
        return waiting_figure(fig, signal)

    ax = fig.add_axes([0.14, 0.32, 0.82, 0.5])
    ax.set_ylabel("amplituda wahań\n[poziomy 0–255]", fontsize=9)
    ax.axvspan(HEART_RATE_MIN_BPM, HEART_RATE_MAX_BPM, color=BAND_MPL, alpha=0.2,
               label=f"pasmo {HEART_RATE_MIN_BPM:.0f}–{HEART_RATE_MAX_BPM:.0f} BPM")
    for name, (bpm_axis, amplitude) in zip(roi.ROI_NAMES, analysis.spectra_before):
        ax.plot(bpm_axis, amplitude, color=ROI_COLORS_MPL[name], lw=1.5, label=ROI_LABELS[name])
    ax.set_xlim(0, SPEC_MAX_BPM)
    ax.set_xlabel("częstotliwość w BPM (uderzenia na minutę = Hz × 60)", fontsize=9)
    ax.legend(loc="upper right", fontsize=7)
    fig.text(0.05, 0.16, f"Niebieskie tło = pasmo {HEART_RATE_MIN_BPM:.0f}–{HEART_RATE_MAX_BPM:.0f} BPM, "
                         "które filtr przepuści.", fontsize=9)
    fig.text(0.05, 0.08, "Wszystko poza tłem (dryf światła, szum) zostanie wycięte.", fontsize=9)
    return figure_to_image(fig)


def draw_filter_window(signal, analysis):
    """Window 4: the signal before and after the Butterworth filter, and what the filter cut out."""
    fig = new_figure(PLOT_W, PLOT_H, f"4 · Filtr Butterwortha {HEART_RATE_MIN_BPM / 60:.1f}"
                                     f"–{HEART_RATE_MAX_BPM / 60:.1f} Hz: przed i po")
    fig.text(0.5, 0.92, "o ile zieleń odbiega od swojego trendu (średnia z trzech obszarów, skala 0–255)",
             ha="center", fontsize=8, color="gray")
    if analysis is None:
        return waiting_figure(fig, signal)

    top = fig.add_axes([0.14, 0.56, 0.82, 0.3])
    bottom = fig.add_axes([0.14, 0.3, 0.82, 0.18])
    top.set_ylabel("odchylenie\n[poziomy 0–255]", fontsize=8)
    bottom.set_ylabel("wycięte\n[poziomy]", fontsize=8)
    top.plot(analysis.time_s, analysis.mean_detrended, color=GREY_MPL, lw=1, label="przed filtrem")
    top.plot(analysis.time_s, analysis.mean_filtered, color=LIME_MPL, lw=2, label="po filtrze (czysty puls)")
    top.set_xlim(-WINDOW_S, 0)
    top.legend(loc="upper right", fontsize=7)
    removed = analysis.mean_detrended - analysis.mean_filtered
    bottom.plot(analysis.time_s, removed, color=RED_MPL, lw=1, label="to, co filtr wyciął")
    bottom.set_xlim(-WINDOW_S, 0)
    bottom.set_xlabel("czas [s] (0 = teraz)", fontsize=9)
    bottom.legend(loc="upper right", fontsize=7)
    fig.text(0.05, 0.12, "Szary minus zielony = czerwony: wolne zmiany światła i szybki szum.", fontsize=9)
    return figure_to_image(fig)


def draw_result_window(signal, analysis):
    """Window 5: the spectra after the filter, the peak of every region, and the heart rate."""
    fig = new_figure(PLOT_W, RESULT_H, "5 · Widmo FFT po filtrze i wynik")
    if analysis is None:
        return waiting_figure(fig, signal)

    fig.text(0.98, 0.95, f"{analysis.heart_rate_bpm:.0f} BPM", ha="right", va="top",
             fontsize=24, color=LIME_MPL, fontweight="bold")
    ax = fig.add_axes([0.14, 0.42, 0.82, 0.42])
    ax.set_ylabel("amplituda wahań\n[poziomy 0–255]", fontsize=9)
    ax.axvspan(HEART_RATE_MIN_BPM, HEART_RATE_MAX_BPM, color=BAND_MPL, alpha=0.2)
    for name, (bpm_axis, amplitude), peak_bpm in zip(roi.ROI_NAMES, analysis.spectra_after,
                                                     analysis.peak_bpm_per_roi):
        ax.plot(bpm_axis, amplitude, color=ROI_COLORS_MPL[name], lw=1, label=ROI_LABELS[name])
        ax.plot(peak_bpm, np.interp(peak_bpm, bpm_axis, amplitude), "o", color=ROI_COLORS_MPL[name])  # dot on the peak
    ax.plot(*analysis.mean_spectrum, color="black", lw=2, label="średnia z trzech")
    ax.axvline(analysis.heart_rate_bpm, color=LIME_MPL, lw=1.5)
    ax.set_xlim(0, SPEC_MAX_BPM)
    ax.set_xlabel("częstotliwość w BPM", fontsize=9)
    ax.legend(loc="upper right", fontsize=7)

    peaks = analysis.peak_bpm_per_roi
    peaks_text = "Szczyty obszarów: " + " · ".join(
        f"{ROI_LABELS[name]} {bpm:.0f}" for name, bpm in zip(roi.ROI_NAMES, peaks))
    if max(peaks) - min(peaks) <= AGREE_BPM:
        peaks_line = (peaks_text + f" — zgodne (rozrzut ≤ {AGREE_BPM:g} BPM)", "black")
    else:
        peaks_line = (peaks_text + " — NIEZGODNE, wynik niepewny", "red")
    lines = [   # (text, colour)
        (f"Tętno = częstotliwość najwyższego szczytu w paśmie "
         f"{HEART_RATE_MIN_BPM:.0f}–{HEART_RATE_MAX_BPM:.0f} BPM.", "black"),
        (f"Ten szczyt jest {analysis.peak_prominence:.1f}× wyższy niż typowy poziom w paśmie.", "black"),
        peaks_line,
    ]
    if analysis.measured_fraction < 0.9:
        lines.append((f"Uwaga: tylko {analysis.measured_fraction * 100:.0f}% próbek zmierzonych "
                      "(reszta dorysowana).", "red"))
    for i, (text, color) in enumerate(lines):
        fig.text(0.05, 0.15 - i * 0.045, text, fontsize=9, color=color)
    return figure_to_image(fig)


def waiting_figure(fig, signal):
    """'Collecting data' placeholder with a progress bar, until the first 8 s are collected."""
    seconds = signal.seconds_collected()
    ax = fig.add_axes([0.1, 0.35, 0.8, 0.3])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.5, 0.85, "Zbieram dane…", ha="center", va="center", fontsize=15, transform=ax.transAxes)
    ax.text(0.5, 0.55, f"{min(seconds, WINDOW_S):.1f} / {WINDOW_S:.0f} s",
            ha="center", va="center", fontsize=10, color="gray", transform=ax.transAxes)
    ax.barh(0.1, 1.0, height=0.12, color="0.85")                               # grey: the whole 8 s
    ax.barh(0.1, min(seconds / WINDOW_S, 1.0), height=0.12, color=LIME_MPL)    # green: collected so far
    return figure_to_image(fig)


def new_figure(width_px, height_px, title):
    """Empty matplotlib figure of the given size in pixels, with a title."""
    fig = plt.figure(figsize=(width_px / PLOT_DPI, height_px / PLOT_DPI), dpi=PLOT_DPI)
    fig.suptitle(title, fontsize=12)
    return fig


def figure_to_image(fig):
    """Draw a matplotlib figure in memory and return it as a BGR picture for cv2.imshow."""
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    plt.close(fig)                 # free the figure, or memory grows with every plot
    return bgr


# =============================================================================
# Small helpers
# =============================================================================
FONT = cv2.FONT_HERSHEY_SIMPLEX
NO_POLISH_LETTERS = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ·", "acelnoszzACELNOSZZ-")   # OpenCV's font is ASCII only


def put_text(image, text, xy, scale, color, anchor="top-left"):
    """Write text on a frame (window 1) with a black outline, so it can be read on any background.
    xy is the text's top-left corner, its bottom-left corner (anchor="bottom-left") or its middle
    (anchor="middle"). OpenCV's font has no Polish letters, so they are written plain: ą -> a, ł -> l."""
    text = text.translate(NO_POLISH_LETTERS)
    (width_px, height_px), _ = cv2.getTextSize(text, FONT, scale, 1)
    x, y = xy
    if anchor == "top-left":
        y += height_px                     # OpenCV places text by the left end of its baseline
    elif anchor == "middle":
        x, y = x - width_px // 2, y + height_px // 2
    # Black outline = the same text shifted 1 px each way. (Not one thicker black text: in OpenCV a
    # thicker line also spaces the letters wider, so it would not sit under the coloured letters.)
    for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
        cv2.putText(image, text, (x + dx, y + dy), FONT, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), FONT, scale, color, 1, cv2.LINE_AA)        # the letters


def mean_ignoring_nan(values):
    """Mean of the values that are not NaN; NaN if there are none (without numpy's warning)."""
    return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")


if __name__ == "__main__":
    main()
