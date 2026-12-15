"""Heart rate from any view of the head: the front, the side (profile) or the back.

The face pipeline (roi.py, live_evm.py) needs MediaPipe's 478 face points. From the side the face
mesh often fails, and from the back there is no face at all. This module does not need a face. It
uses two signals that any view of a head still carries:

* head motion (ballistocardiography; Balakrishnan, Durand & Guttag, "Detecting Pulse from Head
  Motions in Video", CVPR 2013): every heartbeat jolts the head up and down by a fraction of a
  pixel (blood pumped up the neck arteries pushes it). Hair is full of fine texture, so from the
  back it is ideal for tracking points. The vertical paths of ~100 tracked points are band-passed,
  PCA finds the motion they share, and the most periodic component gives the heart rate.
* skin colour (rPPG, POS method from methods.py): whatever skin is visible: the neck and the ears
  from the back, the cheek, temple, jaw and ear from the side. It is found by a skin-colour rule
  (YCrCb) inside a search region placed relative to the head.

Both run every analysis; the one whose spectrum has the clearer peak wins (fuse), and if both are
clear and agree they are averaged. What is done differently for each view (VIEWS): where the skin is
looked for (the neck below the head from the back; the whole profile and the jaw from the side) and
which signal is trusted first when the two are equally clear.

Tracking: the user marks the head once (a box); pyramidal Lucas-Kanade optical flow follows ~150
corner points on it, frame to frame, with a forward-backward check that throws out points that
slipped. The box moves with the median shift of the points, so the regions follow the head.
"""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt

from .methods import pos
from .timeseries import resample_uniform


@dataclass(frozen=True)
class ViewSettings:
    """Where to look for skin around the head box, as shares of the box size, and which signal to
    prefer when both are equally clear."""
    skin_grow_x: float      # widen the search region by this share of the box width on each side
    skin_top: float         # search region starts this far down the box (0 = its top edge)
    skin_grow_down: float   # and ends this far below its bottom edge (share of the box height)
    prefer: str             # "ruch" or "kolor"
    label: str


VIEWS = {
    # From the back: the crown is hair, so skip it; ears at the sides; the bare neck below the head.
    "tyl": ViewSettings(skin_grow_x=0.15, skin_top=0.35, skin_grow_down=0.8, prefer="ruch", label="tył głowy"),
    # From the side: cheek, temple, ear and jaw are all inside the box; the neck just below it.
    "bok": ViewSettings(skin_grow_x=0.08, skin_top=0.0, skin_grow_down=0.4, prefer="kolor", label="bok głowy"),
    # From the front: the face fills the box.
    "przod": ViewSettings(skin_grow_x=0.03, skin_top=0.0, skin_grow_down=0.15, prefer="kolor", label="twarz"),
}

# --- Signal settings -------------------------------------------------------------------------
SAMPLE_RATE_HZ = 30.0
WINDOW_S = 8.0                 # same 8 s window as the face pipeline
FILTER_EDGE_S = 1.0            # the filter also gets the second before the window, which is then cut off:
                               # a band-pass starting cold on a big breathing swing rings for ~1 s
HEART_RATE_MIN_BPM, HEART_RATE_MAX_BPM = 42.0, 180.0
BANDPASS_ORDER = 5             # steeper than the face pipeline's 3: breathing (0.2-0.4 Hz) moves the
                               # head 5-10x more than the heartbeat, so it has to be cut hard
TRIM_MOVING_POINTS = 0.25      # drop the 25 % of points that jump the most (Balakrishnan et al.)
PCA_COMPONENTS = 5
PEAK_HALF_WIDTH_HZ = 0.1       # "power at the peak" = within +-0.1 Hz of it (and of its harmonic)
MIN_QUALITY = 0.5              # share of the band power in the peak + harmonic: on clips without a pulse
                               # the best of the noise reached 0.41, a real (synthetic) pulse 0.7+
AGREE_BPM = 60.0 / WINDOW_S    # two estimates closer than the spectrum resolution (7.5 BPM) agree
FFT_LENGTH = 2 ** 14

# --- Tracking settings ------------------------------------------------------------------------
MAX_POINTS, MIN_POINTS = 150, 60    # re-seed new corners when fewer than MIN_POINTS survive
FORWARD_BACKWARD_MAX_PX = 0.5       # a point tracked forward and back must land this close to where it was
MIN_SKIN_PIXELS = 300               # fewer skin pixels than this: no colour signal

LK_PARAMS = dict(winSize=(21, 21), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.003))


# =============================================================================
# Tracking
# =============================================================================
class HeadTracker:
    """Follows a head marked once with a box, using corner points and optical flow.

    tracks: point id -> deque of (time_s, x_px, y_px), the point's path while it has been tracked
    without a break. A lost point is dropped for good; new ones get new ids."""

    def __init__(self, box, grey, time_s):
        self.box = np.array(box, np.float64)           # x, y, w, h
        self.previous_grey = grey
        self.tracks = {}
        self.next_id = 0
        self.speed = 0.0                               # head speed, box widths per second
        self.previous_time_s = time_s
        self._seed(grey, time_s)

    def update(self, grey, time_s):
        ids = list(self.tracks)
        if ids:
            old = np.float32([self.tracks[i][-1][1:] for i in ids]).reshape(-1, 1, 2)
            new, status, _ = cv2.calcOpticalFlowPyrLK(self.previous_grey, grey, old, None, **LK_PARAMS)
            back, back_status, _ = cv2.calcOpticalFlowPyrLK(grey, self.previous_grey, new, None, **LK_PARAMS)
            error = np.linalg.norm((back - old).reshape(-1, 2), axis=1)
            good = (status.ravel() == 1) & (back_status.ravel() == 1) & (error < FORWARD_BACKWARD_MAX_PX)
            inside = self._inside(new.reshape(-1, 2), grow=0.15)
            shifts = []
            for point_id, point, ok, keep in zip(ids, new.reshape(-1, 2), good, inside):
                if ok and keep:
                    shifts.append(point - np.array(self.tracks[point_id][-1][1:]))
                    self.tracks[point_id].append((time_s, float(point[0]), float(point[1])))
                else:
                    del self.tracks[point_id]
            dt_s = max(time_s - self.previous_time_s, 1e-3)
            if shifts:
                shift = np.median(np.array(shifts), axis=0)
                self.box[:2] += shift
                self.speed = float(np.linalg.norm(shift) / self.box[2] / dt_s)
        self.previous_grey = grey
        self.previous_time_s = time_s
        for path in self.tracks.values():                 # keep only what the analysis needs
            while path[-1][0] - path[0][0] > WINDOW_S + FILTER_EDGE_S + 0.5:
                path.popleft()
        if len(self.tracks) < MIN_POINTS:
            self._seed(grey, time_s)

    def points(self):
        return np.float32([path[-1][1:] for path in self.tracks.values()]).reshape(-1, 2)

    def _seed(self, grey, time_s):
        mask = np.zeros(grey.shape, np.uint8)
        x, y, w, h = self.box.round().astype(int)
        cv2.ellipse(mask, (x + w // 2, y + h // 2), (w // 2, h // 2), 0, 0, 360, 255, -1)
        for path in self.tracks.values():                 # no new corner on top of an existing one
            cv2.circle(mask, (int(path[-1][1]), int(path[-1][2])), 7, 0, -1)
        corners = cv2.goodFeaturesToTrack(grey, MAX_POINTS - len(self.tracks), qualityLevel=0.005,
                                          minDistance=7, mask=mask, blockSize=7)
        for corner in [] if corners is None else corners.reshape(-1, 2):
            self.tracks[self.next_id] = deque([(time_s, float(corner[0]), float(corner[1]))])
            self.next_id += 1

    def _inside(self, points, grow):
        x, y, w, h = self.box
        return ((points[:, 0] > x - grow * w) & (points[:, 0] < x + (1 + grow) * w)
                & (points[:, 1] > y - grow * h) & (points[:, 1] < y + (1 + grow) * h))


def skin_search_box(box, view, frame_shape):
    """The region where skin is looked for, (x0, y0, x1, y1) in pixels, clipped to the frame."""
    settings = VIEWS[view]
    x, y, w, h = box
    x0, x1 = x - settings.skin_grow_x * w, x + (1 + settings.skin_grow_x) * w
    y0, y1 = y + settings.skin_top * h, y + (1 + settings.skin_grow_down) * h
    height_px, width_px = frame_shape[:2]
    return (int(np.clip(x0, 0, width_px)), int(np.clip(y0, 0, height_px)),
            int(np.clip(x1, 0, width_px)), int(np.clip(y1, 0, height_px)))


def skin_mask(frame_rgb, search_box):
    """Boolean mask of skin pixels inside search_box: a YCrCb skin rule (Chai & Ngan 1999, with a
    minimum brightness so dark brown hair, which is reddish too, is not taken for skin), clipped
    pixels left out, specks removed."""
    x0, y0, x1, y1 = search_box
    mask = np.zeros(frame_rgb.shape[:2], bool)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return mask
    patch = frame_rgb[y0:y1, x0:x1]
    ycrcb = cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb)
    skin = cv2.inRange(ycrcb, (71, 138, 80), (255, 175, 130))          # Y > 70, Cr 138-175, Cb 80-130
    skin &= cv2.inRange(patch, (6, 6, 6), (249, 249, 249))             # no clipped channel
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    mask[y0:y1, x0:x1] = skin
    return mask


def head_ellipse_mask(box, frame_shape, grow=0.12):
    """Soft (0-1) ellipse around the head box, for motion EVM: hair, ears and the jaw line are the
    edges whose motion shows, the room around is left alone."""
    x, y, w, h = (v / 4 for v in box)                 # drawn and blurred at 1/4 size: 16x faster
    small = np.zeros((frame_shape[0] // 4, frame_shape[1] // 4), np.float32)
    centre = (int(x + w / 2), int(y + h / 2))
    axes = (int(w / 2 * (1 + grow)), int(h / 2 * (1 + grow)))
    cv2.ellipse(small, centre, axes, 0, 0, 360, 1.0, -1)
    small = cv2.GaussianBlur(small, (0, 0), max(w * grow / 2, 0.5))
    return cv2.resize(small, (frame_shape[1], frame_shape[0]), interpolation=cv2.INTER_LINEAR)


def feather(mask, sigma_px):
    """Soft (0-1) version of a boolean mask, blurred at 1/4 size (a full-size blur costs ~4 ms)."""
    height_px, width_px = mask.shape
    small = cv2.resize(mask.astype(np.float32), (width_px // 4, height_px // 4), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), max(sigma_px / 4, 0.5))
    return cv2.resize(small, (width_px, height_px), interpolation=cv2.INTER_LINEAR)


# =============================================================================
# Signals -> heart rate
# =============================================================================
@dataclass
class SignalResult:
    """One signal (motion or colour) over the last WINDOW_S seconds and what its spectrum says."""
    name: str                   # "ruch" or "kolor"
    time_s: np.ndarray          # even times, -8 s .. 0
    waveform: np.ndarray        # band-passed pulse signal, scaled to unit std
    bpm_axis: np.ndarray
    spectrum: np.ndarray        # power spectrum of waveform, peak = 1
    heart_rate_bpm: float
    quality: float              # share of the band's power at the peak and its harmonic (0-1)
    detail: str                 # e.g. "84 punkty, składowa PCA 1" / "1830 px skóry"


@dataclass
class PulseEstimate:
    heart_rate_bpm: float
    source: str                 # "ruch", "kolor" or "ruch + kolor"
    quality: float
    is_clear: bool              # quality >= MIN_QUALITY
    motion: SignalResult = None
    colour: SignalResult = None


def bandpass(signal, sample_rate_hz=SAMPLE_RATE_HZ, low_hz=HEART_RATE_MIN_BPM / 60,
             high_hz=HEART_RATE_MAX_BPM / 60, order=BANDPASS_ORDER):
    """Zero-phase Butterworth band-pass along axis 0, in second-order sections (an order-5 filter
    written as one polynomial is numerically unstable at 0.7 Hz / 30 Hz)."""
    sections = butter(order, [low_hz, high_hz], btype="bandpass", fs=sample_rate_hz, output="sos")
    padding = min(3 * (2 * len(sections) + 1), len(signal) - 1)
    return sosfiltfilt(sections, signal, axis=0, padlen=padding)


def power_spectrum(signal, sample_rate_hz=SAMPLE_RATE_HZ):
    window = np.hanning(len(signal))
    power = np.abs(np.fft.rfft(detrend(signal) * window, n=FFT_LENGTH)) ** 2
    return np.fft.rfftfreq(FFT_LENGTH, d=1.0 / sample_rate_hz), power


def pulse_quality(signal, sample_rate_hz=SAMPLE_RATE_HZ):
    """(heart rate [BPM], quality, freqs_hz, power). Quality = share of the power inside the HR band
    that sits within +-0.1 Hz of the highest peak and of its second harmonic: ~0.2 for noise, 0.5+
    for a clear pulse (Balakrishnan et al. pick their PCA component the same way).

    Head motion has strong harmonics: when the highest peak has a sub-harmonic (half the frequency,
    still in the band) at least half as strong, the sub-harmonic is the heartbeat."""
    freqs_hz, power = power_spectrum(signal, sample_rate_hz)
    low_hz, high_hz = HEART_RATE_MIN_BPM / 60, HEART_RATE_MAX_BPM / 60
    band = (freqs_hz >= low_hz) & (freqs_hz <= high_hz)
    peak_hz = freqs_hz[band][np.argmax(power[band])]
    half_hz = peak_hz / 2
    if half_hz >= low_hz:
        near_half = np.abs(freqs_hz - half_hz) <= PEAK_HALF_WIDTH_HZ
        if power[near_half].max() >= 0.5 * power[band].max():
            peak_hz = freqs_hz[near_half][np.argmax(power[near_half])]
    near_peak = (np.abs(freqs_hz - peak_hz) <= PEAK_HALF_WIDTH_HZ) | (np.abs(freqs_hz - 2 * peak_hz) <= PEAK_HALF_WIDTH_HZ)
    quality = float(power[band & near_peak].sum() / max(power[band].sum(), 1e-30))
    return float(peak_hz * 60.0), quality, freqs_hz, power


def _result(name, time_s, waveform, detail, sample_rate_hz):
    heart_rate_bpm, quality, freqs_hz, power = pulse_quality(waveform, sample_rate_hz)
    keep = freqs_hz <= 4.0
    return SignalResult(name=name, time_s=time_s, waveform=waveform / max(waveform.std(), 1e-12),
                        bpm_axis=freqs_hz[keep] * 60.0, spectrum=power[keep] / max(power[keep].max(), 1e-30),
                        heart_rate_bpm=heart_rate_bpm, quality=quality, detail=detail)


def motion_pulse_from_paths(paths, sample_rate_hz=SAMPLE_RATE_HZ, time_s=None,
                            min_points=8, trim=TRIM_MOVING_POINTS, edge=0):
    """Head-motion pulse (Balakrishnan et al. 2013) from vertical point paths already on an even
    time grid: paths (T, N) = y position of N points, one row per time step.

        1. drop the `trim` share of points that jump the most (blinks, hair strands, tracking slips)
        2. band-pass every path 42-180 BPM (order 5: breathing and sway are much bigger)
        3. PCA: the heartbeat moves all points together, so it shows in the first few components
        4. of the first 5 components, the pulse is the one that is periodic AND moves the points
           together: a heartbeat jolts the whole head one way, so nearly all points follow it with the
           same sign (coherence ~1). The tracker's own small errors are periodic too (a point moving
           across the pixel grid is pulled towards whole pixels, so breathing leaves ripples at 2x,
           3x, 4x its rate), but every point has them in its own phase (coherence ~0).

    time_s: time axis of `paths` (defaults to one tick per row at sample_rate_hz); edge: rows to
    drop from the start after filtering (the band-pass needs run-up room when `paths` already
    includes it, as motion_signal's live tracks do). None if fewer than min_points points survive.
    """
    if paths.shape[1] < min_points:
        return None
    if time_s is None:
        time_s = np.arange(paths.shape[0]) / sample_rate_hz
    jumps = np.abs(np.diff(paths, axis=0)).max(axis=0)
    paths = paths[:, jumps <= np.quantile(jumps, 1 - trim)]
    filtered = bandpass(detrend(paths, axis=0), sample_rate_hz)[edge:]
    _, _, components_t = np.linalg.svd(filtered.T, full_matrices=False)   # rows: component time series
    best = None
    for index, component in enumerate(components_t[:PCA_COMPONENTS]):
        loading = filtered.T @ component                             # how much every point follows it
        coherence = abs(loading.mean()) / max(np.sqrt((loading ** 2).mean()), 1e-12)
        score = pulse_quality(component, sample_rate_hz)[1] * coherence
        if best is None or score > best[0]:
            best = (score, index, component, loading, coherence)
    _, index, component, loading, coherence = best
    # The sign of a PCA component is arbitrary: make "head up" positive, as image y grows downwards
    if loading.mean() > 0:
        component = -component
    result = _result("ruch", time_s[edge:], component,
                     f"{paths.shape[1]} punktów, składowa PCA {index + 1}", sample_rate_hz)
    result.quality *= coherence           # a rhythm only some points have is not the heartbeat
    return result


def motion_signal(tracks, now_s, sample_rate_hz=SAMPLE_RATE_HZ, window_s=WINDOW_S):
    """Head-motion pulse from the vertical paths of live-tracked points (see motion_pulse_from_paths):
    keep points tracked for the whole window, resample their y to an even 30 Hz grid, then run the
    same algorithm. None if fewer than 8 points lasted the whole window (+ FILTER_EDGE_S)."""
    start_s = now_s - window_s - FILTER_EDGE_S
    grid_s = np.arange(start_s, now_s + 1e-9, 1.0 / sample_rate_hz)
    paths = []
    for path in tracks.values():
        if len(path) < 4 or path[0][0] > start_s + 0.05 or path[-1][0] < now_s - 1e-6:
            continue
        times, _, ys = np.array(path).T
        _, y_even, _, _ = resample_uniform(times, ys, sample_rate_hz, "linear", 0.2, time_grid_s=grid_s)
        paths.append(y_even)
    if len(paths) < 8:
        return None
    paths = np.stack(paths, axis=1)                                   # (T, points)
    edge = int(round(FILTER_EDGE_S * sample_rate_hz))
    return motion_pulse_from_paths(paths, sample_rate_hz, time_s=grid_s - now_s, edge=edge)


def colour_signal(times_s, rgb_means, pixel_counts, now_s, sample_rate_hz=SAMPLE_RATE_HZ, window_s=WINDOW_S):
    """Skin-colour pulse (POS) from per-frame mean RGB of the skin pixels. None without enough skin."""
    times_s, rgb_means, pixel_counts = np.asarray(times_s), np.asarray(rgb_means, float), np.asarray(pixel_counts)
    keep = (times_s >= now_s - window_s - FILTER_EDGE_S - 0.5) & (pixel_counts >= MIN_SKIN_PIXELS)
    if keep.sum() < (window_s + FILTER_EDGE_S) * sample_rate_hz * 0.8:
        return None
    grid_s = np.arange(now_s - window_s - FILTER_EDGE_S, now_s + 1e-9, 1.0 / sample_rate_hz)
    edge = int(round(FILTER_EDGE_S * sample_rate_hz))
    _, rgb_even, _, _ = resample_uniform(times_s[keep], rgb_means[keep], sample_rate_hz, "spline", 0.2,
                                         time_grid_s=grid_s)
    waveform = bandpass(pos(rgb_even, sample_rate_hz), sample_rate_hz)[edge:]
    return _result("kolor", grid_s[edge:] - now_s, waveform, f"{int(np.median(pixel_counts[keep]))} px skóry",
                   sample_rate_hz)


def fuse(motion, colour, prefer="ruch"):
    """One heart rate from the two signals: the clearer one wins; if both are clear and agree, a
    quality-weighted average; equally clear -> the view's preferred signal."""
    candidates = [result for result in (motion, colour) if result is not None]
    if not candidates:
        return None
    candidates.sort(key=lambda r: (r.quality, r.name == prefer), reverse=True)
    best = candidates[0]
    estimate = PulseEstimate(best.heart_rate_bpm, best.name, best.quality, best.quality >= MIN_QUALITY,
                             motion, colour)
    if len(candidates) == 2:
        other = candidates[1]
        if other.quality >= MIN_QUALITY and abs(other.heart_rate_bpm - best.heart_rate_bpm) <= AGREE_BPM:
            weights = np.array([best.quality, other.quality])
            estimate.heart_rate_bpm = float(np.average([best.heart_rate_bpm, other.heart_rate_bpm], weights=weights))
            estimate.source = "ruch + kolor"
    return estimate


# =============================================================================
# Everything per frame, for scripts and tests
# =============================================================================
class HeadPulse:
    """Frame in -> tracked head, skin mask and, every so often, a heart-rate estimate.

        pulse = HeadPulse("tyl", box, first_frame_rgb, 0.0)
        for frame_rgb, time_s in frames:
            pulse.update(frame_rgb, time_s)
            estimate = pulse.analyze()        # None until 8 s are collected
    """

    def __init__(self, view, box, frame_rgb, time_s):
        if view not in VIEWS:
            raise ValueError(f"unknown view {view!r}, expected one of {sorted(VIEWS)}")
        self.view = view
        self.tracker = HeadTracker(box, cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY), time_s)
        self.colour_times = deque()
        self.colour_rgb = deque()
        self.colour_counts = deque()
        self.now_s = time_s
        self.start_s = time_s
        self.skin = np.zeros(frame_rgb.shape[:2], bool)
        self._add_colour(frame_rgb, time_s)

    def update(self, frame_rgb, time_s):
        self.tracker.update(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY), time_s)
        self.now_s = time_s
        self._add_colour(frame_rgb, time_s)

    def _add_colour(self, frame_rgb, time_s):
        self.skin = skin_mask(frame_rgb, skin_search_box(self.tracker.box, self.view, frame_rgb.shape))
        count = int(self.skin.sum())
        mean = frame_rgb[self.skin].mean(axis=0) if count else np.full(3, np.nan)
        self.colour_times.append(time_s)
        self.colour_rgb.append(mean)
        self.colour_counts.append(count if count else 0)
        while time_s - self.colour_times[0] > WINDOW_S + FILTER_EDGE_S + 0.5:
            self.colour_times.popleft()
            self.colour_rgb.popleft()
            self.colour_counts.popleft()

    def seconds_collected(self):
        return self.now_s - self.start_s

    def analyze(self):
        if self.seconds_collected() < WINDOW_S + FILTER_EDGE_S:
            return None
        motion = motion_signal(self.tracker.tracks, self.now_s)
        counts = np.array(self.colour_counts)
        rgb = np.array(self.colour_rgb)
        rgb[counts < MIN_SKIN_PIXELS] = np.nan
        valid = np.isfinite(rgb).all(axis=1)
        colour = colour_signal(np.array(self.colour_times)[valid], rgb[valid], counts[valid], self.now_s)
        return fuse(motion, colour, VIEWS[self.view].prefer)
