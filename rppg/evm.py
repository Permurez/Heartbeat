"""Eulerian Video Magnification (Wu et al., "Eulerian Video Magnification for
Revealing Subtle Changes in the World", SIGGRAPH 2012).

Idea: instead of tracking pixels, look at every pixel's value over time,
keep only the frequencies of interest (here: the heart-rate band) and add
them back to the video multiplied by a gain magnification_gain.

* Colour magnification: done on a heavily blurred, downsampled video (a Gaussian
  pyramid level), because the pulse colour change is spatially smooth and
  blurring removes pixel noise that would otherwise be amplified too.
* Motion magnification: done on a Laplacian pyramid (band-pass images that keep
  edges). Small shifts of edges appear as intensity changes at each level;
  amplifying them makes the motion visible. The gain is limited per level so
  fine levels (noise, aliasing) are not over-amplified.

magnify_color / magnify_motion work offline on a clip held in memory (zero-phase filter,
needs the whole clip). StreamingColorMagnifier does colour magnification live, one frame at
a time, with a causal filter that remembers only its last few inputs (scripts/live_evm.py).
All of them assume roughly uniform frame timing, which is fine for visualisation (not used
for measurements: the heart rate itself always comes from the rPPG pipeline).
"""
import cv2
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt


def temporal_bandpass(signal, sample_rate_hz, low_cutoff_hz, high_cutoff_hz, order=2):
    """Zero-phase Butterworth band-pass along the time axis (axis 0)."""
    filter_sections = butter(order, [low_cutoff_hz, high_cutoff_hz], btype="bandpass",
                             fs=sample_rate_hz, output="sos")
    return sosfiltfilt(filter_sections, signal, axis=0).astype(np.float32)


def gaussian_down(img, levels):
    for _ in range(levels):
        img = cv2.pyrDown(img)
    return img


def magnify_color(frames, sample_rate_hz, low_cutoff_hz, high_cutoff_hz, magnification_gain=80.0, levels=4):
    """frames: (T, H, W, 3) float32 in [0, 1]. Returns magnified frames, same shape."""
    n_frames, frame_height_px, frame_width_px, _ = frames.shape
    downsampled_frames = np.stack([gaussian_down(f, levels) for f in frames])
    magnified_boost = temporal_bandpass(downsampled_frames, sample_rate_hz, low_cutoff_hz,
                                        high_cutoff_hz) * magnification_gain
    magnified_frames = np.empty_like(frames)
    for i in range(n_frames):
        magnified_frames[i] = frames[i] + cv2.resize(
            magnified_boost[i], (frame_width_px, frame_height_px), interpolation=cv2.INTER_LINEAR)
    return np.clip(magnified_frames, 0.0, 1.0)


def laplacian_pyramid(img, levels):
    """List of `levels` band-pass images (finest first) followed by the low-pass residual."""
    pyramid, current_level = [], img
    for _ in range(levels):
        downsampled_level = cv2.pyrDown(current_level)
        upsampled_level = cv2.pyrUp(downsampled_level, dstsize=(current_level.shape[1], current_level.shape[0]))
        pyramid.append(current_level - upsampled_level)
        current_level = downsampled_level
    pyramid.append(current_level)
    return pyramid


def collapse(pyramid):
    current_level = pyramid[-1]
    for band in reversed(pyramid[:-1]):
        current_level = cv2.pyrUp(current_level, dstsize=(band.shape[1], band.shape[0])) + band
    return current_level


def level_gains(frame_height_px, frame_width_px, levels, magnification_gain, lambda_c=16.0):
    """Per-level gain following Wu et al.: magnification_gain is reduced for fine spatial
    scales where (1 + magnification_gain) * max_detail_amplitude would exceed lambda / 8
    and produce artefacts. The finest level and the residual get 0."""
    max_detail_amplitude = lambda_c / 8.0 / (1.0 + magnification_gain)
    representative_wavelength = np.sqrt(frame_height_px ** 2 + frame_width_px ** 2) / 3.0
    level_wavelengths = []
    for level_index in range(levels):      # computed coarse -> fine, stored fine -> coarse
        level_wavelengths.append(representative_wavelength / (2 ** (levels - 1 - level_index)))
    gains = [min(magnification_gain, level_wavelength / max_detail_amplitude / 8.0 - 1.0)
             for level_wavelength in level_wavelengths]
    gains = [max(0.0, gain) for gain in gains]
    gains[0] = 0.0                         # finest band: mostly noise
    return gains + [0.0]                   # residual: overall brightness, leave untouched


def magnify_motion(frames, sample_rate_hz, low_cutoff_hz, high_cutoff_hz, magnification_gain=15.0,
                   levels=4, lambda_c=16.0):
    """Linear Eulerian motion magnification on the luminance channel.
    frames: (T, H, W, 3) float32 RGB in [0, 1]. Returns magnified frames."""
    n_frames, frame_height_px, frame_width_px, _ = frames.shape
    ycc_frames = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2YCrCb) for f in frames])
    gains = level_gains(frame_height_px, frame_width_px, levels, magnification_gain, lambda_c)

    frame_pyramids = [laplacian_pyramid(ycc_frames[i, :, :, 0], levels) for i in range(n_frames)]
    boosted_levels = []
    for level_index, level_gain in enumerate(gains):
        if level_gain == 0:
            boosted_levels.append(None)
            continue
        level_stack = np.stack([pyramid[level_index] for pyramid in frame_pyramids])
        boosted_levels.append(temporal_bandpass(level_stack, sample_rate_hz, low_cutoff_hz,
                                                 high_cutoff_hz) * level_gain)

    magnified_frames = np.empty_like(frames)
    for i in range(n_frames):
        delta = [np.zeros_like(frame_pyramids[i][level_index]) if boosted is None else boosted[i]
                 for level_index, boosted in enumerate(boosted_levels)]
        luma_channel = ycc_frames[i, :, :, 0] + collapse(delta)
        merged_ycc_frame = np.dstack(
            [luma_channel, ycc_frames[i, :, :, 1], ycc_frames[i, :, :, 2]]).astype(np.float32)
        magnified_frames[i] = cv2.cvtColor(merged_ycc_frame, cv2.COLOR_YCrCb2RGB)
    return np.clip(magnified_frames, 0.0, 1.0)


class StreamingColorMagnifier:
    """Colour EVM for live video: one frame in, one magnified frame out.

    Same three steps as magnify_color, but the temporal filter cannot look into the future:
      1. blur + shrink the frame (Gaussian pyramid, 640x480 -> 40x30 at levels=4): the pulse is
         spatially smooth, the camera noise is not, so blurring keeps the first and kills the second;
      2. treat every one of the 40*30*3 small pixels as its own signal over time and run it through
         a causal Butterworth band-pass (sosfilt with a remembered state, zi): only the rhythm in
         the heart-rate band survives;
      3. enlarge that "pulse layer" back to full size, multiply by the gain and add it to the frame.

    The causal filter delays the pulse by a fraction of a beat; for a visualisation that is fine.
    """

    def __init__(self, sample_rate_hz, low_cutoff_hz, high_cutoff_hz, levels=4, order=2):
        self.levels = levels
        self.order = order
        self.set_band(sample_rate_hz, low_cutoff_hz, high_cutoff_hz)

    def set_band(self, sample_rate_hz, low_cutoff_hz, high_cutoff_hz):
        """(Re)design the filter. Its memory is dropped, so the picture settles again within ~1 s."""
        self.sample_rate_hz = float(sample_rate_hz)
        self.band_hz = (float(low_cutoff_hz), float(high_cutoff_hz))
        self.filter_sections = butter(self.order, self.band_hz, btype="bandpass",
                                      fs=self.sample_rate_hz, output="sos")
        self.filter_state = None   # created from the first frame, see pulse_layer

    def pulse_layer(self, frame):
        """frame (H, W, 3) float32 in [0, 1] -> the band-passed small image (H / 2^levels, W / 2^levels, 3).
        Values are tiny (~0.001): the colour swing caused by the pulse."""
        small = gaussian_down(frame, self.levels)
        one_sample = small.reshape(1, -1).astype(np.float64)        # 1 time step x N pixel signals
        if self.filter_state is None or self.filter_state.shape[-1] != one_sample.shape[1]:
            # Start as if the picture had always looked like this frame: no fake jump at the start.
            self.filter_state = sosfilt_zi(self.filter_sections)[:, :, None] * one_sample
        filtered, self.filter_state = sosfilt(self.filter_sections, one_sample, axis=0, zi=self.filter_state)
        return filtered.reshape(small.shape).astype(np.float32)

    BLUSH_RGB = np.array([1.0, -0.3, -0.3], np.float32)   # more blood: redder
    PALE_RGB = np.array([-0.5, -0.5, -0.5], np.float32)   # less blood (pulse < 0): times a negative = brighter

    def magnify(self, frame, magnification_gain, mask=None, blush=False, max_boost=None):
        """(magnified frame, pulse layer). mask (H, W) in [0, 1] limits the boost, e.g. to skin.

        blush=False adds the pulse in its own colours: more blood = darker, mostly in green, so at a
        high gain the face swings between dark-magenta and pale-green. blush=True keeps the rhythm
        and the strength of the green pulse (blood absorbs green the most, so it is the cleanest)
        but shows more blood as red (a blush) and less blood as lighter skin (pale), the way people
        read a face. A visualisation choice only: the timing and size of the swing are unchanged.

        max_boost (e.g. 0.1 = 25 levels of 255) softly limits the boost (tanh): small swings pass
        unchanged, big ones (a strong pulse at a high gain, a shadow moving) do not turn garish."""
        pulse = self.pulse_layer(frame)
        if blush:
            blood = -pulse[:, :, 1:2]                     # green down = more blood
            layer = np.where(blood > 0, blood * self.BLUSH_RGB, blood * self.PALE_RGB)
        else:
            layer = pulse
        boost = cv2.resize(layer, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_CUBIC)
        boost *= magnification_gain
        if max_boost is not None:
            boost = max_boost * np.tanh(boost / max_boost)
        if mask is not None:
            boost *= mask[:, :, None]
        return np.clip(frame + boost, 0.0, 1.0), pulse


class StreamingMotionMagnifier:
    """Motion EVM for live video: makes tiny movements (the head nodding with every heartbeat,
    ~0.1 px) big enough to see.

    A small shift of an edge changes the brightness next to it. A Laplacian pyramid splits the
    brightness (luma) into bands of edges of different sizes; every band goes, pixel by pixel,
    through the same causal band-pass as in StreamingColorMagnifier; the result is multiplied by
    a per-level gain (level_gains: smaller for fine edges, so noise is not blown up) and summed
    back into one image: the "motion layer". Added to the frame, it moves the edges further the
    same way they were already moving.
    """

    def __init__(self, sample_rate_hz, low_cutoff_hz, high_cutoff_hz, levels=4, order=2, lambda_c=16.0):
        self.levels = levels
        self.order = order
        self.lambda_c = lambda_c
        self.set_band(sample_rate_hz, low_cutoff_hz, high_cutoff_hz)

    def set_band(self, sample_rate_hz, low_cutoff_hz, high_cutoff_hz):
        self.sample_rate_hz = float(sample_rate_hz)
        self.band_hz = (float(low_cutoff_hz), float(high_cutoff_hz))
        self.filter_sections = butter(self.order, self.band_hz, btype="bandpass",
                                      fs=self.sample_rate_hz, output="sos")
        self.filter_states = {}    # pyramid level -> filter memory

    def _filter_level(self, level_index, band):
        one_sample = band.reshape(1, -1).astype(np.float64)
        state = self.filter_states.get(level_index)
        if state is None or state.shape[-1] != one_sample.shape[1]:
            state = sosfilt_zi(self.filter_sections)[:, :, None] * one_sample
        filtered, self.filter_states[level_index] = sosfilt(self.filter_sections, one_sample, axis=0, zi=state)
        return filtered.reshape(band.shape).astype(np.float32)

    def motion_layer(self, frame, magnification_gain):
        """frame (H, W, 3) float32 RGB in [0, 1] -> (H, W) brightness to add to every channel."""
        frame_height_px, frame_width_px = frame.shape[:2]
        luma = cv2.cvtColor(frame, cv2.COLOR_RGB2YCrCb)[:, :, 0]
        pyramid = laplacian_pyramid(luma, self.levels)
        # Shape of the gains does not depend on the gain itself, so the filters always run (their
        # memory must see every frame), even while the gain is turned down to 0 by head motion.
        shape_gains = level_gains(frame_height_px, frame_width_px, self.levels, max(magnification_gain, 1.0),
                                  self.lambda_c)
        scale = magnification_gain / max(magnification_gain, 1.0)
        delta = []
        for level_index, (band, level_gain) in enumerate(zip(pyramid, shape_gains)):
            if level_index == 0 or level_index == len(pyramid) - 1:      # finest band (noise), residual
                delta.append(np.zeros_like(band))
                continue
            delta.append(self._filter_level(level_index, band) * level_gain * scale)
        return collapse(delta)

    def magnify(self, frame, magnification_gain, mask=None):
        motion = self.motion_layer(frame, magnification_gain)
        if mask is not None:
            motion *= mask
        return np.clip(frame + motion[:, :, None], 0.0, 1.0), motion
