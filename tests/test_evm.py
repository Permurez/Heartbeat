import numpy as np

from rppg.evm import StreamingColorMagnifier, StreamingMotionMagnifier, collapse, laplacian_pyramid, magnify_color, magnify_motion

SAMPLE_RATE_HZ = 30.0


def test_laplacian_pyramid_reconstructs_exactly():
    img = np.random.default_rng(0).random((96, 128)).astype(np.float32)
    assert np.allclose(collapse(laplacian_pyramid(img, 4)), img, atol=1e-5)


def test_color_magnification_amplifies_in_band_signal_only():
    t = np.arange(150) / SAMPLE_RATE_HZ
    pulse = 0.002 * np.sin(2 * np.pi * 1.5 * t)           # 90 BPM, invisible amplitude
    drift = 0.002 * np.sin(2 * np.pi * 0.1 * t)           # out of band
    frames = np.full((150, 64, 64, 3), 0.5, np.float32)
    frames += (pulse + drift)[:, None, None, None].astype(np.float32)
    out = magnify_color(frames, SAMPLE_RATE_HZ, 1.2, 1.8, magnification_gain=50, levels=3)
    trace = out[:, 32, 32, 1] - frames[:, 32, 32, 1]
    core = slice(30, 120)                                  # ignore filter edge effects
    gain = np.std(trace[core]) / np.std(pulse[core])
    assert 30 < gain < 60


def test_motion_magnification_enlarges_small_oscillation():
    t = np.arange(150) / SAMPLE_RATE_HZ
    shift = 0.3 * np.sin(2 * np.pi * 1.5 * t)              # sub-pixel horizontal wobble
    xx = np.arange(128)[None, :]
    frames = []
    for s in shift:
        row = 1 / (1 + np.exp(-(xx - 64 - s) / 3.0))       # soft vertical edge
        img = np.repeat(row, 96, axis=0).astype(np.float32) * 0.6 + 0.2
        frames.append(np.dstack([img] * 3))
    frames = np.stack(frames)
    out = magnify_motion(frames, SAMPLE_RATE_HZ, 1.2, 1.8, magnification_gain=10, levels=4)

    def edge_pos(f):
        prof = f[48, :, 0]
        return np.interp(0.5, prof[40:90], np.arange(40, 90))
    core = slice(30, 120)
    orig = np.array([edge_pos(f) for f in frames])[core]
    mag = np.array([edge_pos(f) for f in out])[core]
    assert np.std(mag) > 3 * np.std(orig)


def test_streaming_magnifier_amplifies_pulse_and_ignores_drift():
    """The live (causal) version must, like the offline one, boost an in-band colour pulse and
    leave a slow out-of-band drift alone."""
    t = np.arange(300) / SAMPLE_RATE_HZ
    pulse = 0.002 * np.sin(2 * np.pi * 1.2 * t)           # 72 BPM
    drift = 0.02 * np.sin(2 * np.pi * 0.05 * t)           # slow lighting change, 10x stronger
    magnifier = StreamingColorMagnifier(SAMPLE_RATE_HZ, 0.9, 1.5, levels=3)
    boost = []
    for p, d in zip(pulse, drift):
        frame = np.full((64, 64, 3), 0.5 + p + d, np.float32)
        out, _ = magnifier.magnify(frame, magnification_gain=50)
        boost.append(out[32, 32, 1] - frame[32, 32, 1])
    core = slice(90, 300)                                  # let the filter settle for 3 s
    gain = np.std(np.array(boost)[core]) / np.std(pulse[core])
    assert 30 < gain < 60


def test_streaming_magnifier_mask_limits_boost():
    magnifier = StreamingColorMagnifier(SAMPLE_RATE_HZ, 0.9, 1.5, levels=2)
    mask = np.zeros((32, 32), np.float32)
    mask[:, :16] = 1.0                                     # boost only the left half
    for i in range(60):
        frame = np.full((32, 32, 3), 0.5 + 0.002 * np.sin(2 * np.pi * 1.2 * i / SAMPLE_RATE_HZ), np.float32)
        out, _ = magnifier.magnify(frame, 50, mask)
    assert np.allclose(out[:, 16:], frame[:, 16:])
    assert not np.allclose(out[:, :16], frame[:, :16])


def test_streaming_motion_magnifier_enlarges_small_oscillation():
    """Live (causal) motion EVM: a 0.3 px wobble of an edge at 72 BPM must come out much larger."""
    t = np.arange(240) / SAMPLE_RATE_HZ
    shift = 0.3 * np.sin(2 * np.pi * 1.2 * t)
    xx = np.arange(128)[None, :]
    magnifier = StreamingMotionMagnifier(SAMPLE_RATE_HZ, 0.9, 1.5, levels=4)

    def edge_pos(f):
        return np.interp(0.5, f[48, 40:90, 0], np.arange(40, 90))
    orig, mag = [], []
    for s in shift:
        row = 1 / (1 + np.exp(-(xx - 64 - s) / 3.0))
        img = np.repeat(row, 96, axis=0).astype(np.float32) * 0.6 + 0.2
        frame = np.dstack([img] * 3)
        out, _ = magnifier.magnify(frame, magnification_gain=10)
        orig.append(edge_pos(frame))
        mag.append(edge_pos(out))
    core = slice(90, 240)
    assert np.std(np.array(mag)[core]) > 3 * np.std(np.array(orig)[core])


def test_streaming_magnifier_blush_makes_more_blood_redder():
    """With blush on, a green dip (more blood) must show up as more red, and less blood as lighter."""
    magnifier = StreamingColorMagnifier(SAMPLE_RATE_HZ, 0.9, 1.5, levels=2)
    reds, greens, pulses = [], [], []
    for i in range(240):
        green_dip = -0.002 * np.sin(2 * np.pi * 1.2 * i / SAMPLE_RATE_HZ)   # blood up = green down
        frame = np.full((32, 32, 3), 0.5, np.float32)
        frame[:, :, 1] += green_dip
        out, _ = magnifier.magnify(frame, 50, blush=True)
        reds.append(out[16, 16, 0] - 0.5)
        greens.append(out[16, 16, 1] - frame[16, 16, 1])
        pulses.append(-green_dip)
    core = slice(90, 240)
    reds, greens, pulses = np.array(reds[core]), np.array(greens[core]), np.array(pulses[core])
    flush = pulses > 0.001                                  # clearly more blood than average
    assert np.all(reds[flush] > 0) and np.all(greens[flush] < 0)
    pale = pulses < -0.001                                  # clearly less blood than average
    assert np.all(greens[pale] > 0) and np.all(reds[pale] > 0)    # lighter, not tinted
