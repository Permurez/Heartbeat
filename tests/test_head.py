"""Heart rate from the back and the side of the head (rppg/head.py).

There are no real recordings of the back or the side of a head in this repo (UBFC-rPPG films faces
from the front only), so the end-to-end tests run on the synthetic clips of
scripts/make_head_clips.py: a known pulse (colour 0.35 levels, head jolt 0.25 px), plus breathing,
sway, camera noise and 8-bit rounding.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_head_clips as clips                                        # noqa: E402
from rppg.head import (MIN_QUALITY, HeadPulse, HeadTracker, SignalResult, fuse, pulse_quality,  # noqa: E402
                       skin_mask, skin_search_box)

SAMPLE_RATE_HZ = 30.0
CLIP_S = 10.0              # 8 s window + 1 s filter edge + 1 s spare
TOLERANCE_BPM = 4.0        # the clips' heart rate drifts +-2 BPM around the nominal value


def estimate(view, bpm, seed=0):
    frames = clips.render_clip(view, bpm, CLIP_S, seed=seed)
    pulse = HeadPulse(view, clips.HEAD_BOXES[view], next(frames), 0.0)
    for index, frame in enumerate(frames, start=1):
        pulse.update(frame, index / SAMPLE_RATE_HZ)
    return pulse.analyze()


def test_back_of_head_heart_rate():
    result = estimate("tyl", 66)
    assert result.is_clear
    assert abs(result.heart_rate_bpm - 66) < TOLERANCE_BPM
    assert result.motion is not None and abs(result.motion.heart_rate_bpm - 66) < TOLERANCE_BPM
    assert result.colour is not None, "the neck and the ears must be found as skin"


def test_side_of_head_heart_rate():
    result = estimate("bok", 96)
    assert result.is_clear
    assert abs(result.heart_rate_bpm - 96) < TOLERANCE_BPM
    assert result.colour.quality >= MIN_QUALITY and abs(result.colour.heart_rate_bpm - 96) < TOLERANCE_BPM


def test_back_of_head_without_visible_skin_pulse_uses_motion(monkeypatch):
    """Long hair / a scarf: no colour pulse at all, only the head's jolt is left."""
    monkeypatch.setattr(clips, "PULSE_GREEN_LEVELS", 0.0)
    monkeypatch.setattr(clips, "NOISE_LEVELS", 3.0)
    result = estimate("tyl", 80, seed=1)
    assert result.is_clear and "ruch" in result.source
    assert abs(result.heart_rate_bpm - 80) < TOLERANCE_BPM


def test_no_pulse_is_not_reported_as_clear(monkeypatch):
    """Breathing, sway and noise only: the breathing harmonics and the tracker's pixel-grid ripples
    must not pass for a heartbeat."""
    monkeypatch.setattr(clips, "PULSE_GREEN_LEVELS", 0.0)
    monkeypatch.setattr(clips, "NOD_PX", 0.0)
    result = estimate("tyl", 72, seed=2)
    assert not result.is_clear


def test_pulse_quality_separates_a_pulse_from_noise():
    rng = np.random.default_rng(0)
    time_s = np.arange(240) / SAMPLE_RATE_HZ
    heart_rate_bpm, quality, _, _ = pulse_quality(np.sin(2 * np.pi * 1.3 * time_s) + 0.3 * rng.normal(size=240))
    assert abs(heart_rate_bpm - 78) < 1.5 and quality > 0.7
    assert pulse_quality(rng.normal(size=240))[1] < MIN_QUALITY


def test_fuse_prefers_the_clearer_signal_and_averages_agreeing_ones():
    def result(name, bpm, quality):
        return SignalResult(name, None, None, None, None, bpm, quality, "")
    assert fuse(result("ruch", 70, 0.8), result("kolor", 110, 0.3)).source == "ruch"
    assert fuse(result("ruch", 70, 0.3), result("kolor", 110, 0.8)).heart_rate_bpm == 110
    both = fuse(result("ruch", 70, 0.6), result("kolor", 74, 0.6))
    assert both.source == "ruch + kolor" and both.heart_rate_bpm == pytest.approx(72)
    assert fuse(None, None) is None


def test_skin_mask_finds_neck_not_hair():
    scene = clips.build_scene("tyl", np.random.default_rng(0))
    frame = (scene["wall"] * (1 - scene["body_alpha"][:, :, None]) + scene["body_rgb"] * scene["body_alpha"][:, :, None])
    frame = frame * (1 - scene["head_alpha"][:, :, None]) + scene["head_rgb"] * scene["head_alpha"][:, :, None]
    frame = (frame * 255).round().astype(np.uint8)
    mask = skin_mask(frame, skin_search_box(clips.HEAD_BOXES["tyl"], "tyl", frame.shape))
    is_skin = ((scene["body_skin"] > 0.9) & (scene["head_alpha"] < 0.1)) | (scene["head_skin"] > 0.9)   # neck not behind the head
    is_hair = scene["head_alpha"] - scene["head_skin"] > 0.9
    assert mask[is_hair].mean() < 0.02
    assert mask[is_skin].mean() > 0.8                     # the neck and both ears
    assert mask[335:375, 280:360].mean() > 0.95           # the middle of the neck


def test_tracker_follows_a_moving_head():
    rng = np.random.default_rng(0)
    texture = cv2.GaussianBlur(rng.normal(128, 40, (240, 320)).astype(np.float32), (0, 0), 2.0)
    box = (100, 60, 120, 120)
    tracker = HeadTracker(box, np.clip(texture, 0, 255).astype(np.uint8), 0.0)
    for index in range(1, 31):                             # 1 px per frame to the right, 0.5 px down
        moved = cv2.warpAffine(texture, np.float32([[1, 0, index], [0, 1, index / 2]]), (320, 240))
        tracker.update(np.clip(moved, 0, 255).astype(np.uint8), index / SAMPLE_RATE_HZ)
    assert tracker.box[0] == pytest.approx(130, abs=0.5) and tracker.box[1] == pytest.approx(75, abs=0.5)
    assert len(tracker.tracks) >= 60
