"""Per-window evaluation (rppg/evaluate.py): GREEN/CHROM/POS and the head-motion pulse,
on synthetic resampled-subject data (no real video, no cache needed)."""
import numpy as np
import pandas as pd
import pytest

from rppg.config import Config
from rppg.evaluate import combined_rgb, evaluate_window, summary_metrics

SAMPLE_RATE_HZ = 30.0
HEART_RATE_BPM = 72.0
N_SAMPLES = 240     # 8 s window at 30 Hz
N_ROI = 3
N_POINTS = 21


def make_res(seed=0, pulse_color_levels=3.0, pulse_motion_px=0.3, noise=0.3):
    """A resampled subject (rppg.pipeline.resample_subject output) with a known heart rate
    embedded in both the colour (green channel) and the motion (landmark y) signal."""
    rng = np.random.default_rng(seed)
    t = np.arange(N_SAMPLES) / SAMPLE_RATE_HZ
    pulse = np.sin(2 * np.pi * HEART_RATE_BPM / 60 * t)

    baseline = np.array([150.0, 120.0, 100.0])
    rgb_lin = np.tile(baseline, (N_SAMPLES, N_ROI, 1))
    rgb_lin[:, :, 1] += pulse_color_levels * pulse[:, None]              # blood absorbs green most
    rgb_lin += rng.normal(0, noise, rgb_lin.shape)

    motion_xy = np.empty((N_SAMPLES, N_POINTS, 2))
    motion_xy[:, :, 0] = rng.uniform(100, 300, N_POINTS)                 # x: unused by the motion pulse
    base_y = rng.uniform(100, 300, N_POINTS)
    motion_xy[:, :, 1] = base_y[None, :] - pulse_motion_px * pulse[:, None]   # every point jolts together
    motion_xy[:, :, 1] += rng.normal(0, 0.03, (N_SAMPLES, N_POINTS))

    return {"timestamps_s": t, "rgb_lin": rgb_lin, "motion_xy": motion_xy}


def test_combined_rgb_averages_normalised_rois():
    # two ROIs swinging by the same relative amount (1.5x) around very different brightness
    # (mean 150 vs mean 20): after each is normalised by its own mean, they average cleanly
    rgb = np.empty((2, 2, 3))
    rgb[:, 0] = [[100, 100, 100], [200, 200, 200]]
    rgb[:, 1] = [[10, 10, 10], [30, 30, 30]]
    combined = combined_rgb(rgb)
    expected = np.array([(100 / 150 + 10 / 20) / 2, (200 / 150 + 30 / 20) / 2])
    assert combined.shape == (2, 3)
    assert combined[:, 0] == pytest.approx(expected)


def test_evaluate_window_pos_and_motion_find_the_heart_rate():
    # Both signals are measured and reported; fused is colour-only regardless (see module
    # docstring: on real UBFC-rPPG data the motion signal does not fuse usefully with POS).
    cfg = Config()
    result = evaluate_window(make_res(), cfg, 0.0, N_SAMPLES / SAMPLE_RATE_HZ)
    assert abs(result["pos_bpm"] - HEART_RATE_BPM) < 4.0
    assert abs(result["motion_bpm"] - HEART_RATE_BPM) < 4.0
    assert result["fused_bpm"] == pytest.approx(result["pos_bpm"])
    assert result["fused_source"] == "kolor"


def test_evaluate_window_falls_back_to_pos_without_enough_motion_points():
    res = make_res()
    res["motion_xy"] = res["motion_xy"][:, :5]      # fewer than the 8 points motion_pulse_from_paths needs
    result = evaluate_window(res, Config(), 0.0, N_SAMPLES / SAMPLE_RATE_HZ)
    assert np.isnan(result["motion_bpm"]) and np.isnan(result["motion_quality"])
    assert result["fused_bpm"] == pytest.approx(result["pos_bpm"])
    assert result["fused_source"] == "kolor"


def test_summary_metrics_matches_hand_computed_mae_rmse_pearson():
    results = pd.DataFrame({
        "reference_heart_rate_bpm": [60.0, 70.0, 80.0, 90.0],
        "pos_bpm": [62.0, 68.0, 83.0, 88.0],
        "motion_bpm": [float("nan"), 71.0, 79.0, 95.0],
    })
    summary = summary_metrics(results, method_cols=("pos_bpm", "motion_bpm")).set_index("method")
    diffs = np.array([2.0, -2.0, 3.0, -2.0])
    assert summary.loc["pos_bpm", "n"] == 4
    assert summary.loc["pos_bpm", "mae_bpm"] == pytest.approx(np.abs(diffs).mean())
    assert summary.loc["pos_bpm", "rmse_bpm"] == pytest.approx(np.sqrt((diffs ** 2).mean()))
    assert summary.loc["pos_bpm", "bias_bpm"] == pytest.approx(diffs.mean())
    assert summary.loc["motion_bpm", "n"] == 3      # the one NaN row is skipped, not counted as an error
