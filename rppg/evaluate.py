"""Per-window evaluation of rPPG methods against the reference PPG, plus the head-motion
pulse measured the same way as rppg.head does for the back/side of the head.

GREEN/CHROM/POS run on one combined colour trace: every cached ROI (forehead + 2 cheeks)
normalised by its own mean over the window, then averaged - the "average of 3 ROIs" of
archive/progress_figure.py, extended from the green channel to all three so CHROM/POS
(which need R, G and B) can use it too.

The motion pulse reuses rppg.head.motion_pulse_from_paths directly on the landmark
positions already cached per frame (rppg.roi.MOTION_LANDMARKS): MediaPipe gives the same
point id in every frame, so no re-tracking (unlike the optical-flow tracker head.py uses
for the back/side of the head) is needed to get a (T, points) array of paths.

Measured on the full UBFC-rPPG set (see notebooks/03_presentation.ipynb, section 9): this
motion signal does NOT fuse usefully with POS here, unlike the back/side of the head. There,
head.py tracks ~150 points by optical flow on real texture (hair, skin), a genuine physical
measurement. Here the points are MediaPipe's *semantic* landmark predictions (e.g. "left eye
corner"); their frame-to-frame jitter is model-inference noise, not head motion, and it can
look deceptively periodic - pearsonr(motion_bpm, reference) is ~0 across 2362 windows, and
raising the quality bar (rppg.head.pulse_quality's share-of-spectral-power score) makes
accuracy *worse*, not better (confidently-wrong beats correctly-uncertain). So fused_bpm
below is colour-only for the front face: motion_bpm/motion_quality are still computed and
reported, to make this finding visible, but never allowed to override POS.

Reads only the cache built by rppg.pipeline (cache/*.npz, windows.csv); never touches video.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from . import head
from .groundtruth import bandpass, hr_spectral
from .methods import chrom, green, pos
from .pipeline import load_subject, resample_subject

METHOD_COLUMNS = ("green_bpm", "chrom_bpm", "pos_bpm", "motion_bpm", "fused_bpm")


def combined_rgb(rgb_per_roi):
    """(T, n_roi, 3) cached per-ROI colour -> (T, 3): every ROI normalised by its own mean
    over the window, then averaged across ROIs; see module docstring."""
    mean = rgb_per_roi.mean(axis=0, keepdims=True)
    return (rgb_per_roi / np.where(mean == 0, 1.0, mean)).mean(axis=1)


def evaluate_window(res, cfg, window_start_s, window_end_s):
    """One window of a resampled subject (rppg.pipeline.resample_subject) -> dict of BPM
    estimates: green, chrom, pos, motion (diagnostic only, see module docstring), and fused
    (= pos: motion is measured but never allowed to override it, for the reasons above), plus
    pos_quality/motion_quality and fused_source. motion_* is NaN when fewer than 8 landmark
    paths are usable (see rppg.head.motion_pulse_from_paths)."""
    in_window = (res["timestamps_s"] >= window_start_s) & (res["timestamps_s"] < window_end_s)
    sample_rate_hz = cfg.sample_rate_hz
    low_hz, high_hz = cfg.heart_rate_min_bpm / 60, cfg.heart_rate_max_bpm / 60

    rgb = combined_rgb(res["rgb_lin"][in_window])
    green_bpm = hr_spectral(bandpass(green(rgb), sample_rate_hz, low_hz, high_hz),
                            sample_rate_hz, cfg.heart_rate_min_bpm, cfg.heart_rate_max_bpm)
    chrom_bpm = hr_spectral(chrom(rgb, sample_rate_hz, low_hz, high_hz),    # already band-passed internally
                            sample_rate_hz, cfg.heart_rate_min_bpm, cfg.heart_rate_max_bpm)
    # head.bandpass (not groundtruth.bandpass) so POS is filtered exactly like the motion signal
    # (same order, same fixed 42-180 BPM band) - head.pulse_quality expects that.
    pos_waveform = head.bandpass(pos(rgb, sample_rate_hz), sample_rate_hz)
    pos_bpm, pos_quality, _, _ = head.pulse_quality(pos_waveform, sample_rate_hz)

    paths_y = res["motion_xy"][in_window][:, :, 1]
    motion = head.motion_pulse_from_paths(paths_y, sample_rate_hz)

    return {
        "green_bpm": green_bpm, "chrom_bpm": chrom_bpm,
        "pos_bpm": pos_bpm, "pos_quality": pos_quality,
        "motion_bpm": motion.heart_rate_bpm if motion else float("nan"),
        "motion_quality": motion.quality if motion else float("nan"),
        "fused_bpm": pos_bpm, "fused_source": "kolor",
    }


def evaluate_all(cfg, subjects=None):
    """Every accepted window of windows.csv (cfg.cache_dir) -> one row per window with the
    reference heart rate and every method's estimate (see evaluate_window). subjects: only
    these subjects, default all of them."""
    windows_df = pd.read_csv(os.path.join(cfg.cache_dir, "windows.csv"))
    windows_df = windows_df[windows_df["accepted"]]
    if subjects is not None:
        windows_df = windows_df[windows_df["subject"].isin(subjects)]

    rows = []
    for subject, group in windows_df.groupby("subject"):
        res = resample_subject(load_subject(cfg, subject), cfg)
        for _, window in group.iterrows():
            estimate = evaluate_window(res, cfg, window["window_start_s"], window["window_end_s"])
            rows.append({"subject": subject, "window_index": int(window["window_index"]),
                        "reference_heart_rate_bpm": window["reference_heart_rate_bpm"], **estimate})
    return pd.DataFrame(rows)


def summary_metrics(results_df, reference_col="reference_heart_rate_bpm", method_cols=METHOD_COLUMNS):
    """MAE, RMSE, Pearson r and Bland-Altman bias/limits of agreement (bias +- 1.96 sd of the
    difference) for every method column against reference_col. Rows where a method is NaN
    (e.g. motion: too few tracked points) are skipped for that method only; n shows how many
    windows that was."""
    reference = results_df[reference_col]
    rows = []
    for method in method_cols:
        estimate = results_df[method]
        valid = reference.notna() & estimate.notna()
        diff = estimate[valid] - reference[valid]
        r = float(pearsonr(reference[valid], estimate[valid])[0]) if valid.sum() >= 2 else float("nan")
        rows.append({
            "method": method, "n": int(valid.sum()),
            "mae_bpm": float(diff.abs().mean()), "rmse_bpm": float(np.sqrt((diff ** 2).mean())),
            "pearson_r": r, "bias_bpm": float(diff.mean()),
            "loa_low_bpm": float(diff.mean() - 1.96 * diff.std()),
            "loa_high_bpm": float(diff.mean() + 1.96 * diff.std()),
        })
    return pd.DataFrame(rows)
