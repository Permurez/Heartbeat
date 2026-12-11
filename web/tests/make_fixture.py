"""Writes web/tests/fixture.json: a fixed RGB trace and what the Python package makes of it.
The Node tests check that web/rppg-core.js gives the same answers. Re-run after changing
rppg/methods.py or rppg/groundtruth.py:  .venv/bin/python web/tests/make_fixture.py"""
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from rppg.groundtruth import hr_spectral  # noqa: E402
from rppg.methods import pos  # noqa: E402

rng = np.random.default_rng(42)
rate_hz, n = 30.0, 240
t = np.arange(n) / rate_hz
pulse = np.sin(2 * np.pi * 1.25 * t) + 0.35 * np.sin(2 * np.pi * 2.5 * t + 0.6)     # 75 BPM + harmonic
brightness = 1 + 0.03 * np.sin(2 * np.pi * 0.2 * t)                                  # light flicker
rgb = np.stack([150 * brightness + 0.15 * pulse,
                110 * brightness - 0.40 * pulse,
                90 * brightness - 0.20 * pulse], axis=1) + rng.normal(0, 0.08, (n, 3))
pulse_signal = pos(rgb, rate_hz)
fixture = {"sample_rate_hz": rate_hz, "rgb": rgb.tolist(), "pos": pulse_signal.tolist(),
           "hr_spectral_bpm": hr_spectral(pulse_signal, rate_hz)}
out = Path(__file__).with_name("fixture.json")
out.write_text(json.dumps(fixture))
print(f"{out}: HR {fixture['hr_spectral_bpm']:.2f} BPM")
