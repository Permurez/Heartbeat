# Heartbeat — heart rate from video (rPPG)

Remote photoplethysmography: estimating heart rate from subtle skin-colour changes in ordinary
video, using several methods (green channel, CHROM, POS, head-motion) and fusing them.
Semester project for *Grafika i GUI* (G2UI), Wrocław University of Science and Technology.

## Status

- [x] Data layer: UBFC-rPPG loading, timestamp cleaning, resampling, ROI extraction, quality-controlled windows
- [x] rPPG methods: GREEN, CHROM, POS (`rppg/methods.py`); head-motion-based method still missing
- [ ] Fusion + evaluation (MAE, RMSE, Pearson r, Bland-Altman)
- [ ] Multi-person tracking
- [x] Eulerian Video Magnification (colour + motion), `rppg/evm.py`: offline (whole clip) and
  live (one frame at a time, `StreamingColorMagnifier`)
- [x] Live EVM demo (`./evm.sh`, `scripts/live_evm.py`): the face flushes and pales (colour x80) and
  visibly nods (motion x20) with every heartbeat; band centred on the rPPG heart rate, skin / head
  masks, boost faded out during voluntary head motion
- [ ] GUI (live preview, per-face BPM, signal plots, EVM view)

## Data pipeline

```
ubfc_rppg.zip (32 GB, 42 subjects)
   │  rppg.pipeline.build_cache()        one video at a time, resumable
   ▼
cache/subjectN.npz                       per-frame ROI colour means (raw + linear), face/motion data, reference PPG
cache/debug/subjectN.png                 frame with ROIs drawn, for visual checking
   │  rppg.pipeline.build_window_table()
   ▼
cache/windows.csv                        8 s windows, reference HR, quality flags, accepted yes/no
```

Design decisions:

- **Timestamps are irregular** (jitter, ~1 duplicated entry per 4 subjects, gaps of up to ~1 s).
  Signals are cleaned and resampled to a uniform 30 Hz grid with a cubic spline; samples
  interpolated across gaps > 100 ms are flagged as not measured.
- **Reference HR is computed from the reference PPG waveform** with the same spectral method
  used for rPPG, and cross-checked with a beat-interval estimate. Windows where the two
  disagree by > 5 BPM are considered unreliable ground truth.
- **Quality rules use input quality only** (gaps, face detection, clipped pixels, reference
  reliability) and are fixed before any algorithm is evaluated. Reports always state coverage.
- **sRGB gamma is undone** (exact IEC 61966-2-1 curve) for the linear-light colour means, which is
  what optical skin models behind CHROM/POS assume. Raw means are kept for comparison.

## Usage (Google Colab)

Open `notebooks/02_build_cache.ipynb` in Colab to build the cache (`cache/*.npz`,
`cache/windows.csv`) from the raw dataset.

Open `notebooks/03_presentation.ipynb` for the full walkthrough: why skin colour pulses,
loading UBFC-rPPG, face/ROI detection, raw signal, filtering, GREEN/CHROM/POS with the maths
behind each, frequency-domain BPM estimation checked against the reference sensor, and an
Eulerian Video Magnification demo video.

Progress figure (archived, superseded by the presentation notebook): `%run archive/progress_figure.py`.
Offline 3-panel EVM video on UBFC (archived): `archive.demo.make_demo_video(Config(), 'subject1')`.

## Live EVM demo

```
./evm.sh                 # camera 0
./evm.sh clip.mp4        # video file
.venv/bin/python scripts/live_evm.py --source clip.mp4 --record evm.mp4 --no-window   # render to file
```

Left: camera picture with the skin mask. Right: the same picture with the pulse amplified
(Eulerian Video Magnification, Wu et al. 2012), in three modes (key T):

- **colour**: Gaussian pyramid (640x480 -> 40x30), causal Butterworth band-pass on every small pixel
  (filter state kept between frames), x80, upsampled, masked to skin. Shown as a blush (more blood =
  redder, less = paler; key C switches to the pulse's true colours), softly limited to 25/255.
- **motion**: Laplacian pyramid of the brightness, the same causal band-pass on every level, per-level
  gains (Wu et al.) x20, masked to the head: the ~0.3 px nod of the head with every heartbeat
  becomes a visible sway.
- **both** (default).

Bottom: the amplified pulse averaged over the skin and the heart rate from the rPPG pipeline.

The EVM picture is a visualisation, not a measurement: the heart rate shown always comes from the
rPPG pipeline. Keys: SPACE pause, T mode, C blush / true colours, +/- gain, B auto band, M mask, Q quit.

## Tests

```
pytest -q
```

The end-to-end test builds a synthetic UBFC-like dataset (pulsing skin patch, jittery timestamps,
duplicated entry, dropped frames, missing face detections) and runs the whole pipeline offline.

## Dataset

UBFC-rPPG, DATASET_2: S. Bobbia, R. Macwan, Y. Benezeth, A. Mansouri, J. Dubois,
*Unsupervised skin tissue segmentation for remote photoplethysmography*,
Pattern Recognition Letters, 2019. The dataset is not redistributed in this repository.

## AI assistance

In line with university guidelines: the code in `rppg/` and `tests/`, and the presentation
notebook (`notebooks/03_presentation.ipynb`), were drafted with an AI assistant (Claude,
Anthropic) and reviewed, run and validated by the author. Commits containing AI-generated
code are marked in their commit messages.
