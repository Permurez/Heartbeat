# Heartbeat — heart rate from video (rPPG)

**Try it live: https://permurez.github.io/Heartbeat/** — heart rate from your own webcam, in the browser, no install.

Remote photoplethysmography: estimating heart rate from subtle skin-colour changes in ordinary
video. Evaluated end to end on the full UBFC-rPPG set (42 subjects, 2362 accepted 8 s windows,
`rppg/evaluate.py`): **POS MAE 1.5 BPM (r=0.94), CHROM MAE 1.1 BPM (r=0.97)**. A head-motion
signal was also tried as a second, independent witness to fuse with colour - measured, and found
not to work for the front face (see Status); documented as a negative result, not hidden.
Semester project for *Grafika i GUI* (G2UI), Wrocław University of Science and Technology.

## Status

- [x] Data layer: UBFC-rPPG loading, timestamp cleaning, resampling, ROI extraction, quality-controlled windows
- [x] rPPG methods: GREEN, CHROM, POS (`rppg/methods.py`), scored against the reference with MAE,
  RMSE, Pearson r and Bland-Altman limits of agreement on the full UBFC-rPPG set (`rppg/evaluate.py`,
  `notebooks/03_presentation.ipynb` section 9): **POS 1.52 BPM / r=0.94, CHROM 1.09 BPM / r=0.97**;
  GREEN much weaker (8.88 BPM / r=0.59), as expected - it has no defence against motion/lighting
  artefacts (section 7 of the notebook)
- [x] Head-motion pulse (`rppg.head.motion_pulse_from_paths`, ballistocardiography) from the
  landmark positions MediaPipe already gives per frame, tried as a second signal to fuse with
  POS for the front face. **Measured and found not to carry a usable heart rate there**
  (r=0.002 against the reference across all 2362 windows, vs. real optical-flow-tracked motion
  for the back/side of the head, which does work - see below). A higher confidence score did not
  mean a more correct reading, so it is reported (`rppg/evaluate.py`, `scripts/live_evm.py`) but
  never allowed to override POS/GREEN
- [x] Eulerian Video Magnification (colour + motion), `rppg/evm.py`: offline (whole clip) and
  live (one frame at a time, `StreamingColorMagnifier`)
- [x] Live EVM demo (`./evm.sh`, `scripts/live_evm.py`): the face flushes and pales (colour x80) and
  visibly nods (motion x20) with every heartbeat; band centred on the rPPG heart rate, skin / head
  masks, boost faded out during voluntary head motion
- [x] EVM and heart rate from the back and the side of the head (`./evm_head.sh`,
  `scripts/live_evm_head.py`, `rppg/head.py`): no face mesh needed; head tracked with optical flow,
  pulse from the head's ballistocardiographic jolt (PCA of ~150 tracked points) and from the visible
  skin (neck, ears, cheek, POS), the clearer one wins. Tested on synthetic clips only
  (`scripts/make_head_clips.py`): the repo has no real recordings of these views
- [x] Browser app (`web/`), **live at https://permurez.github.io/Heartbeat/** (GitHub Pages):
  heart rate from your own webcam during a video call, computed entirely in the browser
  (MediaPipe Tasks + POS in JavaScript), floating always-on-top BPM window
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

Bottom: the amplified pulse averaged over the skin, the heart rate (GREEN), and - for
comparison, labelled "nieużywany" (unused) - a head-motion pulse (the same ballistocardiography
as the back/side-of-head demo, from the landmark positions MediaPipe already tracks). It is shown
but not trusted: measured against the full UBFC-rPPG set it turned out to be noise, not a real
second signal (see Status and `rppg/evaluate.py`), so it never overrides the colour estimate.

The EVM picture is a visualisation, not a measurement: the heart rate shown always comes from the
rPPG pipeline (GREEN, not the EVM pixels). Keys: SPACE pause, T mode,
C blush / true colours, +/- gain, B auto band, M mask, Q quit.

## EVM from the back and the side of the head

```
./evm_head.sh                    # camera 0, back of the head: mark the head with the mouse, ENTER
./evm_head.sh 0 bok              # side of the head (profile)
.venv/bin/python scripts/live_evm_head.py --view tyl --source clip.mp4 --box 200,75,240,260 \
    --record evm_tyl.mp4 --summary evm_tyl.png --no-window      # render to files
```

The face demo needs MediaPipe's face mesh, which fails on a profile and finds nothing on the back of
a head. `rppg/head.py` works on any view:

- **tracking**: the head is marked once; ~150 corner points on it (hair, ear, jaw) are followed with
  pyramidal Lucas-Kanade optical flow and a forward-backward check; the head box moves with their
  median shift.
- **motion signal** (ballistocardiography, Balakrishnan et al., CVPR 2013): every heartbeat jolts the
  head by ~0.1-0.5 px. The points' vertical paths are band-passed (order-5 Butterworth, 42-180 BPM,
  with 1 s of extra signal for the filter to settle: breathing moves the head 5-10x more), the 25 %
  that jump the most dropped, and PCA finds the shared rhythm. The component chosen is the one that
  is periodic *and* moves all points the same way: the tracker's own pixel-grid ripples (breathing
  harmonics at 2x, 3x, 4x its rate) are periodic too, but in a different phase for every point.
- **colour signal**: skin found with a YCrCb rule (with a minimum brightness, so brown hair is left
  out) in a region placed by the view: from the back the neck below the head and the ears; from the
  side the cheek, temple, ear and jaw. POS method on its mean colour.
- **fusion**: the signal with the larger share of power at its peak and harmonic wins; both clear and
  within 7.5 BPM: weighted average. Below 0.5 the result is shown as uncertain (pulse-free test clips
  reach at most 0.41).

On screen: left the tracked head, points and skin; right EVM (colour x80 on the skin, motion x20 on
the head, band centred on the measured heart rate); bottom both signals, their quality and the result.
`--summary` (key S) saves a picture: EVM at the top and bottom of a beat, where they differ, both
signals and their spectra.

There are no real recordings of these views in the repo (UBFC-rPPG films faces from the front), so
`scripts/make_head_clips.py` renders synthetic ones with a known pulse (colour 0.35 levels, jolt
0.25 px, breathing, sway, camera noise, codec): `pytest tests/test_head.py` and the demo run on
them. They test the code, not real heads; a real recording is still needed.

## Browser app: heart rate during a video call

**Live, no setup: https://permurez.github.io/Heartbeat/** (deployed from `web/` by
`.github/workflows/pages.yml` on every push that touches it).

`web/` is a static page: open it, allow the camera, and after 8 s it shows your heart rate, the
pulse wave and the spectrum. "Floating window" (Chrome / Edge, Document Picture-in-Picture) moves
the BPM widget into a small always-on-top window, so it stays visible over Meet, Zoom or Teams.

**Teacher mode** (toggle button, remembered per browser): turns the "how does it work?" text into
a live demo on your own face - a chart of the raw, unprocessed forehead colour (the pulse is
already in there, just invisible), next to the existing pulse-after-POS and spectrum charts, with
a one-line caption at each stage. Drawn at most twice a second (the same cadence the BPM number
already updates at, `ESTIMATE_EVERY_MS`), never per video frame, so it costs nothing on top of the
camera loop - verified in Chrome (`web/app.js`'s `drawTeacherRaw`, ~0.1 ms/call; frame rate
unchanged with it on vs. off).

```
python3 -m http.server 8000 --directory web      # then open http://localhost:8000
```

- **Private by design:** frames are analysed in the tab (MediaPipe Face Landmarker via WebAssembly,
  maths in `web/rppg-core.js`); nothing is uploaded or stored. The camera needs `localhost` or HTTPS.
- **Same maths as the Python package:** the forehead + cheek regions of `rppg/roi.py`, clipped pixels
  skipped, the last 8 s resampled to 30 Hz, POS (`rppg.methods.pos`), Hann window + zero-padded FFT,
  highest peak in 42-180 BPM. `web/tests/fixture.json` is made by the Python code
  (`web/tests/make_fixture.py`) and the Node tests check that the JavaScript POS matches it to
  1e-9 and the heart rate to 0.5 BPM.
- **Harmonic check** (the safeguard from `docs/rppg_tabele.md`, table 6): if there is a clear peak at
  half the winning frequency, the winner was the 2nd harmonic and the half is shown.
- **No made-up numbers from a photo.** The highest peak of pure camera noise also stands out now and
  then (simulated: 4 % of windows passed "peak 3x above the median"). A number is shown only if
  (1) the peak is clear, (2) forehead, left and right cheek analysed separately agree within
  7.5 BPM in at least 2 of 3 (blood reaches all of them, sensor noise is independent) and (3) the
  estimates of the last 3 s were all like that and within 7.5 BPM. Tested: 50 simulated minutes of a
  still photo, and a real photo clip through MediaPipe in the browser: no number shown; a weak pulse
  (0.15 of 255 levels) is shown after ~11 s.
- **Measure yourself only.** Heart rate is health data (GDPR art. 9); the page is meant for the
  person in front of the camera, not for measuring others. Not a medical device.
- `?video=<same-site url>` plays a recording instead of the camera (demos, browser tests).

## Tests

```
pytest -q                                   # Python package
node --test web/tests/rppg-core.test.mjs    # browser maths, checked against the Python output
```

The end-to-end test builds a synthetic UBFC-like dataset (pulsing skin patch, jittery timestamps,
duplicated entry, dropped frames, missing face detections) and runs the whole pipeline offline.

## Dataset

UBFC-rPPG, DATASET_2: S. Bobbia, R. Macwan, Y. Benezeth, A. Mansouri, J. Dubois,
*Unsupervised skin tissue segmentation for remote photoplethysmography*,
Pattern Recognition Letters, 2019. The dataset is not redistributed in this repository.
