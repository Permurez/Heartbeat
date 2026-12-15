// rPPG maths for the browser: the same steps as the Python package (rppg/), with no DOM,
// so it runs in the page and in Node tests alike.
//
//   per frame : face landmarks -> 3 skin regions -> mean R, G, B of each (clipped pixels left out)
//   every 0.5 s, on the last 8 s:
//               uneven frame times -> even 30 Hz grid (linear interpolation)
//               -> POS pulse signal (Wang et al. 2017, same as rppg.methods.pos)
//               -> Hann window + zero-padded FFT -> highest peak in 42-180 BPM = heart rate
//               -> harmonic check: a peak at 2x the true rate must not win

export const ROI_LANDMARKS = {            // MediaPipe face-mesh indices, identical to rppg/roi.py
  forehead: [10, 338, 297, 299, 337, 9, 108, 69, 67, 109],
  left_cheek: [117, 118, 101, 36, 205, 187, 123, 50],     // image-left = subject's right
  right_cheek: [346, 347, 330, 266, 425, 411, 352, 280],
};
export const ROI_NAMES = Object.keys(ROI_LANDMARKS);

export const SETTINGS = {                 // the same values as rppg/config.py
  sampleRateHz: 30,
  windowS: 8,
  heartRateMinBpm: 42,
  heartRateMaxBpm: 180,
  roiShrink: 0.85,
  clipLow: 5,
  clipHigh: 250,
  maxGapS: 0.1,
  posSubWindowS: 1.6,
  fftLength: 4096,          // 30 Hz / 4096 = 0.44 BPM per bin, refined further by a parabola fit
  harmonicRatio: 0.5,       // f/2 wins if its peak is at least this share of the peak at f
};

// ---------------------------------------------------------------- geometry
/** Convex hull (Andrew's monotone chain) of [[x, y], ...], counter-clockwise. */
export function convexHull(points) {
  const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [];
  for (const pt of p) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], pt) <= 0) lower.pop();
    lower.push(pt);
  }
  const upper = [];
  for (let i = p.length - 1; i >= 0; i--) {
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p[i]) <= 0) upper.pop();
    upper.push(p[i]);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

/** Move the corners towards their centre: factor 1 = unchanged (rppg.roi.shrink_polygon). */
export function shrinkPolygon(points, factor) {
  const cx = points.reduce((s, q) => s + q[0], 0) / points.length;
  const cy = points.reduce((s, q) => s + q[1], 0) / points.length;
  return points.map(([x, y]) => [cx + (x - cx) * factor, cy + (y - cy) * factor]);
}

/** landmarks: [[x_px, y_px], ...] (478) -> {region: convex polygon in pixels}. */
export function roiPolygons(landmarks, shrink = SETTINGS.roiShrink) {
  const out = {};
  for (const name of ROI_NAMES) {
    out[name] = convexHull(shrinkPolygon(ROI_LANDMARKS[name].map(i => landmarks[i]), shrink));
  }
  return out;
}

function insideConvex(polygon, x, y) {
  // Counter-clockwise polygon: the point must be left of (or on) every edge.
  for (let i = 0; i < polygon.length; i++) {
    const [ax, ay] = polygon[i];
    const [bx, by] = polygon[(i + 1) % polygon.length];
    if ((bx - ax) * (y - ay) - (by - ay) * (x - ax) < 0) return false;
  }
  return true;
}

/** Mean R, G, B of the pixels inside one polygon, with clipped pixels (any channel <= clipLow or
 * >= clipHigh) left out, like rppg.roi.roi_stats. rgba: ImageData.data, width/height in pixels.
 * Returns {mean: [r, g, b] or null, count, clippedFraction}. Pixel centres are tested. */
export function regionMean(rgba, width, height, polygon, clipLow = SETTINGS.clipLow, clipHigh = SETTINGS.clipHigh) {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [x, y] of polygon) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  x0 = Math.max(0, Math.floor(x0)); y0 = Math.max(0, Math.floor(y0));
  x1 = Math.min(width - 1, Math.ceil(x1)); y1 = Math.min(height - 1, Math.ceil(y1));
  let r = 0, g = 0, b = 0, count = 0, total = 0;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      if (!insideConvex(polygon, x, y)) continue;
      total++;
      const k = (y * width + x) * 4;
      const R = rgba[k], G = rgba[k + 1], B = rgba[k + 2];
      if (R <= clipLow || G <= clipLow || B <= clipLow || R >= clipHigh || G >= clipHigh || B >= clipHigh) continue;
      r += R; g += G; b += B; count++;
    }
  }
  return {
    mean: count ? [r / count, g / count, b / count] : null,
    count,
    clippedFraction: total ? 1 - count / total : NaN,
  };
}

// ---------------------------------------------------------------- signals
/** Uneven samples -> even grid ending at the last sample. values: array of equal-length arrays.
 * Linear interpolation; also reports which share of grid points fell inside a gap > maxGapS
 * (guessed, not measured), like rppg.timeseries.resample_uniform. */
export function resampleUniform(times, values, rateHz, durationS, maxGapS = SETTINGS.maxGapS) {
  const n = Math.round(durationS * rateHz);
  const tEnd = times[times.length - 1];
  const grid = Array.from({ length: n }, (_, i) => tEnd - (n - 1 - i) / rateHz);
  const out = [];
  let j = 0, guessed = 0;
  for (const t of grid) {
    while (j < times.length - 2 && times[j + 1] < t) j++;
    const ta = times[j], tb = times[j + 1];
    const w = tb > ta ? Math.min(1, Math.max(0, (t - ta) / (tb - ta))) : 0;
    out.push(values[j].map((v, c) => v + (values[j + 1][c] - v) * w));
    if (tb - ta > maxGapS) guessed++;
  }
  return { grid, values: out, measuredFraction: 1 - guessed / n };
}

/** Subtract the least-squares straight line (scipy.signal.detrend). */
export function detrend(x) {
  const n = x.length;
  const tm = (n - 1) / 2;
  const xm = x.reduce((s, v) => s + v, 0) / n;
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) { num += (i - tm) * (x[i] - xm); den += (i - tm) ** 2; }
  const slope = den ? num / den : 0;
  return x.map((v, i) => v - xm - slope * (i - tm));
}

function std(x) {
  const m = x.reduce((s, v) => s + v, 0) / x.length;
  return Math.sqrt(x.reduce((s, v) => s + (v - m) ** 2, 0) / x.length);
}

/** POS pulse signal, line for line the same as rppg.methods.pos. rgb: [[r, g, b], ...] over time. */
export function pos(rgb, sampleRateHz, subWindowS = SETTINGS.posSubWindowS) {
  const n = rgb.length;
  const len = Math.max(3, Math.round(subWindowS * sampleRateHz));
  const pulse = new Array(n).fill(0);
  for (let start = 0; start < Math.max(1, n - len + 1); start++) {
    const seg = rgb.slice(start, start + len);
    const mean = [0, 1, 2].map(c => seg.reduce((s, p) => s + p[c], 0) / seg.length);
    const norm = seg.map(p => p.map((v, c) => v / (mean[c] === 0 ? 1 : mean[c])));
    const s1 = norm.map(p => p[1] - p[2]);
    const s2 = norm.map(p => -2 * p[0] + p[1] + p[2]);
    const sd2 = std(s2);
    const ratio = sd2 > 0 ? std(s1) / sd2 : 0;
    const combined = s1.map((v, i) => v + ratio * s2[i]);
    const cm = combined.reduce((s, v) => s + v, 0) / combined.length;
    for (let i = 0; i < combined.length; i++) pulse[start + i] += combined[i] - cm;
  }
  return pulse;
}

// ---------------------------------------------------------------- spectrum
/** In-place radix-2 FFT of re/im (Float64Array, power-of-two length). */
export function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {            // bit-reversal permutation
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let size = 2; size <= n; size <<= 1) {
    const step = (-2 * Math.PI) / size;
    for (let start = 0; start < n; start += size) {
      for (let k = 0; k < size / 2; k++) {
        const wr = Math.cos(step * k), wi = Math.sin(step * k);
        const a = start + k, b = a + size / 2;
        const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
        re[b] = re[a] - tr; im[b] = im[a] - ti;
        re[a] += tr; im[a] += ti;
      }
    }
  }
}

/** Amplitude spectrum after detrend + Hann window + zero padding (groundtruth.hr_spectral).
 * Returns {bpm: Float64Array, amplitude: Float64Array} up to the Nyquist frequency. */
export function spectrum(signal, sampleRateHz, fftLength = SETTINGS.fftLength) {
  const x = detrend(signal);
  const n = x.length;
  const re = new Float64Array(fftLength), im = new Float64Array(fftLength);
  let wsum = 0;
  for (let i = 0; i < n; i++) {
    const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1));      // numpy.hanning
    re[i] = x[i] * w;
    wsum += w;
  }
  fft(re, im);
  const half = fftLength / 2 + 1;
  const bpm = new Float64Array(half), amplitude = new Float64Array(half);
  for (let k = 0; k < half; k++) {
    bpm[k] = (k * sampleRateHz / fftLength) * 60;
    amplitude[k] = (Math.hypot(re[k], im[k]) * 2) / wsum;
  }
  return { bpm, amplitude };
}

function peakIn(spec, lo, hi) {
  let best = -1;
  for (let k = 0; k < spec.bpm.length; k++) {
    if (spec.bpm[k] < lo || spec.bpm[k] > hi) continue;
    if (best < 0 || spec.amplitude[k] > spec.amplitude[best]) best = k;
  }
  return best;
}

/** Peak position refined between bins with a parabola through the 3 highest bins. */
function refinedBpm(spec, k) {
  if (k <= 0 || k >= spec.bpm.length - 1) return spec.bpm[k];
  const [a, b, c] = [spec.amplitude[k - 1], spec.amplitude[k], spec.amplitude[k + 1]];
  const den = a - 2 * b + c;
  const shift = den ? 0.5 * (a - c) / den : 0;
  return spec.bpm[k] + shift * (spec.bpm[1] - spec.bpm[0]);
}

/** Heart rate from a pulse signal. Returns {bpm, prominence, halved, spectrum}.
 * prominence = peak / median of the band (5x = clear pulse, 1.5x = probably noise).
 * halved = true if the harmonic check moved the answer from f to f/2: the pulse wave is not a
 * sine, so it has a 2nd harmonic at 2x the rate; when noise weakens the main peak, the harmonic
 * can win and the rate comes out doubled (docs/rppg_tabele.md, table 6). */
export function heartRate(signal, sampleRateHz, s = SETTINGS) {
  const spec = spectrum(signal, sampleRateHz, s.fftLength);
  let k = peakIn(spec, s.heartRateMinBpm, s.heartRateMaxBpm);
  let halved = false;
  const halfBpm = spec.bpm[k] / 2;
  if (halfBpm >= s.heartRateMinBpm) {
    const tol = 3;                                         // BPM around f/2 to look for its peak
    const kh = peakIn(spec, halfBpm - tol, halfBpm + tol);
    if (kh >= 0 && spec.amplitude[kh] >= s.harmonicRatio * spec.amplitude[k] && isLocalMax(spec, kh)) {
      k = kh;
      halved = true;
    }
  }
  const band = [];
  for (let i = 0; i < spec.bpm.length; i++) {
    if (spec.bpm[i] >= s.heartRateMinBpm && spec.bpm[i] <= s.heartRateMaxBpm) band.push(spec.amplitude[i]);
  }
  band.sort((a, b) => a - b);
  const median = band[Math.floor(band.length / 2)] || 1e-12;
  return { bpm: refinedBpm(spec, k), prominence: spec.amplitude[k] / Math.max(median, 1e-12), halved, spectrum: spec };
}

function isLocalMax(spec, k) {
  return k > 0 && k < spec.amplitude.length - 1 &&
    spec.amplitude[k] >= spec.amplitude[k - 1] && spec.amplitude[k] >= spec.amplitude[k + 1];
}

/** One 2nd-order band-pass section (RBJ "audio EQ cookbook", 0 dB peak gain) around the
 * geometric centre of the band, with the band's width in octaves. */
function bandpassBiquad(sampleRateHz, lowHz, highHz) {
  const f0 = Math.sqrt(lowHz * highHz);
  const w0 = (2 * Math.PI * f0) / sampleRateHz;
  const octaves = Math.log2(highHz / lowHz);
  const alpha = Math.sin(w0) * Math.sinh((Math.LN2 / 2) * octaves * (w0 / Math.sin(w0)));
  const a0 = 1 + alpha;
  return { b: [alpha / a0, 0, -alpha / a0], a: [1, (-2 * Math.cos(w0)) / a0, (1 - alpha) / a0] };
}

function runBiquad({ b, a }, x) {
  const y = new Array(x.length);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < x.length; i++) {
    const v = b[0] * x[i] + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2;
    x2 = x1; x1 = x[i]; y2 = y1; y1 = v; y[i] = v;
  }
  return y;
}

/** Keep only 42-180 BPM, for drawing the pulse wave: the band-pass run forwards and then
 * backwards (like scipy's filtfilt), so the wave is not shifted in time. The signal is first
 * extended at both ends by its mirror image (odd reflection), so the filter does not "ring"
 * where the window starts and stops. */
export function bandLimit(signal, sampleRateHz, s = SETTINGS) {
  const x = detrend(signal);
  const n = x.length;
  const pad = Math.min(n - 1, Math.round(sampleRateHz * 2));
  const head = Array.from({ length: pad }, (_, i) => 2 * x[0] - x[pad - i]);
  const tail = Array.from({ length: pad }, (_, i) => 2 * x[n - 1] - x[n - 2 - i]);
  const section = bandpassBiquad(sampleRateHz, s.heartRateMinBpm / 60, s.heartRateMaxBpm / 60);
  let y = runBiquad(section, [...head, ...x, ...tail]);
  y = runBiquad(section, y.reverse()).reverse();
  return y.slice(pad, pad + n);
}

// ---------------------------------------------------------------- the running estimator
/** Collects per-frame colour means and turns the last windowS seconds into a heart rate.
 *
 * A number is shown only when it passes three checks, because the highest peak of pure camera
 * noise (a photo, a mask, a dark room) also stands out sometimes: measured on simulated noise,
 * "peak 3x above the median" alone accepted 4 % of windows, i.e. a made-up BPM within a minute.
 *   1. clear peak      prominence >= 3 and >= 90 % of samples measured, not guessed across gaps;
 *   2. regions agree   forehead, left and right cheek analysed separately: at least 2 of 3 have
 *                      their own peak within one FFT bin width (60 / 8 s = 7.5 BPM) of the result.
 *                      Blood reaches all of them together; sensor noise in each is independent;
 *   3. stable in time  the last LOCK_SPAN_S seconds of estimates were all clear and agreeing and
 *                      within 7.5 BPM of each other. */
const AGREE_BPM = 60 / SETTINGS.windowS;
const LOCK_SPAN_S = 3;

export class PulseEstimator {
  constructor(settings = SETTINGS) {
    this.s = settings;
    this.reset();
  }

  /** time_s: seconds (camera clock); regions: array of regionMean results, or null = no face. */
  add(timeS, regions) {
    const ok = regions && regions.every(r => r.mean);
    if (!ok) {
      if (this.lostSince === null) this.lostSince = timeS;
      if (timeS - this.lostSince > 1) this.reset();        // never bridge a long gap with a guess
      return;
    }
    this.lostSince = null;
    const total = regions.reduce((sum, r) => sum + r.count, 0);
    const combined = [0, 1, 2].map(c => regions.reduce((sum, r) => sum + r.mean[c] * r.count, 0) / total);
    this.times.push(timeS);
    this.samples.push([...combined, ...regions.flatMap(r => r.mean)]);   // 3 + 3 per region
    while (this.times.length && timeS - this.times[0] > this.s.windowS + 1) { this.times.shift(); this.samples.shift(); }
  }

  reset() {
    this.times = [];
    this.samples = [];
    this.recent = [];       // {timeS, bpm, ok} of the last few estimates
    this.lostSince = null;
  }

  secondsCollected() { return this.times.length > 1 ? this.times[this.times.length - 1] - this.times[0] : 0; }

  /** null until windowS seconds are collected. steadyBpm is null unless all three checks pass. */
  estimate() {
    if (this.secondsCollected() < this.s.windowS) return null;
    const rate = this.s.sampleRateHz;
    const { values, measuredFraction } = resampleUniform(this.times, this.samples, rate, this.s.windowS);
    const pulse = pos(values.map(v => v.slice(0, 3)), rate);
    const hr = heartRate(pulse, rate, this.s);

    const nRegions = (values[0].length - 3) / 3;
    const regionBpm = [];
    for (let r = 0; r < nRegions; r++) {
      const track = values.map(v => v.slice(3 + 3 * r, 6 + 3 * r));
      regionBpm.push(heartRate(pos(track, rate), rate, this.s).bpm);
    }
    const agreeing = regionBpm.filter(b => Math.abs(b - hr.bpm) <= AGREE_BPM).length;
    const regionsAgree = nRegions < 2 || agreeing >= Math.min(2, nRegions);
    const clear = hr.prominence >= 3 && measuredFraction >= 0.9;
    const ok = clear && regionsAgree;

    const now = this.times[this.times.length - 1];
    this.recent.push({ timeS: now, bpm: hr.bpm, ok });
    while (this.recent.length && now - this.recent[0].timeS > LOCK_SPAN_S + 1) this.recent.shift();
    const span = this.recent.filter(e => now - e.timeS <= LOCK_SPAN_S);
    const covered = span.length >= 2 && now - span[0].timeS >= LOCK_SPAN_S - 0.75;
    const bpms = span.map(e => e.bpm);
    const locked = covered && span.every(e => e.ok) && Math.max(...bpms) - Math.min(...bpms) <= AGREE_BPM;
    const sorted = [...bpms].sort((a, b) => a - b);

    return {
      ...hr,
      clear,
      regionsAgree,
      regionBpm,
      locked,
      measuredFraction,
      steadyBpm: locked ? sorted[Math.floor(sorted.length / 2)] : null,
      wave: bandLimit(pulse, rate, this.s),
      rawForehead: values.map(v => v.slice(3, 6)),   // forehead R,G,B before POS - for teacher mode only
    };
  }
}
