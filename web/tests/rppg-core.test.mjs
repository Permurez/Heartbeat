// Run: node --test web/tests
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import {
  PulseEstimator, bandLimit, convexHull, heartRate, pos, regionMean, resampleUniform,
} from "../rppg-core.js";

const fixture = JSON.parse(readFileSync(new URL("./fixture.json", import.meta.url)));

test("POS matches the Python package sample for sample", () => {
  const js = pos(fixture.rgb, fixture.sample_rate_hz);
  const maxDiff = Math.max(...js.map((v, i) => Math.abs(v - fixture.pos[i])));
  assert.ok(maxDiff < 1e-9, `max difference ${maxDiff}`);
});

test("heart rate matches groundtruth.hr_spectral within 0.5 BPM", () => {
  const { bpm } = heartRate(fixture.pos, fixture.sample_rate_hz);
  assert.ok(Math.abs(bpm - fixture.hr_spectral_bpm) < 0.5, `${bpm} vs ${fixture.hr_spectral_bpm}`);
});

function syntheticFrames({ bpm, seconds, fps = 30, jitterS = 0.006, seed = 1, harmonic = 0.3, pulseAmp = 0.5 }) {
  let state = seed;
  const rand = () => ((state = (state * 1664525 + 1013904223) % 4294967296) / 4294967296);
  const frames = [];
  let t = 0;
  while (t < seconds) {
    const phase = 2 * Math.PI * (bpm / 60) * t;
    const p = Math.sin(phase) + harmonic * Math.sin(2 * phase + 0.6);
    const light = 1 + 0.02 * Math.sin(2 * Math.PI * 0.15 * t);          // slow lighting drift
    const noise = () => (rand() - 0.5) * 0.3;
    frames.push([t, [150 * light + 0.3 * pulseAmp * p + noise(), 110 * light - pulseAmp * p + noise(),
                     90 * light - 0.5 * pulseAmp * p + noise()]]);
    t += 1 / fps + (rand() - 0.5) * 2 * jitterS;                         // uneven camera frame times
  }
  return frames;
}

for (const bpm of [48, 65, 90, 130, 170]) {
  test(`estimator finds ${bpm} BPM from jittery frames with lighting drift`, () => {
    const est = new PulseEstimator();
    for (const [t, rgb] of syntheticFrames({ bpm, seconds: 10 })) est.add(t, [{ mean: rgb, count: 1000 }]);
    const r = est.estimate();
    assert.ok(r && r.clear, "estimate should be clear");
    assert.ok(Math.abs(r.bpm - bpm) < 1.5, `${r.bpm} vs ${bpm}`);
  });
}

test("harmonic check: a strong 2nd harmonic does not double a low heart rate", () => {
  const est = new PulseEstimator();
  for (const [t, rgb] of syntheticFrames({ bpm: 50, seconds: 10, harmonic: 1.3 })) est.add(t, [{ mean: rgb, count: 1000 }]);
  const r = est.estimate();
  assert.ok(Math.abs(r.bpm - 50) < 1.5, `${r.bpm} (halved=${r.halved})`);
});

test("estimator waits for 8 s and resets after the face is gone for more than 1 s", () => {
  const est = new PulseEstimator();
  const frames = syntheticFrames({ bpm: 70, seconds: 10 });
  for (const [t, rgb] of frames.filter(([t]) => t < 6)) est.add(t, [{ mean: rgb, count: 1000 }]);
  assert.equal(est.estimate(), null);
  est.add(6.0, null);
  est.add(7.5, null);
  assert.equal(est.secondsCollected(), 0);
});

test("resampling flags samples inside a gap as guessed", () => {
  const times = [0, 0.033, 0.066, 0.5, 0.533, 0.566, 1.0];
  const values = times.map(t => [t, t, t]);
  const r = resampleUniform(times, values, 30, 1.0);
  assert.ok(r.measuredFraction < 0.2, String(r.measuredFraction));
  assert.ok(Math.abs(r.values[r.values.length - 1][0] - 1.0) < 1e-9);
});

test("region mean leaves clipped pixels out", () => {
  const w = 20, h = 20, data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const k = (y * w + x) * 4;
    const v = x < 10 ? 100 : 255;                       // right half is blown out
    data.set([v, v, v, 255], k);
  }
  const square = convexHull([[2, 2], [17, 2], [17, 17], [2, 17]]);
  const r = regionMean(data, w, h, square);
  assert.deepEqual(r.mean, [100, 100, 100]);
  assert.ok(Math.abs(r.clippedFraction - 0.5) < 0.1);
});

test("band limit removes slow drift and keeps the pulse", () => {
  const n = 240, rate = 30;
  const x = Array.from({ length: n }, (_, i) => Math.sin(2 * Math.PI * 1.2 * i / rate) + 5 * Math.sin(2 * Math.PI * 0.1 * i / rate));
  const y = bandLimit(x, rate);
  const core = y.slice(30, 210);
  const peak = Math.max(...core.map(Math.abs));
  assert.ok(peak > 0.7 && peak < 1.4, String(peak));
});

function gaussian(seed) {
  let state = seed;
  const rand = () => ((state = (state * 1664525 + 1013904223) % 4294967296) / 4294967296);
  return () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
}

/** One minute of 3 skin regions (~330 px each, 1.5 levels of sensor noise), estimated every 0.5 s. */
function minuteOfRegions(pulseLevels, bpm, seed) {
  const noise = gaussian(seed);
  const est = new PulseEstimator();
  const shown = [];
  for (let i = 0; i < 1800; i++) {
    const t = i / 30;
    const p = pulseLevels * Math.sin(2 * Math.PI * (bpm / 60) * t);
    const n = () => noise() * 1.5 / Math.sqrt(330);
    est.add(t, [0, 1, 2].map(() => ({ mean: [150 + 0.4 * p + n(), 110 - p + n(), 90 - 0.5 * p + n()], count: 330 })));
    if (i % 15 === 0) {
      const r = est.estimate();
      if (r && r.steadyBpm !== null) shown.push(r.steadyBpm);
    }
  }
  return shown;
}

test("a still photo (camera noise only) never gets a heart rate", () => {
  for (let seed = 1; seed <= 10; seed++) {
    const shown = minuteOfRegions(0, 72, seed);
    assert.equal(shown.length, 0, `seed ${seed}: showed ${shown.slice(0, 3)}`);
  }
});

test("a weak real pulse (0.15 levels) is shown, and correctly", () => {
  const shown = minuteOfRegions(0.15, 66, 3);
  assert.ok(shown.length > 80, `only ${shown.length} estimates shown`);
  assert.ok(shown.every(b => Math.abs(b - 66) < 2), String(shown.find(b => Math.abs(b - 66) >= 2)));
});
