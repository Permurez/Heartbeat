// Browser app: camera (or a video file) -> MediaPipe face landmarks -> skin regions -> rppg-core.
// Everything runs in this tab; no frame or number is sent anywhere.
import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import { PulseEstimator, ROI_NAMES, SETTINGS, regionMean, roiPolygons } from "./rppg-core.js";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const WORK_WIDTH = 640;          // frames are analysed at this width: enough skin pixels, fast enough
const ESTIMATE_EVERY_MS = 500;
const ROI_COLORS = { forehead: "#ffa03c", left_cheek: "#3cc8ff", right_cheek: "#ff5ac8" };
const CHANNEL_COLORS = ["#e05260", "#2e8b57", "#3c78ff"];   // R, G, B - teacher mode's raw-colour chart

// ---------------------------------------------------------------- texts (PL / EN)
const TEXT = {
  pl: {
    title: "Puls z kamerki", placeholder: "Włącz kamerkę albo wybierz nagranie. Obraz nie opuszcza Twojego komputera.",
    startCamera: "Włącz kamerkę", openFile: "Nagranie z dysku…", stop: "Zatrzymaj",
    waiting: "czekam na twarz…", collecting: s => `zbieram sygnał: ${s} / 8 s, siedź spokojnie`,
    clear: p => `wyraźny puls (pik ${p}× ponad tło, czoło i policzki zgodne)`, checking: "puls widoczny, sprawdzam, czy jest stały…",
    noPulse: "nie widzę pulsu: zdjęcie, za ciemno albo ruch",
    halved: "wykryto harmoniczną: pokazuję połowę", noFace: "brak twarzy", face: "twarz OK",
    fps: f => `${f} kl./s`, lowFps: f => `${f} kl./s: za mało światła?`,
    dark: "za ciemno", bright: "prześwietlone", lightOk: "światło OK",
    pip: "Pływające okno nad wideorozmową", pipUnsupported: "Pływające okno działa w Chrome i Edge (Document Picture-in-Picture).",
    spectrumTitle: "Widmo sygnału (ostatnie 8 s)", howTitle: "Jak to działa?",
    how1: "MediaPipe znajduje 478 punktów twarzy; z nich czoło i dwa policzki.",
    how2: "Na każdej klatce liczymy średni kolor tych obszarów (piksele prześwietlone pomijamy).",
    how3: "Ostatnie 8 s, równo co 1/30 s, metodą POS: zostaje zmiana koloru od krwi, a znika zmiana jasności (ruch, światło).",
    how4: "FFT: najwyższy pik między 42 a 180 BPM to tętno. Jeśli w połowie tej częstotliwości też jest wyraźny pik, wybieramy go (to była harmoniczna).",
    howRepo: "Ta sama matematyka co w pakiecie Pythona w repozytorium, sprawdzona testami na tych samych danych.",
    privacy: "Wszystko liczy się w tej karcie przeglądarki. Nic nie jest wysyłane ani zapisywane. Mierz tylko siebie: tętno to dane o zdrowiu, innej osoby nie mierz bez jej wyraźnej zgody. To nie jest wyrób medyczny.",
    cameraError: e => `Nie udało się włączyć kamerki: ${e}`, modelError: "Nie udało się wczytać modelu twarzy (potrzebny internet przy pierwszym uruchomieniu).",
    loading: "wczytuję model twarzy…",
    teacherToggle: "Tryb nauczyciela", teacherToggleOff: "Wyłącz tryb nauczyciela",
    teachWave: "Po metodzie POS: ruch i światło odjęte, zostaje wspólny rytm serca",
    teachRaw: "Zanim zadziała POS: surowy kolor czoła z ostatnich 8 s (każdy kanał osobno znormalizowany) — puls już tu jest, tylko niewidoczny gołym okiem",
    teachSpectrum: "FFT (szybka transformata Fouriera) zamienia ten rytm na częstotliwości — najwyższy pik w niebieskim paśmie to tętno",
  },
  en: {
    title: "Heart rate from your webcam", placeholder: "Turn on the camera or pick a recording. The picture never leaves your computer.",
    startCamera: "Start camera", openFile: "Video file…", stop: "Stop",
    waiting: "waiting for a face…", collecting: s => `collecting signal: ${s} / 8 s, keep still`,
    clear: p => `clear pulse (peak ${p}× above noise, forehead and cheeks agree)`, checking: "pulse visible, checking that it is steady…",
    noPulse: "no pulse found: a photo, too dark or moving",
    halved: "harmonic detected: showing half", noFace: "no face", face: "face OK",
    fps: f => `${f} fps`, lowFps: f => `${f} fps: too dark?`,
    dark: "too dark", bright: "overexposed", lightOk: "light OK",
    pip: "Floating window over your video call", pipUnsupported: "The floating window needs Chrome or Edge (Document Picture-in-Picture).",
    spectrumTitle: "Signal spectrum (last 8 s)", howTitle: "How does it work?",
    how1: "MediaPipe finds 478 face points; from them the forehead and both cheeks.",
    how2: "Every frame, the mean colour of those regions is taken (overexposed pixels are skipped).",
    how3: "The last 8 s, evenly every 1/30 s, through POS: the colour change from blood stays, brightness changes (motion, light) cancel out.",
    how4: "FFT: the highest peak between 42 and 180 BPM is the heart rate. If there is also a clear peak at half that frequency, that one wins (the first was a harmonic).",
    howRepo: "The same maths as the Python package in the repository, checked by tests on the same data.",
    privacy: "Everything is computed in this browser tab. Nothing is uploaded or stored. Measure yourself only: heart rate is health data, never measure another person without their explicit consent. Not a medical device.",
    cameraError: e => `Could not start the camera: ${e}`, modelError: "Could not load the face model (needs internet the first time).",
    loading: "loading the face model…",
    teacherToggle: "Teacher mode", teacherToggleOff: "Turn off teacher mode",
    teachWave: "After POS: motion and light subtracted out, only the shared heartbeat rhythm remains",
    teachRaw: "Before POS runs: raw forehead colour, last 8 s (each channel normalised on its own) — the pulse is already in here, just invisible to the eye",
    teachSpectrum: "FFT (fast Fourier transform) turns that rhythm into frequencies — the highest peak inside the blue band is the heart rate",
  },
};
let lang = (navigator.language || "pl").toLowerCase().startsWith("pl") ? "pl" : "en";
const t = key => TEXT[lang][key];

function applyLanguage() {
  document.documentElement.lang = lang;
  document.title = `Heartbeat: ${lang === "pl" ? "puls z kamerki" : "heart rate from your webcam"}`;
  document.querySelectorAll("[data-i18n]").forEach(el => {
    const value = TEXT[lang][el.dataset.i18n];
    if (typeof value === "string") el.textContent = value;
  });
  $("lang").textContent = lang === "pl" ? "EN" : "PL";
  updateTeacherUi();
}

/** Toggle button label + the CSS class that shows/hides the teacher captions and raw-colour chart
 * (document.body.classList, not per-element [hidden]: one flag, CSS does the rest for free). */
function updateTeacherUi() {
  document.body.classList.toggle("teacher", state.teacherMode);
  const button = $("teacher");
  button.textContent = t(state.teacherMode ? "teacherToggleOff" : "teacherToggle");
  button.setAttribute("aria-pressed", String(state.teacherMode));
}

function toggleTeacherMode() {
  state.teacherMode = !state.teacherMode;
  writeTeacherModePreference(state.teacherMode);
  updateTeacherUi();
  showResult();           // redraw (or clear) the raw-colour chart immediately, don't wait ~0.5 s
}

// ---------------------------------------------------------------- page elements
const $ = id => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), wrap = $("videoWrap");
const work = document.createElement("canvas");
const workCtx = work.getContext("2d", { willReadFrequently: true });

const state = {
  landmarker: null, stream: null, running: false, isCamera: false,
  estimator: new PulseEstimator(), result: null, lastEstimateMs: 0,
  frames: 0, fpsSince: performance.now(), fps: 0, lastBeatMs: 0, brightness: NaN, clipped: NaN, faceFound: false,
  teacherMode: readTeacherModePreference(),
};

// Remembered per browser only (no server, no account) - a per-viewer convenience, not data that
// needs to survive or be shared, so plain localStorage is the right tool (not a backend capability).
function readTeacherModePreference() {
  try {
    return localStorage.getItem("heartbeatTeacherMode") === "1";
  } catch {
    return false;                 // private browsing / storage blocked: default off, nothing breaks
  }
}
function writeTeacherModePreference(on) {
  try {
    localStorage.setItem("heartbeatTeacherMode", on ? "1" : "0");
  } catch { /* ignore: a remembered toggle is a nicety, not a requirement */ }
}

// ---------------------------------------------------------------- start / stop
async function loadModel() {
  if (state.landmarker) return state.landmarker;
  $("quality").textContent = t("loading");
  const files = await FilesetResolver.forVisionTasks(WASM_URL);
  const options = { baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" }, runningMode: "VIDEO", numFaces: 1 };
  try {
    state.landmarker = await FaceLandmarker.createFromOptions(files, options);
  } catch {
    options.baseOptions.delegate = "CPU";                     // no WebGL: slower, still fine
    state.landmarker = await FaceLandmarker.createFromOptions(files, options);
  }
  return state.landmarker;
}

async function startCamera() {
  try {
    await loadModel();
  } catch (e) {
    $("quality").textContent = t("modelError");
    return;
  }
  try {
    // 30 fps matters more than resolution: the pulse is measured from samples per second
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30, min: 15 }, facingMode: "user" },
      audio: false,
    });
  } catch (e) {
    $("quality").textContent = t("cameraError")(e.message || e.name);
    return;
  }
  video.srcObject = state.stream;
  state.isCamera = true;
  wrap.classList.add("mirror");
  await begin();
}

async function startFile(fileOrUrl) {
  try {
    await loadModel();
  } catch {
    $("quality").textContent = t("modelError");
    return;
  }
  stop();
  video.srcObject = null;
  video.src = typeof fileOrUrl === "string" ? fileOrUrl : URL.createObjectURL(fileOrUrl);
  video.loop = false;
  state.isCamera = false;
  wrap.classList.remove("mirror");
  await begin();
}

async function begin() {
  state.estimator.reset();
  state.result = null;
  await video.play();
  $("placeholder").hidden = true;
  $("stop").hidden = false;
  state.running = true;
  scheduleFrame();
}

function stop() {
  state.running = false;
  if (state.stream) state.stream.getTracks().forEach(track => track.stop());
  state.stream = null;
  video.pause();
  $("placeholder").hidden = false;
  $("stop").hidden = true;
  ["fps", "light", "face"].forEach(id => { $(id).textContent = ""; });
}

// ---------------------------------------------------------------- every frame
function scheduleFrame() {
  if (!state.running) return;
  if ("requestVideoFrameCallback" in video) video.requestVideoFrameCallback((now, meta) => onFrame(now, meta));
  else requestAnimationFrame(now => onFrame(now, null));
}

function onFrame(nowMs, meta) {
  if (!state.running) return;
  if (video.ended) { state.running = false; $("stop").hidden = true; return; }
  if (video.readyState >= 2 && video.videoWidth) processFrame(nowMs, meta);
  scheduleFrame();
}

function processFrame(nowMs, meta) {
  // Time of this frame: the file's own clock for a recording (it may play slower than real time),
  // the moment the camera delivered it otherwise. Camera frames come at uneven intervals; the
  // estimator puts them on an even grid later.
  const timeS = state.isCamera ? (meta?.captureTime ?? meta?.expectedDisplayTime ?? nowMs) / 1000
                               : (meta?.mediaTime ?? video.currentTime);
  const scale = WORK_WIDTH / video.videoWidth;
  work.width = WORK_WIDTH;
  work.height = Math.round(video.videoHeight * scale);
  workCtx.drawImage(video, 0, 0, work.width, work.height);

  const detection = state.landmarker.detectForVideo(work, nowMs);
  const points = detection.faceLandmarks?.[0];
  state.faceFound = Boolean(points);
  let polygons = null, regions = null;
  if (points) {
    const landmarks = points.map(p => [p.x * work.width, p.y * work.height]);
    polygons = roiPolygons(landmarks);
    const pixels = workCtx.getImageData(0, 0, work.width, work.height).data;
    regions = ROI_NAMES.map(name => regionMean(pixels, work.width, work.height, polygons[name]));
    measureLight(regions);
  }
  state.estimator.add(timeS, regions);
  countFps(nowMs);
  drawOverlay(polygons);

  if (nowMs - state.lastEstimateMs >= ESTIMATE_EVERY_MS) {
    state.lastEstimateMs = nowMs;
    state.result = state.estimator.estimate();
    showResult();
  }
  animateHeart(nowMs);
}

function measureLight(regions) {
  const usable = regions.filter(r => r.mean);
  state.brightness = usable.length ? usable.reduce((s, r) => s + (r.mean[0] + r.mean[1] + r.mean[2]) / 3, 0) / usable.length : NaN;
  const clipped = regions.map(r => r.clippedFraction).filter(Number.isFinite);
  state.clipped = clipped.length ? clipped.reduce((a, b) => a + b, 0) / clipped.length : NaN;
}

function countFps(nowMs) {
  state.frames++;
  if (nowMs - state.fpsSince >= 1000) {
    state.fps = (state.frames * 1000) / (nowMs - state.fpsSince);
    state.frames = 0;
    state.fpsSince = nowMs;
    showStatus();
  }
}

// ---------------------------------------------------------------- drawing
function drawOverlay(polygons) {
  const rect = overlay.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  overlay.width = Math.round(rect.width * dpr);
  overlay.height = Math.round(rect.height * dpr);
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (!polygons) return;
  // the video is drawn with object-fit: contain, so map work-canvas pixels to the shown picture
  const s = Math.min(overlay.width / work.width, overlay.height / work.height);
  const ox = (overlay.width - work.width * s) / 2, oy = (overlay.height - work.height * s) / 2;
  for (const name of ROI_NAMES) {
    ctx.beginPath();
    polygons[name].forEach(([x, y], i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, ox + x * s, oy + y * s));
    ctx.closePath();
    ctx.fillStyle = ROI_COLORS[name] + "40";
    ctx.strokeStyle = ROI_COLORS[name];
    ctx.lineWidth = 2 * dpr;
    ctx.fill();
    ctx.stroke();
  }
}

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

function sizeCanvas(canvas) {
  const dpr = canvas.ownerDocument.defaultView.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.round(rect.width * dpr));
  canvas.height = Math.max(1, Math.round(rect.height * dpr));
  return { ctx: canvas.getContext("2d"), w: canvas.width, h: canvas.height, dpr };
}

function drawWave(canvas, wave) {
  const { ctx, w, h, dpr } = sizeCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!wave) return;
  const peak = Math.max(...wave.map(Math.abs)) || 1;
  ctx.strokeStyle = css("--wave");
  ctx.lineWidth = 2 * dpr;
  ctx.lineJoin = "round";
  ctx.beginPath();
  wave.forEach((v, i) => {
    const x = (i / (wave.length - 1)) * w, y = h / 2 - (v / peak) * (h / 2 - 4 * dpr);
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
}

/** Teacher mode only (showResult's 2/s cadence, never per frame - see state.teacherMode):
 * the forehead's raw R, G, B over the last 8 s, each channel scaled to its own min/max so its
 * shape is visible despite the three channels sitting at very different brightness levels. */
function drawTeacherRaw(canvas, rawForehead) {
  const { ctx, w, h, dpr } = sizeCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!rawForehead) return;
  const top = 6 * dpr, bottom = h - 6 * dpr;
  for (let channel = 0; channel < 3; channel++) {
    const series = rawForehead.map(sample => sample[channel]);
    const min = Math.min(...series), range = Math.max(Math.max(...series) - min, 1e-6);
    ctx.strokeStyle = CHANNEL_COLORS[channel];
    ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath();
    series.forEach((v, i) => {
      const x = (i / (series.length - 1)) * w, y = bottom - ((v - min) / range) * (bottom - top);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
  }
}

function drawSpectrum(result) {
  const { ctx, w, h, dpr } = sizeCanvas($("spectrum"));
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 10 * dpr, r: 10 * dpr, t: 10 * dpr, b: 22 * dpr };
  const maxBpm = 200;
  const xOf = bpm => pad.l + (bpm / maxBpm) * (w - pad.l - pad.r);
  // the heart-rate band
  ctx.fillStyle = css("--accent-soft");
  ctx.fillRect(xOf(SETTINGS.heartRateMinBpm), pad.t, xOf(SETTINGS.heartRateMaxBpm) - xOf(SETTINGS.heartRateMinBpm), h - pad.t - pad.b);
  ctx.fillStyle = css("--muted");
  ctx.font = `${11 * dpr}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  for (const bpm of [0, 42, 60, 90, 120, 150, 180]) ctx.fillText(String(bpm), xOf(bpm), h - 6 * dpr);
  if (!result) return;
  const { bpm, amplitude } = result.spectrum;
  let top = 0;
  for (let k = 0; k < bpm.length && bpm[k] <= maxBpm; k++) top = Math.max(top, amplitude[k]);
  ctx.strokeStyle = css("--ink");
  ctx.lineWidth = 1.5 * dpr;
  ctx.beginPath();
  for (let k = 0; k < bpm.length && bpm[k] <= maxBpm; k++) {
    const x = xOf(bpm[k]), y = h - pad.b - (amplitude[k] / (top || 1)) * (h - pad.t - pad.b);
    k ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  }
  ctx.stroke();
  ctx.fillStyle = css("--accent");
  ctx.beginPath();
  ctx.arc(xOf(result.bpm), pad.t + 2 * dpr, 4 * dpr, 0, 2 * Math.PI);
  ctx.fill();
}

// ---------------------------------------------------------------- numbers on screen
function showResult() {
  const r = state.result;
  const bpmEl = widgetEl("bpm"), qualityEl = widgetEl("quality");
  qualityEl.className = "quality";
  if (!state.faceFound && !r) {
    bpmEl.textContent = "--";
    qualityEl.textContent = t("waiting");
  } else if (!r) {
    bpmEl.textContent = "--";
    qualityEl.textContent = t("collecting")(Math.floor(state.estimator.secondsCollected()));
  } else {
    // A number only when the pulse passed all checks (see PulseEstimator): no made-up BPM from a photo
    bpmEl.textContent = r.steadyBpm !== null ? Math.round(r.steadyBpm) : "--";
    bpmEl.classList.remove("dim");
    const candidate = r.clear && r.regionsAgree;
    qualityEl.textContent = r.locked ? (r.halved ? t("halved") : t("clear")(r.prominence.toFixed(1)))
                                     : candidate ? t("checking") : t("noPulse");
    qualityEl.classList.add(r.locked ? "good" : "warn");
  }
  drawWave(widgetEl("wave"), r?.wave);
  drawSpectrum(r);
  // Gated on state.teacherMode: skipped entirely when off, and even when on this only runs at
  // showResult's ~2/s cadence (set by ESTIMATE_EVERY_MS), never per video frame - see processFrame.
  if (state.teacherMode) drawTeacherRaw($("teacherRaw"), r?.rawForehead);
}

function showStatus() {
  const fps = Math.round(state.fps);
  setChip("fps", fps >= 18 || !state.isCamera ? t("fps")(fps) : t("lowFps")(fps), fps >= 18 || !state.isCamera ? "good" : "warn");
  if (!state.faceFound) {
    setChip("face", t("noFace"), "bad");
    setChip("light", "", "");
    return;
  }
  setChip("face", t("face"), "good");
  if (state.clipped > 0.05) setChip("light", t("bright"), "bad");
  else if (state.brightness < 70) setChip("light", t("dark"), "warn");
  else setChip("light", t("lightOk"), "good");
}

function setChip(id, text, cls) {
  const el = $(id);
  el.textContent = text;
  el.className = `chip ${cls}`;
}

/** The heart icon beats in time with the measured rate (not with each detected beat). */
function animateHeart(nowMs) {
  const bpm = state.result?.steadyBpm ?? null;
  if (!bpm) return;
  if (nowMs - state.lastBeatMs >= 60000 / bpm) {
    state.lastBeatMs = nowMs;
    const heart = widgetEl("heart");
    heart.classList.remove("beat");
    void heart.offsetWidth;                  // restart the CSS animation
    heart.classList.add("beat");
  }
}

// ---------------------------------------------------------------- floating window
// Document Picture-in-Picture: the BPM widget moves into a small always-on-top window, so it
// stays visible over Meet / Zoom / Teams while this tab keeps measuring in the background.
let pipWindow = null;
function widgetEl(id) { return (pipWindow?.document.getElementById(id)) || $(id); }

async function openPip() {
  if (!("documentPictureInPicture" in window)) { alert(t("pipUnsupported")); return; }
  if (pipWindow) { pipWindow.close(); return; }
  const widget = $("widget");
  pipWindow = await window.documentPictureInPicture.requestWindow({ width: 300, height: 190 });
  for (const sheet of document.styleSheets) {
    const style = pipWindow.document.createElement("style");
    style.textContent = [...sheet.cssRules].map(rule => rule.cssText).join("\n");
    pipWindow.document.head.append(style);
  }
  pipWindow.document.documentElement.dataset.theme = document.documentElement.dataset.theme || "";
  pipWindow.document.body.classList.add("pip");
  pipWindow.document.body.append(widget);
  pipWindow.addEventListener("pagehide", () => {
    $("pip").before(widget);
    pipWindow = null;
  });
}

// ---------------------------------------------------------------- wiring
$("startCamera").addEventListener("click", startCamera);
$("fileInput").addEventListener("change", e => e.target.files[0] && startFile(e.target.files[0]));
$("stop").addEventListener("click", stop);
$("pip").addEventListener("click", openPip);
$("teacher").addEventListener("click", toggleTeacherMode);
$("lang").addEventListener("click", () => { lang = lang === "pl" ? "en" : "pl"; applyLanguage(); showResult(); });
window.addEventListener("resize", showResult);
applyLanguage();
showResult();

// ?video=<url of a recording on the same site>: play it instead of asking (demos, browser tests)
const videoParam = new URLSearchParams(location.search).get("video");
if (videoParam && new URL(videoParam, location.href).origin === location.origin) {
  video.muted = true;
  startFile(videoParam);
}

// for automated checks in a browser: read the latest numbers
window.heartbeat = { state };
