import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const video = document.getElementById("cam");
const cv = document.getElementById("fx");
const ctx = cv.getContext("2d");
const statusEl = document.getElementById("status");

let W = 0, H = 0, dpr = 1;
function resize() {
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  W = innerWidth; H = innerHeight;
  cv.width = W * dpr; cv.height = H * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
addEventListener("resize", resize); resize();

// ---------- state ----------
const strokes = [];          // each: {pts:[{x,y}] normalized 0..1}
let current = null;
const hits = [];             // glowing hit flashes {x,y,t}
let loopSec = 4;
let playX = 0, prevPlayX = 0, lastT = performance.now();
let palmTimer = 0;
const cursors = [];          // fingertip markers

// ---------- audio ----------
let actx, master, verb;
function initAudio() {
  actx = new (window.AudioContext || window.webkitAudioContext)();
  master = actx.createGain(); master.gain.value = 0.5;
  const delay = actx.createDelay(); delay.delayTime.value = 0.28;
  const fb = actx.createGain(); fb.gain.value = 0.3;
  const wet = actx.createGain(); wet.gain.value = 0.35;
  master.connect(actx.destination);
  master.connect(delay); delay.connect(fb); fb.connect(delay); delay.connect(wet); wet.connect(actx.destination);
}
const SCALE = [0, 2, 4, 7, 9]; // pentatonic
function noteFor(y) {
  const steps = 15;
  const i = Math.round((1 - y) * (steps - 1));
  const midi = 48 + Math.floor(i / 5) * 12 + SCALE[i % 5];
  return 440 * Math.pow(2, (midi - 69) / 12);
}
function play(y) {
  if (!actx) return;
  const t = actx.currentTime, f = noteFor(y);
  const g = actx.createGain();
  g.gain.setValueAtTime(0, t);
  g.gain.linearRampToValueAtTime(0.35, t + 0.008);
  g.gain.exponentialRampToValueAtTime(0.001, t + 0.9);
  const o1 = actx.createOscillator(); o1.type = "triangle"; o1.frequency.value = f;
  const o2 = actx.createOscillator(); o2.type = "sine"; o2.frequency.value = f * 2;
  const g2 = actx.createGain(); g2.gain.value = 0.3;
  const lp = actx.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 3000;
  o1.connect(lp); o2.connect(g2); g2.connect(lp); lp.connect(g); g.connect(master);
  o1.start(t); o2.start(t); o1.stop(t + 1); o2.stop(t + 1);
}

// ---------- drawing input ----------
function beginStroke(x, y) { current = { pts: [{ x, y }] }; strokes.push(current); }
function extend(x, y) {
  if (!current) return beginStroke(x, y);
  const p = current.pts[current.pts.length - 1];
  const d = Math.hypot((x - p.x) * W, (y - p.y) * H);
  if (d > 3) {
    // smoothing
    current.pts.push({ x: p.x + (x - p.x) * 0.6, y: p.y + (y - p.y) * 0.6 });
  }
}
function endStroke() {
  if (current && current.pts.length === 1) current.pts.push({ x: current.pts[0].x + 0.004, y: current.pts[0].y + 0.004 });
  current = null;
}

// mouse / touch
cv.addEventListener("pointerdown", e => { beginStroke(e.clientX / W, e.clientY / H); cv.setPointerCapture(e.pointerId); });
cv.addEventListener("pointermove", e => { if (current && e.buttons) extend(e.clientX / W, e.clientY / H); });
cv.addEventListener("pointerup", endStroke);

document.getElementById("undo").onclick = () => strokes.pop();
document.getElementById("clear").onclick = () => strokes.length = 0;
document.getElementById("slower").onclick = () => loopSec = Math.min(12, loopSec + 1);
document.getElementById("faster").onclick = () => loopSec = Math.max(1, loopSec - 1);

// ---------- hand tracking ----------
let landmarker = null, pinching = false, lastVideoTime = -1;
async function initHands() {
  const fs = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  landmarker = await HandLandmarker.createFromOptions(fs, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU"
    },
    runningMode: "VIDEO", numHands: 2
  });
}

// map video-normalized coords to screen (object-fit: cover + mirror)
function toScreen(lm) {
  const vw = video.videoWidth, vh = video.videoHeight;
  const s = Math.max(W / vw, H / vh);
  const ox = (W - vw * s) / 2, oy = (H - vh * s) / 2;
  const x = W - (lm.x * vw * s + ox);
  const y = lm.y * vh * s + oy;
  return { x: x / W, y: y / H };
}

function processHands(dt) {
  cursors.length = 0;
  if (!landmarker || video.readyState < 2 || video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;
  const res = landmarker.detectForVideo(video, performance.now());
  let anyPinch = false, drawPt = null, openPalm = false;
  (res.landmarks || []).forEach((lm, hi) => {
    const th = lm[4], ix = lm[8];
    const handSize = Math.hypot(lm[0].x - lm[9].x, lm[0].y - lm[9].y);
    const pd = Math.hypot(th.x - ix.x, th.y - ix.y) / handSize;
    const mid = toScreen({ x: (th.x + ix.x) / 2, y: (th.y + ix.y) / 2 });
    const thresh = pinching ? 0.45 : 0.3; // hysteresis
    const isPinch = pd < thresh;
    // open palm: all fingertips far from wrist
    const ext = [8, 12, 16, 20].every(i => Math.hypot(lm[i].x - lm[0].x, lm[i].y - lm[0].y) / handSize > 1.6);
    if (ext && pd > 0.8) openPalm = true;
    [4, 8, 12, 16, 20].forEach(i => cursors.push(toScreen(lm[i])));
    if (isPinch && !anyPinch) { anyPinch = true; drawPt = mid; }
  });
  if (anyPinch) { if (!pinching) beginStroke(drawPt.x, drawPt.y); else extend(drawPt.x, drawPt.y); }
  else if (pinching) endStroke();
  pinching = anyPinch;

  if (openPalm && !anyPinch) {
    palmTimer += dt;
    if (palmTimer > 2) { strokes.pop(); palmTimer = 0; }
  } else palmTimer = 0;
}

// ---------- playhead / collision ----------
function checkHits(a, b) {
  // playhead moved from a to b (normalized x), wrapping handled by caller
  for (const s of strokes) {
    if (s === current) continue;
    const p = s.pts;
    for (let i = 1; i < p.length; i++) {
      const x0 = p[i - 1].x, x1 = p[i].x;
      const lo = Math.min(x0, x1), hi = Math.max(x0, x1);
      // the playhead crossed some x in (a, b] that lies on this segment
      if (hi > a && lo <= b) {
        const xt = Math.min(Math.max(b, lo), hi);
        const t = x1 === x0 ? 0 : (xt - x0) / (x1 - x0);
        const y = p[i - 1].y + (p[i].y - p[i - 1].y) * t;
        if (!hits.some(h => Math.abs(h.y - y) < 0.02 && performance.now() - h.t < 80)) {
          hits.push({ x: xt, y, t: performance.now() });
          play(y);
        }
      }
    }
  }
}

// ---------- render ----------
function tube(pts, alpha = 1) {
  if (pts.length < 2) return;
  ctx.lineCap = "round"; ctx.lineJoin = "round";
  const path = new Path2D();
  path.moveTo(pts[0].x * W, pts[0].y * H);
  for (let i = 1; i < pts.length - 1; i++) {
    const mx = (pts[i].x + pts[i + 1].x) / 2 * W, my = (pts[i].y + pts[i + 1].y) / 2 * H;
    path.quadraticCurveTo(pts[i].x * W, pts[i].y * H, mx, my);
  }
  path.lineTo(pts[pts.length - 1].x * W, pts[pts.length - 1].y * H);
  const base = Math.max(8, Math.min(W, H) * 0.016);
  ctx.globalAlpha = alpha;
  ctx.shadowColor = "#a6ff00"; ctx.shadowBlur = 18;
  ctx.strokeStyle = "#3d6b00"; ctx.lineWidth = base + 4; ctx.stroke(path);
  ctx.shadowBlur = 0;
  ctx.strokeStyle = "#9be81a"; ctx.lineWidth = base; ctx.stroke(path);
  ctx.strokeStyle = "#d8ff6a"; ctx.lineWidth = base * 0.55; ctx.stroke(path);
  ctx.strokeStyle = "rgba(255,255,255,0.85)"; ctx.lineWidth = base * 0.18;
  ctx.save(); ctx.translate(-base * 0.15, -base * 0.15); ctx.stroke(path); ctx.restore();
  ctx.globalAlpha = 1;
}

function drawHUD() {
  // vignette
  const g = ctx.createRadialGradient(W / 2, H / 2, Math.min(W, H) * 0.35, W / 2, H / 2, Math.max(W, H) * 0.75);
  g.addColorStop(0, "rgba(0,0,0,0)"); g.addColorStop(1, "rgba(0,0,0,0.55)");
  ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
  // left ruler ticks
  ctx.fillStyle = "rgba(255,255,255,0.35)"; ctx.font = "9px monospace";
  for (let i = 0; i <= 24; i++) {
    const y = H * i / 24;
    ctx.fillRect(0, y, i % 4 ? 4 : 9, 1);
  }
}

function frame(now) {
  const dt = Math.min(0.1, (now - lastT) / 1000); lastT = now;
  processHands(dt);

  prevPlayX = playX;
  playX += dt / loopSec;
  if (playX >= 1) { checkHits(prevPlayX, 1.0001); playX -= 1; checkHits(-0.0001, playX); }
  else checkHits(prevPlayX, playX);

  ctx.clearRect(0, 0, W, H);
  drawHUD();
  for (const s of strokes) tube(s.pts);

  // playhead
  const px = playX * W;
  ctx.shadowColor = "#ff2bd6"; ctx.shadowBlur = 12;
  ctx.fillStyle = "#ff3ad8"; ctx.fillRect(px - 1.5, 0, 3, H);
  ctx.shadowBlur = 0;

  // hit flashes
  for (let i = hits.length - 1; i >= 0; i--) {
    const h = hits[i], age = (now - h.t) / 450;
    if (age > 1) { hits.splice(i, 1); continue; }
    const r = 10 + 22 * (1 - age);
    const gr = ctx.createRadialGradient(h.x * W, h.y * H, 0, h.x * W, h.y * H, r * 1.8);
    gr.addColorStop(0, `rgba(255,255,255,${1 - age})`);
    gr.addColorStop(0.3, `rgba(255,60,220,${1 - age})`);
    gr.addColorStop(1, "rgba(255,0,200,0)");
    ctx.fillStyle = gr; ctx.beginPath(); ctx.arc(h.x * W, h.y * H, r * 1.8, 0, 7); ctx.fill();
    // sparks
    ctx.fillStyle = `rgba(255,255,255,${1 - age})`;
    for (let k = 0; k < 5; k++) {
      const a = k * 1.3 + h.t, d = 30 * age;
      ctx.fillRect(h.x * W + Math.cos(a) * d, h.y * H + Math.sin(a) * d, 2, 2);
    }
  }

  // fingertip markers
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 1;
  for (const c of cursors) ctx.strokeRect(c.x * W - 3, c.y * H - 3, 6, 6);
  if (palmTimer > 0.2) {
    ctx.strokeStyle = "#ff3ad8"; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(W - 40, 40, 18, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * palmTimer / 2); ctx.stroke();
  }
  statusEl.textContent = `ループ ${loopSec}秒 / 線 ${strokes.length}本` + (landmarker ? "" : " / 手認識 読み込み中…");
  requestAnimationFrame(frame);
}

document.getElementById("go").onclick = async () => {
  initAudio();
  const err = document.getElementById("err");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720, facingMode: "user" }, audio: false });
    video.srcObject = stream; await video.play();
  } catch (e) {
    err.textContent = "カメラが使えません（マウス/タッチで描画できます）";
  }
  document.getElementById("start").style.display = "none";
  requestAnimationFrame(frame);
  initHands().catch(e => { console.error(e); statusEl.textContent = "手認識の読み込みに失敗"; });
};
