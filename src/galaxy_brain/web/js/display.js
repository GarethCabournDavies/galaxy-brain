// Big-screen visualisation: replays one forward pass of the network slowly,
// layer by layer, colouring each unit by its activation (inferno colour map),
// then shows the class probabilities and a verdict card.
import { connect } from "/static/js/sketchpad.js";

const W = 1920, H = 1080;            // design resolution; scaled to the screen
const IDLE_DEMO_MS = 15000;           // attract-mode demo interval when nobody draws
const PHASES = [                      // [caption, duration ms]
  ["1 · Reading your drawing, pixel by pixel", 1800],
  ["2 · First layer: spotting edges and curves", 2200],
  ["3 · Second layer: combining curves into shapes", 2200],
  ["4 · Thinking layer: weighing up the clues", 2000],
  ["5 · Deciding which galaxy it is…", 2200],
];
const VERDICT_MS = 9000;

const canvas = document.getElementById("screen");
const ctx = canvas.getContext("2d");
let meta = null, run = null, lastActivity = performance.now();
const galaxyImages = {};

// --- colour ----------------------------------------------------------------
// Polynomial fit to matplotlib's inferno colour map (perceptually uniform, colour-blind safe).
const INF = [
  [0.0002189, 0.0016510, -0.0194809], [0.1065134, 0.5639564, 3.9327124],
  [11.6024931, -3.9728540, -15.9423941], [-41.7039961, 17.4363989, 44.3541452],
  [77.1629357, -33.4023589, -81.8073093], [-71.3194282, 32.6260643, 73.2095199],
  [25.1311262, -12.2426690, -23.0703250],
];
function inferno(t) {
  t = Math.min(1, Math.max(0, t));
  const c = [0, 0, 0];
  for (let k = 6; k >= 0; k--) for (let i = 0; i < 3; i++) c[i] = c[i] * t + INF[k][i];
  return c.map((v) => Math.round(255 * Math.min(1, Math.max(0, v))));
}
const rgb = (t, a = 1) => { const [r, g, b] = inferno(t); return `rgba(${r},${g},${b},${a})`; };

function mapImage(grid, reveal = 1) {
  // grid: 2-D array of 0..1 → offscreen canvas coloured with inferno.
  const h = grid.length, w = grid[0].length;
  const off = new OffscreenCanvas(w, h), o = off.getContext("2d");
  const img = o.createImageData(w, h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const [r, g, b] = inferno(grid[y][x] * reveal), i = 4 * (y * w + x);
    img.data.set([r, g, b, 255], i);
  }
  o.putImageData(img, 0, 0);
  return off;
}

// --- layout ----------------------------------------------------------------
const L = {
  input: { x: 90, y: 300, s: 380 },
  conv1: { x: 560, y: 210, cols: 2, rows: 4, s: 120, gap: 18 },
  conv2: { x: 900, y: 230, cols: 4, rows: 4, s: 92, gap: 14 },
  dense: { x: 1400, y: 175, h: 760, n: 32, r: 10 },
  out:   { x: 1520, y: 250, h: 600, r: 22 },
};
const tilePos = (g, i) => [g.x + (i % g.cols) * (g.s + g.gap), g.y + Math.floor(i / g.cols) * (g.s + g.gap)];
const densePos = (i) => [L.dense.x, L.dense.y + (i + 0.5) * L.dense.h / L.dense.n];
const outPos = (i, n) => [L.out.x, L.out.y + (i + 0.5) * L.out.h / n];

// --- background ------------------------------------------------------------
const stars = Array.from({ length: 260 }, () => [Math.random() * W, Math.random() * H, Math.random() * 1.6 + 0.2, Math.random() * 6]);
function background(now) {
  ctx.fillStyle = "#05060f"; ctx.fillRect(0, 0, W, H);
  for (const [x, y, r, ph] of stars) {
    ctx.fillStyle = `rgba(220,220,255,${0.35 + 0.3 * Math.sin(now / 900 + ph)})`;
    ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill();
  }
}

// --- drawing helpers -------------------------------------------------------
const ease = (t) => 1 - Math.pow(1 - Math.min(1, Math.max(0, t)), 3);
function text(str, x, y, size, color = "#f4f1ff", align = "left", weight = 700) {
  ctx.font = `${weight} ${size}px system-ui, -apple-system, sans-serif`;
  ctx.fillStyle = color; ctx.textAlign = align; ctx.textBaseline = "middle";
  ctx.fillText(str, x, y);
}
function frame(x, y, w, h, lit) {
  ctx.strokeStyle = lit ? "rgba(252,176,69,0.9)" : "rgba(120,125,180,0.35)";
  ctx.lineWidth = 2; ctx.strokeRect(x - 3, y - 3, w + 6, h + 6);
}
function pulses(from, to, p, color, count = 3) {
  // Dots travelling along each connection while a phase plays.
  if (p <= 0 || p >= 1) return;
  ctx.fillStyle = color;
  for (const [x0, y0] of from) for (const [x1, y1] of to) for (let k = 0; k < count; k++) {
    const f = (p * 2 + k / count) % 1;
    ctx.globalAlpha = Math.sin(Math.PI * f) * 0.8;
    ctx.beginPath(); ctx.arc(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, 3, 0, 7); ctx.fill();
  }
  ctx.globalAlpha = 1;
}
function wires(from, to, alpha) {
  ctx.strokeStyle = `rgba(140,145,210,${alpha})`; ctx.lineWidth = 1;
  ctx.beginPath();
  for (const [x0, y0] of from) for (const [x1, y1] of to) { ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); }
  ctx.stroke();
}

// --- one frame of the forward-pass animation --------------------------------
function drawRun(now) {
  const r = run, t = now - r.start;
  let acc = 0;
  const p = PHASES.map(([, d]) => { const v = (t - acc) / d; acc += d; return Math.min(1, Math.max(0, v)); });
  const phase = p.findIndex((v) => v < 1);
  const verdictT = t - acc;

  // Header
  text("Galaxy Brain", 60, 70, 64, "#fcb045", "left", 800);
  text(phase >= 0 ? PHASES[phase][0] : "✨ Decision!", 60, 135, 36, "#c9c6ee", "left", 600);
  if (r.demo) text("Demo · draw your own galaxy on the touchscreen!", W - 60, 135, 30, "#b14aed", "right");
  drawLogos(W - 60, 40, 70);

  // Layer labels
  const labels = [[L.input.x + L.input.s / 2, "Your drawing"], [L.conv1.x + 129, "Edge spotters"],
    [L.conv2.x + 205, "Shape spotters"], [L.dense.x, "Thinking"], [L.out.x + 150, "Galaxy type"]];
  labels.forEach(([x, s], i) => text(s, x, 1010, 28, p[i] > 0 ? "#f4f1ff" : "#555a85", "center", 600));

  // Input grid revealed as a top-to-bottom sweep
  const { input } = L;
  const rows = Math.ceil(28 * ease(p[0]));
  const shown = r.input.map((row, y) => (y < rows ? row : row.map(() => 0)));
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(mapImage(shown), input.x, input.y, input.s, input.s);
  frame(input.x, input.y, input.s, input.s, phase === 0);
  ctx.strokeStyle = "rgba(255,255,255,0.05)";
  for (let i = 1; i < 28; i++) {
    const o = (i * input.s) / 28;
    ctx.beginPath(); ctx.moveTo(input.x + o, input.y); ctx.lineTo(input.x + o, input.y + input.s);
    ctx.moveTo(input.x, input.y + o); ctx.lineTo(input.x + input.s, input.y + o); ctx.stroke();
  }

  // Connections between blocks
  const inEdge = [[input.x + input.s + 4, input.y + input.s / 2]];
  const c1Pos = r.conv1.map((_, i) => tilePos(L.conv1, i)).map(([x, y]) => [x, y + L.conv1.s / 2]);
  const c1Right = r.conv1.map((_, i) => tilePos(L.conv1, i)).map(([x, y]) => [x + L.conv1.s, y + L.conv1.s / 2]);
  const c2Left = r.conv2.map((_, i) => tilePos(L.conv2, i)).filter((_, i) => i % 4 === 0).map(([x, y]) => [x, y + L.conv2.s / 2]);
  const c2Right = [0, 1, 2, 3].map((k) => tilePos(L.conv2, 4 * k + 3)).map(([x, y]) => [x + L.conv2.s + 4, y + L.conv2.s / 2]);
  const dPos = r.dense.map((_, i) => densePos(i));
  // Output rows: one per galaxy class, plus a single "???" row that merges the
  // secret cat and "other" outputs so the surprise isn't given away.
  const hidden = meta.hidden || [];
  const rowOf = r.classes.map((c) => (hidden.includes(c) || c === meta.other ? -1 : 0));
  let nRows = 0;
  rowOf.forEach((v, i) => { if (v === 0) rowOf[i] = nRows++; });
  const mystery = nRows++;
  rowOf.forEach((v, i) => { if (v === -1) rowOf[i] = mystery; });
  const rowProb = Array(nRows).fill(0);
  r.probs.forEach((pr, i) => (rowProb[rowOf[i]] += pr));
  const oPos = rowProb.map((_, i) => outPos(i, nRows));
  wires(inEdge, c1Pos, 0.12); wires(c1Right, c2Left, 0.06); wires(c2Right, dPos, 0.04);
  pulses(inEdge, c1Pos, p[1], "#fcb045");
  pulses(c1Right, c2Left, p[2], "#fcb045", 2);
  pulses(c2Right, dPos, p[3], "#fcb045", 1);

  // Feature-map tiles light up one after another
  for (const [key, grp, k] of [["conv1", L.conv1, 1], ["conv2", L.conv2, 2]]) {
    r[key].forEach((fmap, i) => {
      const local = ease(p[k] * 1.6 - (i / r[key].length) * 0.6);
      const [x, y] = tilePos(grp, i);
      ctx.drawImage(mapImage(fmap, local), x, y, grp.s, grp.s);
      frame(x, y, grp.s, grp.s, local > 0 && local < 1);
    });
  }

  // Dense neurons glow with their activation
  r.dense.forEach((a, i) => {
    const local = ease(p[3] * 1.5 - (i / r.dense.length) * 0.5);
    const [x, y] = dPos[i], v = a * local;
    if (v > 0.05) { ctx.fillStyle = rgb(v, 0.35); ctx.beginPath(); ctx.arc(x, y, L.dense.r * (1 + 1.4 * v), 0, 7); ctx.fill(); }
    ctx.fillStyle = rgb(v); ctx.strokeStyle = "rgba(160,165,220,0.5)";
    ctx.beginPath(); ctx.arc(x, y, L.dense.r, 0, 7); ctx.fill(); ctx.stroke();
  });

  // Strongest positive dense→output weights, lit by how active their source neuron is
  const grow = ease(p[4]);
  if (p[4] > 0) for (const [j, c, w] of meta.dense_to_output_edges) {
    const strength = Math.min(1, Math.abs(w) * r.dense[j] * 2) * grow;
    if (strength < 0.03) continue;
    ctx.strokeStyle = w > 0 ? `rgba(252,176,69,${strength})` : `rgba(177,74,237,${strength})`;
    ctx.lineWidth = 1 + 3 * strength;
    ctx.beginPath(); ctx.moveTo(...dPos[j]); ctx.lineTo(...oPos[rowOf[c]]); ctx.stroke();
  }
  pulses(dPos.filter((_, j) => r.dense[j] > 0.4), oPos, p[4], "#fcb045", 1);

  // Output neurons with probability bars
  const best = r.probs.indexOf(Math.max(...r.probs));
  const winRow = r.classes.includes(r.prediction) ? rowOf[r.classes.indexOf(r.prediction)] : mystery;
  rowProb.forEach((pr, row) => {
    const [x, y] = oPos[row], v = pr * grow, win = row === winRow && p[4] >= 1;
    let label = "???";
    if (row !== mystery) label = meta.info[r.classes[rowOf.indexOf(row)]].name.replace(" galaxy", "");
    else if (win && hidden.includes(r.prediction)) label = `${meta.info[r.prediction].name}!`;
    ctx.fillStyle = rgb(v); ctx.strokeStyle = win ? "#fcb045" : "rgba(160,165,220,0.6)"; ctx.lineWidth = win ? 4 : 2;
    ctx.beginPath(); ctx.arc(x, y, L.out.r, 0, 7); ctx.fill(); ctx.stroke();
    text(label, x + 40, y - 18, 26, win ? "#fcb045" : "#e6e3ff", "left", 600);
    ctx.fillStyle = "rgba(255,255,255,0.08)"; ctx.fillRect(x + 40, y + 4, 280, 14);
    ctx.fillStyle = rgb(0.35 + 0.65 * pr); ctx.fillRect(x + 40, y + 4, 280 * v, 14);
    text(`${Math.round(100 * v)}%`, x + 335, y + 11, 22, "#c9c6ee");
  });

  if (verdictT > 0) drawVerdict(r, best, ease(verdictT / 600));
  return verdictT > VERDICT_MS;
}

function pickImage(name, r) {
  // Choose once per run so the picture doesn't flicker between frames.
  const list = galaxyImages[name] || [];
  if (!list.length) return null;
  if (r.imageIndex === undefined) r.imageIndex = Math.floor(Math.random() * list.length);
  return list[r.imageIndex % list.length];
}

function drawVerdict(r, best, a) {
  const name = r.prediction, info = meta.info[name], conf = r.probs[best];
  const surprise = (meta.hidden || []).includes(name) || name === meta.other;
  const x = 470, y = 330, w = 900, h = 420;
  ctx.globalAlpha = a;
  ctx.fillStyle = "rgba(13,16,36,0.94)"; ctx.strokeStyle = "#fcb045"; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.roundRect(x, y, w, h, 28); ctx.fill(); ctx.stroke();
  const img = pickImage(name, r);
  const tx = img ? x + 340 : x + 50;
  if (img) {
    ctx.save(); ctx.beginPath(); ctx.roundRect(x + 30, y + 30, 280, h - 60, 18); ctx.clip();
    const s = Math.max(280 / img.width, (h - 60) / img.height);
    ctx.drawImage(img, x + 170 - (img.width * s) / 2, y + h / 2 - (img.height * s) / 2, img.width * s, img.height * s);
    ctx.restore();
  }
  const lead = name === meta.other ? "Hmm, that doesn't look like any galaxy I know…"
    : surprise ? "Wait a minute… that's not a galaxy!"
    : conf >= 0.75 ? "I'm pretty sure that's a…" : conf >= 0.5 ? "I think that's a…" : "Hmm, tricky! Maybe a…";
  text(lead, tx, y + 60, 32, "#c9c6ee", "left", 500);
  text(name === meta.other ? "???" : surprise ? `It's a ${info.name.toLowerCase()}! 🐱` : info.name,
    tx, y + 125, 56, "#fcb045", "left", 800);
  if (name !== meta.other) text(`${Math.round(100 * conf)}% sure`, tx, y + 190, 40);
  wrap(surprise ? info.fact : `Like ${info.example}. ${info.fact}`, tx, y + 260, w - (tx - x) - 40, 28);
  if (img && img.credit) text(img.credit, x + 170, y + h - 14, 15, "#8a8fb8", "center", 500);
  ctx.globalAlpha = 1;
}
function wrap(str, x, y, maxW, size) {
  ctx.font = `500 ${size}px system-ui, sans-serif`;
  let line = "";
  for (const word of str.split(" ")) {
    if (ctx.measureText(line + word).width > maxW && line) { text(line, x, y, size, "#e6e3ff", "left", 500); line = ""; y += size * 1.35; }
    line += word + " ";
  }
  text(line, x, y, size, "#e6e3ff", "left", 500);
}

// Partner logos, right-aligned in a row; any file that is missing is skipped.
const LOGOS = ["euclid", "zooniverse", "uop"].map((name) => {
  const img = new Image();
  img.src = `/static/assets/logos/${name}.png`;
  return img;
});
function drawLogos(right, top, height) {
  let x = right;
  for (const img of [...LOGOS].reverse()) {
    if (!img.complete || !img.naturalWidth) continue;
    const w = (img.naturalWidth / img.naturalHeight) * height;
    x -= w;
    ctx.drawImage(img, x, top, w, height);
    x -= 30;
  }
}

function drawIdle(now) {
  drawLogos(W / 2 + 170, H - 200, 110);
  text("Galaxy Brain", W / 2, H / 2 - 80, 120, "#fcb045", "center", 800);
  text("Draw a galaxy on the touchscreen and watch a neural network think!", W / 2, H / 2 + 40, 40, "#c9c6ee", "center", 500);
}

// --- main loop ---------------------------------------------------------------
function loop(now) {
  const scale = Math.min(innerWidth / W, innerHeight / H);
  canvas.width = innerWidth * devicePixelRatio; canvas.height = innerHeight * devicePixelRatio;
  ctx.setTransform(scale * devicePixelRatio, 0, 0, scale * devicePixelRatio,
    ((innerWidth - W * scale) / 2) * devicePixelRatio, ((innerHeight - H * scale) / 2) * devicePixelRatio);
  background(now);
  if (run && meta) {
    if (drawRun(now)) {
      if (!run.demo) link.send({ type: "done" });
      run = null; lastActivity = now;
    }
  } else {
    drawIdle(now);
    if (meta && now - lastActivity > IDLE_DEMO_MS) { lastActivity = now; demo(); }
  }
  requestAnimationFrame(loop);
}

async function demo() {
  const r = await (await fetch("/api/demo")).json();
  if (!run) run = { ...r, demo: true, start: performance.now() };
}

const link = connect("display", (msg) => {
  if (msg.type === "result") run = { ...msg, demo: false, start: performance.now() };
});

meta = await (await fetch("/api/meta")).json();
// Real Euclid images per class (see scripts/fetch_euclid.py); a class with none just shows text.
const listing = await (await fetch("/api/galaxy-images")).json();
for (const [c, entries] of Object.entries(listing)) {
  galaxyImages[c] = [];
  for (const e of entries) {
    const img = new Image();
    img.onload = () => galaxyImages[c].push(Object.assign(img, { credit: e.credit }));
    img.src = e.url;
  }
}
requestAnimationFrame(loop);
