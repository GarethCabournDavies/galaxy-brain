// Big-screen visualisation: replays one forward pass of the network slowly,
// layer by layer, colouring each unit by its activation (inferno colour map),
// then shows the class probabilities and a verdict card.
import { connect } from "./sketchpad.js";
import { getDemo, getGalaxyImages, getMeta } from "./source.js";

// On the exhibit's /display page results arrive over the WebSocket. On the
// one-window play page (<canvas data-link="local">) the page calls
// window.galaxyBrain.show(result) itself.
const LOCAL = document.getElementById("screen").dataset.link === "local";

const W = 1920, H = 1080;            // design resolution; scaled to the screen
const IDLE_DEMO_MS = 15000;           // attract-mode demo interval when nobody draws
const PHASES = [                      // [caption, duration ms]
  ["1 · Reading your drawing, pixel by pixel", 1800],
  ["2 · First layer: spotting edges and curves", 2200],
  ["3 · Second layer: combining curves into shapes", 2200],
  ["4 · Thinking layers: weighing up the clues", 3600],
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
  input: { x: 60, y: 330, s: 320 },
  conv1: { x: 440, y: 230, cols: 2, rows: 4, s: 104, gap: 14 },
  conv2: { x: 720, y: 250, cols: 4, rows: 4, s: 78, gap: 12 },
  dense: { xs: [1150, 1240, 1330, 1420], y: 175, h: 760, r: 9 },
  out:   { x: 1510, y: 250, h: 600, r: 22, bar: 240 },
};
const tilePos = (g, i) => [g.x + (i % g.cols) * (g.s + g.gap), g.y + Math.floor(i / g.cols) * (g.s + g.gap)];
// Neuron i of n in thinking column l, spread over the same height so columns line up.
const densePos = (l, i, n) => [L.dense.xs[l], L.dense.y + L.dense.h / 2 + (i - (n - 1) / 2) * (L.dense.h / 32)];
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
function signals(edges, p, count = 2) {
  // Dots travelling along real connections. Each edge is [x0, y0, x1, y1, s],
  // where s (0..1) is the signal it carries: how strongly the sending neuron
  // fires times the connection's weight. Stronger signals send brighter, bigger dots.
  if (p <= 0 || p >= 1) return;
  ctx.fillStyle = "#fcb045";
  for (const [x0, y0, x1, y1, s] of edges) {
    if (s < 0.05) continue;
    for (let k = 0; k < count; k++) {
      const f = (p * 2 + k / count) % 1;
      ctx.globalAlpha = Math.sin(Math.PI * f) * (0.25 + 0.75 * s);
      ctx.beginPath(); ctx.arc(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, 1.5 + 3.5 * s, 0, 7); ctx.fill();
    }
  }
  ctx.globalAlpha = 1;
}
const mean = (a) => (Array.isArray(a) ? a.reduce((t, v) => t + mean(v), 0) / a.length : a);
const scaleTo1 = (xs) => { const m = Math.max(...xs.map((e) => e[4]), 1e-6); return xs.map((e) => [...e.slice(0, 4), e[4] / m]); };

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
  if (r.demo) text(canvas.dataset.demo || "Demo · draw your own galaxy on the touchscreen!", W - 60, 135, 30, "#b14aed", "right");
  else if (r.waiting) text(`${r.waiting} more drawing${r.waiting > 1 ? "s" : ""} waiting…`, W - 60, 135, 30, "#b14aed", "right");
  drawLogos(W - 60, 40, 70);

  // Layer labels
  const midDense = (L.dense.xs[0] + L.dense.xs[L.dense.xs.length - 1]) / 2;
  const labels = [[L.input.x + L.input.s / 2, "Your drawing"], [L.conv1.x + 111, "Edge spotters"],
    [L.conv2.x + 174, "Shape spotters"], [midDense, "Thinking"], [L.out.x + 140, "Galaxy type"]];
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

  // Positions
  const inEdge = [input.x + input.s + 4, input.y + input.s / 2];
  const c1Tiles = r.conv1.map((_, i) => tilePos(L.conv1, i));
  const c2Tiles = r.conv2.map((_, i) => tilePos(L.conv2, i));
  const nCols = r.dense.length;
  const dPos = r.dense.map((layer, l) => layer.map((_, i) => densePos(l, i, layer.length)));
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

  // Signals between the image layers: strength is how strongly each receiving
  // feature map responds (its average activation).
  const c1Mean = r.conv1.map(mean), c2Mean = r.conv2.map(mean);
  const inToC1 = scaleTo1(c1Tiles.map(([x, y], i) => [...inEdge, x, y + L.conv1.s / 2, c1Mean[i]]));
  const c1ToC2 = scaleTo1(c1Tiles.flatMap(([x0, y0], i) => c2Tiles.filter((_, k) => k % 4 === 0).map(([x1, y1], row) =>
    [x0 + L.conv1.s, y0 + L.conv1.s / 2, x1, y1 + L.conv2.s / 2, c1Mean[i] * mean(c2Mean.slice(4 * row, 4 * row + 4))])));
  const c2Out = [0, 1, 2, 3].map((k) => c2Tiles[4 * k + 3]).map(([x, y], row) => [x + L.conv2.s + 4, y + L.conv2.s / 2, mean(c2Mean.slice(4 * row, 4 * row + 4))]);
  const c2ToD1 = scaleTo1(c2Out.flatMap(([x0, y0, s0]) => dPos[0].map(([x1, y1], i) => [x0, y0, x1, y1, s0 * r.dense[0][i]])));
  wires(inToC1.map((e) => [e[0], e[1]]).slice(0, 1), inToC1.map((e) => [e[2], e[3]]), 0.12);
  wires(c1Tiles.map(([x, y]) => [x + L.conv1.s, y + L.conv1.s / 2]), c2Tiles.filter((_, k) => k % 4 === 0).map(([x, y]) => [x, y + L.conv2.s / 2]), 0.05);
  wires(c2Out.map((e) => [e[0], e[1]]), dPos[0], 0.03);
  signals(inToC1, p[1], 3);
  signals(c1ToC2, p[2], 2);

  // Feature-map tiles light up one after another
  for (const [key, grp, k] of [["conv1", L.conv1, 1], ["conv2", L.conv2, 2]]) {
    r[key].forEach((fmap, i) => {
      const local = ease(p[k] * 1.6 - (i / r[key].length) * 0.6);
      const [x, y] = tilePos(grp, i);
      ctx.drawImage(mapImage(fmap, local), x, y, grp.s, grp.s);
      frame(x, y, grp.s, grp.s, local > 0 && local < 1);
    });
  }

  // Thinking layers: each column fires in turn. Wires and dots follow the
  // strongest real connections (from meta.dense_edges), scaled by signal =
  // sender activation x weight.
  const sub = (l) => Math.min(1, Math.max(0, p[3] * nCols - l));
  const layerEdges = meta.dense_edges.map((edges, l) => {
    const to = l + 1 < nCols ? (k) => dPos[l + 1][k] : (k) => oPos[rowOf[k]];
    return scaleTo1(edges.map(([j, k, w]) => [...dPos[l][j], ...to(k), r.dense[l][j] * w]));
  });
  layerEdges.forEach((edges, l) => {
    const show = l + 1 < nCols ? ease(sub(l + 1)) : ease(p[4]);
    for (const [x0, y0, x1, y1, s] of edges) {
      const a = Math.max(0.04, s * show);
      ctx.strokeStyle = s * show > 0.05 ? `rgba(252,176,69,${a})` : "rgba(140,145,210,0.05)";
      ctx.lineWidth = 1 + 2.5 * s * show;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    }
  });
  signals(c2ToD1, sub(0), 1);
  layerEdges.forEach((edges, l) => signals(edges, l + 1 < nCols ? sub(l + 1) : p[4], 2));

  r.dense.forEach((layer, l) => layer.forEach((a, i) => {
    const local = ease(sub(l) * 1.4 - (i / layer.length) * 0.4);
    const [x, y] = dPos[l][i], v = a * local;
    if (v > 0.05) { ctx.fillStyle = rgb(v, 0.35); ctx.beginPath(); ctx.arc(x, y, L.dense.r * (1 + 1.4 * v), 0, 7); ctx.fill(); }
    ctx.fillStyle = rgb(v); ctx.strokeStyle = "rgba(160,165,220,0.5)";
    ctx.beginPath(); ctx.arc(x, y, L.dense.r, 0, 7); ctx.fill(); ctx.stroke();
  }));
  const grow = ease(p[4]);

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
    ctx.fillStyle = "rgba(255,255,255,0.08)"; ctx.fillRect(x + 40, y + 4, L.out.bar, 14);
    ctx.fillStyle = rgb(0.35 + 0.65 * pr); ctx.fillRect(x + 40, y + 4, L.out.bar * v, 14);
    text(`${Math.round(100 * v)}%`, x + L.out.bar + 55, y + 11, 22, "#c9c6ee");
  });

  if (verdictT > 0) drawVerdict(r, best, ease(verdictT / 600));
  return verdictT > VERDICT_MS;
}

function pickImage(name, r) {
  // A random photo of the predicted class for every run (weighted, so
  // favourites appear more often), chosen once so it doesn't flicker.
  const list = galaxyImages[name] || [];
  if (!list.length) return null;
  if (r.image === undefined) {
    let x = Math.random() * list.reduce((t, im) => t + im.weight, 0);
    r.image = list.find((im) => (x -= im.weight) < 0) || list[list.length - 1];
  }
  return r.image;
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
  img.src = `static/assets/logos/${name}.png`;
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

const BRAND = new Image();
BRAND.src = "static/assets/logos/galaxy-brain.svg";
function drawIdle(now) {
  drawLogos(W / 2 + 170, H - 200, 110);
  if (BRAND.complete && BRAND.naturalWidth) {
    // Gentle pulse, like the brain is thinking.
    const s = 1 + 0.03 * Math.sin(now / 600), h = 300 * s, w = h;
    ctx.drawImage(BRAND, W / 2 - w / 2, 90 - (h - 300) / 2, w, h);
  }
  text("Galaxy Brain", W / 2, H / 2 + 20, 120, "#fcb045", "center", 800);
  text(canvas.dataset.idle || "Draw a galaxy on the touchscreen and watch a neural network think!", W / 2, H / 2 + 120, 40, "#c9c6ee", "center", 500);
}

// --- main loop ---------------------------------------------------------------
function loop(now) {
  // Fit the 1920x1080 design into whatever box the canvas occupies.
  const cw = canvas.clientWidth, ch = canvas.clientHeight;
  const scale = Math.min(cw / W, ch / H);
  canvas.width = cw * devicePixelRatio; canvas.height = ch * devicePixelRatio;
  ctx.setTransform(scale * devicePixelRatio, 0, 0, scale * devicePixelRatio,
    ((cw - W * scale) / 2) * devicePixelRatio, ((ch - H * scale) / 2) * devicePixelRatio);
  background(now);
  if (run && meta) {
    if (drawRun(now)) {
      if (!run.demo) {
        link.send({ type: "done" });
        window.dispatchEvent(new Event("galaxybrain:done"));  // the play page listens for this
      }
      run = null; lastActivity = now;
    }
  } else {
    drawIdle(now);
    if (meta && now - lastActivity > IDLE_DEMO_MS) { lastActivity = now; demo(); }
  }
  requestAnimationFrame(loop);
}

async function demo() {
  const r = await getDemo();
  if (!run) run = { ...r, demo: true, start: performance.now() };
}

const startRun = (result, instant = false) => {
  // Instant runs skip straight to the end, with every layer already lit.
  const skip = instant ? PHASES.reduce((t, [, d]) => t + d, 0) : 0;
  run = { ...result, demo: false, start: performance.now() - skip };
};
const link = LOCAL ? { send: () => false } : connect("display", (msg) => {
  if (msg.type === "result") startRun(msg);
});
window.galaxyBrain = { show: startRun };

meta = await getMeta();
// Real Euclid images per class (see scripts/fetch_euclid.py); a class with none just shows text.
const listing = await getGalaxyImages();
for (const [c, entries] of Object.entries(listing)) {
  galaxyImages[c] = [];
  for (const e of entries) {
    const img = new Image();
    img.onload = () => galaxyImages[c].push(Object.assign(img, { credit: e.credit, weight: e.weight || 1 }));
    img.src = e.url;
  }
}
requestAnimationFrame(loop);
