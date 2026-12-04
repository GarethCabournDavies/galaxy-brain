// Big-screen visualisation: replays one forward pass of the network slowly,
// layer by layer, colouring each unit by its activation (inferno colour map),
// then shows the class probabilities and a verdict card.
import { connect } from "./sketchpad.js";
import { getDemo, getGalaxyImages, getMeta } from "./source.js";

// On the exhibit's /display page results arrive over the WebSocket. On the
// one-window play page (<canvas data-link="local">) the page calls
// window.galaxyBrain.show(result) itself.
const LOCAL = document.getElementById("screen").dataset.link === "local";

// Design resolution, scaled to the screen; set from the layout each frame.
let W = 1920, H = 1080;
const IDLE_DEMO_MS = 15000;           // attract-mode demo interval when nobody draws
const HOLD_MS = 180000;               // kiosk: a finished answer stays up this long unless a new drawing arrives
const PHASES = [                      // [caption, duration ms]
  ["1 · Reading your drawing, pixel by pixel", 1800],
  ["2 · First layer: spotting edges and curves", 2200],
  ["3 · Second layer: combining curves into shapes", 2200],
  ["4 · Thinking layers: weighing up the clues", 3600],
  ["5 · Deciding which galaxy it is…", 2200],
];
const VERDICT_MS = 9000;
// Explanations shown when someone picks a stage after the answer (tablet
// buttons, play-page buttons or the arrow keys).
const STAGES = [
  ["Reading your drawing", "Your drawing is shrunk to 28 × 28 squares. Each square is just a number: how much ink is in it. Those 784 numbers are all the network ever sees."],
  ["Edge spotters", "Each of these 8 squares is a filter: a tiny 3 × 3 pattern detector slid across your drawing. It lights up wherever it finds its pattern, such as a curve or a diagonal edge. Nobody told it which patterns to look for: it learned them from examples."],
  ["Shape spotters", "These 16 filters look at the edge maps, not your drawing, so they combine edges into bigger pieces: arcs, loops, blobs and lines. The squares get smaller because the picture is shrunk at every step."],
  ["Thinking layers", "Each dot is a neuron. It adds up the signals from the layer before, each multiplied by a weight it learned in training, and lights up if the total is high. Solid orange lines are the strongest \u201cyes\u201d votes, dashed purple lines the strongest \u201cno\u201d."],
  ["Deciding", "The last layer has one neuron per answer, and their scores become percentages that add up to 100%. The network names a galaxy if it scores at least 30% with a clear lead. If two shapes are neck and neck but together score at least 60%, it names both; otherwise it says \u201c???\u201d."],
];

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
// Two layouts: the network flows left to right on wide screens (the TV) and
// top to bottom on tall ones (a phone held upright). The canvas's shape picks
// one each frame, so turning a phone switches between them.
const LAYOUTS = {
  landscape: {
    W: 1920, H: 1080, portrait: false,
    input: { x: 60, y: 330, s: 320 },
    conv1: { x: 440, y: 230, cols: 2, rows: 4, s: 104, gap: 14 },
    conv2: { x: 720, y: 250, cols: 4, rows: 4, s: 78, gap: 12 },
    // Thinking layers are columns at these x positions, neurons spread down 175..935.
    dense: { at: [1150, 1240, 1330, 1420], from: 175, span: 760, r: 9 },
    out: { x: 1510, y: 250, h: 600, r: 22, bar: 240 },
    labelY: 1010, noteY: 135, verdict: { x: 30, y: 160, w: 400, h: 830 },
  },
  portrait: {
    W: 1080, H: 1920, portrait: true,
    input: { x: 380, y: 250, s: 320 },
    conv1: { x: 51, y: 660, cols: 8, rows: 1, s: 110, gap: 14 },
    conv2: { x: 51, y: 860, cols: 8, rows: 2, s: 110, gap: 14 },
    // Thinking layers are rows at these y positions, neurons spread across 60..1020.
    dense: { at: [1180, 1255, 1330, 1405], from: 60, span: 960, r: 9 },
    out: { x: 230, y: 1490, h: 380, r: 22, bar: 600 },
    noteY: 185, verdict: { x: 40, y: 215, w: 1000, h: 395 },
  },
};
let L = LAYOUTS.landscape;
const tilePos = (g, i) => [g.x + (i % g.cols) * (g.s + g.gap), g.y + Math.floor(i / g.cols) * (g.s + g.gap)];
// Neuron i of n in thinking layer l, spread over the same span so layers line up.
function densePos(l, i, n) {
  const along = L.dense.from + L.dense.span / 2 + (i - (n - 1) / 2) * (L.dense.span / 32);
  return L.portrait ? [along, L.dense.at[l]] : [L.dense.at[l], along];
}
const outPos = (i, n) => [L.out.x, L.out.y + (i + 0.5) * L.out.h / n];
// Where signals enter and leave a tile or block: from the side in landscape,
// from the top and bottom in portrait.
const inPt = (x, y, s) => (L.portrait ? [x + s / 2, y] : [x, y + s / 2]);
const outPt = (x, y, s) => (L.portrait ? [x + s / 2, y + s + 4] : [x + s + 4, y + s / 2]);

// --- background ------------------------------------------------------------
const stars = Array.from({ length: 340 }, () => [Math.random() * 1920, Math.random() * 1920, Math.random() * 1.6 + 0.2, Math.random() * 6]);
function background(now, w = W, h = H) {
  ctx.fillStyle = "#05060f"; ctx.fillRect(0, 0, w, h);
  for (const [x, y, r, ph] of stars) {
    ctx.fillStyle = `rgba(220,220,255,${0.35 + 0.3 * Math.sin(now / 900 + ph)})`;
    ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill();
  }
}

// --- drawing helpers -------------------------------------------------------
const ease = (t) => 1 - Math.pow(1 - Math.min(1, Math.max(0, t)), 3);
// Headings (weight 800 and up) use the heading font from style.css; other text Open Sans.
const HEAD_FONT = '"Encode Sans Expanded", system-ui, sans-serif';
const BODY_FONT = '"Open Sans", system-ui, sans-serif';
const fontFor = (weight, size) => `${weight} ${size}px ${weight >= 800 ? HEAD_FONT : BODY_FONT}`;
function text(str, x, y, size, color = "#f4f1ff", align = "left", weight = 700) {
  ctx.font = fontFor(weight, size);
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
// Sounds, in the style of an old arcade game (square waves, no samples):
// a quick upward "bloop" as each convolution feature map lights up, a short
// blip for each thinking neuron as it fires (louder for stronger neurons,
// higher for later layers), then a stepped "power-up" climb while the
// answer's percentages grow. Browsers only allow sound after a tap or key
// press on the page, or with Chromium's --autoplay-policy flag (kiosk.sh).
let audio = null;
function sound() {
  try {
    audio ||= new AudioContext();
    if (audio.state === "suspended") audio.resume();
    return audio;
  } catch (e) { console.debug("no sound", e); return null; }
}
function tone(t0, freq, length, vol, slideTo = freq) {
  // One square-wave note, optionally sliding in pitch.
  const ac = audio, osc = ac.createOscillator(), gain = ac.createGain();
  osc.type = "square";
  osc.frequency.setValueAtTime(freq, t0);
  if (slideTo !== freq) osc.frequency.exponentialRampToValueAtTime(slideTo, t0 + length);
  gain.gain.setValueAtTime(vol, t0);
  gain.gain.setValueAtTime(vol, t0 + length * 0.7);
  gain.gain.linearRampToValueAtTime(0, t0 + length);
  osc.connect(gain).connect(ac.destination);
  osc.start(t0); osc.stop(t0 + length + 0.01);
}
function plink(freq, vol = 1) {
  if (sound()) tone(audio.currentTime, freq, 0.035, 0.035 * vol);
}
function bloop(freq) {
  if (sound()) tone(audio.currentTime, freq, 0.07, 0.03, freq * 2);
}
function rise(seconds) {
  // Climbs the scale one note at a time, like a power-up.
  if (!sound()) return;
  const step = 0.07, n = Math.floor(seconds / step), t0 = audio.currentTime;
  for (let i = 0; i < n; i++) tone(t0 + i * step, NOTES[Math.floor((i / n) * NOTES.length)], step * 0.9, 0.012 + 0.03 * (i / n));
}
// Pentatonic notes (C D E G A) over three octaves: every mix sounds pleasant.
const NOTES = [0, 2, 4, 7, 9].flatMap((s) => [0, 12, 24].map((o) => 523.25 * 2 ** ((s + o - 12) / 12))).sort((a, b) => a - b);
const quiet = (r) => r.demo || r.instant;  // demos and instant replays make no sound
["pointerdown", "keydown"].forEach((ev) => addEventListener(ev, sound, { once: true }));

function drawRun(now) {
  const r = run, t = now - r.start;
  let acc = 0;
  const p = PHASES.map(([, d]) => { const v = (t - acc) / d; acc += d; return Math.min(1, Math.max(0, v)); });
  const phase = p.findIndex((v) => v < 1);
  // The answer's percentages build up with a rising "wooooo".
  if (phase === 4 && !quiet(r) && !r.rose) { r.rose = true; rise(PHASES[4][1] / 1000); }
  const verdictT = t - acc;

  // Header
  text("Galaxy Brain", 60, 70, 64, "#fcb045", "left", 800);
  const focus = phase < 0 ? r.focus : undefined;
  text(focus != null ? PHASES[focus][0] : phase >= 0 ? PHASES[phase][0] : "✨ Decision!", 60, 135, 36, "#c9c6ee", "left", 600);
  if (r.demo) text(canvas.dataset.demo || "Demo · draw your own galaxy on the touchscreen!", W - 60, L.noteY, 30, "#b14aed", "right");
  else if (r.waiting) text(`${r.waiting} more drawing${r.waiting > 1 ? "s" : ""} waiting…`, W - 60, L.noteY, 30, "#b14aed", "right");
  drawLogos(W - 60, 40, 70);

  // Layer labels: under each block in landscape, above each block in portrait.
  const names = ["Your drawing", "Edge spotters", "Shape spotters", "Thinking", "Galaxy type"];
  const blockW = (g) => g.cols * (g.s + g.gap) - g.gap;
  const labels = L.portrait
    ? [[W / 2, L.input.y - 26], [W / 2, L.conv1.y - 26], [W / 2, L.conv2.y - 26], [W / 2, L.dense.at[0] - 40], [W / 2, L.out.y - 30]]
    : [[L.input.x + L.input.s / 2, L.labelY], [L.conv1.x + blockW(L.conv1) / 2, L.labelY], [L.conv2.x + blockW(L.conv2) / 2, L.labelY],
      [(L.dense.at[0] + L.dense.at[L.dense.at.length - 1]) / 2, L.labelY], [L.out.x + 140, L.labelY]];
  labels.forEach(([x, y], i) => text(names[i], x, y, 28, p[i] > 0 ? "#f4f1ff" : "#555a85", "center", 600));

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
  const inEdge = outPt(input.x, input.y, input.s);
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
  // Shape-spotter tiles come in groups that signals enter and leave together:
  // rows in landscape (enter at the first tile, leave from the last), columns
  // in portrait (enter at the top tile, leave from the bottom one).
  const c2 = L.conv2;
  const groups = L.portrait
    ? Array.from({ length: c2.cols }, (_, g) => Array.from({ length: c2.rows }, (_, k) => g + k * c2.cols))
    : Array.from({ length: c2.rows }, (_, g) => Array.from({ length: c2.cols }, (_, k) => g * c2.cols + k));
  const groupMean = groups.map((g) => mean(g.map((i) => c2Mean[i])));
  const groupIn = groups.map((g) => inPt(...c2Tiles[g[0]], c2.s));
  const groupOut = groups.map((g) => outPt(...c2Tiles[g[g.length - 1]], c2.s));
  const inToC1 = scaleTo1(c1Tiles.map(([x, y], i) => [...inEdge, ...inPt(x, y, L.conv1.s), c1Mean[i]]));
  const c1ToC2 = scaleTo1(c1Tiles.flatMap(([x0, y0], i) => groupIn.map((pt, g) =>
    [...outPt(x0, y0, L.conv1.s), ...pt, c1Mean[i] * groupMean[g]])));
  const c2ToD1 = scaleTo1(groupOut.flatMap(([x0, y0], g) => dPos[0].map(([x1, y1], i) => [x0, y0, x1, y1, groupMean[g] * r.dense[0][i]])));
  wires([inEdge], c1Tiles.map(([x, y]) => inPt(x, y, L.conv1.s)), 0.12);
  wires(c1Tiles.map(([x, y]) => outPt(x, y, L.conv1.s)), groupIn, 0.05);
  wires(groupOut, dPos[0], 0.03);
  signals(inToC1, p[1], 3);
  signals(c1ToC2, p[2], 2);

  // Feature-map tiles light up one after another
  for (const [key, grp, k] of [["conv1", L.conv1, 1], ["conv2", L.conv2, 2]]) {
    r[key].forEach((fmap, i) => {
      const local = ease(p[k] * 1.6 - (i / r[key].length) * 0.6);
      const [x, y] = tilePos(grp, i);
      // One bloop per feature map as it lights up, a little higher each time;
      // shape spotters sit above edge spotters.
      r.swished ||= new Set();
      if (local > 0 && !quiet(r) && !r.swished.has(key + i)) {
        r.swished.add(key + i);
        bloop((k === 1 ? 220 : 440) * 2 ** (i / r[key].length));
      }
      ctx.drawImage(mapImage(fmap, local), x, y, grp.s, grp.s);
      frame(x, y, grp.s, grp.s, local > 0 && local < 1);
    });
  }

  // Thinking layers: each layer fires in turn. Lines are worked out for this
  // drawing: for every neuron, the inputs that pushed it on hardest (orange,
  // "yes" votes) and the one that pushed it off hardest (purple, "no" vote),
  // where a push is the sending neuron's activation times the connection's
  // weight. A dark dot with an orange line was outvoted by its purple one.
  const sub = (l) => Math.min(1, Math.max(0, p[3] * nCols - l));
  r.flow = r.flow || meta.dense_weights.map((Wt, l) => {
    const acts = r.dense[l], out = [];
    Wt.forEach((row, k) => {
      const pushes = row.map((w, j) => [j, acts[j] * w]);
      const yes = pushes.filter(([, c]) => c > 0).sort((a, b) => b[1] - a[1]).slice(0, 2);
      const no = pushes.filter(([, c]) => c < 0).sort((a, b) => a[1] - b[1]).slice(0, 1);
      for (const [j, c] of [...yes, ...no]) out.push([j, k, c]);
    });
    const biggest = Math.max(...out.map(([, , c]) => Math.abs(c)), 1e-6);
    // How strongly each receiving neuron ended up firing (0..1). Orange lines
    // into neurons that ended up dark are dimmed: they were outvoted, and the
    // purple line shows by what.
    const fired = l + 1 < r.dense.length ? r.dense[l + 1] : r.probs.map((q) => q / Math.max(...r.probs));
    return out.map(([j, k, c]) => [j, k, (c > 0 ? 0.15 + 0.85 * fired[k] : 1) * c / biggest]);  // -1..1
  });
  const flowLines = r.flow.map((edges, l) => {
    const to = l + 1 < nCols ? (k) => dPos[l + 1][k] : (k) => oPos[rowOf[k]];
    return edges.filter(([, , c]) => Math.abs(c) > 0.04).map(([j, k, c]) => [...dPos[l][j], ...to(k), c]);
  });
  flowLines.forEach((edges, l) => {
    const show = l + 1 < nCols ? ease(sub(l + 1)) : ease(p[4]);
    for (const [x0, y0, x1, y1, c] of edges) {
      const s = Math.abs(c) * show;
      if (s <= 0.01) continue;
      ctx.strokeStyle = c > 0 ? `rgba(252,176,69,${Math.max(0.08, s)})` : `rgba(177,74,237,${Math.max(0.08, 0.85 * s)})`;
      ctx.lineWidth = c > 0 ? 1 + 2.5 * s : 1 + 2 * s;
      // "No" lines are dashed as well as purple, so they stand out without colour.
      ctx.setLineDash(c > 0 ? [] : [8, 6]);
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    }
    ctx.setLineDash([]);
  });
  signals(c2ToD1, sub(0), 1);
  flowLines.forEach((edges, l) => signals(edges.filter((e) => e[4] > 0), l + 1 < nCols ? sub(l + 1) : p[4], 2));

  r.dense.forEach((layer, l) => layer.forEach((a, i) => {
    const local = ease(sub(l) * 1.4 - (i / layer.length) * 0.4);
    const [x, y] = dPos[l][i], v = a * local;
    r.plinked ||= new Set();
    const id = l * 100 + i;
    if (local > 0 && a > 0.15 && !quiet(r) && !r.plinked.has(id)) {
      r.plinked.add(id);
      const k = Math.floor(((l + i / layer.length) / r.dense.length) * NOTES.length);
      plink(NOTES[Math.min(NOTES.length - 1, k)], Math.min(1, a));
    }
    if (v > 0.05) { ctx.fillStyle = rgb(v, 0.35); ctx.beginPath(); ctx.arc(x, y, L.dense.r * (1 + 1.4 * v), 0, 7); ctx.fill(); }
    ctx.fillStyle = rgb(v); ctx.strokeStyle = "rgba(160,165,220,0.5)";
    ctx.beginPath(); ctx.arc(x, y, L.dense.r, 0, 7); ctx.fill(); ctx.stroke();
  }));
  const grow = ease(p[4]);

  // Output neurons with probability bars
  const best = r.probs.indexOf(Math.max(...r.probs));
  const winRow = r.classes.includes(r.prediction) ? rowOf[r.classes.indexOf(r.prediction)] : mystery;
  const pairRow = r.certainty === "either" ? rowOf[r.classes.indexOf(otherShape(r))] : -1;
  rowProb.forEach((pr, row) => {
    const [x, y] = oPos[row], v = pr * grow, win = (row === winRow || row === pairRow) && p[4] >= 1;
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

  if (focus != null) drawFocus(r, focus);
  else if (verdictT > 0) drawVerdict(r, best, ease(verdictT / 600));
  return verdictT > VERDICT_MS;
}

// Screen area of each stage, for dimming everything else while it is explained.
function stageRect(i) {
  const g = [L.input, L.conv1, L.conv2][i], m = 16;
  if (i === 0) return null;  // the explanation box already shows the drawing
  if (g) {
    const cols = g.cols, rows = g.rows;
    return [g.x - m, g.y - m, cols * (g.s + g.gap) - g.gap + 2 * m, rows * (g.s + g.gap) - g.gap + 2 * m];
  }
  const d = L.dense, a = d.at[0] - 30, b = d.at[d.at.length - 1] + 30, lo = d.from - 20, hi = d.from + d.span + 20;
  if (i === 3) return L.portrait ? [lo, a, hi - lo, b - a] : [a, lo, b - a, hi - lo];
  return [L.out.x - 40, L.out.y - 20, L.out.bar + 150, L.out.h + 40];
}
function drawFocus(r, i) {
  // Dim everything but the chosen stage, and explain it in the answer's corner.
  ctx.fillStyle = "rgba(5,6,15,0.72)";
  ctx.beginPath(); ctx.rect(-HISTORY_COL, 0, W + HISTORY_COL, H);
  const hole = stageRect(i);
  if (hole) ctx.rect(...hole);
  ctx.fill("evenodd");
  const { x, y, w, h } = L.verdict;
  ctx.fillStyle = "rgba(13,16,36,0.96)"; ctx.strokeStyle = "#fcb045"; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.roundRect(x, y, w, h, 24); ctx.fill(); ctx.stroke();
  const s = L.portrait ? 240 : i === 0 ? 300 : 180, dx = L.portrait ? x + 24 : x + (w - s) / 2, dy = y + 24;
  ctx.imageSmoothingEnabled = false; ctx.drawImage(mapImage(r.input), dx, dy, s, s); ctx.imageSmoothingEnabled = true;
  frame(dx, dy, s, s, i === 0);
  if (i === 0) {  // show the grid of squares
    ctx.strokeStyle = "rgba(255,255,255,0.15)"; ctx.lineWidth = 1; ctx.beginPath();
    for (let k = 1; k < 28; k++) { const o = (k * s) / 28; ctx.moveTo(dx + o, dy); ctx.lineTo(dx + o, dy + s); ctx.moveTo(dx, dy + o); ctx.lineTo(dx + s, dy + o); }
    ctx.stroke();
  }
  const [title, body] = STAGES[i];
  const tx = L.portrait ? x + 290 : x + 24, tw = L.portrait ? w - 314 : w - 48;
  const ty = wrap(`${i + 1} · ${title}`, tx, L.portrait ? y + 44 : dy + s + 44, tw, 34, "#fcb045", 800);
  wrap(body, tx, ty + 48, tw, L.portrait ? 25 : 23);
}

// For an "either" answer: the other galaxy shape it might be (the next most likely).
function otherShape(r) {
  const galaxies = r.classes.filter((c) => !(meta.hidden || []).includes(c) && c !== meta.other && c !== r.prediction);
  return galaxies.reduce((a, b) => (r.probs[r.classes.indexOf(b)] > r.probs[r.classes.indexOf(a)] ? b : a));
}
const shortName = (c) => meta.info[c].name.replace(" galaxy", "").replace(" disk", "");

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
  // The answer covers only the "Your drawing" corner, so the lit-up network
  // stays visible to talk about: drawing and photo stacked in landscape,
  // side by side in portrait, with the answer text alongside.
  const name = r.prediction, info = meta.info[name], conf = r.probs[r.classes.indexOf(name)];
  const surprise = (meta.hidden || []).includes(name) || name === meta.other;
  const { x, y, w, h } = L.verdict;
  ctx.globalAlpha = a;
  ctx.fillStyle = "rgba(13,16,36,0.96)"; ctx.strokeStyle = "#fcb045"; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.roundRect(x, y, w, h, 24); ctx.fill(); ctx.stroke();
  const img = pickImage(name, r);
  const P = L.portrait
    ? { draw: { x: x + 24, y: y + 24, s: 240 }, photo: { x: x + 280, y: y + 24, w: 300, h: 240 },
        tx: x + 610, ty: y + 50, tw: w - 630, fx: x + 24, fy: y + 310, fw: w - 48, k: 1 }
    : { draw: { x: x + (w - 180) / 2, y: y + 20, s: 180 }, photo: { x: x + 20, y: y + 215, w: w - 40, h: 200 },
        tx: x + 20, ty: y + 470, tw: w - 40, k: 0.85 };
  const d = P.draw;
  ctx.imageSmoothingEnabled = false; ctx.drawImage(mapImage(r.input), d.x, d.y, d.s, d.s); ctx.imageSmoothingEnabled = true;
  frame(d.x, d.y, d.s, d.s, true);
  const ph = P.photo;
  if (img) {
    ctx.save(); ctx.beginPath(); ctx.roundRect(ph.x, ph.y, ph.w, ph.h, 14); ctx.clip();
    // Fill the box, but zoom out if needed so the photo's "keep" region
    // (e.g. a cat's face and bow tie) stays wholly visible.
    let sc = Math.max(ph.w / img.width, ph.h / img.height);
    if (img.keep) {
      const [x0, y0, x1, y1] = img.keep;
      sc = Math.min(sc, ph.w / ((x1 - x0) * img.width), ph.h / ((y1 - y0) * img.height));
    }
    // Crop around the photo's focus point (e.g. a cat's face), kept inside the
    // image; a photo narrower or shorter than the box is centred.
    const iw = img.width * sc, ih = img.height * sc, [fx, fy] = img.focus || [0.5, 0.5];
    const place = (box, len, f) => (len <= box ? (box - len) / 2 : Math.min(0, Math.max(box - len, box / 2 - f * len)));
    const ox = place(ph.w, iw, fx), oy = place(ph.h, ih, fy);
    ctx.drawImage(img, ph.x + ox, ph.y + oy, iw, ih);
    ctx.restore();
    if (img.credit) {
      // Shrink the credit to fit under the photo, so it never spills out of the box.
      ctx.font = fontFor(500, 13);
      const size = Math.max(8, 13 * Math.min(1, ph.w / ctx.measureText(img.credit).width));
      text(img.credit, ph.x + ph.w / 2, ph.y + ph.h + 14, size, "#8a8fb8", "center", 500);
    }
  }
  const k = P.k;
  const either = r.certainty === "either" ? otherShape(r) : null;
  const lead = name === meta.other ? "Hmm, that doesn't look like any galaxy I know…"
    : surprise ? "Wait a minute… that's not a galaxy!"
    : either ? "It's one of these two, but I can't tell which…"
    : r.certainty === "sure" ? "I'm pretty sure that's a…" : r.certainty === "probably" ? "I think that's probably a…"
    : "I don't know… but I'm leaning towards a…";
  let ty = wrap(lead, P.tx, P.ty, P.tw, 28 * k, "#c9c6ee");
  const pct = (c) => Math.round(100 * r.probs[r.classes.indexOf(c)]);
  ty = wrap(name === meta.other ? "???" : surprise ? `It's a ${info.name.toLowerCase()}! 🐱`
    : either ? `${shortName(name)} or ${shortName(either).toLowerCase()}?` : info.name,
    P.tx, ty + 50 * k, P.tw, 48 * k, "#fcb045", 800);
  if (either) { text(`${pct(name)}% / ${pct(either)}%`, P.tx, ty + 50 * k, 36 * k); ty += 50 * k; }
  else if (name !== meta.other) { text(`${Math.round(100 * conf)}% sure`, P.tx, ty + 50 * k, 36 * k); ty += 50 * k; }
  const fact = either ? "Some drawings could be either shape, and real galaxies can be tricky to sort too."
    : surprise ? info.fact : `Like ${info.example}. ${info.fact}`;
  if (L.portrait) wrap(fact, P.fx, P.fy, P.fw, 26);
  else wrap(fact, P.tx, ty + 50 * k, P.tw, 22);
  ctx.globalAlpha = 1;
}
function wrap(str, x, y, maxW, size, color = "#e6e3ff", weight = 500) {
  // Word-wrapped text; returns the y of the last line.
  ctx.font = fontFor(weight, size);
  let line = "";
  for (const word of str.split(" ")) {
    if (ctx.measureText(line + word).width > maxW && line) { text(line.trim(), x, y, size, color, "left", weight); line = ""; y += size * 1.3; }
    line += word + " ";
  }
  text(line.trim(), x, y, size, color, "left", weight);
  return y;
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

// Example shapes for visitors to copy: how to draw each one, a real Euclid
// photo and a one-line hint. Sketches use a 100x100 box, like the play page.
const EXAMPLES = [
  { cls: "elliptical", name: "Elliptical", hint: "A smooth oval. No arms.",
    draw: (c) => { c.ellipse(50, 50, 40, 28, 0, 0, 7); c.moveTo(72, 50); c.ellipse(50, 50, 22, 15, 0, 0, 7); } },
  { cls: "spiral", name: "Spiral", hint: "A dot with arms curling out.",
    draw: (c) => { c.addPath(new Path2D("M50 50 C 60 30, 85 35, 85 55 C 85 75, 65 88, 45 85 M50 50 C 40 70, 15 65, 15 45 C 15 25, 35 12, 55 15")); },
    dot: 6 },
  { cls: "edge_on", name: "Edge-on", hint: "A thin line with a bulge.",
    draw: (c) => { c.ellipse(50, 50, 44, 6, 0, 0, 7); c.moveTo(63, 50); c.ellipse(50, 50, 13, 11, 0, 0, 7); } },
  { cls: "ring", name: "Ring", hint: "A circle with a dot inside.",
    draw: (c) => { c.arc(50, 50, 38, 0, 7); }, dot: 7 },
];

function drawExample(ex, x, y, w, now) {
  // Name, then the sketch and a real photo side by side, then the hint.
  const s = (w - 20) / 2;
  ctx.fillStyle = "rgba(26,29,66,0.85)";
  ctx.beginPath(); ctx.roundRect(x, y, w, s + 130, 18); ctx.fill();
  text(ex.name, x + w / 2, y + 32, 34, "#fcb045", "center", 800);
  const sy = y + 62;
  ctx.save(); ctx.translate(x + 8, sy); ctx.scale(s / 100, s / 100);
  const path = new Path2D(); ex.draw(path);
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 5; ctx.lineCap = "round"; ctx.stroke(path);
  if (ex.dot) { ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(50, 50, ex.dot, 0, 7); ctx.fill(); }
  ctx.restore();
  const list = galaxyImages[ex.cls] || [];
  if (list.length) {
    // Show each photo for 20 s, so repeat visitors see different galaxies.
    const img = list[Math.floor(now / 20000) % list.length], px = x + w - 8 - s;
    ctx.save(); ctx.beginPath(); ctx.roundRect(px, sy, s, s, 10); ctx.clip();
    const sc = Math.max(s / img.width, s / img.height);
    ctx.drawImage(img, px + (s - img.width * sc) / 2, sy + (s - img.height * sc) / 2, img.width * sc, img.height * sc);
    ctx.restore();
  }
  text(ex.hint, x + w / 2, sy + s + 36, 22, "#c9c6ee", "center", 500);
}

const BRAND = new Image();
BRAND.src = "static/assets/logos/galaxy-brain.svg";
function drawIdle(now) {
  // The website shows its own shape guide under the screen; the kiosk TV
  // shows the example shapes here, so nothing needs to be printed.
  const examples = !LOCAL;
  const top = examples ? (L.portrait ? 60 : 20) : 90, size = examples ? 200 : 300;
  drawLogos(W / 2 + 170, H - 200, 110);
  if (BRAND.complete && BRAND.naturalWidth) {
    // The logo stays still; a soft light over the brain brightens and fades,
    // like the brain is thinking. Logo units: the brain's centre is at
    // (120, 98) of 220, inside the inner circle of radius 80 at (110, 110).
    const x0 = W / 2 - size / 2, u = size / 220;
    ctx.drawImage(BRAND, x0, top, size, size);
    const glow = 0.5 + 0.5 * Math.sin(now / 700);
    const g = ctx.createRadialGradient(x0 + 120 * u, top + 98 * u, 0, x0 + 120 * u, top + 98 * u, 60 * u);
    g.addColorStop(0, `rgba(255, 236, 190, ${0.15 + 0.4 * glow})`);
    g.addColorStop(0.5, `rgba(252, 176, 69, ${0.08 + 0.22 * glow})`);
    g.addColorStop(1, "rgba(252, 176, 69, 0)");
    ctx.save();
    ctx.beginPath(); ctx.arc(x0 + 110 * u, top + 110 * u, 80 * u, 0, 2 * Math.PI); ctx.clip();
    ctx.globalCompositeOperation = "lighter";
    ctx.fillStyle = g; ctx.fillRect(x0, top, size, size);
    ctx.restore();
  }
  const titleY = examples ? top + size + 60 : H / 2 + 20;
  text("Galaxy Brain", W / 2, titleY, examples ? 90 : 120, "#fcb045", "center", 800);
  const sub = canvas.dataset.idle || "Draw a galaxy on the touchscreen and watch a neural network think!";
  const subY = titleY + (examples ? 80 : 100);
  ctx.font = fontFor(500, 40);
  if (ctx.measureText(sub).width < W - 120) text(sub, W / 2, subY, 40, "#c9c6ee", "center", 500);
  else {
    const words = sub.split(" "), half = Math.ceil(words.length / 2);
    text(words.slice(0, half).join(" "), W / 2, subY - 10, 40, "#c9c6ee", "center", 500);
    text(words.slice(half).join(" "), W / 2, subY + 45, 40, "#c9c6ee", "center", 500);
  }
  if (!examples) return;
  // Four in a row on the TV, two by two on a tall screen.
  const cols = L.portrait ? 2 : 4, gap = 30, w = L.portrait ? 470 : 400;
  const x0 = (W - cols * w - (cols - 1) * gap) / 2, y0 = subY + (L.portrait ? 110 : 60);
  const h = (w - 20) / 2 + 130;
  EXAMPLES.forEach((ex, i) => drawExample(ex, x0 + (i % cols) * (w + gap), y0 + Math.floor(i / cols) * (h + gap), w, now));
}

// --- previously classified (kiosk only) -------------------------------------
const HISTORY_COL = 260, HISTORY_ROW = 230, HISTORY_N = 5;
const history = [];  // newest first: { thumb, label, sure }
// Only galaxy answers are listed: "???" and cat answers (often scribbles or
// rude drawings) never appear in the history.
function remember(r) {
  const name = r.prediction, info = meta.info[name];
  if (name === meta.other || name === "cat") return;
  r.remembered = true;
  if (r.certainty === "either") {
    history.unshift({ thumb: mapImage(r.input), label: `${shortName(name)}/${shortName(otherShape(r)).toLowerCase()}?` });
  } else {
    const label = name === meta.other ? "???" : info.name.replace(" galaxy", "").replace(" disk", "");
    const pct = name === meta.other ? "" : ` ${Math.round(100 * r.probs[r.classes.indexOf(name)])}%`;
    history.unshift({ thumb: mapImage(r.input), label: label + (r.certainty === "leaning" ? "?" : "") + pct });
  }
  history.length = Math.min(history.length, HISTORY_N + 1);
}
function drawHistory() {
  // The answer still on screen is not "previous" yet, so skip it while held.
  const items = history.slice(run && run.held && run.remembered ? 1 : 0).slice(0, HISTORY_N);
  const tile = (it, x, y, s, lx, ly, align) => {
    ctx.imageSmoothingEnabled = false; ctx.drawImage(it.thumb, x, y, s, s); ctx.imageSmoothingEnabled = true;
    frame(x, y, s, s, false);
    text(it.label, lx, ly, 26, "#e6e3ff", align, 600);
  };
  if (L.portrait) {
    text("Previously", HISTORY_COL / 2, 70, 30, "#fcb045", "center", 800);
    text("classified", HISTORY_COL / 2, 108, 30, "#fcb045", "center", 800);
    items.forEach((it, i) => { const y = 160 + i * 340, s = 180; tile(it, (HISTORY_COL - s) / 2, y, s, HISTORY_COL / 2, y + s + 30, "center"); });
  } else {
    text("Previously classified", 60, H + 20, 28, "#fcb045", "left", 800);
    items.forEach((it, i) => { const x = 60 + i * 370, s = 150; tile(it, x, H + 50, s, x + s + 18, H + 50 + s / 2, "left"); });
  }
  if (!items.length) {
    const msg = "Your drawings will appear here";
    if (L.portrait) text("(none yet)", HISTORY_COL / 2, 200, 24, "#8a8fb8", "center", 500);
    else text(msg, 60, H + 120, 26, "#8a8fb8", "left", 500);
  }
}

// --- main loop ---------------------------------------------------------------
function loop(now) {
  // Pick the layout from the canvas's shape, then fit its design into the box.
  // The kiosk adds a "previously classified" panel: a column on the left in
  // portrait, a row along the bottom in landscape.
  const cw = canvas.clientWidth, ch = canvas.clientHeight;
  const tall = (w, h) => h > w * 1.05;
  L = tall(cw, ch) ? LAYOUTS.portrait : LAYOUTS.landscape;
  W = L.W; H = L.H;
  const [dx, dy] = LOCAL ? [0, 0] : L.portrait ? [HISTORY_COL, 0] : [0, HISTORY_ROW];
  const scale = Math.min(cw / (W + dx), ch / (H + dy));
  canvas.width = cw * devicePixelRatio; canvas.height = ch * devicePixelRatio;
  ctx.setTransform(scale * devicePixelRatio, 0, 0, scale * devicePixelRatio,
    ((cw - (W + dx) * scale) / 2) * devicePixelRatio, ((ch - (H + dy) * scale) / 2) * devicePixelRatio);
  background(now, W + dx, H + dy);
  if (!LOCAL) drawHistory();
  ctx.translate(dx, 0);
  if (run && meta) {
    const finished = drawRun(now);
    if (finished && !run.held) {
      if (!run.demo) {
        if (!LOCAL) remember(run);
        link.send({ type: "done" });  // unlocks the tablet; the answer stays on screen
        window.dispatchEvent(new Event("galaxybrain:done"));  // the play page listens for this
      }
      // The answer stays up until the next drawing (or HOLD_MS), so its
      // stages can be explained; demos go back to idle.
      if (run.demo) { run = null; lastActivity = now; } else { run.held = true; run.heldSince = now; }
    }
    if (run && run.held && now - run.heldSince > HOLD_MS) { run = null; lastActivity = now; }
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
  run = { ...result, demo: false, instant, start: performance.now() - skip };
};
const link = LOCAL ? { send: () => false } : connect("display", (msg) => {
  if (msg.type === "result") startRun(msg);
  else if (msg.type === "focus") focusStage(msg.stage);
  else if (msg.type === "clear") { history.length = 0; run = null; lastActivity = performance.now(); }  // staff menu: wipe the drawing on screen and the history
  else if (msg.type === "demo" && (!run || run.held || run.demo)) { run = null; demo(); }  // staff menu; never interrupts a visitor's drawing
});
// Pick a stage to explain (0-4), or null for the answer. Only once a real
// drawing's animation has finished.
const ANIMATION_MS = PHASES.reduce((t, [, d]) => t + d, 0);
const explorable = () => run && !run.demo && performance.now() - run.start >= ANIMATION_MS;
function focusStage(stage) {
  if (!explorable()) return false;
  run.focus = stage == null ? null : Math.max(0, Math.min(STAGES.length - 1, stage));
  run.heldSince = performance.now();
  window.dispatchEvent(new CustomEvent("galaxybrain:focus", { detail: run.focus }));
  return true;
}
// Arrow keys step through the stages: answer → 1 … 5 → answer. Escape goes back to the answer.
addEventListener("keydown", (e) => {
  if (!explorable()) return;
  const n = STAGES.length, cur = run.focus == null ? n : run.focus;
  if (e.key === "ArrowRight" || e.key === "ArrowDown" || e.key === " ") focusStage((cur + 1) % (n + 1) === n ? null : (cur + 1) % (n + 1));
  else if (e.key === "ArrowLeft" || e.key === "ArrowUp") focusStage((cur + n) % (n + 1) === n ? null : (cur + n) % (n + 1));
  else if (e.key === "Escape" || e.key === "Enter") focusStage(null);
  else return;
  e.preventDefault();
});
window.galaxyBrain = { show: startRun, focus: focusStage, current: () => (run && run.focus != null ? run.focus : null) };

// The canvas only uses a web font once it has loaded.
await Promise.all([`800 20px ${HEAD_FONT}`, ...[400, 600, 700].map((w) => `${w} 20px ${BODY_FONT}`)]
  .map((f) => document.fonts.load(f).catch(() => {})));
meta = await getMeta();
// Real Euclid images per class (see scripts/fetch_euclid.py); a class with none just shows text.
const listing = await getGalaxyImages();
for (const [c, entries] of Object.entries(listing)) {
  galaxyImages[c] = [];
  for (const e of entries) {
    const img = new Image();
    img.onload = () => galaxyImages[c].push(Object.assign(img, { credit: e.credit, weight: e.weight || 1, focus: e.focus || [0.5, 0.5], keep: e.keep }));
    img.src = e.url;
  }
}
requestAnimationFrame(loop);
