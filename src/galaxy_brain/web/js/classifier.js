// In-browser version of the server's classifier: the same preprocessing as
// galaxy_brain/preprocess.py and the same ONNX model, run with ONNX Runtime Web
// (loaded as the global `ort` by the page). Drawings never leave the browser.
const SIZE = 28;
const MARGIN = 0.12;
const INK_THRESHOLD = 0.1;
const LAYERS = ["conv1", "conv2", "dense1", "dense2", "dense3", "dense4", "logits"];

let session = null;
export async function loadModel(url = "model/galaxy_brain.onnx") {
  session = session || (await ort.InferenceSession.create(url, { executionProviders: ["wasm"] }));
  return session;
}

// Crop to the ink, pad to a square, shrink to SIZE x SIZE, scale to 0..1.
// Ink is read from the alpha channel of a transparent canvas.
export function toInput(canvas) {
  const { width: w, height: h } = canvas;
  const alpha = canvas.getContext("2d").getImageData(0, 0, w, h).data;
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (alpha[4 * (y * w + x) + 3] / 255 > INK_THRESHOLD) {
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
  }
  if (x1 < 0) return Array.from({ length: SIZE }, () => new Array(SIZE).fill(0));
  const cw = x1 - x0 + 1, ch = y1 - y0 + 1;
  const side = Math.floor(Math.max(cw, ch) / (1 - 2 * MARGIN)) + 1;
  // Grey ink on black in a square canvas, centred like the Python version.
  let sq = document.createElement("canvas");
  sq.width = sq.height = side;
  const sctx = sq.getContext("2d");
  const img = sctx.createImageData(side, side);
  const ox = Math.floor((side - cw) / 2), oy = Math.floor((side - ch) / 2);
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
    const a = alpha[4 * ((y + y0) * w + (x + x0)) + 3];
    img.data.set([a, a, a, 255], 4 * ((y + oy) * side + (x + ox)));
  }
  for (let i = 3; i < img.data.length; i += 4) img.data[i] = 255;
  sctx.putImageData(img, 0, 0);
  // Halve repeatedly before the final resize: a cheap stand-in for the
  // Lanczos filter Python uses, so thin lines don't vanish.
  while (sq.width / 2 > SIZE) {
    const half = document.createElement("canvas");
    half.width = half.height = Math.floor(sq.width / 2);
    const hctx = half.getContext("2d");
    hctx.imageSmoothingQuality = "high";
    hctx.drawImage(sq, 0, 0, half.width, half.height);
    sq = half;
  }
  const out = document.createElement("canvas");
  out.width = out.height = SIZE;
  const octx = out.getContext("2d");
  octx.imageSmoothingQuality = "high";
  octx.drawImage(sq, 0, 0, SIZE, SIZE);
  const px = octx.getImageData(0, 0, SIZE, SIZE).data;
  const grid = Array.from({ length: SIZE }, (_, y) => Array.from({ length: SIZE }, (_, x) => px[4 * (y * SIZE + x)] / 255));
  const peak = Math.max(...grid.flat());
  return peak > 0 ? grid.map((row) => row.map((v) => v / peak)) : grid;
}

const round3 = (v) => Math.round(v * 1000) / 1000;
function reshape(data, dims) {
  // Turn a flat tensor (batch dimension dropped) into nested arrays.
  if (dims.length === 1) return Array.from(data, round3);
  const step = data.length / dims[0];
  return Array.from({ length: dims[0] }, (_, i) => reshape(data.subarray(i * step, (i + 1) * step), dims.slice(1)));
}
function normalise(arr) {
  // Scale a layer to 0..1 so its brightest unit glows fully on screen.
  const m = Math.max(...arr.flat(Infinity));
  const f = (a) => (Array.isArray(a) ? a.map(f) : round3(m > 0 ? a / m : a));
  return f(arr);
}

// Same answer rule as galaxy_brain.classes.decide: returns [label, certainty].
function decide(probs, meta) {
  const R = meta.rules, p = Object.fromEntries(meta.classes.map((c, i) => [c, probs[i]]));
  if ((p.cat || 0) >= R.cat) return ["cat", "sure"];
  const galaxies = meta.classes.filter((c) => !meta.hidden.includes(c) && c !== meta.other);
  const best = galaxies.reduce((a, b) => (p[b] > p[a] ? b : a));
  if (p[meta.other] >= R.probably && p[meta.other] > p[best]) return [meta.other, "unknown"];
  const runnerUp = Math.max(...[...galaxies, meta.other].filter((c) => c !== best).map((c) => p[c]));
  if (p[best] >= R.sure) return [best, "sure"];
  if (p[best] >= R.probably) return [best, "probably"];
  if (p[best] >= R.lean && p[best] - runnerUp >= R.lead) return [best, "leaning"];
  // Two close galaxy shapes that together are likely: "either" of them.
  const second = galaxies.filter((c) => c !== best).reduce((a, b) => (p[b] > p[a] ? b : a));
  if (p[best] >= R.lean && p[best] + p[second] >= (R.pair ?? 1.1)) return [best, "either"];
  return [meta.other, "unknown"];
}

export async function classify(grid, meta) {
  await loadModel();
  const input = new ort.Tensor("float32", Float32Array.from(grid.flat()), [1, 1, SIZE, SIZE]);
  const out = await session.run({ input });
  const layer = (name) => reshape(out[name].data, out[name].dims.slice(1));
  const logits = Array.from(out.logits.data);
  const top = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(z - top));
  const sum = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map((e) => Math.round((e / sum) * 10000) / 10000);
  const [prediction, certainty] = decide(probs, meta);
  return {
    input: grid.map((row) => row.map(round3)),
    conv1: normalise(layer("conv1")),
    conv2: normalise(layer("conv2")),
    dense: LAYERS.slice(2, 6).map((n) => normalise(layer(n))),
    probs,
    classes: meta.classes,
    prediction,
    certainty,
  };
}
