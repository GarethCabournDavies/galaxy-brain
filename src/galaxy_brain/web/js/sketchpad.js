// Shared drawing surface for the draw and collect pages: thick round strokes on
// a transparent canvas, exported as a PNG data URL (ink lives in the alpha channel).
// The visible strokes glow; a hidden copy without glow is what gets exported, so
// the network sees clean lines like the ones it was trained on.
export class Sketchpad {
  // Strokes are kept as lists of points (fractions of the canvas size), so the
  // drawing survives resizes and the last stroke can be undone.
  constructor(canvas, { onStroke } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.clean = document.createElement("canvas");
    this.cleanCtx = this.clean.getContext("2d");
    this.onStroke = onStroke || (() => {});
    this.strokes = [];
    this.drawing = false;
    this.enabled = true;
    new ResizeObserver(() => this.resize()).observe(canvas);
    canvas.addEventListener("pointerdown", (e) => this.start(e));
    canvas.addEventListener("pointermove", (e) => this.move(e));
    for (const ev of ["pointerup", "pointercancel", "pointerleave"]) canvas.addEventListener(ev, () => this.end());
  }
  get empty() { return this.strokes.length === 0; }
  resize() {
    const r = this.canvas.getBoundingClientRect();
    this.canvas.width = this.clean.width = r.width * devicePixelRatio;
    this.canvas.height = this.clean.height = r.height * devicePixelRatio;
    this.brush = Math.max(10, Math.min(r.width, r.height) * 0.03) * devicePixelRatio;
    this.redraw();
  }
  point(e) {
    const r = this.canvas.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
  }
  start(e) {
    if (!this.enabled) return;
    this.canvas.setPointerCapture(e.pointerId);
    this.drawing = true;
    const p = this.point(e);
    this.strokes.push([p]);
    this.line(p, p);
  }
  move(e) {
    if (!this.drawing) return;
    const stroke = this.strokes[this.strokes.length - 1], p = this.point(e);
    this.line(stroke[stroke.length - 1], p);
    stroke.push(p);
  }
  end() {
    if (!this.drawing) return;
    this.drawing = false;
    this.onStroke();
  }
  line([x0, y0], [x1, y1]) {
    const w = this.canvas.width, h = this.canvas.height;
    for (const [c, glow] of [[this.ctx, true], [this.cleanCtx, false]]) {
      c.strokeStyle = "#ffffff";
      c.shadowColor = "#fcb045";
      c.shadowBlur = glow ? this.brush * 0.6 : 0;
      c.lineWidth = this.brush;
      c.lineCap = c.lineJoin = "round";
      c.beginPath(); c.moveTo(x0 * w, y0 * h); c.lineTo(x1 * w, y1 * h); c.stroke();
    }
  }
  redraw() {
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this.cleanCtx.clearRect(0, 0, this.clean.width, this.clean.height);
    for (const stroke of this.strokes) {
      this.line(stroke[0], stroke[0]);
      for (let i = 1; i < stroke.length; i++) this.line(stroke[i - 1], stroke[i]);
    }
  }
  undo() { this.strokes.pop(); this.redraw(); }
  clear() { this.strokes = []; this.redraw(); }
  dataURL() { return this.clean.toDataURL("image/png"); }
}

// WebSocket that reconnects forever, so pages survive server restarts at events.
export function connect(role, onMessage) {
  const api = { send: () => false };
  const open = () => {
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws?role=${role}`);
    ws.onmessage = (e) => onMessage(JSON.parse(e.data));
    ws.onclose = () => setTimeout(open, 1500);
    api.send = (msg) => ws.readyState === 1 && (ws.send(JSON.stringify(msg)), true);
  };
  open();
  return api;
}
