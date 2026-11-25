// Shared drawing surface for the draw and collect pages: thick round strokes on
// a transparent canvas, exported as a PNG data URL (ink lives in the alpha channel).
// The visible strokes glow; a hidden copy without glow is what gets exported, so
// the network sees clean lines like the ones it was trained on.
export class Sketchpad {
  constructor(canvas, { onStroke } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.clean = document.createElement("canvas");
    this.cleanCtx = this.clean.getContext("2d");
    this.onStroke = onStroke || (() => {});
    this.drawing = false;
    this.empty = true;
    this.enabled = true;
    new ResizeObserver(() => this.resize()).observe(canvas);
    canvas.addEventListener("pointerdown", (e) => this.start(e));
    canvas.addEventListener("pointermove", (e) => this.move(e));
    for (const ev of ["pointerup", "pointercancel", "pointerleave"]) canvas.addEventListener(ev, () => this.end());
  }
  resize() {
    const r = this.canvas.getBoundingClientRect();
    const snapshot = this.empty ? null : this.canvas.toDataURL();
    const cleanSnapshot = this.empty ? null : this.clean.toDataURL();
    this.canvas.width = this.clean.width = r.width * devicePixelRatio;
    this.canvas.height = this.clean.height = r.height * devicePixelRatio;
    this.brush = Math.max(10, Math.min(r.width, r.height) * 0.03) * devicePixelRatio;
    if (snapshot) {
      const img = new Image();
      img.onload = () => this.ctx.drawImage(img, 0, 0, this.canvas.width, this.canvas.height);
      img.src = snapshot;
      const cimg = new Image();
      cimg.onload = () => this.cleanCtx.drawImage(cimg, 0, 0, this.clean.width, this.clean.height);
      cimg.src = cleanSnapshot;
    }
  }
  point(e) {
    const r = this.canvas.getBoundingClientRect();
    return [(e.clientX - r.left) * devicePixelRatio, (e.clientY - r.top) * devicePixelRatio];
  }
  start(e) {
    if (!this.enabled) return;
    this.canvas.setPointerCapture(e.pointerId);
    this.drawing = true;
    this.last = this.point(e);
    this.line(this.last, this.last);
  }
  move(e) {
    if (!this.drawing) return;
    const p = this.point(e);
    this.line(this.last, p);
    this.last = p;
  }
  end() {
    if (!this.drawing) return;
    this.drawing = false;
    this.empty = false;
    this.onStroke();
  }
  line([x0, y0], [x1, y1]) {
    const c = this.ctx;
    c.strokeStyle = "#ffffff";
    c.shadowColor = "#fcb045";
    c.shadowBlur = this.brush * 0.6;
    c.lineWidth = this.brush;
    c.lineCap = c.lineJoin = "round";
    c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke();
    const k = this.cleanCtx;
    k.strokeStyle = "#ffffff";
    k.lineWidth = this.brush;
    k.lineCap = k.lineJoin = "round";
    k.beginPath(); k.moveTo(x0, y0); k.lineTo(x1, y1); k.stroke();
  }
  clear() {
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this.cleanCtx.clearRect(0, 0, this.clean.width, this.clean.height);
    this.empty = true;
  }
  dataURL() { return this.clean.toDataURL("image/png"); }
}

import { STATIC } from "./source.js";

// Link between the draw and display pages. With the exhibit server it is a
// WebSocket that reconnects forever, so pages survive server restarts. In the
// static web build there is no server, so windows of the same browser talk
// over a BroadcastChannel instead.
export function connect(role, onMessage) {
  if (STATIC) {
    const channel = new BroadcastChannel("galaxy-brain");
    channel.onmessage = (e) => { if (e.data.from !== role) onMessage(e.data); };
    return { send: (msg) => (channel.postMessage({ ...msg, from: role }), true) };
  }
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
