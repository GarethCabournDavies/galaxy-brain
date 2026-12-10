"""Exhibit server: serves the draw and display pages and runs the network.

Pages:
  /          touchscreen drawing page
  /display   big-screen neural network animation
  /play      one-window version: draw and watch on the same screen, with
             the network running in the browser (also the static web build)
  /collect   labelled drawing collection for training (only with --collect)
  /label     sort saved visitor drawings into classes

The pages talk over one WebSocket hub (/ws). A drawing submitted from the
touchscreen is classified and queued; the display plays queued drawings one
at a time, each tablet showing its place in the queue, and a tablet unlocks
when its own drawing has finished playing (or a timeout passes). Any number
of drawing tablets can be connected.
"""
import argparse
import asyncio
import json
import logging
import os
import time
import uuid
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import synth
from .classes import CLASSES, GALAXY_CLASSES, OTHER, RULES, decide
from .layers import LAYER_NAMES
from .preprocess import decode_data_url, to_input

log = logging.getLogger("galaxy_brain.server")
ROOT = Path(__file__).resolve().parents[2]
WEB = Path(__file__).resolve().parent / "web"
BUSY_TIMEOUT = 25.0  # seconds before the touchscreen unlocks if no display replies


class Classifier:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.session = ort.InferenceSession(str(model_dir / "galaxy_brain.onnx"), providers=["CPUExecutionProvider"])
        self.meta = json.loads((model_dir / "meta.json").read_text())
        log.info("loaded model from %s", model_dir)

    def __call__(self, grid):
        conv1, conv2, *dense, logits = self.session.run(LAYER_NAMES, {"input": grid[None, None].astype(np.float32)})
        z = logits[0] - logits[0].max()
        probs = np.exp(z) / np.exp(z).sum()

        def norm(a):
            # Scale each layer to 0..1 so its brightest unit glows fully on screen.
            m = float(a.max())
            return np.round(a / m if m > 0 else a, 3).tolist()

        return {
            "input": np.round(grid, 3).tolist(),
            "conv1": norm(conv1[0]),
            "conv2": norm(conv2[0]),
            "dense": [norm(d[0]) for d in dense],
            "probs": np.round(probs, 4).tolist(),
            "classes": self.meta["classes"],
            **dict(zip(("prediction", "certainty"), decide(probs.tolist(), self.meta["classes"],
                                                          self.meta.get("rules", RULES)))),
        }


SOUND_KINDS = {"plink", "bloop", "rise"}  # see web/js/sounds.js


class Hub:
    """Connected pages, and a first-come-first-served queue of drawings.

    Any number of drawing tablets can submit. The display plays one drawing
    at a time; the rest wait in order. Each tablet is told when its drawing
    is playing ("watch the big screen") or how many drawings are ahead of it,
    and unlocks when its own drawing has finished playing. A tablet can have
    one drawing queued at a time.
    """

    def __init__(self):
        self.clients = {}  # websocket -> role
        self.queue = []  # [(tablet websocket, result)] waiting to play
        self.playing = None  # (tablet websocket, result) on screen now
        self.run_id = 0  # increases each time a drawing starts playing

    def has_display(self):
        return any(r == "display" for r in self.clients.values())

    def waiting(self, ws):
        return any(t is ws for t, _ in self.queue) or (self.playing is not None and self.playing[0] is ws)

    async def send(self, role, message):
        for ws, r in list(self.clients.items()):
            if r == role:
                await self.send_to(ws, message)

    async def send_to(self, ws, message):
        try:
            await ws.send_json(message)
        except Exception as exc:  # client vanished mid-send
            log.debug("dropping client after failed send: %r", exc)
            self.clients.pop(ws, None)

    async def submit(self, ws, result):
        log.debug("queueing a drawing: %d waiting, one playing: %s", len(self.queue), self.playing is not None)
        if not self.has_display():
            # Nothing to show it on: unlock straight away.
            await self.send_to(ws, {"type": "state", "busy": False})
            return
        self.queue.append((ws, result))
        if self.playing is None:
            await self.play_next()
        else:
            await self.tell_positions()

    async def play_next(self):
        self.playing = self.queue.pop(0) if self.queue else None
        if self.playing is None:
            return
        self.run_id += 1
        run = self.run_id
        tablet, result = self.playing
        log.debug("playing next drawing; %d still waiting", len(self.queue))
        await self.send("display", {"type": "result", "waiting": len(self.queue), **result})
        await self.send_to(tablet, {"type": "state", "busy": True})
        await self.tell_positions()
        # If the display never reports back (closed, crashed), move on anyway.
        asyncio.get_running_loop().call_later(BUSY_TIMEOUT, lambda: asyncio.ensure_future(self.finish(run)))

    async def finish(self, run=None):
        """The drawing on screen has finished: unlock its tablet, play the next."""
        if self.playing is None or (run is not None and run != self.run_id):
            return
        tablet, _ = self.playing
        self.playing = None
        await self.send_to(tablet, {"type": "state", "busy": False})
        await self.play_next()

    async def clear_screen(self):
        """Staff: wipe the display and its history, then play the next drawing."""
        log.debug("clearing the display; %d drawings still waiting", len(self.queue))
        await self.send("display", {"type": "clear"})
        await self.finish()

    async def tell_positions(self):
        for i, (tablet, _) in enumerate(self.queue):
            await self.send_to(tablet, {"type": "queue", "ahead": i + 1})

    async def drop(self, ws):
        """Forget a page that disconnected, including any drawing it queued."""
        self.clients.pop(ws, None)
        self.queue = [(t, r) for t, r in self.queue if t is not ws]
        if self.playing is not None and self.playing[0] is ws:
            self.playing = (None, self.playing[1])  # let it finish playing; nobody to unlock
        if self.queue:
            await self.tell_positions()


def list_galaxy_images(url_prefix="static/assets/galaxies"):
    """List real galaxy photos per class with their credit lines."""
    root = WEB / "assets" / "galaxies"
    credits_path = root / "credits.json"
    credits = json.loads(credits_path.read_text()) if credits_path.exists() else {}
    out = {}
    for path in sorted(root.glob("*/*.jpg")):
        rel = f"{path.parent.name}/{path.name}"
        out.setdefault(path.parent.name, []).append({
            "url": f"{url_prefix}/{rel}",
            "credit": credits.get(rel, {}).get("credit", ""),
            "weight": credits.get(rel, {}).get("weight", 1),
            "focus": credits.get(rel, {}).get("focus", [0.5, 0.5]),
            "keep": credits.get(rel, {}).get("keep"),
        })
    return out


class Sample(BaseModel):
    label: str
    image: str


def create_app(model_dir, collect_dir=None, visitor_log=None, label_dir=None, labelled_dir=None):
    app = FastAPI(title="Galaxy Brain")

    @app.middleware("http")
    async def revalidate(request, call_next):
        # Browsers must re-check pages and scripts on every load, so a
        # `git pull` and restart on the Pi takes effect without clearing caches.
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-cache"
        return response
    clf = Classifier(model_dir)
    hub = Hub()
    rng = np.random.default_rng()

    page = lambda name: (lambda: FileResponse(WEB / name))  # noqa: E731
    app.get("/")(page("draw.html"))
    app.get("/display")(page("display.html"))
    app.get("/play")(page("play.html"))
    app.mount("/static", StaticFiles(directory=WEB), name="static")
    # The one-window play page runs this same model in the browser.
    app.mount("/model", StaticFiles(directory=Path(model_dir)), name="model")

    @app.get("/collect")
    def collect_page():
        if collect_dir is None:
            raise HTTPException(404, "collection disabled; start the server with --collect")
        return FileResponse(WEB / "collect.html")

    saved = []  # paths saved this session, newest last, so the page can undo
    last_saved = {}  # tablet websocket -> (its latest saved visitor drawing, what the network said)

    def counts():
        root = Path(collect_dir)
        return {c: len(list((root / c).glob("*.png"))) for c in CLASSES}

    @app.post("/api/collect")
    def collect(sample: Sample):
        if collect_dir is None or sample.label not in CLASSES:
            raise HTTPException(400, "collection disabled or unknown label")
        out = Path(collect_dir) / sample.label
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
        decode_data_url(sample.image).save(path)
        saved.append(path)
        log.info("collected %s", path)
        return {"saved": True, "count": len(list(out.glob("*.png"))), "counts": counts()}

    @app.get("/api/collect/counts")
    def collect_counts():
        if collect_dir is None:
            raise HTTPException(404, "collection disabled")
        return counts()

    @app.post("/api/collect/undo")
    def collect_undo():
        """Delete the most recent drawing saved in this session."""
        if collect_dir is None or not saved:
            raise HTTPException(400, "nothing to undo")
        path = saved.pop()
        path.unlink(missing_ok=True)
        log.info("removed %s", path)
        return {"removed": path.parent.name, "counts": counts()}

    # --- sorting saved visitor drawings ------------------------------------
    # Drawings saved with --log-visitors are sorted by a person into
    # labelled_dir/<class>/ (or _unclear/), which train.py reads as real
    # drawings. Each move is remembered so the page can undo it.
    LABELS = CLASSES + ["_unclear"]
    moves = []  # (from path, to path), newest last

    def unsorted():
        return sorted(p.name for p in Path(label_dir).glob("*.png"))

    def sorted_counts():
        return {c: len(list((Path(labelled_dir) / c).glob("*.png"))) for c in LABELS}

    @app.get("/label")
    def label_page():
        if label_dir is None:
            raise HTTPException(404, "labelling disabled; start the server with --label DIR")
        return FileResponse(WEB / "label.html")

    @app.get("/api/label/next")
    def label_next():
        if label_dir is None:
            raise HTTPException(404, "labelling disabled")
        names = unsorted()
        note = Path(label_dir) / Path(names[0]).with_suffix(".json") if names else None
        visitor = json.loads(note.read_text()).get("visitor") if note and note.exists() else None
        return {"name": names[0] if names else None, "visitor": visitor, "left": len(names),
                "counts": sorted_counts(), "classes": CLASSES, "info": clf.meta["info"]}

    @app.get("/api/label/image/{name}")
    def label_image(name: str):
        path = Path(label_dir) / Path(name).name
        if label_dir is None or not path.exists():
            raise HTTPException(404, "no such drawing")
        return FileResponse(path)

    class Label(BaseModel):
        name: str
        label: str

    @app.post("/api/label")
    def label_save(item: Label):
        src = Path(label_dir or ".") / Path(item.name).name
        if label_dir is None or item.label not in LABELS or not src.exists():
            raise HTTPException(400, "labelling disabled, unknown label or missing drawing")
        out = Path(labelled_dir) / item.label
        out.mkdir(parents=True, exist_ok=True)
        dst = out / src.name
        src.rename(dst)
        if src.with_suffix(".json").exists():  # the visitor's suggestion goes with it
            src.with_suffix(".json").rename(dst.with_suffix(".json"))
        moves.append((src, dst))
        log.info("labelled %s as %s", src.name, item.label)
        return label_next()

    @app.post("/api/label/undo")
    def label_undo():
        if label_dir is None or not moves:
            raise HTTPException(400, "nothing to undo")
        src, dst = moves.pop()
        dst.rename(src)
        if dst.with_suffix(".json").exists():
            dst.with_suffix(".json").rename(src.with_suffix(".json"))
        log.info("unlabelled %s", src.name)
        return label_next()

    @app.get("/api/meta")
    def meta():
        return clf.meta

    @app.get("/api/galaxy-images")
    def galaxy_images():
        return list_galaxy_images()

    @app.get("/api/demo")
    def demo():
        """Classify a random synthetic sketch, for the display's attract mode."""
        label = GALAXY_CLASSES[rng.integers(len(GALAXY_CLASSES))]
        return clf(to_input(synth.render(label, rng)))

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket, role: str = "draw"):
        await ws.accept()
        hub.clients[ws] = role
        log.info("%s connected (%d clients)", role, len(hub.clients))
        if role == "draw":
            await ws.send_json({"type": "state", "busy": False})
        try:
            while True:
                msg = await ws.receive_json()
                if msg.get("type") == "submit" and role == "draw" and not hub.waiting(ws):
                    img = decode_data_url(msg["image"])
                    result = clf(to_input(img))
                    log.info("classified drawing as %s (%.0f%%)", result["prediction"], 100 * max(result["probs"]))
                    if visitor_log:
                        Path(visitor_log).mkdir(parents=True, exist_ok=True)
                        path = Path(visitor_log) / f"{int(time.time())}_{result['prediction']}.png"
                        img.save(path)
                        last_saved[ws] = (path, result["prediction"])
                    await hub.submit(ws, result)
                elif msg.get("type") == "focus" and role == "draw":
                    # A tablet picked a network stage to explain on the display.
                    stage = msg.get("stage")
                    await hub.send("display", {"type": "focus", "stage": stage if isinstance(stage, int) else None})
                elif msg.get("type") == "correction" and role == "draw":
                    # "Wrong answer?": what the visitor meant to draw. Kept as a
                    # suggestion beside the saved drawing for staff to confirm on
                    # /label; it is not a training label until then.
                    label = msg.get("label")
                    if label in GALAXY_CLASSES + [OTHER] and ws in last_saved:
                        path, said = last_saved[ws]
                        path.with_suffix(".json").write_text(json.dumps({"network": said, "visitor": label}))
                        log.info("visitor says %s was meant to be %s", path.name, label)
                    else:
                        log.info("visitor correction %r not saved (drawings are not being kept)", label)
                elif msg.get("type") == "demo" and role == "draw":
                    await hub.send("display", {"type": "demo"})  # staff menu: play a demo now
                elif msg.get("type") == "clear" and role == "draw":
                    await hub.clear_screen()  # staff menu: remove rude drawings from the display
                elif msg.get("type") == "sound" and role == "display":
                    # /display?sound=draw: the drawing window plays the display's sounds.
                    kind, args = msg.get("kind"), msg.get("args")
                    if kind in SOUND_KINDS and isinstance(args, list) and all(isinstance(a, (int, float)) for a in args[:3]):
                        await hub.send("draw", {"type": "sound", "kind": kind, "args": args[:3]})
                elif msg.get("type") == "done" and role == "display":
                    await hub.finish()
        except WebSocketDisconnect:
            pass
        finally:
            last_saved.pop(ws, None)
            await hub.drop(ws)
            log.info("%s disconnected", role)

    return app


def main(argv=None):
    p = argparse.ArgumentParser(description="Run the Galaxy Brain exhibit server.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    p.add_argument("--model", type=Path, default=ROOT / "model")
    p.add_argument("--collect", action="store_true", help="enable the /collect training-data page")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "drawings")
    visitor_log = ROOT / "data" / "visitor_log"
    p.add_argument("--log-visitors", type=Path, default=visitor_log, metavar="DIR",
                   help="save visitor drawings here (default %(default)s; put up the consent sign)")
    p.add_argument("--no-log-visitors", dest="log_visitors", action="store_const", const=None,
                   help="do not save visitor drawings")
    p.add_argument("--label", type=Path, default=visitor_log, metavar="DIR",
                   help="sort the saved visitor drawings in DIR on the /label page (default %(default)s)")
    p.add_argument("--labelled", type=Path, default=ROOT / "data" / "visitor_drawings",
                   help="where /label puts sorted drawings, one subfolder per class")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(name)s %(message)s")
    import uvicorn
    app = create_app(args.model, args.data if args.collect else None, args.log_visitors, args.label, args.labelled)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
