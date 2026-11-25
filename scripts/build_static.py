"""Build the static web version of Galaxy Brain (for GitHub Pages or any web host).

The static site is the one-window play page: draw a galaxy and watch the
network on the same screen. The network runs in the visitor's browser with
ONNX Runtime Web, so no server is needed.

Output (default ``site/``):
  index.html                 the play page in static mode
  draw.html, display.html    two-window kiosk version (windows of one browser)
  static/                    styles, scripts, logos and Euclid galaxy images
  static/data/meta.json      class names, display text and network wiring
  static/data/galaxy-images.json
  static/data/demos.json     pre-computed runs for the idle demo loop
  model/galaxy_brain.onnx    the trained network

Usage: python scripts/build_static.py [--out site] [--demos 12]
Preview: python -m http.server -d site 8124
"""
import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np

from galaxy_brain import synth
from galaxy_brain.classes import GALAXY_CLASSES
from galaxy_brain.preprocess import to_input
from galaxy_brain.server import WEB, Classifier, list_galaxy_images

log = logging.getLogger("build_static")
ROOT = Path(__file__).resolve().parents[1]


def build(out, model_dir, n_demos, seed=0):
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(WEB, out / "static", ignore=shutil.ignore_patterns("*.html", "README.md", "credits.json"))
    # The one-window page is the front page; draw.html and display.html are the
    # two-window kiosk version, linked within one browser.
    for src, dest in (("play.html", "index.html"), ("draw.html", "draw.html"), ("display.html", "display.html")):
        page = (WEB / src).read_text()
        (out / dest).write_text(page.replace('data-mode="server"', 'data-mode="static"', 1))
    (out / "model").mkdir()
    shutil.copy(model_dir / "galaxy_brain.onnx", out / "model")
    data = out / "static" / "data"
    data.mkdir()
    shutil.copy(model_dir / "meta.json", data / "meta.json")
    (data / "galaxy-images.json").write_text(json.dumps(list_galaxy_images()))
    clf = Classifier(model_dir)
    rng = np.random.default_rng(seed)
    demos = [clf(to_input(synth.render(GALAXY_CLASSES[i % len(GALAXY_CLASSES)], rng))) for i in range(n_demos)]
    (data / "demos.json").write_text(json.dumps(demos, separators=(",", ":")))
    (out / ".nojekyll").write_text("")  # serve files as-is on GitHub Pages
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    log.info("built %s (%d demos, %.1f MB)", out, n_demos, size / 1e6)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "site")
    p.add_argument("--model", type=Path, default=ROOT / "model")
    p.add_argument("--demos", type=int, default=12)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build(args.out, args.model, args.demos)


if __name__ == "__main__":
    main()
