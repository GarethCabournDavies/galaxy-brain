"""Make the "what does it look for?" images for the website (activation maximisation).

For each answer, start from a faint random picture and repeatedly nudge its
pixels to raise the network's raw score for that answer (the logit, before the
softmax turns the scores into percentages). The picture is kept smooth, and it
is shifted and rescaled slightly at every step, so the result shows broad
features the network responds to rather than pixel noise.

Two kinds of image are made:
  <class>-<n>.png   raise the raw score: "what makes it say spiral?"
  <class>-sure.png  raise the percentage after the softmax: "what makes it sure
                    it is spiral and nothing else?" (also pushes other answers down)

Writes src/galaxy_brain/web/assets/dreams/ plus dreams.json, which records
which model made the pictures (a short fingerprint of the ONNX file) and the
network's full answer for each picture, so the page can show those results.
Needs PyTorch (a training install). galaxy-brain-train runs this after
training into the default model folder, so the pictures match the model.

Usage: python -m galaxy_brain.dreams [--model model] [--per-class 3]
"""
import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper
from PIL import Image

from .classes import CLASSES
from .model import GalaxyBrain

log = logging.getLogger("galaxy_brain.dreams")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src" / "galaxy_brain" / "web" / "assets" / "dreams"

# Polynomial fit to matplotlib's inferno colour map, as on the display.
INFERNO = np.array([
    [0.0002189, 0.0016510, -0.0194809], [0.1065134, 0.5639564, 3.9327124],
    [11.6024931, -3.9728540, -15.9423941], [-41.7039961, 17.4363989, 44.3541452],
    [77.1629357, -33.4023589, -81.8073093], [-71.3194282, 32.6260643, 73.2095199],
    [25.1311262, -12.2426690, -23.0703250],
])


def inferno(a):
    a = np.clip(a, 0, 1)[..., None]
    c = np.zeros(a.shape[:-1] + (3,))
    for k in range(6, -1, -1):
        c = c * a + INFERNO[k]
    return (255 * np.clip(c, 0, 1)).astype(np.uint8)


def load_model(model_dir):
    """Rebuild the PyTorch network from the weights stored in the ONNX export."""
    graph = onnx.load(str(model_dir / "galaxy_brain.onnx")).graph
    weights = {i.name.removeprefix("model."): torch.tensor(numpy_helper.to_array(i)) for i in graph.initializer}
    net = GalaxyBrain()
    net.load_state_dict(weights)
    return net.eval()


def blur(x):
    k = torch.tensor([1.0, 2.0, 1.0])
    k = (k[:, None] * k[None, :])
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), (k / k.sum())[None, None])


def dream(net, ci, seed, sure=False, steps=600, ink=0.04):
    """Optimise a 28x28 picture to raise answer ``ci``; returns (picture, the network's answer probabilities)."""
    g = torch.Generator().manual_seed(seed)
    # A 14x14 grid, smoothly enlarged to 28x28, keeps the picture free of pixel noise.
    z = (torch.randn(1, 1, 14, 14, generator=g) * 0.3 - 1.5).requires_grad_()
    opt = torch.optim.Adam([z], lr=0.08)

    def picture(z):
        return blur(blur(F.interpolate(torch.sigmoid(z), size=28, mode="bilinear", align_corners=False)))

    for _ in range(steps):
        x = picture(z)
        # Shift and rescale a little each step, so it works wherever it sits, like a real drawing.
        scale = float(torch.empty(1).uniform_(0.85, 1.15, generator=g))
        shift = tuple(torch.randint(-2, 3, (2,), generator=g).tolist())
        xt = torch.roll(F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False), shift, (2, 3))
        xt = F.interpolate(xt, size=28, mode="bilinear", align_corners=False)
        logits = net(xt)
        score = torch.log_softmax(logits, 1)[0, ci] if sure else logits[0, ci] - 0.5 * (x ** 2).mean() * 28
        loss = -score + ink * x.mean() * 28  # the ink term keeps the picture sparse, like a drawing
        opt.zero_grad()
        loss.backward()
        opt.step()
    x = picture(z).detach()
    return x[0, 0].numpy(), torch.softmax(net(x), 1)[0].tolist()


def save(a, path, size=224):
    Image.fromarray(inferno(a / max(float(a.max()), 1e-6))).resize((size, size), Image.NEAREST).save(path)


def make(model_dir, per_class=3):
    """Write the pictures for every answer of the model in ``model_dir``."""
    torch.manual_seed(0)
    net = load_model(model_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for ci, name in enumerate(CLASSES):
        results[name] = {}
        for n in [*map(str, range(per_class)), "sure"]:
            a, probs = dream(net, ci, seed=0 if n == "sure" else int(n), sure=n == "sure")
            save(a, OUT / f"{name}-{n}.png")
            results[name][n] = [round(q, 4) for q in probs]
        log.info("%s: %s", name, {n: r[ci] for n, r in results[name].items()})
    fingerprint = hashlib.sha256((model_dir / "galaxy_brain.onnx").read_bytes()).hexdigest()[:12]
    (OUT / "dreams.json").write_text(json.dumps({"model": fingerprint, "classes": CLASSES, "results": results}, indent=1))
    log.info("pictures made with model %s", fingerprint)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=ROOT / "model")
    p.add_argument("--per-class", type=int, default=3)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    make(args.model, args.per_class)


if __name__ == "__main__":
    main()
