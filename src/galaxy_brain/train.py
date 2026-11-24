"""Train the network on synthetic sketches plus any collected drawings, then export.

Collected drawings live in ``data/drawings/<class>/*.png`` (written by the
server's /collect page). Each epoch they are re-augmented with random
rotation, flips, scaling and stroke thickness (galaxies have no "up"; cats only
tilt a little), and roughened with blur, gaps and stray marks. Label smoothing
keeps the network from being 100% sure of anything.

Usage: galaxy-brain-train [--epochs N] [--synthetic-per-class N] [--out model/]
"""
import argparse
import logging
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from torch import nn

from . import synth
from .classes import CLASSES
from .synth import MAX_TILT
from .model import GalaxyBrain
from .preprocess import to_grey, to_input

log = logging.getLogger("galaxy_brain.train")
ROOT = Path(__file__).resolve().parents[2]


def augment(img, rng, label=None):
    """Random rotation, flip, scale and stroke thickness for a greyscale drawing.

    Galaxies are rotated freely; upright classes (cats) only get small tilts.
    """
    img = img.convert("L")
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    tilt = math.degrees(MAX_TILT.get(label, math.pi))
    img = img.rotate(rng.uniform(-tilt, tilt), resample=Image.BILINEAR, expand=True)
    w, h = img.size
    sx, sy = rng.uniform(0.8, 1.2, 2)
    img = img.resize((max(8, int(w * sx)), max(8, int(h * sy))), Image.BILINEAR)
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.MaxFilter(int(rng.choice([3, 5]))))
    return img


def roughen(img, rng):
    """Make a drawing messier: blur, gaps in strokes and stray specks.

    Visitors draw far less tidily than the synthetic sketches; training on
    messier versions stops the network being confidently wrong on them.
    """
    img = img.convert("L")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    for _ in range(rng.integers(0, 4)):  # gaps where the finger lifted
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(0.03, 0.08) * w
        draw.ellipse((x - r, y - r, x + r, y + r), fill=0)
    for _ in range(rng.integers(0, 3)):  # stray specks and short marks
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        draw.line([(x, y), (x + rng.normal(0, 0.05 * w), y + rng.normal(0, 0.05 * h))], fill=255,
                  width=int(rng.integers(2, 6)))
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 2.0)))
    return img


def load_collected(root):
    """Return a list of (greyscale image, class index) for collected drawings."""
    items = []
    for idx, name in enumerate(CLASSES):
        for path in sorted((root / name).glob("*.png")):
            grey = to_grey(Image.open(path))
            items.append((Image.fromarray((grey * 255).astype(np.uint8)), idx))
    log.info("loaded %d collected drawings from %s", len(items), root)
    return items


def make_dataset(rng, n_synth, collected, copies):
    xs, ys = [], []
    for idx, name in enumerate(CLASSES):
        for _ in range(n_synth):
            img = synth.render(name, rng)
            xs.append(to_input(roughen(img, rng) if rng.random() < 0.6 else img))
            ys.append(idx)
    for img, idx in collected:
        for _ in range(copies):
            xs.append(to_input(roughen(augment(img, rng, CLASSES[idx]), rng)))
            ys.append(idx)
    x = torch.tensor(np.stack(xs))[:, None]
    return x, torch.tensor(ys)


def train(epochs, n_synth, data_dir, copies, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    collected = load_collected(data_dir)
    x_val, y_val = make_dataset(np.random.default_rng(seed + 1), max(50, n_synth // 5), [], 0)
    model = GalaxyBrain()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    # Label smoothing: the target for the right class is 0.85, not 1, so the
    # network learns to hedge instead of being 100% sure of everything.
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.15)
    for epoch in range(epochs):
        # Fresh synthetic samples and augmentations every epoch limit overfitting.
        x, y = make_dataset(rng, n_synth, collected, copies)
        model.train()
        perm = torch.randperm(len(x))
        total = 0.0
        for i in range(0, len(x), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            loss = loss_fn(model(x[b]), y[b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            acc = (model(x_val).argmax(1) == y_val).float().mean().item()
        log.info("epoch %d: loss %.3f, synthetic val acc %.1f%%", epoch + 1, total / len(x), 100 * acc)
    return model, acc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--synthetic-per-class", type=int, default=600)
    p.add_argument("--copies", type=int, default=8, help="augmented copies per collected drawing per epoch")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "drawings")
    p.add_argument("--out", type=Path, default=ROOT / "model")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    model, acc = train(args.epochs, args.synthetic_per_class, args.data, args.copies, args.seed)
    from .export import export
    export(model, args.out, extra={"val_accuracy": round(acc, 4)})


if __name__ == "__main__":
    main()
