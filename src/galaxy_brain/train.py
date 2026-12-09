"""Train the network on synthetic sketches plus any collected drawings, then export.

Real drawings come from three places: ``data/drawings/<class>/*.png``
(written by the server's /collect page), ``training_data/traced/<class>/``
(Euclid galaxies traced by scripts/trace_euclid.py) and Quick, Draw! doodles
in ``data/quickdraw/`` (cats, and everyday objects as "other"); 25% of them
are held back, the same ones whatever the seed. Half of those ("choosing")
pick the best of several runs; the other half ("reporting") give the
accuracy figures, which are then not flattered by the choice. Each epoch they are re-augmented with random
rotation, flips, scaling and stroke thickness (galaxies have no "up"; cats only
tilt a little), and roughened with blur, gaps and stray marks. Label smoothing
keeps the network from being 100% sure of galaxies; cats get much less
smoothing so a real cat can pass the 90% needed to announce one.

With --runs N, N networks are trained from different random starts and only
the one with the best choosing score is exported; the others are kept in
data/runs/ for comparison.

Usage: galaxy-brain-train [--epochs N] [--runs N] [--synthetic-per-class N] [--out model/]
"""
import argparse
import json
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
SMOOTHING, CAT_SMOOTHING = 0.15, 0.03
# The held-out drawings are picked with this seed, not the training seed, so
# every run is tested on the same drawings.
SPLIT_SEED = 0
# How much each class counts in a run's score. Ring has only a handful of real
# drawings, and cats are a hidden extra, so they count for half.
SCORE_WEIGHTS = {"elliptical": 1, "spiral": 1, "edge_on": 1, "ring": 0.5, "cat": 0.5, "other": 1}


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


def shake(img, rng, strength=0.04, grid=5):
    """Warp a drawing with a smooth random displacement, like a shaky hand.

    Lines wobble and the shape's proportions drift a little, so one drawing
    stands in for many slightly different, less tidy versions of itself.
    ``strength`` is the typical displacement as a fraction of the image size.
    """
    img = img.convert("L")
    a = torch.from_numpy(np.asarray(img, np.float32))[None, None]
    h, w = a.shape[-2:]
    # Coarse random offsets, smoothly interpolated over the whole image.
    coarse = torch.from_numpy(rng.normal(0, 2 * strength, (1, 2, grid, grid)).astype(np.float32))
    flow = nn.functional.interpolate(coarse, size=(h, w), mode="bicubic", align_corners=True)
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    base = torch.stack([xs, ys], -1)[None]
    out = nn.functional.grid_sample(a, base + flow.permute(0, 2, 3, 1), align_corners=True)
    return Image.fromarray(out[0, 0].clamp(0, 255).numpy().astype(np.uint8))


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
    """Return {class index: [greyscale images]} for drawings saved in class folders.

    Used for drawings from the /collect page (data/drawings/), visitor drawings
    sorted on the /label page (data/visitor_drawings/) and for traced
    Euclid galaxies (training_data/traced/).
    """
    pools = {}
    for idx, name in enumerate(CLASSES):
        for path in sorted((root / name).glob("*.png")):
            grey = to_grey(Image.open(path))
            pools.setdefault(idx, []).append(Image.fromarray((grey * 255).astype(np.uint8)))
    log.info("loaded %d drawings from %s", sum(map(len, pools.values())), root)
    return pools


def load_ambiguous(root):
    """Return {(class a, class b): [images]} for drawings that fit two classes.

    Folders are named ``<a>+<b>`` (e.g. ``training_data/ambiguous/elliptical+ring``).
    These are trained towards a 50/50 answer, so the network shows both bars
    about equally and answers "???" rather than guessing one.
    """
    pools = {}
    for folder in sorted(root.glob("*+*")) if root.exists() else []:
        a, b = folder.name.split("+")
        key = (CLASSES.index(a), CLASSES.index(b))
        for path in sorted(folder.glob("*.png")):
            grey = to_grey(Image.open(path))
            pools.setdefault(key, []).append(Image.fromarray((grey * 255).astype(np.uint8)))
    log.info("loaded %d two-class drawings from %s", sum(map(len, pools.values())), root)
    return pools


# Quick, Draw! categories (Google, CC BY 4.0) used as training data: real
# people's doodles of cats, and of everyday things that are neither galaxies
# nor cats (things children like to draw), which teach the network to answer "???".
QUICKDRAW = {"cat": "cat", **{name: "other" for name in [
    "house", "car", "tree", "fish", "smiley_face", "star", "flower", "bicycle", "tractor", "truck", "train",
    "airplane", "dog", "rabbit", "butterfly", "spider", "snowman", "rainbow", "sun", "ice_cream",
    "face", "dragon"]}}


def load_quickdraw(root, rng, per_category=None):
    """Return {class index: [images]} rendered from Quick, Draw! ndjson strokes.

    Only drawings that Quick, Draw!'s own classifier recognised are used, which
    filters out most wrong or unfinished doodles.
    """
    per_category = per_category or {"cat": 2500}
    pools = {}
    for name, label in QUICKDRAW.items():
        path = root / f"{name}.ndjson"
        if not path.exists():
            continue
        keep = []
        with path.open() as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("recognized"):
                    keep.append(rec["drawing"])
        limit = per_category.get(name, 400)
        for strokes in keep[:limit]:
            img = Image.new("L", (160, 160), 0)
            d = ImageDraw.Draw(img)
            width = int(rng.integers(3, 8))
            for xs, ys in strokes:  # coordinates are already scaled to 0..255
                pts = [(12 + x * 136 / 255, 12 + y * 136 / 255) for x, y in zip(xs, ys)]
                d.line(pts, fill=255, width=width, joint="curve") if len(pts) > 1 else d.point(pts, 255)
            pools.setdefault(CLASSES.index(label), []).append(img)
        log.info("quickdraw %s: %d recognised drawings, using %d as %s", name, len(keep), min(limit, len(keep)), label)
    return pools


def merge(*pools):
    out = {}
    for p in pools:
        for idx, imgs in p.items():
            out.setdefault(idx, []).extend(imgs)
    return out


def split(pools, rng, frac=0.25):
    """Hold back a fraction of every real-drawing pool for validation."""
    train, val = {}, {}
    for idx, imgs in pools.items():
        order = rng.permutation(len(imgs))
        k = int(len(imgs) * frac)
        val[idx] = [imgs[i] for i in order[:k]]
        train[idx] = [imgs[i] for i in order[k:]]
    return train, val


def make_dataset(rng, n_synth, pools, copies, ambiguous=None):
    """Synthetic sketches for every class, plus augmented real drawings.

    Each class gets n_synth synthetic sketches and, if it has real drawings,
    up to twice as many augmented ones (at most `copies` per drawing), so real
    drawings make up most of the data where there are plenty of them.
    Returns images, labels and second labels (-1 unless the drawing is one of
    the ``ambiguous`` two-class drawings, whose target is split 50/50).
    """
    xs, ys, ys2 = [], [], []
    for idx, name in enumerate(CLASSES):
        for _ in range(n_synth):
            img = synth.render(name, rng)
            if rng.random() < 0.5:  # shaky hand, as for the real drawings below
                img = shake(img, rng, rng.uniform(0.02, 0.05))
            xs.append(to_input(roughen(img, rng) if rng.random() < 0.6 else img))
            ys.append(idx)
            ys2.append(-1)
        imgs = pools.get(idx, [])
        for i in rng.integers(0, len(imgs), min(2 * n_synth, len(imgs) * copies)) if imgs else []:
            img = augment(imgs[i], rng, name)
            if rng.random() < 0.8:
                img = shake(img, rng, rng.uniform(0.02, 0.05))
            xs.append(to_input(roughen(img, rng)))
            ys.append(idx)
            ys2.append(-1)
    for (a, b), imgs in (ambiguous or {}).items():
        for i in rng.integers(0, len(imgs), len(imgs) * copies):
            img = augment(imgs[i], rng, CLASSES[a])
            if rng.random() < 0.8:
                img = shake(img, rng, rng.uniform(0.02, 0.05))
            xs.append(to_input(roughen(img, rng)))
            ys.append(a)
            ys2.append(b)
    x = torch.tensor(np.stack(xs))[:, None]
    return x, torch.tensor(ys), torch.tensor(ys2)


def halves(pools):
    """Split each held-out pool into a choosing half and a reporting half."""
    choose = {idx: imgs[::2] for idx, imgs in pools.items()}
    report = {idx: imgs[1::2] for idx, imgs in pools.items()}
    return choose, report


def per_class(model, pools):
    """Accuracy on real drawings for each class that has any."""
    model.eval()
    out = {}
    with torch.no_grad():
        for idx, imgs in pools.items():
            if imgs:
                x, y = real_dataset({idx: imgs})
                out[CLASSES[idx]] = (model(x).argmax(1) == y).float().mean().item()
    return out


def score(acc):
    """Weighted mean of per-class accuracies (see SCORE_WEIGHTS)."""
    w = {c: SCORE_WEIGHTS.get(c, 1) for c in acc}
    return sum(w[c] * a for c, a in acc.items()) / sum(w.values())


def load_real(data_dirs, quickdraw_dir):
    """All real drawings, split into training, choosing and reporting pools."""
    rng = np.random.default_rng(SPLIT_SEED)
    real = merge(*(load_collected(d) for d in data_dirs), load_quickdraw(quickdraw_dir, rng))
    real, held = split(real, rng)
    return (real, *halves(held))


def real_dataset(pools):
    xs, ys = [], []
    for idx, imgs in pools.items():
        for img in imgs:
            xs.append(to_input(img))
            ys.append(idx)
    return torch.tensor(np.stack(xs))[:, None], torch.tensor(ys)


def train(epochs, n_synth, real, real_val, copies, seed, ambiguous=None):
    """Train one network from random start ``seed``; ``real_val`` is checked each epoch."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x_val, y_val, _ = make_dataset(np.random.default_rng(seed + 1), max(50, n_synth // 5), {}, 0)
    x_rval, y_rval = real_dataset(real_val) if any(real_val.values()) else (None, None)
    model = GalaxyBrain()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    # Label smoothing: the target for the right galaxy class is about 0.88,
    # not 1, so the network learns to hedge instead of being 100% sure.
    # Cats get only light smoothing so they can clear the 90% cat rule.
    smooth = torch.tensor([CAT_SMOOTHING if c == "cat" else SMOOTHING for c in CLASSES])

    def loss_fn(logits, y, y2):
        eps = smooth[y][:, None]
        hot = nn.functional.one_hot(y, len(CLASSES)).float()
        two = y2 >= 0  # two-class drawings: half the weight on each class
        hot[two] = 0.5 * hot[two] + 0.5 * nn.functional.one_hot(y2[two], len(CLASSES)).float()
        target = (1 - eps) * hot + eps / len(CLASSES)
        return -(target * logits.log_softmax(1)).sum(1).mean()
    stats = {}
    for epoch in range(epochs):
        # Fresh synthetic samples and augmentations every epoch limit overfitting.
        x, y, y2 = make_dataset(rng, n_synth, real, copies, ambiguous)
        model.train()
        perm = torch.randperm(len(x))
        total = 0.0
        for i in range(0, len(x), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            loss = loss_fn(model(x[b]), y[b], y2[b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            stats["val_accuracy"] = round((model(x_val).argmax(1) == y_val).float().mean().item(), 4)
            if x_rval is not None:
                stats["real_val_accuracy"] = round((model(x_rval).argmax(1) == y_rval).float().mean().item(), 4)
        log.info("epoch %d: loss %.3f, synthetic val %.1f%%, held-out real drawings %s", epoch + 1, total / len(x),
                 100 * stats["val_accuracy"],
                 f"{100 * stats['real_val_accuracy']:.1f}%" if "real_val_accuracy" in stats else "n/a")
    return model, stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--synthetic-per-class", type=int, default=600)
    p.add_argument("--copies", type=int, default=8, help="augmented copies per collected drawing per epoch")
    p.add_argument("--data", type=Path, nargs="*",
                   default=[ROOT / "data" / "drawings", ROOT / "data" / "visitor_drawings",
                            ROOT / "training_data" / "traced"],
                   help="folders of real drawings, one subfolder per class")
    p.add_argument("--quickdraw", type=Path, default=ROOT / "data" / "quickdraw",
                   help="folder of Quick, Draw! <category>.ndjson files")
    p.add_argument("--ambiguous", type=Path, default=ROOT / "training_data" / "ambiguous",
                   help="folders of drawings that fit two classes, named <a>+<b>, trained towards 50/50")
    p.add_argument("--out", type=Path, default=ROOT / "model")
    p.add_argument("--seed", type=int, default=0, help="random start of the first run")
    p.add_argument("--runs", type=int, default=1, help="networks to train; only the best is exported")
    p.add_argument("--box-share", type=float, default=synth.BOX_SHARE,
                   help="fraction of synthetic ??? sketches that are squares or rectangles")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "data" / "runs",
                   help="where the runs that are not chosen are kept")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    synth.BOX_SHARE = args.box_share
    real, choose, report = load_real(args.data, args.quickdraw)
    ambiguous = load_ambiguous(args.ambiguous) if args.ambiguous else {}
    from .export import export
    results = []
    for seed in range(args.seed, args.seed + args.runs):
        log.info("run with seed %d of %d", seed - args.seed + 1, args.runs)
        model, stats = train(args.epochs, args.synthetic_per_class, real, choose, args.copies, seed, ambiguous)
        chose, rep = per_class(model, choose), per_class(model, report)
        stats.update(seed=seed, choosing_score=round(score(chose), 4), report_accuracy={c: round(a, 4) for c, a in rep.items()})
        results.append((score(chose), seed, model, stats))
        if args.runs > 1:
            export(model, args.runs_dir / f"seed-{seed}", extra=stats)
    # Table of every run: choosing score, then reporting accuracy per class.
    classes = list(results[0][3]["report_accuracy"])
    log.info("seed  score  " + "  ".join(f"{c[:10]:>10}" for c in classes))
    for sc, seed, _, st in sorted(results, key=lambda r: -r[0]):
        log.info("%4d  %4.1f%%  " % (seed, 100 * sc) + "  ".join(f"{100 * st['report_accuracy'][c]:9.0f}%" for c in classes))
    _, best_seed, model, stats = max(results, key=lambda r: r[0])
    log.info("keeping seed %d", best_seed)
    export(model, args.out, extra=stats)
    if args.out.resolve() == (ROOT / "model").resolve():
        # The website's "what does it look for?" pictures must match the shipped model.
        from .dreams import make
        log.info("remaking the website's activation-maximisation pictures")
        make(args.out)


if __name__ == "__main__":
    main()
