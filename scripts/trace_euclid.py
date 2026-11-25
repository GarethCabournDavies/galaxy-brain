"""Make crude line drawings of real Euclid DR1 galaxies, for training.

Galaxies are chosen with the DR1 Zoobot morphology catalogue (see
fetch_euclid.py), so every drawing is labelled by Zoobot rather than by a
visitor. For each galaxy we cut out its VIS image and trace it the way a
person sketching from the photo might:

- the outline of the galaxy (an outer contour of constant brightness),
- an inner contour around the bright centre,
- any extra structure, found by subtracting a blurred copy of the image and
  outlining what is left.

Spirals are drawn differently, the way people sketch them: a dot in the
middle with arms curling out from it, followed outward ring by ring.

The traced drawings are saved as PNGs (white ink on black) under
training_data/traced/<class>/, which train.py reads alongside the synthetic
sketches. Raw cutouts are cached under data/euclid_cache/ (not committed) so
the tracing can be re-run without downloading again.

Usage: python scripts/trace_euclid.py [--per-class 100] [--classes spiral ...]
Needs: astroquery, astropy, scikit-image.
"""
import argparse
import logging
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d, map_coordinates
from skimage.filters import gaussian
from skimage.measure import approximate_polygon, find_contours, points_in_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_euclid  # noqa: E402

log = logging.getLogger("trace_euclid")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "training_data" / "traced"
CACHE = ROOT / "data" / "euclid_cache"
CANVAS = 160
CUTOUT_RADII = 4.0  # cutout half-width in flux radii


def stretch(img):
    """Asinh stretch with saturated (NaN) pixels filled as bright."""
    a = np.where(np.isfinite(img), img, np.nanmax(img))
    a = a - np.median(a)
    return np.arcsinh(a / max(np.percentile(a, 99.5) * 0.05, 1e-6))


def _keep_central(contours, shape, max_dist):
    """Contours that surround, or lie close to, the image centre."""
    c = np.array(shape) / 2
    kept = []
    for con in contours:
        if len(con) < 12:
            continue
        closed = np.allclose(con[0], con[-1])
        if closed and points_in_poly(c[None], con)[0]:
            kept.append(con)
        elif np.linalg.norm(con.mean(0) - c) < max_dist:
            kept.append(con)
    return kept


def trace(img):
    """Return polylines (in pixel coordinates) sketching a galaxy image."""
    n = img.shape[0]
    s = gaussian(stretch(img), sigma=max(1.5, n * 0.012))
    c = n // 2
    peak = s[c - n // 20:c + n // 20, c - n // 20:c + n // 20].max()
    bg = np.median(s)
    lines = []
    # Outline and centre: contours at a low and a high brightness.
    for frac, dist in ((0.18, 0.15 * n), (0.6, 0.08 * n)):
        found = _keep_central(find_contours(s, bg + frac * (peak - bg)), s.shape, dist)
        if found:
            lines.append(max(found, key=len))
    if not lines:
        return []
    outline = lines[0]
    reach = np.linalg.norm(outline - c, axis=1).max()
    # Structure: what stands out above a heavily blurred copy (spiral arms,
    # bars, rings). Keep only sizeable pieces inside the galaxy.
    resid = s - gaussian(s, sigma=n * 0.06)
    for con in find_contours(resid, resid[np.hypot(*np.indices(s.shape) - c) < reach].std() * 1.2):
        d = np.linalg.norm(con - c, axis=1)
        if len(con) > n * 0.25 and d.max() < reach * 1.05 and d.min() > n * 0.02:
            lines.append(con)
    # Simplify, as a quick sketch would.
    return [approximate_polygon(l, tolerance=n * 0.012) for l in lines]


def follow(prof, th, radii, seed, direction, taken, level):
    """Track one arm outward; its angle only ever turns one way (spiral arms wind one way)."""
    ang, pts, score, miss, track = th[seed], [], 0.0, 0, {}
    step = np.radians(14)
    for i in range(3, len(radii)):
        rel = np.angle(np.exp(1j * (th - ang))) * direction
        cand = np.where((rel >= -np.radians(2)) & (rel <= step))[0]
        j = cand[np.argmax(prof[i, cand])]
        if prof[i, j] < 0.15 * level:
            miss += 1
            if miss > 3: break
            continue
        miss = 0
        if any(i in t and abs(np.angle(np.exp(1j * (th[j] - t[i])))) < np.radians(25) for t in taken):
            break
        ang = th[j]; track[i] = ang; score += prof[i, j]; pts.append((i, ang))
    return pts, score, track

def trace_arms(img, max_arms=3):
    """Spiral arms as a person draws them: a dot, then arms curling out from it.

    Arms are found ring by ring in the image with smooth light removed, and
    always wind the same way. Returns [] if fewer than two arms are found.
    """
    n = img.shape[0]
    s = gaussian(stretch(img), sigma=max(1.5, n * 0.012))
    c = n / 2
    peak = s[int(c)-n//20:int(c)+n//20, int(c)-n//20:int(c)+n//20].max(); bg = np.median(s)
    found = _keep_central(find_contours(s, bg + 0.18*(peak-bg)), s.shape, 0.15*n)
    if not found: return []
    reach = np.linalg.norm(max(found, key=len) - c, axis=1).max()
    resid = s - gaussian(s, sigma=max(2, 0.2*reach))
    th = np.linspace(0, 2*np.pi, 360, endpoint=False)
    radii = np.linspace(0.15*reach, 0.95*reach, 40)
    prof = np.array([map_coordinates(resid, [c + r*np.sin(th), c + r*np.cos(th)], order=1) for r in radii])
    prof = gaussian_filter1d(gaussian_filter1d(prof, 6, axis=1, mode='wrap'), 1.5, axis=0)
    level = prof.std()
    row = prof[3]
    peaks = [k for k in range(360) if row[k] == row[max(0,k-20):k+20].max() and row[k] > 0.2*level]
    seeds = []
    for k in sorted(peaks, key=lambda k: -row[k]):
        if all(abs(np.angle(np.exp(1j*(th[k]-th[q])))) > np.radians(80) for q in seeds):
            seeds.append(k)
    best = None
    for direction in (1, -1):
        arms, taken, total = [], [], 0.0
        for k in seeds[:max_arms]:
            pts, score, track = follow(prof, th, radii, k, direction, taken, level)
            taken.append(track)
            if len(pts) > len(radii) * 0.4:
                arms.append(pts); total += score
        if best is None or total > best[0]:
            best = (total, arms)
    arms = best[1]
    if len(arms) < 2: return []
    lines = []
    for pts in arms:
        r = np.array([radii[i] for i, _ in pts]); a = np.unwrap([a for _, a in pts])
        a = gaussian_filter1d(a, 3, mode='nearest')
        r = np.concatenate([[0.06*reach], r]); a = np.concatenate([[a[0]], a])
        lines.append(np.stack([c + r*np.sin(a), c + r*np.cos(a)], 1))
    t = np.linspace(0, 2*np.pi, 16)
    return [np.stack([c + 0.07*reach*np.sin(t), c + 0.07*reach*np.cos(t)], 1)] + lines

def trace_ring(img):
    """A ring galaxy as a person draws it: an oval with a dot in the middle.

    In each direction the ring is the brightest point (with smooth light
    removed) between 30% and 100% of the galaxy's size; an ellipse fitted
    through those points becomes the drawn ring.
    """
    from skimage.measure import EllipseModel
    n = img.shape[0]
    s = gaussian(stretch(img), sigma=max(1.5, n * 0.012))
    c = n / 2
    peak = s[int(c) - n // 20:int(c) + n // 20, int(c) - n // 20:int(c) + n // 20].max()
    bg = np.median(s)
    found = _keep_central(find_contours(s, bg + 0.18 * (peak - bg)), s.shape, 0.15 * n)
    if not found:
        return []
    reach = np.linalg.norm(max(found, key=len) - c, axis=1).max()
    resid = s - gaussian(s, sigma=max(2, 0.25 * reach))
    th = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    radii = np.linspace(0.3 * reach, reach, 40)
    prof = np.array([map_coordinates(resid, [c + r * np.sin(th), c + r * np.cos(th)], order=1) for r in radii])
    best = prof.argmax(0)
    pts = np.stack([c + radii[best] * np.sin(th), c + radii[best] * np.cos(th)], 1)
    model = EllipseModel.from_estimate(pts)
    if not model:
        return []
    (yc, xc), (a, b), theta = model.center, model.axis_lengths, model.theta
    t = np.linspace(0, 2 * np.pi, 60)
    ring = np.stack([yc + a * np.cos(t) * np.cos(theta) - b * np.sin(t) * np.sin(theta),
                     xc + a * np.cos(t) * np.sin(theta) + b * np.sin(t) * np.cos(theta)], 1)
    if not (0.25 * reach < (a + b) / 2 < 1.2 * reach):
        return []
    dot = np.stack([c + 0.07 * reach * np.sin(t[::4]), c + 0.07 * reach * np.cos(t[::4])], 1)
    return [ring, dot]


def render(lines, n, rng, size=CANVAS):
    """Draw traced lines as white ink on black at the training canvas size."""
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    width = int(rng.integers(3, 7))
    for l in lines:
        pts = [(x * size / n, y * size / n) for y, x in l]
        if len(pts) > 1:
            d.line(pts, fill=255, width=width, joint="curve")
    return img


def vis_cutout(euclid, row, cache):
    """VIS cutout for one catalogue row, cached on disk."""
    path = cache / f"{row['object_id']}.npy"
    if path.exists():
        return np.load(path)
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    files = fetch_euclid.mosaics(euclid, row["ra"], row["dec"])
    if "VIS" not in files:
        return None
    tile, fpath = files["VIS"]
    radius = min(20.0, max(6.0, CUTOUT_RADII * row["flux_radius"] * fetch_euclid.PIXEL_ARCSEC)) * u.arcsec
    with tempfile.TemporaryDirectory() as tmp:
        img = fetch_euclid.cutout(euclid, fpath, "VIS", tile, SkyCoord(row["ra"], row["dec"], unit="deg"), radius, tmp)
    cache.mkdir(parents=True, exist_ok=True)
    np.save(path, img.astype(np.float32))
    return img


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-class", type=int, default=100)
    p.add_argument("--classes", nargs="*", default=["elliptical", "spiral", "edge_on"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6, help="parallel cutout downloads")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from astroquery.esa.euclid import Euclid
    rng = np.random.default_rng(args.seed)
    for label in args.classes:
        # Medium-sized galaxies: big enough to show structure, small enough
        # that each cutout downloads in a few seconds.
        rows = fetch_euclid.candidates(Euclid, label, args.per_class, pool=6000, prefer_large=False,
                                       min_radius=35, max_radius=110)
        log.info("%s: %d galaxies", label, len(rows))
        out = OUT / label
        out.mkdir(parents=True, exist_ok=True)

        def fetch(row):
            try:
                return row, vis_cutout(Euclid, row, CACHE)
            except Exception as exc:  # one bad cutout shouldn't stop the batch
                log.warning("  %d: cutout failed (%s)", row["object_id"], exc)
                return row, None

        done = 0
        # Downloads run in parallel; tracing and drawing stay in this thread.
        with ThreadPoolExecutor(args.workers) as pool:
            for row, img in pool.map(fetch, rows):
                if img is None:
                    continue
                img = np.flipud(img)
                lines = trace_arms(img) if label == "spiral" else trace(img)
                if not lines:
                    log.warning("  %d: nothing traced", row["object_id"])
                    continue
                render(lines, img.shape[0], rng).save(out / f"{row['object_id']}.png")
                done += 1
        log.info("  traced %d", done)


if __name__ == "__main__":
    main()
