"""Search Euclid DR1 for ring galaxies by looking at the images.

The DR1 Zoobot catalogue leaves its ring question blank, so this script takes
face-on disk galaxies from it (the kind that can host rings), downloads their
VIS cutouts and scores how ring-like each one is: a band of extra light at a
fixed distance from the centre that goes most of the way round, with a
fainter gap inside it. Spiral arms also add light, but only along part of
each circle, so they score lower.

It writes a contact sheet of the best candidates and a list of their scores,
so a person can confirm which are real rings before they are used.

Usage: python scripts/find_rings.py [--pool 400] [--show 40]
"""
import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d, map_coordinates
from skimage.filters import gaussian
from skimage.measure import find_contours

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_euclid  # noqa: E402
import trace_euclid  # noqa: E402

log = logging.getLogger("find_rings")
ROOT = Path(__file__).resolve().parents[1]


def ring_score(img):
    """Return (score, ring radius as a fraction of galaxy size) for a VIS cutout."""
    n = img.shape[0]
    s = gaussian(trace_euclid.stretch(img), sigma=max(1.5, n * 0.012))
    c = n / 2
    peak = s[int(c) - n // 20:int(c) + n // 20, int(c) - n // 20:int(c) + n // 20].max()
    bg = np.median(s)
    found = trace_euclid._keep_central(find_contours(s, bg + 0.18 * (peak - bg)), s.shape, 0.15 * n)
    if not found:
        return 0.0, 0.0
    reach = np.linalg.norm(max(found, key=len) - c, axis=1).max()
    resid = s - gaussian(s, sigma=max(2, 0.25 * reach))
    th = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    radii = np.linspace(0.1 * reach, 1.0 * reach, 40)
    prof = np.array([map_coordinates(resid, [c + r * np.sin(th), c + r * np.cos(th)], order=1) for r in radii])
    prof = gaussian_filter1d(prof, 3, axis=1, mode="wrap")
    mean = prof.mean(1)
    best = (0.0, 0.0)
    for i in range(8, len(radii) - 2):
        inner = mean[2:i - 3].min() if i > 6 else mean[2]
        contrast = mean[i] - inner  # bright band versus the gap inside it
        coverage = (prof[i] > 0.3 * max(mean[i], 1e-9)).mean()  # how much of the circle is bright
        score = contrast * coverage ** 3 / (prof.std() + 1e-9)
        if score > best[0] and mean[i] > 0:
            best = (float(score), float(radii[i] / reach))
    return best


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", type=int, default=400, help="face-on disks to download and score")
    p.add_argument("--show", type=int, default=40, help="candidates on the contact sheet")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from astroquery.esa.euclid import Euclid
    rows = disk_candidates(Euclid, args.pool)
    log.info("scoring %d face-on disks", len(rows))

    def fetch(row):
        try:
            return row, trace_euclid.vis_cutout(Euclid, row, trace_euclid.CACHE)
        except Exception as exc:
            log.warning("  %d: cutout failed (%s)", row["object_id"], exc)
            return row, None

    scored = []
    with ThreadPoolExecutor(args.workers) as pool:
        for row, img in pool.map(fetch, rows):
            if img is not None:
                score, frac = ring_score(np.flipud(img))
                scored.append({**row, "ring_score": score, "ring_radius": frac})
    scored.sort(key=lambda r: -r["ring_score"])
    out = ROOT / "data" / "ring_candidates"
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.json").write_text(json.dumps(scored, indent=1))
    tiles = []
    for i, r in enumerate(scored[:args.show]):
        a = trace_euclid.stretch(np.flipud(np.load(trace_euclid.CACHE / f"{r['object_id']}.npy")))
        im = Image.fromarray((np.clip(a / a.max(), 0, 1) * 255).astype(np.uint8)).resize((180, 180))
        t = Image.new("L", (180, 200), 255)
        t.paste(im, (0, 0))
        ImageDraw.Draw(t).text((4, 184), f"{i + 1}  score {r['ring_score']:.2f}", fill=0)
        tiles.append(t)
    sheet = Image.new("L", (180 * 8, 200 * ((len(tiles) + 7) // 8)), 255)
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 8) * 180, (i // 8) * 200))
    sheet.save(out / "candidates.png")
    log.info("wrote %s", out / "candidates.png")


def disk_candidates(euclid, n):
    """Face-on disk galaxies of medium size with weak or no spiral arms.

    Rings are most common in smooth-ish disks (S0 and early spirals), so the
    search skips galaxies Zoobot is sure have prominent spiral arms.
    """
    rows = fetch_euclid.query(euclid, (
        f"SELECT TOP {n * 3} object_id, flux_radius, smooth_or_featured_featured_or_disk, smooth_or_featured_smooth, "
        "disk_edge_on_yes, disk_edge_on_no, has_spiral_arms_yes, has_spiral_arms_no FROM dr1.mer_morphology_wide_survey "
        "WHERE flux_radius BETWEEN 40 AND 110 AND disk_edge_on_no < 1000000 "
        "AND disk_edge_on_no > 8 * disk_edge_on_yes "
        "AND smooth_or_featured_featured_or_disk > smooth_or_featured_smooth "
        "AND has_spiral_arms_no > 0.6 * has_spiral_arms_yes"
    ))
    ids = [int(r["object_id"]) for r in rows][:n]
    pos = {}
    for k in range(0, len(ids), 200):
        chunk = ", ".join(map(str, ids[k:k + 200]))
        for r in fetch_euclid.query(euclid, "SELECT object_id, right_ascension, declination FROM "
                                            f"dr1.mer_catalogue_wide_survey WHERE object_id IN ({chunk})"):
            pos[int(r["object_id"])] = (float(r["right_ascension"]), float(r["declination"]))
    size = {int(r["object_id"]): float(r["flux_radius"]) for r in rows}
    return [{"object_id": i, "flux_radius": size[i], "ra": pos[i][0], "dec": pos[i][1], "confidence": 1.0}
            for i in ids if i in pos]


if __name__ == "__main__":
    main()
