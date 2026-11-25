"""Fetch real Euclid DR1 galaxies for the verdict card, one set per class.

Galaxies are chosen with the Zoobot morphology catalogue that ships with
Euclid DR1 (dr1.mer_morphology_wide_survey). Zoobot is a neural network
trained on Galaxy Zoo volunteers' votes; each column is a Dirichlet
concentration for one answer, so a vote fraction is that answer's value over
the sum for its question. For each class we take the largest, most confident
examples, cut them out of the MER mosaics (VIS, NISP Y, NISP H) with the ESA
Euclid archive cutout service, and make a colour JPEG.

Output: src/galaxy_brain/web/assets/galaxies/<class>/<object_id>.jpg plus
credits.json describing every image.

Usage: python scripts/fetch_euclid.py [--per-class 3] [--dry-run]
Needs: astroquery, astropy (pip install astroquery).
"""
import argparse
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.visualization import make_lupton_rgb
from PIL import Image

log = logging.getLogger("fetch_euclid")
OUT = Path(__file__).resolve().parents[1] / "src" / "galaxy_brain" / "web" / "assets" / "galaxies"
CREDIT = "ESA/Euclid/Euclid Consortium/NASA · Euclid DR1"
PIXEL_ARCSEC = 0.1  # MER mosaics share the VIS 0.1"/pixel grid

# Smallest size (flux_radius, VIS pixels) considered per class, and how many
# flux radii the cutout spans. Ellipticals fade smoothly into the sky, so they
# need to be large and cropped tightly or they look like a point.
MIN_RADIUS = {"elliptical": 70}
CUTOUT_RADII = {"elliptical": 3.5}

# Zoobot questions (Galaxy Zoo decision tree) and their answer columns.
QUESTIONS = {
    "smooth_or_featured": ["smooth_or_featured_smooth", "smooth_or_featured_featured_or_disk",
                           "smooth_or_featured_artifact_star_zoom"],
    "how_rounded": ["how_rounded_completely", "how_rounded_in_between", "how_rounded_cigar_shaped"],
    "disk_edge_on": ["disk_edge_on_yes", "disk_edge_on_no"],
    "has_spiral_arms": ["has_spiral_arms_yes", "has_spiral_arms_no"],
    "bar": ["bar_no", "bar_weak", "bar_strong"],
    "ring": ["ring_yes", "ring_no"],
}
COLUMNS = [c for cols in QUESTIONS.values() for c in cols]

# Per exhibit class: a cheap server-side prefilter (raw Dirichlet values) and a
# function of vote fractions returning a confidence, or 0 if the galaxy fails.
PREFILTER = {
    "elliptical": "smooth_or_featured_smooth > 5 * smooth_or_featured_featured_or_disk",
    "spiral": "has_spiral_arms_yes > 10 * has_spiral_arms_no",
    "edge_on": "disk_edge_on_yes > 10 * disk_edge_on_no",
    "ring": "ring_yes > 3 * ring_no",
}


def score(label, f):
    feat, edge = f["smooth_or_featured_featured_or_disk"], f["disk_edge_on_yes"]
    if label == "elliptical":
        # Smooth and clearly elongated ("in between" or "cigar" rounded), ranked by
        # how elongated, so it reads as an ellipse rather than a round blob.
        elong = f["how_rounded_in_between"] + 2 * f["how_rounded_cigar_shaped"]
        return f["smooth_or_featured_smooth"] * elong * (f["smooth_or_featured_smooth"] > 0.85)
    if label == "spiral":
        return f["has_spiral_arms_yes"] * (feat > 0.8) * (edge < 0.1)
    if label == "edge_on":
        return edge * (feat > 0.7)
    if label == "ring":
        return f["ring_yes"] * (feat > 0.5)
    raise KeyError(label)


def query(euclid, adql):
    log.debug("ADQL: %s", adql)
    job = euclid.launch_job_async(adql, verbose=False)
    if job is None:
        raise RuntimeError("archive query failed: " + adql)
    return job.get_results()


def candidates(euclid, label, n, pool=3000, prefer_large=True, min_radius=None, max_radius=300):
    """Rank a pool of prefiltered galaxies by Zoobot vote fraction; return the top n.

    With prefer_large, the biggest of the confident examples come first (best
    for display photos); otherwise the most confident come first.
    """
    # Missing values are NaN, which the archive treats as larger than every
    # number, so the prefilter's columns get an explicit finite upper bound.
    # Other answers may be missing (Zoobot leaves some questions blank); those
    # count as zero votes below.
    # (Bounding every prefilter column makes some archive queries fail, so
    # only the leading one is bounded; NaN in the others fails the comparison.)
    lead = PREFILTER[label].split()[0]
    finite = f"{lead} < 1000000"
    rows = query(euclid, (
        f"SELECT TOP {pool} object_id, flux_radius, {', '.join(COLUMNS)} "
        "FROM dr1.mer_morphology_wide_survey "
        f"WHERE flux_radius BETWEEN {min_radius or MIN_RADIUS.get(label, 40)} AND {max_radius} "
        f"AND {finite} AND {PREFILTER[label]}"
    ))
    frac = {}
    for cols in QUESTIONS.values():
        vals = {c: np.nan_to_num(np.ma.filled(np.ma.asarray(rows[c], float), np.nan)) for c in cols}
        total = sum(vals.values())
        for c in cols:
            frac[c] = vals[c] / np.where(total > 0, total, np.inf)
    conf = np.nan_to_num(score(label, frac).astype(float))
    # Among confident examples, prefer the biggest on the sky: they show the
    # most structure in a small picture.
    size = np.asarray(rows["flux_radius"], float)
    confident = conf >= min(0.9, np.sort(conf)[-n] if len(conf) >= n else 0)
    order = np.argsort(-(confident * size + conf)) if prefer_large else np.argsort(-conf)
    best = [i for i in order[:n] if conf[i] > 0]
    if not best:
        return []
    ids = ", ".join(str(int(rows["object_id"][i])) for i in best)
    pos = query(euclid, "SELECT object_id, right_ascension, declination FROM dr1.mer_catalogue_wide_survey "
                        f"WHERE object_id IN ({ids})")
    where = {int(r["object_id"]): (float(r["right_ascension"]), float(r["declination"])) for r in pos}
    return [{"object_id": int(rows["object_id"][i]), "flux_radius": float(rows["flux_radius"][i]),
             "confidence": float(conf[i]), "ra": where[int(rows["object_id"][i])][0],
             "dec": where[int(rows["object_id"][i])][1]} for i in best if int(rows["object_id"][i]) in where]


def mosaics(euclid, ra, dec):
    """Return {filter: (tile_index, full file path)} for the tile nearest (ra, dec)."""
    adql = (
        "SELECT tile_index, filter_name, file_path, file_name, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra}, {dec})) AS d "
        "FROM dr1.mosaic_product WHERE product_type = 'DpdMerBksMosaic' "
        f"AND 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, 0.3)) ORDER BY d"
    )
    rows = query(euclid, adql)
    if len(rows) == 0:
        return {}
    tile = rows["tile_index"][0]
    return {r["filter_name"]: (tile, f"{r['file_path']}/{r['file_name']}") for r in rows if r["tile_index"] == tile}


def cutout(euclid, path, instrument, tile, coord, radius, tmp):
    out = Path(tmp) / f"{instrument}_{Path(path).stem}.fits"
    euclid.get_cutout(file_path=path, instrument=instrument, id=str(tile), coordinate=coord,
                      radius=radius, output_file=str(out))
    with fits.open(out) as hdul:
        return next(h.data for h in hdul if h.data is not None).astype(float)


def colour_jpeg(vis, y, h, dest, size=512, stretch=0.35):
    """VIS -> blue, NISP Y -> green, NISP H -> red, asinh-stretched like ESA releases."""
    def norm(a):
        # Saturated star and galaxy cores are blank (NaN) in the mosaics; fill
        # them with the brightest valid value so they show as bright, not as holes.
        a = np.where(np.isfinite(a), a, np.nanmax(a))
        return a / np.percentile(a, 99.7)
    s = min(x.shape[0] for x in (vis, y, h)), min(x.shape[1] for x in (vis, y, h))
    r, g, b = (norm(x[: s[0], : s[1]]) for x in (h, y, vis))
    rgb = make_lupton_rgb(r, g, b, stretch=stretch, Q=8)
    # A saturated VIS core shows as a patch of pure blue; reject those images.
    c = rgb.shape[0] // 2, rgb.shape[1] // 2
    core = rgb[c[0] - 40:c[0] + 40, c[1] - 40:c[1] + 40].astype(int)
    if ((core[..., 2] > 180) & (core[..., 0] < 90)).mean() > 0.002:
        return False
    img = Image.fromarray(np.flipud(rgb)).resize((size, size), Image.LANCZOS)
    img.save(dest, quality=90)
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-class", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT, help="folder for images and credits.json")
    p.add_argument("--classes", nargs="*", default=list(PREFILTER))
    p.add_argument("--dry-run", action="store_true", help="only list the chosen galaxies")
    p.add_argument("--from-json", type=Path, help="fetch these galaxies (a JSON list of rows with object_id, "
                   "ra, dec, flux_radius) instead of searching; needs exactly one --classes")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")

    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.esa.euclid import Euclid

    out_root = args.out
    credits_path = out_root / "credits.json"
    credits = json.loads(credits_path.read_text()) if credits_path.exists() else {}
    for label in args.classes:
        if label not in PREFILTER and not args.from_json:
            p.error(f"unknown class {label}")
        rows = json.loads(args.from_json.read_text()) if args.from_json else candidates(Euclid, label, args.per_class)
        log.info("%s: %d candidates", label, len(rows))
        for row in rows:
            oid, ra, dec = row["object_id"], row["ra"], row["dec"]
            log.info("  %d  RA %.5f Dec %.5f  radius %.0f px", oid, ra, dec, row["flux_radius"])
            if args.dry_run:
                continue
            files = mosaics(Euclid, ra, dec)
            need = {"VIS": "VIS", "NIR_Y": "NISP", "NIR_H": "NISP"}
            if not all(f in files for f in need):
                log.warning("  skipping %d: mosaics found for %s", oid, sorted(files))
                continue
            radius = max(8.0, CUTOUT_RADII.get(label, 5) * row["flux_radius"] * PIXEL_ARCSEC) * u.arcsec
            coord = SkyCoord(ra, dec, unit="deg")
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    planes = [cutout(Euclid, files[f][1], inst, files[f][0], coord, radius, tmp) for f, inst in need.items()]
            except Exception as exc:  # e.g. a galaxy at the edge of a mosaic; skip it
                log.warning("  skipping %d: cutout failed (%s)", oid, exc)
                continue
            dest = out_root / label / f"{oid}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            # A gentler stretch shows the faint outer light of ellipticals.
            if not colour_jpeg(*planes, dest, stretch=0.25 if label == "elliptical" else 0.35):
                log.warning("  skipping %d: saturated core", oid)
                continue
            credits[f"{label}/{oid}.jpg"] = {
                "class": label, "object_id": oid, "ra": round(ra, 6), "dec": round(dec, 6),
                "zoobot_confidence": round(row.get("confidence", 0), 3), "credit": CREDIT,
            }
            log.info("  saved %s", dest)
    if not args.dry_run:
        credits_path.write_text(json.dumps(credits, indent=1))


if __name__ == "__main__":
    main()
