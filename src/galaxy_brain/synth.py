"""Procedural "hand-drawn" galaxy sketches for bootstrapping the model.

Real drawings collected on the touchscreen (see the /collect page) are the
best training data; these synthetic sketches give a working model before any
have been collected and keep every class represented afterwards.
"""
import math

import numpy as np
from PIL import Image, ImageDraw

from .classes import CLASSES

CANVAS = 160
# Fraction of synthetic "other" sketches that are squares or rectangles
# (after the rude doodles); train.py's --box-share sets it.
BOX_SHARE = 0.2


def _densify(pts, n=40):
    """Resample a polyline to n points so short strokes get smooth tremor too."""
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if seg[-1] == 0:
        return np.repeat(pts[:1], n, 0)
    t = np.linspace(0, seg[-1], n)
    return np.stack([np.interp(t, seg, pts[:, i]) for i in (0, 1)], 1)


def _wobble(pts, rng, amount=0.015):
    """Add smooth hand-tremor noise to a polyline in unit coordinates."""
    if len(pts) < 20:
        pts = _densify(pts)
    n = len(pts)
    noise = rng.normal(0, amount, (n, 2))
    k = np.ones(5) / 5
    noise[:, 0] = np.convolve(noise[:, 0], k, mode="same")
    noise[:, 1] = np.convolve(noise[:, 1], k, mode="same")
    return pts + noise


def _ellipse(rng, a, b, cx=0.0, cy=0.0, start=0.0, sweep=2 * math.pi, n=80):
    t = start + np.linspace(0, sweep, n)
    return np.stack([cx + a * np.cos(t), cy + b * np.sin(t)], 1)


def _blob(rng, r):
    """Small scribbled-in centre: a few tight loops."""
    loops = rng.integers(1, 4)
    t = np.linspace(0, 2 * math.pi * loops, 30 * loops)
    rr = r * (0.4 + 0.6 * np.abs(np.sin(t * 0.37)))
    return [np.stack([rr * np.cos(t), rr * np.sin(t)], 1)]


def _arm(rng, theta0, r0, r1, turns, pitch_sign, curl=1.0):
    """One spiral arm from radius r0 to r1. ``curl`` shapes the winding:
    1 winds evenly, above 1 stays straight then hooks at the tip, below 1
    winds tightly near the centre then runs straight out."""
    t = np.linspace(0, 1, 60)
    r = r0 + (r1 - r0) * t
    th = theta0 + pitch_sign * turns * 2 * math.pi * t ** curl
    return np.stack([r * np.cos(th), r * np.sin(th)], 1)


def elliptical(rng):
    q = rng.uniform(0.45, 1.0)
    strokes = [_ellipse(rng, 0.45, 0.45 * q)]
    for _ in range(rng.integers(0, 3)):  # optional inner contours / shading
        s = rng.uniform(0.3, 0.75)
        strokes.append(_ellipse(rng, 0.45 * s, 0.45 * q * s))
    return strokes


def spiral(rng):
    if rng.random() < 0.45:  # barred spirals count as spirals for the exhibit
        return barred_spiral(rng)
    # Visitors often draw many arms, so 2 to 6 arms, each with its own length,
    # around a scribbled centre or a small circle.
    n_arms = rng.choice([2, 2, 3, 3, 4, 4, 5, 6])
    sign = rng.choice([-1, 1])
    turns = rng.uniform(0.3, 1.4)
    curl = rng.choice([0.5, 1.0, 1.0, 2.5])
    r0 = rng.uniform(0.04, 0.15)
    strokes = [_ellipse(rng, r0, r0)] if rng.random() < 0.3 else _blob(rng, max(r0, 0.05))
    offset = rng.uniform(0, 2 * math.pi)
    for i in range(n_arms):
        theta = offset + 2 * math.pi * i / n_arms + rng.normal(0, 0.15)
        strokes.append(_arm(rng, theta, r0, rng.uniform(0.32, 0.48), turns * rng.uniform(0.85, 1.15), sign, curl))
    return strokes


def barred_spiral(rng, style=None):
    """A bar across the middle with an arm trailing from each end.

    People draw the bar as a single line, a long thin oval or a box, often with
    a bulge in the middle, sometimes with an inner ring round the bar, and the
    arms anywhere from short hooks to a full turn.
    """
    L = rng.uniform(0.14, 0.32)
    sign = rng.choice([-1, 1])
    turns = rng.uniform(0.2, 0.7)
    style = style or rng.choice(["line", "line", "oval", "box"])
    if style == "line":
        strokes = [np.stack([np.linspace(-L, L, 20), np.zeros(20)], 1)]
    elif style == "oval":
        strokes = [_ellipse(rng, L, L * rng.uniform(0.15, 0.3))]
    else:
        w = L * rng.uniform(0.12, 0.25)
        strokes = [np.array([[-L, -w], [L, -w], [L, w], [-L, w], [-L, -w]])]
    if rng.random() < 0.5:
        strokes += _blob(rng, rng.uniform(0.04, 0.08))
    if rng.random() < 0.2:  # inner ring round the bar
        strokes.append(_ellipse(rng, L * 1.05, L * rng.uniform(0.7, 1.0)))
    for theta0 in (0.0, math.pi):
        strokes.append(_arm(rng, theta0, L, rng.uniform(0.4, 0.5), turns, sign))
    return strokes


def edge_on(rng):
    if rng.random() < 0.15:
        # Just a line: the simplest edge-on drawing, sometimes slightly bowed.
        half, bow = rng.uniform(0.3, 0.5), rng.uniform(-0.04, 0.04)
        t = np.linspace(-1, 1, 24)
        return [np.stack([half * t, bow * (1 - t ** 2)], 1)]
    if rng.random() < 0.4:
        # The quick way many visitors draw it: a straight line for the disk
        # with a circle for the bulge, the line either crossing the circle or
        # stopping at its edge.
        r = rng.uniform(0.06, 0.18)
        half = rng.uniform(max(0.32, 2.4 * r), 0.5)  # the disk is much longer than the bulge is wide
        strokes = [_ellipse(rng, r * rng.uniform(0.9, 1.3), r)]
        if rng.random() < 0.3:
            strokes += _blob(rng, r * 0.5)
        if rng.random() < 0.5:
            strokes.append(np.stack([np.linspace(-half, half, 24), np.zeros(24)], 1))
        else:
            for s in (-1, 1):
                strokes.append(np.stack([np.linspace(s * r, s * half, 12), np.zeros(12)], 1))
        return strokes
    q = rng.uniform(0.05, 0.16)
    strokes = [_ellipse(rng, 0.48, 0.48 * q)]
    if rng.random() < 0.75:  # central bulge
        bq = rng.uniform(0.12, 0.22)
        strokes.append(_ellipse(rng, bq * rng.uniform(0.9, 1.4), bq))
    if rng.random() < 0.4:  # dust lane drawn through the middle
        strokes.append(np.stack([np.linspace(-0.45, 0.45, 20), np.zeros(20)], 1))
    return strokes


def ring(rng):
    q = rng.uniform(0.7, 1.0)
    strokes = [_ellipse(rng, 0.45, 0.45 * q)]
    if rng.random() < 0.4:  # thick ring: drawn twice
        strokes.append(_ellipse(rng, 0.4, 0.4 * q))
    strokes += _blob(rng, rng.uniform(0.03, 0.08))
    return strokes


def _lumpy(rng, r, cx=0.0, cy=0.0, wiggle=0.35):
    """Closed lumpy outline: a circle with random low-order radial harmonics."""
    t = np.linspace(0, 2 * math.pi, 90)
    rr = np.ones_like(t)
    for k in range(2, 6):
        rr += wiggle / k * rng.normal() * np.cos(k * t + rng.uniform(0, 2 * math.pi))
    rr = r * np.clip(rr, 0.3, None)
    return np.stack([cx + rr * np.cos(t), cy + rr * rng.uniform(0.5, 1) * np.sin(t)], 1)


def _rude(rng):
    """The rude doodle children inevitably draw: a shaft on two round blobs."""
    r = rng.uniform(0.12, 0.18)
    half, length = r * rng.uniform(0.6, 0.9), rng.uniform(0.45, 0.7)
    tip = _ellipse(rng, half, half * rng.uniform(0.6, 1.0), 0, length, 0, math.pi, 30)
    shaft = [np.array([[half, 0], [half, length]]), tip, np.array([[-half, length], [-half, 0]])]
    balls = [_ellipse(rng, r, r * rng.uniform(0.8, 1.1), sx * r * 0.9, -r * 0.4) for sx in (-1, 1)]
    shift = np.array([0, (length + half - r * 1.4) / 2])  # centre the doodle
    return [s - shift for s in [np.concatenate(shaft)] + balls]


def _box(rng):
    """A square or rectangle, the outline most often mistaken for an elliptical.
    Corners stay sharp or only slightly rounded; the end may overshoot or fall
    short of the start, as in a quick finger drawing."""
    w = rng.uniform(0.25, 0.45)
    h = w / rng.choice([1.0, rng.uniform(1.0, 1.3), rng.uniform(1.3, 2.5)])
    round_ = rng.uniform(0, 0.15) * min(w, h) if rng.random() < 0.5 else 0.0
    corners = [(w, h), (-w, h), (-w, -h), (w, -h)]
    pts = []
    for i, (cx, cy) in enumerate(corners):
        if round_:
            sx, sy = np.sign(cx), np.sign(cy)
            pts.extend(_ellipse(rng, round_, round_, cx - sx * round_, cy - sy * round_,
                                (i * math.pi / 2), math.pi / 2, 6))
        else:
            pts.append((cx, cy))
    pts = np.asarray(pts, float)
    start = np.array([pts[0]])
    end = pts[0] + rng.uniform(-0.06, 0.06, 2)
    strokes = [np.concatenate([start, pts[1:], [pts[0]], [end]])]
    if rng.random() < 0.2:  # sometimes something drawn inside
        strokes += _blob(rng, rng.uniform(0.03, 0.08)) if rng.random() < 0.5 else [_box(rng)[0] * rng.uniform(0.3, 0.6)]
    return strokes


def other(rng):
    """Not one of the galaxy shapes: lumpy blobs, clumps, scribbles, squares
    and rectangles, and rude doodles."""
    if rng.random() < 0.15:
        return _rude(rng)
    if rng.random() < BOX_SHARE:
        return _box(rng)
    if rng.random() < 0.3:
        pts = np.cumsum(rng.normal(0, 0.08, (80, 2)), 0)
        k = np.ones(5) / 5
        return [np.stack([np.convolve(pts[:, i] - pts[:, i].mean(), k, "valid") for i in (0, 1)], 1)]
    strokes = [_lumpy(rng, rng.uniform(0.3, 0.45), wiggle=rng.uniform(0.6, 1.2))]
    for _ in range(rng.integers(1, 5)):  # star-forming clumps and loose scribbles
        c = rng.uniform(-0.3, 0.3, 2)
        if rng.random() < 0.6:
            strokes.append(_lumpy(rng, rng.uniform(0.04, 0.12), *c))
        else:
            pts = np.cumsum(rng.normal(0, 0.06, (40, 2)), 0) + c
            k = np.ones(7) / 7
            strokes.append(np.stack([np.convolve(pts[:, i], k, "valid") for i in (0, 1)], 1))
    return strokes


def _cat_face(rng, strokes, w, h):
    """Optional eyes, nose, mouth and whiskers, in the many ways people draw them."""
    if rng.random() < 0.85:  # eyes
        for side in (-1, 1):
            ex = side * w * 0.4
            if rng.random() < 0.5:
                strokes.append(_ellipse(rng, 0.04, 0.05, ex, -h * 0.15, n=20))
            else:
                strokes.append(np.array([[ex - 0.01, -h * 0.15], [ex + 0.01, -h * 0.15]]))
    if rng.random() < 0.7:  # nose
        strokes.append(_ellipse(rng, 0.04, 0.03, 0, h * 0.2, n=16))
    if rng.random() < 0.5:  # "w" mouth
        strokes.append(np.array([[-0.1, h * 0.35], [-0.05, h * 0.45], [0, h * 0.35], [0.05, h * 0.45], [0.1, h * 0.35]]))
    if rng.random() < 0.6:  # whiskers
        for side in (-1, 1):
            for k in range(rng.integers(1, 4)):
                y = h * (0.2 + 0.12 * k)
                strokes.append(np.array([[side * w * 0.25, h * 0.25], [side * w * 1.3, y + rng.normal(0, 0.03)]]))


def cat_side(rng):
    """Side-on cartoon cat: long body, head with pointy ears at one end, legs and a tail."""
    bw, bh = rng.uniform(0.22, 0.3), rng.uniform(0.1, 0.16)
    hr = rng.uniform(0.1, 0.15)
    hx, hy = -bw - hr * 0.5, -bh * 0.6
    strokes = [_ellipse(rng, bw, bh), _ellipse(rng, hr, hr * 0.9, hx, hy)]
    ear_h = rng.uniform(0.06, 0.12)
    for dx in (-0.6, 0.3):
        strokes.append(np.array([[hx + dx * hr, hy - hr * 0.6], [hx + (dx + 0.2) * hr, hy - hr - ear_h],
                                 [hx + (dx + 0.6) * hr, hy - hr * 0.7]]))
    if rng.random() < 0.7:  # eye
        strokes.append(np.array([[hx - hr * 0.3, hy - hr * 0.1], [hx - hr * 0.28, hy - hr * 0.1]]))
    if rng.random() < 0.6:  # whiskers sticking out of the face
        for k in range(rng.integers(2, 4)):
            strokes.append(np.array([[hx - hr * 0.5, hy + hr * 0.2], [hx - hr * 2.0, hy + hr * (0.0 + 0.25 * k)]]))
    if rng.random() < 0.85:  # legs
        for lx in (-0.6, -0.25, 0.3, 0.65):
            strokes.append(np.array([[lx * bw, bh * 0.7], [lx * bw, bh + rng.uniform(0.1, 0.16)]]))
    # Tail, curling up from the back end.
    t = np.linspace(0, 1, 30)
    curl = rng.choice([-1, 1])
    strokes.append(np.stack([bw + 0.2 * t, -0.05 - 0.3 * t ** 1.5 * curl * -1 + 0.05 * np.sin(6 * t)], 1))
    return strokes


def cat(rng):
    """Cartoon cat: a face with pointy ears, a sitting cat with a tail, or a side-on cat."""
    if rng.random() < 0.4:
        return cat_side(rng)
    w, h = 0.36, 0.36 * rng.uniform(0.75, 1.0)
    ear_h = rng.uniform(0.12, 0.28)
    ear_w = rng.uniform(0.2, 0.45)
    if rng.random() < 0.5:
        # Head and ears drawn as one continuous outline: round the bottom from
        # the right ear to the left one, up over both ears, back to the start.
        t = np.linspace(-0.2 * math.pi, 1.2 * math.pi, 70)
        body = np.stack([w * np.cos(t), h * np.sin(t)], 1)
        top = np.array([
            [-w * 0.8, -h - ear_h], [-w * (0.8 - ear_w), -h * 0.75],
            [w * (0.8 - ear_w), -h * 0.75], [w * 0.8, -h - ear_h], body[0],
        ])
        strokes = [np.vstack([body, top])]
    else:
        strokes = [_ellipse(rng, w, h)]
        for side in (-1, 1):
            x0 = side * w * 0.85
            strokes.append(np.array([[x0, -h * 0.5], [side * w * (0.9 - ear_w / 2), -h - ear_h], [side * w * (0.85 - ear_w), -h * 0.95]]))
    _cat_face(rng, strokes, w, h)
    if rng.random() < 0.3:
        # Sitting body under the head, with a curly tail.
        strokes.append(_ellipse(rng, w * 1.1, h * 1.2, 0, h + h * 1.1, start=-0.35 * math.pi, sweep=1.7 * math.pi))
        t = np.linspace(0, 1, 30)
        strokes.append(np.stack([w * 1.1 + 0.25 * t, h * 2.1 - 0.4 * t ** 2], 1))
        strokes = [s * 0.6 + np.array([0, -0.15]) for s in strokes]  # fit the whole cat
    return strokes


GENERATORS = {name: globals()[name] for name in CLASSES}
# Cats are drawn upright, so only small tilts; galaxies can point any way.
MAX_TILT = {"cat": math.radians(25)}


def render(label, rng, size=CANVAS):
    """Draw one synthetic sketch of ``label`` as a greyscale PIL image (ink = white)."""
    strokes = GENERATORS[label](rng)
    tilt = MAX_TILT.get(label, math.pi)
    angle = rng.uniform(-tilt, tilt)
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    # Mirror half the drawings: any way for galaxies, left-right only for
    # upright classes (a cat can face either way but not upside down).
    flip = (np.diag([-1, 1]) if label in MAX_TILT else np.diag([1, -1])) if rng.random() < 0.5 else np.eye(2)
    scale = rng.uniform(0.55, 0.9) * size
    offset = size / 2 + rng.uniform(-0.1, 0.1, 2) * size
    width = int(rng.integers(3, 9))
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    for s in strokes:
        pts = _wobble(np.asarray(s, float), rng) @ rot.T @ flip.T * scale + offset
        draw.line([tuple(p) for p in pts], fill=255, width=width, joint="curve")
    return img
