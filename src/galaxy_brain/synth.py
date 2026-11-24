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


def _wobble(pts, rng, amount=0.015):
    """Add smooth hand-tremor noise to a polyline in unit coordinates."""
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


def _arm(rng, theta0, r0, r1, turns, pitch_sign):
    t = np.linspace(0, 1, 60)
    r = r0 + (r1 - r0) * t
    th = theta0 + pitch_sign * turns * 2 * math.pi * t
    return np.stack([r * np.cos(th), r * np.sin(th)], 1)


def elliptical(rng):
    q = rng.uniform(0.45, 1.0)
    strokes = [_ellipse(rng, 0.45, 0.45 * q)]
    for _ in range(rng.integers(0, 3)):  # optional inner contours / shading
        s = rng.uniform(0.3, 0.75)
        strokes.append(_ellipse(rng, 0.45 * s, 0.45 * q * s))
    return strokes


def spiral(rng):
    n_arms = rng.choice([2, 2, 2, 3, 4])
    sign = rng.choice([-1, 1])
    turns = rng.uniform(0.45, 1.0)
    strokes = _blob(rng, rng.uniform(0.05, 0.1))
    for i in range(n_arms):
        strokes.append(_arm(rng, 2 * math.pi * i / n_arms, 0.06, 0.48, turns, sign))
    return strokes


def barred_spiral(rng):
    L = rng.uniform(0.15, 0.25)
    sign = rng.choice([-1, 1])
    turns = rng.uniform(0.3, 0.6)
    strokes = [np.stack([np.linspace(-L, L, 20), np.zeros(20)], 1)]
    if rng.random() < 0.5:
        strokes += _blob(rng, 0.05)
    for theta0 in (0.0, math.pi):
        strokes.append(_arm(rng, theta0, L, 0.48, turns, sign))
    return strokes


def edge_on(rng):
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


def irregular(rng):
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


GENERATORS = {name: globals()[name] for name in CLASSES}


def render(label, rng, size=CANVAS):
    """Draw one synthetic sketch of ``label`` as a greyscale PIL image (ink = white)."""
    strokes = GENERATORS[label](rng)
    angle = rng.uniform(0, 2 * math.pi)
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    flip = np.diag([1, -1]) if rng.random() < 0.5 else np.eye(2)
    scale = rng.uniform(0.55, 0.9) * size
    offset = size / 2 + rng.uniform(-0.1, 0.1, 2) * size
    width = int(rng.integers(3, 9))
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    for s in strokes:
        pts = _wobble(np.asarray(s, float), rng) @ rot.T @ flip.T * scale + offset
        draw.line([tuple(p) for p in pts], fill=255, width=width, joint="curve")
    return img
