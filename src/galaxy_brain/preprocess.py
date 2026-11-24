"""Turn a drawing into the network's input grid.

Training and the live server both call :func:`to_input`, so the model always
sees drawings prepared the same way: crop to the ink, pad to a square, shrink
to SIZE x SIZE and scale to 0..1 (1 = ink).
"""
import base64
import io
import logging

import numpy as np
from PIL import Image

SIZE = 28
MARGIN = 0.12  # fraction of the padded square left empty around the drawing
INK_THRESHOLD = 0.1

log = logging.getLogger(__name__)


def decode_data_url(data_url):
    """Decode a browser canvas ``data:image/png;base64,...`` string to an image."""
    _, _, payload = data_url.partition(",")
    return Image.open(io.BytesIO(base64.b64decode(payload or data_url)))


def to_grey(img):
    """Return ink intensity in 0..1, accepting light-on-dark or transparent PNGs."""
    if img.mode in ("RGBA", "LA"):
        # Canvas exports keep strokes in alpha; the background is transparent.
        alpha = np.asarray(img.getchannel("A"), dtype=np.float32) / 255.0
        if alpha.min() < 0.99:
            return alpha
    grey = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    # Assume the background is the majority colour; flip dark-on-light drawings.
    if np.median(grey) > 0.5:
        grey = 1.0 - grey
    return grey


def to_input(img):
    """Crop, centre and resize a drawing to a float32 (SIZE, SIZE) array."""
    grey = to_grey(img) if isinstance(img, Image.Image) else np.asarray(img, np.float32)
    ys, xs = np.nonzero(grey > INK_THRESHOLD)
    if len(xs) == 0:
        log.debug("empty drawing, returning blank input")
        return np.zeros((SIZE, SIZE), np.float32)
    crop = grey[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    # Pad to a square so the aspect ratio of the shape is preserved.
    side = int(max(crop.shape) / (1 - 2 * MARGIN)) + 1
    square = np.zeros((side, side), np.float32)
    y0 = (side - crop.shape[0]) // 2
    x0 = (side - crop.shape[1]) // 2
    square[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    small = Image.fromarray((square * 255).astype(np.uint8)).resize((SIZE, SIZE), Image.LANCZOS)
    out = np.asarray(small, np.float32) / 255.0
    peak = out.max()
    log.debug("preprocessed drawing: crop %s -> %d px square, peak %.2f", crop.shape, side, peak)
    return out / peak if peak > 0 else out
