import numpy as np
from PIL import Image, ImageDraw

from galaxy_brain.preprocess import SIZE, to_input


def test_blank_drawing_gives_zeros():
    assert not to_input(Image.new("L", (100, 100))).any()


def test_drawing_is_centred_and_normalised():
    img = Image.new("L", (300, 300))
    ImageDraw.Draw(img).ellipse((10, 10, 60, 60), outline=255, width=4)  # off-centre
    grid = to_input(img)
    assert grid.shape == (SIZE, SIZE)
    assert grid.max() == 1.0
    ys, xs = np.nonzero(grid > 0.1)
    assert abs(xs.mean() - (SIZE - 1) / 2) < 1.5
    assert abs(ys.mean() - (SIZE - 1) / 2) < 1.5


def test_dark_on_light_and_transparent_inputs_match():
    light = Image.new("L", (120, 120), 255)
    ImageDraw.Draw(light).line((20, 60, 100, 60), fill=0, width=6)
    rgba = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
    ImageDraw.Draw(rgba).line((20, 60, 100, 60), fill=(255, 255, 255, 255), width=6)
    assert np.allclose(to_input(light), to_input(rgba), atol=0.05)
