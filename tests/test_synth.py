import numpy as np
import pytest

from galaxy_brain import synth
from galaxy_brain.classes import CLASSES, INFO


@pytest.mark.parametrize("label", CLASSES)
def test_every_class_renders_ink(label):
    rng = np.random.default_rng(0)
    for _ in range(5):
        arr = np.asarray(synth.render(label, rng))
        assert arr.max() == 255 and (arr > 0).mean() > 0.01


def test_every_class_has_display_text():
    assert set(INFO) == set(CLASSES)


def test_certainty_ladder():
    from galaxy_brain.classes import CLASSES, OTHER, decide

    def probs(**kw):
        return [kw.get(c, 0.0) for c in CLASSES]
    assert decide(probs(cat=0.92, spiral=0.08)) == ("cat", "sure")
    assert decide(probs(cat=0.8, spiral=0.2)) == (OTHER, "unknown")  # cat needs 90%
    assert decide(probs(spiral=0.75, ring=0.25)) == ("spiral", "sure")
    assert decide(probs(spiral=0.55, ring=0.45)) == ("spiral", "probably")
    assert decide(probs(spiral=0.45, ring=0.2, elliptical=0.2, other=0.15)) == ("spiral", "leaning")
    assert decide(probs(spiral=0.4, ring=0.35, other=0.25)) == ("spiral", "either")  # one of two
    assert decide(probs(spiral=0.35, ring=0.2, elliptical=0.2, other=0.25)) == (OTHER, "unknown")  # too close
    assert decide(probs(other=0.6, spiral=0.4)) == (OTHER, "unknown")
