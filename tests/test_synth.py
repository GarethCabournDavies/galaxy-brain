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


def test_unsure_answers_become_other():
    from galaxy_brain.classes import CLASSES, OTHER, decide
    probs = [0.0] * len(CLASSES)
    probs[CLASSES.index("cat")] = 0.9
    assert decide(probs) == "cat"
    probs = [0.45, 0.3, 0.25] + [0.0] * (len(CLASSES) - 3)
    assert decide(probs) == OTHER
