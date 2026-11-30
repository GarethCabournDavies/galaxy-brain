"""Classes the network distinguishes, with display text for each.

Besides the four galaxy shapes on the handout cards the network has two extra
outputs: a secret ``cat`` (a surprise, left off the cards) and ``other``,
trained on scribbles and doodles of everyday things. decide() turns the
probabilities into an answer and a certainty level (see RULES).
"""

GALAXY_CLASSES = ["elliptical", "spiral", "edge_on", "ring"]
HIDDEN_CLASSES = ["cat"]
OTHER = "other"
CLASSES = GALAXY_CLASSES + HIDDEN_CLASSES + [OTHER]
# Certainty ladder for the best galaxy shape: "sure" at SURE or more,
# "probably" at PROBABLY or more, "leaning" at LEAN or more when it is at
# least LEAD ahead of the runner-up. If two galaxy shapes are close but
# together reach PAIR or more, the answer is "either" of those two (the label
# is the higher one; the other is the next galaxy shape); otherwise "???".
# The cat is only announced when the network is at least CAT sure, and is
# never "leaning" or "either".
RULES = {"sure": 0.7, "probably": 0.5, "lean": 0.3, "lead": 0.1, "pair": 0.6, "cat": 0.9}

INFO = {
    "elliptical": {
        "name": "Elliptical galaxy",
        "example": "M87",
        "fact": "Smooth balls of old, red stars. M87 hosts the first black hole ever imaged.",
    },
    "spiral": {
        "name": "Spiral galaxy",
        "example": "M51, the Whirlpool Galaxy",
        "fact": "Spiral arms are where new stars are born. Our Milky Way is a spiral, with a bar of stars across its middle.",
    },
    "edge_on": {
        "name": "Edge-on disk galaxy",
        "example": "M104, the Sombrero Galaxy",
        "fact": "A disk galaxy seen side-on looks like a thin line with a bulge in the middle.",
    },
    "ring": {
        "name": "Ring galaxy",
        "example": "Hoag's Object",
        "fact": "Rings can form when a small galaxy punches straight through a bigger one.",
    },
    "cat": {
        "name": "Cat",
        "example": "a very good kitty",
        "fact": "A neural network only knows what it was trained on, and this one secretly learned cats too.",
    },
    OTHER: {
        "name": "???",
        "example": "nothing I know",
        "fact": "When a neural network isn't sure, the honest answer is \"I don't know\". Astronomers flag odd galaxies the same way.",
    },
}


def decide(probs, classes=CLASSES, rules=RULES):
    """Return (label, level): level is "sure", "probably", "leaning", "either" or "unknown".

    For "either", the label is the more likely of two galaxy shapes; the other
    is the next most likely galaxy shape.
    """
    p = dict(zip(classes, probs))
    if p.get("cat", 0) >= rules["cat"]:
        return "cat", "sure"
    galaxies = [c for c in classes if c in GALAXY_CLASSES]
    best = max(galaxies, key=p.get)
    if p[OTHER] >= rules["probably"] and p[OTHER] > p[best]:
        return OTHER, "unknown"
    runner_up = max(p[c] for c in galaxies + [OTHER] if c != best)
    if p[best] >= rules["sure"]:
        return best, "sure"
    if p[best] >= rules["probably"]:
        return best, "probably"
    if p[best] >= rules["lean"] and p[best] - runner_up >= rules["lead"]:
        return best, "leaning"
    second = max((c for c in galaxies if c != best), key=p.get)
    if p[best] >= rules["lean"] and p[best] + p[second] >= rules.get("pair", 1.1):
        return best, "either"
    return OTHER, "unknown"
