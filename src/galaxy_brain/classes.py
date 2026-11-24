"""Classes the network distinguishes, with display text for each.

Besides the four galaxy shapes on the handout cards the network has two extra
outputs: a secret ``cat`` (a surprise, left off the cards) and ``other``,
trained on random blobs and scribbles. Any answer the network is not more than
THRESHOLD sure of is reported as ``other`` and shown as "???".
"""

GALAXY_CLASSES = ["elliptical", "spiral", "edge_on", "ring"]
HIDDEN_CLASSES = ["cat"]
OTHER = "other"
CLASSES = GALAXY_CLASSES + HIDDEN_CLASSES + [OTHER]
THRESHOLD = 0.5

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


def decide(probs, classes=CLASSES):
    """Return the label to announce: the top class, or ``other`` if it is not sure enough."""
    best = max(range(len(probs)), key=probs.__getitem__)
    if probs[best] <= THRESHOLD:
        return OTHER
    return classes[best]
