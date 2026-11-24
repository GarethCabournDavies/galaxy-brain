"""Galaxy classes the network distinguishes, with display text for each."""

CLASSES = ["elliptical", "spiral", "barred_spiral", "edge_on", "ring", "irregular"]

INFO = {
    "elliptical": {
        "name": "Elliptical galaxy",
        "example": "M87",
        "fact": "Smooth balls of old, red stars. M87 hosts the first black hole ever imaged.",
    },
    "spiral": {
        "name": "Spiral galaxy",
        "example": "M51, the Whirlpool Galaxy",
        "fact": "Spiral arms are where new stars are born. Our Milky Way is a spiral too.",
    },
    "barred_spiral": {
        "name": "Barred spiral galaxy",
        "example": "NGC 1300",
        "fact": "A bar of stars crosses the centre. Our Milky Way has a bar like this.",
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
    "irregular": {
        "name": "Irregular galaxy",
        "example": "The Large Magellanic Cloud",
        "fact": "No neat shape at all, often stirred up by a nearby bigger galaxy.",
    },
}
