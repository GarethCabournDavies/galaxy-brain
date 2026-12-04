"""The network: a deliberately tiny CNN whose every unit can be shown on screen.

Layers (all visualised by the display):
  input  1 x 28 x 28
  conv1  8 x 28 x 28   (3x3, leaky ReLU) -> max-pool -> 8 x 14 x 14
  conv2 16 x 14 x 14   (3x3, leaky ReLU) -> max-pool -> 16 x 7 x 7
  dense 32 -> 24 -> 16 -> 12   (four "thinking" layers, leaky ReLU)
  output 6             (softmax over classes)

Leaky ReLU lets a small signal through below zero, so a unit that stops firing
still learns and comes back; with plain ReLU such units stay dark for good.
"""
import torch
from torch import nn

from .classes import CLASSES

from .layers import DENSE_SIZES, LAYER_NAMES  # noqa: F401  (re-exported for export.py)


def act(x):
    return nn.functional.leaky_relu(x, 0.05)


class GalaxyBrain(nn.Module):
    def __init__(self, n_classes=len(CLASSES)):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        sizes = [16 * 7 * 7, *DENSE_SIZES]
        self.dense = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        self.out = nn.Linear(DENSE_SIZES[-1], n_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x, return_all=False):
        c1 = act(self.conv1(x))
        c2 = act(self.conv2(self.pool(c1)))
        h = self.pool(c2).flatten(1)
        dense = []
        for layer in self.dense:
            h = act(layer(h))
            dense.append(h)
        logits = self.out(self.dropout(h))
        if return_all:
            return (c1, c2, *dense, logits)
        return logits
