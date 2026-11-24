"""The network: a deliberately tiny CNN whose every unit can be shown on screen.

Layers (all visualised by the display):
  input  1 x 28 x 28
  conv1  8 x 28 x 28   (3x3, ReLU) -> max-pool -> 8 x 14 x 14
  conv2 16 x 14 x 14   (3x3, ReLU) -> max-pool -> 16 x 7 x 7
  dense 32             (ReLU)
  output 6             (softmax over galaxy classes)
"""
import torch
from torch import nn

from .classes import CLASSES

LAYER_NAMES = ["conv1", "conv2", "dense", "logits"]


class GalaxyBrain(nn.Module):
    def __init__(self, n_classes=len(CLASSES)):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.dense = nn.Linear(16 * 7 * 7, 32)
        self.out = nn.Linear(32, n_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x, return_all=False):
        c1 = torch.relu(self.conv1(x))
        c2 = torch.relu(self.conv2(self.pool(c1)))
        d = torch.relu(self.dense(self.pool(c2).flatten(1)))
        logits = self.out(self.dropout(d))
        if return_all:
            return c1, c2, d, logits
        return logits
