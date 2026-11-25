"""Export a trained model to ONNX with every layer's activations as outputs.

Writes ``galaxy_brain.onnx`` and ``meta.json``: class names plus the full
weight matrices between neighbouring thinking layers (and the last thinking
layer -> outputs). For each drawing the display works out which connections
actually pushed each neuron on (orange lines) or off (purple lines): the
sending neuron's activation times the connection's weight.
"""
import json
import logging
from pathlib import Path

import torch

from .classes import CLASSES, HIDDEN_CLASSES, INFO, OTHER, THRESHOLD
from .model import LAYER_NAMES

log = logging.getLogger(__name__)


class _AllLayers(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x, return_all=True)


def export(model, out_dir, extra=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    onnx_path = out_dir / "galaxy_brain.onnx"
    torch.onnx.export(
        _AllLayers(model), torch.zeros(1, 1, 28, 28), str(onnx_path),
        input_names=["input"], output_names=LAYER_NAMES, opset_version=17, dynamo=False,
    )
    weights = [layer.weight.detach() for layer in model.dense[1:]] + [model.out.weight.detach()]
    dense_weights = [[[round(float(v), 3) for v in row] for row in w] for w in weights]  # each: targets x sources
    meta = {"classes": CLASSES, "hidden": HIDDEN_CLASSES, "other": OTHER, "threshold": THRESHOLD, "info": INFO, "dense_weights": dense_weights, **(extra or {})}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("exported %s and meta.json", onnx_path)
    return onnx_path
