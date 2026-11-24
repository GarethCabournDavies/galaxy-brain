"""Export a trained model to ONNX with every layer's activations as outputs.

Writes ``galaxy_brain.onnx`` and ``meta.json``: class names plus, for every
pair of neighbouring dense layers (and the last dense layer -> outputs), each
target neuron's strongest positive incoming connections. The display draws
these as wires and sends signal dots along them in proportion to
(source activation x weight).
"""
import json
import logging
from pathlib import Path

import torch

from .classes import CLASSES, HIDDEN_CLASSES, INFO, OTHER, THRESHOLD
from .model import LAYER_NAMES

log = logging.getLogger(__name__)
EDGES_PER_TARGET = 3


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
    dense_edges = []
    for w in weights:  # w: (targets, sources)
        edges = []
        for k in range(w.shape[0]):
            for j in w[k].argsort(descending=True)[:EDGES_PER_TARGET].tolist():
                if w[k, j] > 0:
                    edges.append([j, k, round(float(w[k, j]), 4)])
        dense_edges.append(edges)
    meta = {"classes": CLASSES, "hidden": HIDDEN_CLASSES, "other": OTHER, "threshold": THRESHOLD, "info": INFO, "dense_edges": dense_edges, **(extra or {})}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("exported %s and meta.json", onnx_path)
    return onnx_path
