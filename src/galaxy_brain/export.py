"""Export a trained model to ONNX with every layer's activations as outputs.

Writes ``galaxy_brain.onnx`` and ``meta.json`` (class names plus the strongest
dense->output connections, which the display draws as edges).
"""
import json
import logging
from pathlib import Path

import torch

from .classes import CLASSES, HIDDEN_CLASSES, INFO, OTHER, THRESHOLD
from .model import LAYER_NAMES

log = logging.getLogger(__name__)
EDGES_PER_OUTPUT = 6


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
    # The display draws, for each class, the dense neurons that most strongly
    # vote *for* it, so a lit path shows the evidence behind the answer.
    w = model.out.weight.detach()  # (classes, 32)
    edges = []
    for c in range(w.shape[0]):
        for j in w[c].argsort(descending=True)[:EDGES_PER_OUTPUT].tolist():
            edges.append([j, c, round(float(w[c, j]), 4)])
    meta = {"classes": CLASSES, "hidden": HIDDEN_CLASSES, "other": OTHER, "threshold": THRESHOLD, "info": INFO, "dense_to_output_edges": edges, **(extra or {})}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("exported %s and meta.json", onnx_path)
    return onnx_path
