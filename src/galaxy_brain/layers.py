"""Layer names and sizes, shared by training (PyTorch) and serving (ONNX only).

Kept free of PyTorch so the exhibit server and the static-site build run with
just the runtime dependencies.
"""

DENSE_SIZES = [32, 24, 16, 12]
DENSE_NAMES = [f"dense{i + 1}" for i in range(len(DENSE_SIZES))]
LAYER_NAMES = ["conv1", "conv2", *DENSE_NAMES, "logits"]
