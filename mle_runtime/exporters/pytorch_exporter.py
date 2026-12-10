"""PyTorch models.

MLE Runtime 3.0 does not convert ``torch.nn.Module`` objects directly. The
supported path is: export with PyTorch's own ONNX exporter, then convert the
ONNX file (``mle.convert("model.onnx", "model.mle")``). Operators outside the
supported ONNX subset are reported precisely by the importer.

MLE Runtime 2.x returned fabricated export statistics from this function
without writing a file; 3.0 raises instead.
"""

from ..errors import UnsupportedModelError


def export_pytorch_model(model, output_path, input_shape=None, **kwargs):
    raise UnsupportedModelError(
        "direct PyTorch conversion is not implemented. Export to ONNX first, e.g.\n"
        "    torch.onnx.export(model, example_input, 'model.onnx', dynamo=False)\n"
        "then convert it with mle.convert('model.onnx', 'model.mle').")
