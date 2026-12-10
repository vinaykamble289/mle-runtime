"""TensorFlow / Keras models.

Direct conversion is not implemented in 3.0. Export the model to ONNX (for
example with ``tf2onnx``) and convert the ONNX file with ``mle.convert``.
MLE Runtime 2.x returned fabricated export statistics from this function.
"""

from ..errors import UnsupportedModelError


def export_tensorflow_model(model, output_path, input_shape=None, **kwargs):
    raise UnsupportedModelError(
        "direct TensorFlow/Keras conversion is not implemented. Export to ONNX (e.g. tf2onnx) and convert the "
        ".onnx file with mle.convert('model.onnx', 'model.mle').")
