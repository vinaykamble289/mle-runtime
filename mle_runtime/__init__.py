"""MLE Runtime — portable machine-learning inference with a native C++ engine.

    import mle_runtime as mle
    info = mle.export(model, "model.mle", example_inputs=X[:16])
    session = mle.load("model.mle")
    y = session.predict(X)

Importing this package does not import scikit-learn, XGBoost, LightGBM, ONNX or
any other training framework; adapters import them on demand.

Original author and maintainer: Vinay Kamble. License: MIT.
"""

from ._version import __version__
from .api import (available_providers, benchmark, check_compatibility, convert, export, get_core_info,
                  get_system_info, inspect, load, optimize, supported_frameworks, validate)
from .benchmark import BenchmarkResult
from .dtypes import DType
from .errors import (FormatError, GraphValidationError, InferenceError, IntegrityError, LegacyFormatError,
                     MissingDependencyError, MLEError, NativeRuntimeUnavailableError, ResourceLimitError,
                     SignatureError, UnsupportedFormatVersionError, UnsupportedModelError,
                     UnsupportedOperatorError)
from .exporters import (export_catboost_model, export_lightgbm_model, export_pytorch_model, export_sklearn_model,
                        export_tensorflow_model, export_xgboost_model)
from .exporters.base import CompatibilityReport
from .legacy import (Device, MLERuntime, benchmark_model, get_supported_operators, get_version_info,
                     inspect_model, load_model)
from .session import InferenceSession, ModelMetadata, SessionOptions


def export_model(model, output_path, input_shape=None, **kwargs):
    """2.x-compatible alias of :func:`export` (``input_shape[-1]`` = number of features)."""
    n = int(input_shape[-1]) if input_shape else kwargs.pop("n_features", None)
    return export(model, output_path, n_features=n, **kwargs)


__author__ = "Vinay Kamble"
__license__ = "MIT"

__all__ = [
    "__version__", "export", "export_model", "convert", "load", "inspect", "validate", "optimize", "benchmark",
    "check_compatibility", "supported_frameworks", "available_providers", "get_system_info", "get_core_info",
    "InferenceSession", "SessionOptions", "ModelMetadata", "BenchmarkResult", "CompatibilityReport", "DType",
    "MLEError", "FormatError", "IntegrityError", "LegacyFormatError", "UnsupportedFormatVersionError",
    "SignatureError", "GraphValidationError", "UnsupportedModelError", "UnsupportedOperatorError",
    "InferenceError", "ResourceLimitError", "MissingDependencyError", "NativeRuntimeUnavailableError",
    "MLERuntime", "Device", "load_model", "inspect_model", "benchmark_model", "get_supported_operators",
    "get_version_info", "export_sklearn_model", "export_pytorch_model", "export_tensorflow_model",
    "export_xgboost_model", "export_lightgbm_model", "export_catboost_model",
]
