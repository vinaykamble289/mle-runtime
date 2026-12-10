"""Public functional API: export, load, inspect, validate, convert, benchmark, ..."""

from __future__ import annotations

import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from . import _native
from ._version import __version__
from .errors import FormatError, LegacyFormatError, MLEError, UnsupportedModelError
from .exporters.base import CompatibilityReport, Conversion, adapters, find_adapter
from .format import read_model, sniff, write_model
from .session import InferenceSession, SessionOptions

PathLike = Union[str, os.PathLike]


def _producer() -> Dict[str, Any]:
    return {"name": "mle-runtime", "version": __version__}


def _write(conv: Conversion, path: PathLike, *, compress: bool, signing_key, metadata: Optional[Dict[str, Any]],
           optimization_level: int) -> Dict[str, Any]:
    graph = conv.graph
    if optimization_level:
        from .optimization import optimize_graph
        graph = optimize_graph(graph, level=optimization_level)
    meta = dict(conv.metadata)
    meta["producer"] = _producer()
    meta["format"] = {"name": "mle", "version": "3.0"}
    meta["opset"] = {"domain": graph.opset_domain, "version": graph.opset_version}
    meta["optimization_level"] = int(optimization_level)
    if metadata:
        from .exporters.base import json_safe
        meta["user"] = json_safe(metadata)
    t0 = time.perf_counter()
    info = write_model(path, graph, meta, compress=compress, signing_key=signing_key)
    info["write_seconds"] = time.perf_counter() - t0
    info["framework"] = meta.get("source", {}).get("framework")
    info["model_type"] = meta.get("source", {}).get("model_type")
    info["operators"] = graph.op_types()
    return info


def export(model: Any, path: PathLike, *, n_features: Optional[int] = None, example_inputs=None,
           optimization_level: int = 1, compress: bool = False, signing_key=None,
           metadata: Optional[Dict[str, Any]] = None, validate: bool = True, **kwargs) -> Dict[str, Any]:
    """Convert a trained model to a native ``.mle`` artifact.

    The model is converted to MLE-IR (no pickle). With ``validate=True`` and
    ``example_inputs`` given, the artifact is loaded back and its outputs are
    compared against the original framework before returning.
    """
    if n_features is None and example_inputs is not None:
        arr = np.asarray(example_inputs)
        if arr.ndim == 2:
            n_features = arr.shape[1]
    adapter = find_adapter(model)
    t0 = time.perf_counter()
    conv = adapter.convert(model, n_features=n_features, **kwargs)
    convert_s = time.perf_counter() - t0
    info = _write(conv, path, compress=compress, signing_key=signing_key, metadata=metadata,
                  optimization_level=optimization_level)
    info["convert_seconds"] = convert_s
    if validate and example_inputs is not None:
        from .diagnostics.parity import compare_with_framework
        report = compare_with_framework(model, path, example_inputs)
        info["validation"] = report
        if not report["passed"]:
            raise MLEError(f"exported model does not reproduce the framework outputs: {report}")
    return info


def convert(source: PathLike, destination: PathLike, *, optimization_level: int = 1, compress: bool = False,
            signing_key=None, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Convert an interchange file (currently ``.onnx``) to ``.mle``."""
    src = str(source)
    if src.lower().endswith(".onnx"):
        from .importers.onnx_importer import import_onnx
        conv = import_onnx(src)
    else:
        raise UnsupportedModelError(
            f"cannot convert '{src}': only ONNX files are supported by convert(). For in-memory models use export().")
    return _write(conv, destination, compress=compress, signing_key=signing_key, metadata=metadata,
                  optimization_level=optimization_level)


def load(path: PathLike, provider: str = "auto", allow_fallback: bool = False, **options) -> InferenceSession:
    """Load an ``.mle`` artifact and return an :class:`InferenceSession`."""
    return InferenceSession(path, SessionOptions(provider=provider, allow_fallback=allow_fallback, **options))


def inspect(path: PathLike, verify_integrity: bool = True) -> Dict[str, Any]:
    """Describe an artifact (header, sections, metadata, graph summary) without executing it."""
    path = str(path)
    with open(path, "rb") as f:
        kind = sniff(f.read(8))
    if kind == "legacy":
        return {"path": path, "format": "legacy-2.x", "loadable": False,
                "hint": "convert with `mle migrate --trust-pickle` if you trust this file"}
    art = read_model(path, verify_integrity=verify_integrity, load_tensors=False)
    try:
        return {
            "path": path,
            "file_size_bytes": art.header.file_size,
            "format_version": f"{art.header.major}.{art.header.minor}",
            "compressed": bool(art.header.required_features & 1),
            "integrity": "verified" if art.integrity_verified else ("present" if any(s.kind == 5 for s in art.sections) else "absent"),
            "signed": art.signature_present,
            "sections": [{"name": s.name, "offset": s.offset, "stored_size": s.stored_size,
                          "uncompressed_size": s.uncompressed_size, "alignment": s.alignment,
                          "compression": ["none", "zlib"][s.compression]} for s in art.sections],
            "tensors": len(art.tensors),
            "graph": art.graph.summary(),
            "metadata": art.metadata,
        }
    finally:
        art.close()


def validate(path: PathLike, public_key: Optional[bytes] = None) -> Dict[str, Any]:
    """Fully validate an artifact: structure, SHA-256 integrity, graph, operator support, signature."""
    from .ops.registry import infer_types
    report: Dict[str, Any] = {"path": str(path), "valid": False, "checks": []}
    art = read_model(path, verify_integrity=True, public_key=public_key)
    try:
        report["checks"].append("structure")
        report["checks"].append("integrity:sha256" if art.integrity_verified else "integrity:absent")
        if public_key is not None:
            report["checks"].append("signature:ed25519")
        art.graph.validate()
        report["checks"].append("graph")
        infer_types(art.graph)
        report["checks"].append("types")
        if _native.available():
            core = _native.core()
            m = core.Model.load(str(path), True)
            core.Session(m, 1, 0, False, False)
            report["checks"].append("native-plan")
        report["valid"] = True
    finally:
        art.close()
    return report


def benchmark(path_or_session, X, runs: int = 100, warmup: int = 10, method: Optional[str] = None):
    from .benchmark import benchmark_session
    sess = path_or_session if isinstance(path_or_session, InferenceSession) else load(path_or_session)
    return benchmark_session(sess, X, runs=runs, warmup=warmup, method=method)


def optimize(path: PathLike, destination: PathLike, level: int = 2) -> Dict[str, Any]:
    from .optimization import optimize_graph
    art = read_model(path)
    try:
        g = optimize_graph(art.graph, level=level)
        g.initializers = {k: np.array(v) for k, v in g.initializers.items()}  # detach from the mapping
        meta = dict(art.metadata)
    finally:
        art.close()
    meta["optimization_level"] = level
    return write_model(destination, g, meta)


def check_compatibility(model: Any, **kwargs) -> CompatibilityReport:
    """Report whether ``model`` can be exported, without writing anything."""
    try:
        adapter = find_adapter(model)
    except UnsupportedModelError as e:
        return CompatibilityReport(False, None, type(model).__name__, [str(e)], "unsupported")
    return adapter.check(model, **kwargs)


def supported_frameworks() -> List[Dict[str, Any]]:
    out = []
    for name, a in sorted(adapters().items()):
        out.append({"framework": name, "status": a.status, "installed_version": a.installed_version(),
                    "tested_versions": a.tested_versions, "install_extra": a.extra,
                    "model_types": a.supported_types()})
    out.append({"framework": "onnx", "status": "beta", "installed_version": _onnx_version(),
                "tested_versions": "1.23.2", "install_extra": "onnx", "model_types": ["ONNX graphs (operator subset)"]})
    return out


def _onnx_version():
    try:
        import onnx
        return onnx.__version__
    except Exception:
        return None


def available_providers() -> List[Dict[str, Any]]:
    provs = []
    if _native.available():
        core = _native.core()
        f = core.cpu_features()
        isa = "avx2-fma" if (f["avx2"] and f["fma"]) else "scalar"
        provs.append({"name": "cpu", "available": True, "kind": "native", "device": f["arch"],
                      "simd": isa, "operators": len(core.supported_operators())})
    else:
        provs.append({"name": "cpu", "available": False, "kind": "native"})
    from .ops.registry import all_schemas
    provs.append({"name": "reference", "available": True, "kind": "numpy-reference",
                  "operators": len(all_schemas()), "note": "specification interpreter; slow"})
    return provs


def get_system_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "mle_runtime": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "native_available": _native.available(),
    }
    if info["native_available"]:
        core = _native.core()
        info["native_version"] = core.__version__
        info["cpu_features"] = core.cpu_features()
    info["cpu_count"] = os.cpu_count()
    return info


def get_core_info() -> Dict[str, Any]:
    """Legacy 2.x name for :func:`get_system_info`."""
    return get_system_info()
