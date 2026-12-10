"""InferenceSession: load an ``.mle`` artifact and run it on an execution provider."""

from __future__ import annotations

import json
import os
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from . import _native
from .dtypes import DType, c_contiguous
from .errors import (FormatError, InferenceError, LegacyFormatError, MLEError, NativeRuntimeUnavailableError,
                     UnsupportedModelError)
from .format import constants as C
from .format.reader import Artifact, ReaderLimits, read_model

PROVIDERS = ("cpu", "reference")


@dataclass
class SessionOptions:
    """Execution options.

    provider:
        ``"auto"`` (native CPU), ``"cpu"`` (native C++ provider) or ``"reference"``
        (pure NumPy specification interpreter; slow, for debugging/differential testing).
    allow_fallback:
        If the native provider is unavailable, fall back to ``"reference"`` instead of
        raising. Off by default: a fallback is never silent and always warns.
    num_threads:
        Worker threads for the native provider (0 = automatic).
    memory_limit_bytes:
        Upper bound on live intermediate tensor memory per run (0 = unlimited).
    verify_integrity:
        Verify SHA-256 section digests in Python before loading (reads the whole file).
    verify_checksums:
        Native CRC-32 verification of every section at load (touches every page; disable
        for lazy, page-on-demand loading of large models).
    public_key:
        Trusted Ed25519 public key (32 bytes). When given, a valid signature is required.
    """
    provider: str = "auto"
    allow_fallback: bool = False
    num_threads: int = 0
    memory_limit_bytes: int = 0
    force_scalar: bool = False
    profile: bool = False
    verify_integrity: bool = False
    verify_checksums: bool = True
    public_key: Optional[bytes] = None
    allow_input_cast: bool = False
    limits: ReaderLimits = field(default_factory=ReaderLimits)


@dataclass
class ModelMetadata:
    raw: Dict[str, Any]

    @property
    def framework(self) -> Optional[str]:
        return self.raw.get("source", {}).get("framework")

    @property
    def model_type(self) -> Optional[str]:
        return self.raw.get("source", {}).get("model_type")

    @property
    def task(self) -> Optional[str]:
        return self.raw.get("task")

    @property
    def methods(self) -> Dict[str, Any]:
        return self.raw.get("methods", {})

    @property
    def classes(self) -> Optional[np.ndarray]:
        if "classes" not in self.raw:
            return None
        dt = self.raw.get("classes_dtype", None)
        return np.asarray(self.raw["classes"], dtype=object if dt in (None, "object", "|O") else np.dtype(dt))

    @property
    def feature_names(self) -> Optional[List[str]]:
        return self.raw.get("feature_names")

    def __getitem__(self, k):
        return self.raw[k]


def _is_compressed(path: str) -> bool:
    with open(path, "rb") as f:
        head = f.read(C.HEADER_SIZE)
    if head[:8] != C.MAGIC:
        return False
    req = int.from_bytes(head[44:48], "little")
    return bool(req & C.REQ_FEATURE_COMPRESSED_SECTIONS)


class InferenceSession:
    """A loaded model bound to an execution provider. Thread-safe for concurrent ``run``."""

    def __init__(self, path: Union[str, os.PathLike], options: Optional[SessionOptions] = None, **kwargs):
        opts = options or SessionOptions()
        for k, v in kwargs.items():
            if not hasattr(opts, k):
                raise TypeError(f"unknown session option '{k}'")
            setattr(opts, k, v)
        self.options = opts
        self.path = str(path)
        if not os.path.isfile(self.path):
            raise FileNotFoundError(self.path)
        with open(self.path, "rb") as f:
            if f.read(4) == C.LEGACY_MAGIC:
                raise LegacyFormatError(
                    f"{self.path} is a legacy MLE 1.x/2.x file. 2.x Python exports contain pickled objects, which "
                    "are never loaded implicitly. If you trust the file, convert it with "
                    "`mle migrate --trust-pickle OLD.mle -o NEW.mle`; otherwise re-export the original model.")
        provider = opts.provider
        if provider not in ("auto",) + PROVIDERS:
            raise ValueError(f"unknown provider '{provider}'; available: auto, {', '.join(PROVIDERS)}")
        if provider in ("auto", "cpu"):
            if not _native.available():
                if not opts.allow_fallback:
                    _native.core()  # raises with a descriptive message
                warnings.warn("native provider unavailable; falling back to the slow 'reference' provider "
                              "because allow_fallback=True", RuntimeWarning, stacklevel=2)
                provider = "reference"
            else:
                provider = "cpu"
        self.provider = provider
        self._lock = threading.Lock()
        self._artifact: Optional[Artifact] = None
        self._native_session = None
        self._native_model = None
        self._closed = False

        need_python_parse = (opts.verify_integrity or opts.public_key is not None or provider == "reference"
                             or _is_compressed(self.path))
        meta_raw: Optional[Dict[str, Any]] = None
        if need_python_parse:
            art = read_model(self.path, limits=opts.limits, verify_integrity=opts.verify_integrity,
                             public_key=opts.public_key, load_tensors=(provider == "reference"))
            meta_raw = art.metadata
            if provider == "reference":
                self._artifact = art
                art.graph.validate()
            else:
                compressed = bool(art.header.required_features & C.REQ_FEATURE_COMPRESSED_SECTIONS)
                art.close()
                if compressed:
                    from .format.reader import expand_to_uncompressed
                    image = expand_to_uncompressed(self.path, limits=opts.limits)
                    self._native_model = _native.core().Model.from_bytes(image, opts.verify_checksums)
        if provider == "cpu":
            core = _native.core()
            if self._native_model is None:
                self._native_model = core.Model.load(self.path, opts.verify_checksums)
            self._native_session = core.Session(self._native_model, opts.num_threads, opts.memory_limit_bytes,
                                                opts.force_scalar, opts.profile)
            meta_raw = json.loads(bytes(self._native_model.metadata_json).decode("utf-8"))
            self._inputs = [dict(d) for d in self._native_model.inputs]
            self._outputs = [dict(d) for d in self._native_model.outputs]
        else:
            g = self._artifact.graph
            self._inputs = [{"name": v.name, "dtype": v.dtype.name.lower(), "shape": list(v.shape)} for v in g.inputs]
            self._outputs = [{"name": v.name, "dtype": v.dtype.name.lower(), "shape": list(v.shape)} for v in g.outputs]
        self.metadata = ModelMetadata(meta_raw or {})
        self.last_run_stats: Dict[str, Any] = {}

    # ----------------------------------------------------------- properties
    @property
    def inputs(self) -> List[Dict[str, Any]]:
        return self._inputs

    @property
    def outputs(self) -> List[Dict[str, Any]]:
        return self._outputs

    @property
    def kernel_isa(self) -> str:
        return self._native_session.kernel_isa if self._native_session is not None else "numpy"

    def close(self) -> None:
        self._closed = True
        if self._artifact is not None:
            self._artifact.close()
            self._artifact = None
        self._native_session = None
        self._native_model = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -------------------------------------------------------------- inputs
    def _prepare(self, name: str, value: Any, spec: Dict[str, Any]) -> np.ndarray:
        want = DType.parse(spec["dtype"]).numpy
        arr = _to_numpy(value, self.metadata.feature_names if len(self._inputs) == 1 else None)
        if arr.dtype != want:
            if arr.dtype == object:
                raise InferenceError(f"input '{name}': object arrays are not supported; pass numeric data")
            if np.can_cast(arr.dtype, want, "safe") or self.options.allow_input_cast:
                arr = arr.astype(want)
            else:
                raise InferenceError(
                    f"input '{name}' has dtype {arr.dtype} but the model expects {want}; converting would lose "
                    f"precision. Convert explicitly or set allow_input_cast=True.")
        if arr.ndim != len(spec["shape"]):
            if arr.ndim == 1 and len(spec["shape"]) == 2:
                raise InferenceError(f"input '{name}' must be 2-D [n_samples, n_features]; "
                                     f"reshape a single sample with x.reshape(1, -1)")
            raise InferenceError(f"input '{name}' must have rank {len(spec['shape'])}, got {arr.ndim}")
        return c_contiguous(arr)  # copies only when non-contiguous (e.g. slices, Fortran order)

    def _feeds(self, inputs) -> Dict[str, np.ndarray]:
        if isinstance(inputs, Mapping):
            feeds = dict(inputs)
        elif len(self._inputs) == 1:
            feeds = {self._inputs[0]["name"]: inputs}
        else:
            raise InferenceError("this model has several inputs; pass a dict {name: array}")
        out = {}
        specs = {s["name"]: s for s in self._inputs}
        for name, v in feeds.items():
            if name not in specs:
                raise InferenceError(f"unknown input '{name}'; model inputs: {list(specs)}")
            out[name] = self._prepare(name, v, specs[name])
        missing = set(specs) - set(out)
        if missing:
            raise InferenceError(f"missing inputs: {sorted(missing)}")
        return out

    # ----------------------------------------------------------------- run
    def run(self, output_names: Optional[Sequence[str]], inputs) -> List[np.ndarray]:
        """Run the graph. ``inputs`` is an array (single-input models) or a dict name->array."""
        native, artifact = self._native_session, self._artifact  # local refs: close() may run concurrently
        if self._closed or (native is None and artifact is None):
            raise MLEError("this InferenceSession has been closed")
        feeds = self._feeds(inputs)
        if self.provider == "cpu":
            outs, peak, prof = native.run(feeds, list(output_names) if output_names else None)
            self.last_run_stats = {"peak_intermediate_bytes": peak, "profile": prof, "provider": "cpu"}
            return outs
        from .ops.reference import run_reference
        t0 = time.perf_counter()
        outs = run_reference(artifact.graph, feeds, output_names)
        self.last_run_stats = {"provider": "reference", "seconds": time.perf_counter() - t0}
        return outs

    def _method(self, method: str, X) -> np.ndarray:
        spec = self.metadata.methods.get(method)
        if spec is None:
            avail = ", ".join(sorted(self.metadata.methods)) or "none"
            raise UnsupportedModelError(f"this model does not provide '{method}' (available: {avail})")
        out = self.run([spec["output"]], X)[0]
        post = spec.get("post")
        if post == "classes":
            classes = self.metadata.classes
            if classes is None:
                raise FormatError("model declares class labels but none are stored")
            out = classes[out]
        if spec.get("ravel"):
            out = out.reshape(-1)
        return out

    def predict(self, X) -> np.ndarray:
        return self._method("predict", X)

    def predict_proba(self, X) -> np.ndarray:
        return self._method("predict_proba", X)

    def predict_log_proba(self, X) -> np.ndarray:
        return self._method("predict_log_proba", X)

    def decision_function(self, X) -> np.ndarray:
        return self._method("decision_function", X)

    def transform(self, X) -> np.ndarray:
        return self._method("transform", X)

    def score_samples(self, X) -> np.ndarray:
        return self._method("score_samples", X)

    def benchmark(self, X, runs: int = 100, warmup: int = 10, method: Optional[str] = None):
        from .benchmark import benchmark_session
        return benchmark_session(self, X, runs=runs, warmup=warmup, method=method)


def _to_numpy(value: Any, feature_names: Optional[List[str]]) -> np.ndarray:
    """Convert supported containers to a NumPy array without importing heavy frameworks."""
    mod = type(value).__module__.split(".")[0]
    if mod == "pandas":
        import pandas as pd  # noqa: F401  (only imported when a DataFrame is passed)
        if hasattr(value, "columns"):
            cols = [str(c) for c in value.columns]
            if feature_names is not None and cols != list(feature_names):
                missing = [f for f in feature_names if f not in cols]
                if missing:
                    raise InferenceError(f"DataFrame is missing columns required by the model: {missing}")
                value = value[list(feature_names)]  # reorder to training column order
        return value.to_numpy()
    if mod == "scipy" and hasattr(value, "toarray"):
        return value.toarray()  # explicit densification; sparse kernels are not implemented natively
    if mod == "torch" and hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if hasattr(value, "__dlpack__") and not isinstance(value, np.ndarray):
        try:
            return np.from_dlpack(value)
        except Exception:
            pass
    return np.asarray(value)
