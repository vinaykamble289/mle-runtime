"""Framework adapter registry and shared conversion helpers."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ..errors import UnsupportedModelError
from ..ir.graph import Graph, GraphBuilder
from ..ops.registry import FLAG_MISSING_LEFT, MODE_LEAF


@dataclass
class Conversion:
    """Result of converting a framework model: an MLE-IR graph plus metadata."""
    graph: Graph
    metadata: Dict[str, Any]


@dataclass
class CompatibilityReport:
    supported: bool
    framework: Optional[str]
    model_type: str
    reasons: List[str] = field(default_factory=list)
    execution: str = "native"  # native | unsupported

    def to_dict(self) -> Dict[str, Any]:
        return {"supported": self.supported, "framework": self.framework, "model_type": self.model_type,
                "reasons": self.reasons, "execution": self.execution}

    def __bool__(self) -> bool:
        return self.supported


@dataclass
class Adapter:
    framework: str
    package: str
    extra: str
    tested_versions: str
    detect: Callable[[Any], bool]
    convert: Callable[..., Conversion]
    supported_types: Callable[[], List[str]]
    status: str = "beta"

    def installed_version(self) -> Optional[str]:
        try:
            mod = importlib.import_module(self.package)
            return getattr(mod, "__version__", "unknown")
        except Exception:
            return None

    def check(self, model: Any, **kw) -> CompatibilityReport:
        name = type(model).__name__
        try:
            self.convert(model, **kw)
        except UnsupportedModelError as e:
            return CompatibilityReport(False, self.framework, name, [str(e)], "unsupported")
        return CompatibilityReport(True, self.framework, name, [], "native")


_ADAPTERS: Dict[str, Adapter] = {}


def register_adapter(adapter: Adapter) -> Adapter:
    """Register a framework adapter (also the extension point for custom adapters)."""
    _ADAPTERS[adapter.framework] = adapter
    return adapter


def adapters() -> Dict[str, Adapter]:
    _load_builtin()
    return dict(_ADAPTERS)


def _load_builtin() -> None:
    if _ADAPTERS:
        return
    from . import sklearn_exporter, xgboost_exporter  # noqa: F401  (register on import)


def _module_root(model: Any) -> str:
    return type(model).__module__.split(".")[0]


def find_adapter(model: Any) -> Adapter:
    _load_builtin()
    root = _module_root(model)
    # Prefer the adapter of the package that defines the model: XGBoost/LightGBM estimators
    # also subclass scikit-learn's BaseEstimator.
    ordered = sorted(_ADAPTERS.values(), key=lambda a: a.package != root)
    for a in ordered:
        if a.detect(model):
            return a
    hints = {
        "torch": "PyTorch models: export to ONNX with torch.onnx.export(...) and convert the .onnx file "
                 "with mle.convert('model.onnx', 'model.mle').",
        "tensorflow": "TensorFlow/Keras models: export to ONNX (e.g. tf2onnx) and convert the .onnx file.",
        "keras": "Keras models: export to ONNX (e.g. tf2onnx) and convert the .onnx file.",
        "catboost": "CatBoost conversion is not implemented yet (planned).",
        "jax": "JAX/Flax conversion is not implemented (planned).",
    }
    raise UnsupportedModelError(
        f"no MLE adapter handles objects of type {type(model).__module__}.{type(model).__name__}. "
        + hints.get(root, f"Supported frameworks: {', '.join(sorted(_ADAPTERS))} and ONNX files."))


# ----------------------------------------------------------------- helpers
def json_safe(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return [json_safe(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [json_safe(x) for x in v]
    if isinstance(v, dict):
        return {str(k): json_safe(x) for k, x in v.items()}
    if isinstance(v, float) and not np.isfinite(v):
        return str(v)
    return v


def classes_metadata(classes) -> Dict[str, Any]:
    arr = np.asarray(classes)
    if arr.dtype == object:
        if not all(isinstance(c, (str, int, float, bool, np.generic)) for c in arr):
            raise UnsupportedModelError("class labels must be strings or numbers")
        dt = "object"
    else:
        if arr.dtype.kind not in "biufU":
            raise UnsupportedModelError(f"unsupported class label dtype {arr.dtype}")
        dt = arr.dtype.str
    return {"classes": json_safe(arr), "classes_dtype": dt}


class TreeEnsembleBuilder:
    """Accumulates decision trees and emits one ``TreeEnsemble`` node.

    Trees are renumbered breadth-first so every child index is larger than its
    parent's (a property the native runtime verifies to guarantee termination).
    """

    def __init__(self, n_targets: int, mode: int):
        self.n_targets = n_targets
        self.mode = mode  # MODE_LEQ or MODE_LT
        self.nodes: List[List[int]] = []
        self.thresholds: List[float] = []
        self.leaf_values: List[float] = []
        self.trees: List[Tuple[int, int, int]] = []
        self.weights: List[float] = []

    def add_tree(self, left, right, feature, threshold, values, missing_left=None,
                 weight: float = 1.0, target_offset: int = 0, is_leaf=None) -> None:
        """Add one tree given parallel node arrays.

        values: array [n_nodes, n_out] of leaf outputs (rows of internal nodes ignored).
        is_leaf: optional boolean mask; defaults to ``left < 0``.
        """
        left = np.asarray(left, dtype=np.int64)
        right = np.asarray(right, dtype=np.int64)
        n = len(left)
        values = np.asarray(values, dtype=np.float64).reshape(n, -1)
        n_out = values.shape[1]
        leaf = np.asarray(is_leaf, dtype=bool) if is_leaf is not None else left < 0
        if target_offset < 0 or target_offset + n_out > self.n_targets:
            raise UnsupportedModelError("tree output width exceeds the ensemble's targets")
        order: List[int] = []
        seen = set()
        queue = [0]
        while queue:  # BFS renumbering
            k = queue.pop(0)
            if k in seen or not 0 <= k < n:
                raise UnsupportedModelError("malformed tree structure (cycle or invalid child index)")
            seen.add(k)
            order.append(k)
            if not leaf[k]:
                queue.append(int(left[k]))
                queue.append(int(right[k]))
        new_id = {old: len(self.nodes) + i for i, old in enumerate(order)}
        root = len(self.nodes)
        for old in order:
            if leaf[old]:
                off = len(self.leaf_values)
                self.leaf_values.extend(values[old].tolist())
                self.nodes.append([-1, 0, 0, MODE_LEAF, off])
                self.thresholds.append(0.0)
            else:
                f = int(feature[old])
                if f < 0:
                    raise UnsupportedModelError("internal tree node without a valid feature index")
                flags = self.mode | (FLAG_MISSING_LEFT if (missing_left is not None and missing_left[old]) else 0)
                self.nodes.append([f, new_id[int(left[old])], new_id[int(right[old])], flags, 0])
                self.thresholds.append(float(threshold[old]))
        self.trees.append((root, target_offset, n_out))
        self.weights.append(float(weight))

    def emit(self, b: GraphBuilder, x: str, *, aggregate: int = 0, cast_input_float32: bool = False,
             base_values=None) -> str:
        if not self.trees:
            raise UnsupportedModelError("ensemble contains no trees")
        if len(self.nodes) >= 2 ** 31 - 1:
            raise UnsupportedModelError("ensemble too large (node count exceeds int32)")
        ins = [x,
               b.const(np.asarray(self.nodes, dtype=np.int32).reshape(-1, 5), "tree_nodes"),
               b.const(np.asarray(self.thresholds, dtype=np.float64), "tree_thresholds"),
               b.const(np.asarray(self.leaf_values, dtype=np.float64), "tree_leaf_values"),
               b.const(np.asarray(self.trees, dtype=np.int32).reshape(-1, 3), "tree_roots"),
               b.const(np.asarray(self.weights, dtype=np.float64), "tree_weights")]
        attrs: Dict[str, Any] = {"n_targets": int(self.n_targets), "aggregate": int(aggregate),
                                 "cast_input_float32": int(bool(cast_input_float32))}
        if base_values is not None:
            attrs["base_values"] = [float(v) for v in np.asarray(base_values, dtype=np.float64).ravel()]
        return b.op("TreeEnsemble", ins, hint="tree_out", **attrs)


def add_classifier_outputs(b: GraphBuilder, scores: str, *, proba: Optional[str], label_from: str,
                           binary_threshold: Optional[str] = None, decision: Optional[str] = None,
                           decision_ravel: bool = False) -> Dict[str, Any]:
    """Name standard classifier outputs and return the ``methods`` metadata.

    label_from: 'argmax' (argmax of ``scores``), 'gt0' (scores[:,0] > 0), 'ge0' (>= 0).
    """
    methods: Dict[str, Any] = {}
    if label_from == "argmax":
        idx = b.op("ArgMax", [scores], axis=1, keepdims=0)
    else:
        flat = b.op("Reshape", [scores], shape=[-1])
        zero = b.const(np.zeros((), dtype=np.float64))
        cmp = b.op("Greater" if label_from == "gt0" else "GreaterOrEqual", [flat, zero])
        idx = b.op("Cast", [cmp], to=9)
    b.rename(idx, "label")
    b.output("label", "int64", ["N"])
    methods["predict"] = {"output": "label", "post": "classes"}
    if proba is not None:
        b.rename(proba, "probabilities")
        b.output("probabilities", "float64", ["N", None])
        methods["predict_proba"] = {"output": "probabilities"}
        lp = b.op("Log", ["probabilities"])
        b.rename(lp, "log_probabilities")
        b.output("log_probabilities", "float64", ["N", None])
        methods["predict_log_proba"] = {"output": "log_probabilities"}
    if decision is not None:
        if decision_ravel:
            decision = b.op("Reshape", [decision], shape=[-1])
        b.rename(decision, "decision")
        b.output("decision", "float64", ["N"] if decision_ravel else ["N", None])
        methods["decision_function"] = {"output": "decision"}
    return methods
