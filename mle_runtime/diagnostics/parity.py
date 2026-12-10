"""Differential comparison between a framework model and its MLE artifact."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

# Default tolerances for float64 graph execution against float64 frameworks.
DEFAULT_RTOL = 1e-9
DEFAULT_ATOL = 1e-9
# Frameworks that compute in float32 (e.g. XGBoost) differ from MLE's float64 evaluation by
# float32 rounding/accumulation error, which scales with the magnitude of the outputs.
FLOAT32_RTOL = 1e-5
FLOAT32_ATOL_SCALE = 1e-6


def tolerance_for(ref: np.ndarray, rtol: Optional[float], atol: Optional[float]):
    """(rtol, atol) for comparing against ``ref``; explicit values always win."""
    if ref.dtype == np.float32:
        scale = max(1.0, float(np.nanmax(np.abs(ref[np.isfinite(ref)])))) if np.isfinite(ref).any() else 1.0
        return (FLOAT32_RTOL if rtol is None else rtol), (FLOAT32_ATOL_SCALE * scale if atol is None else atol)
    return (DEFAULT_RTOL if rtol is None else rtol), (DEFAULT_ATOL if atol is None else atol)


def error_stats(ref: np.ndarray, got: np.ndarray) -> Dict[str, float]:
    ref = np.asarray(ref, dtype=np.float64)
    got = np.asarray(got, dtype=np.float64)
    if ref.shape != got.shape:
        return {"shape_mismatch": True, "ref_shape": list(ref.shape), "got_shape": list(got.shape)}
    if ref.size == 0:
        return {"max_abs": 0.0, "max_rel": 0.0, "mean_abs": 0.0, "rmse": 0.0}
    same = (ref == got) | (np.isnan(ref) & np.isnan(got))  # equal values, equal infinities, both NaN
    with np.errstate(invalid="ignore", over="ignore"):
        d = np.where(same, 0.0, np.abs(ref - got))
        d = np.where(np.isnan(d), np.inf, d)  # NaN on one side only -> infinite error
        rel = d / np.maximum(np.abs(np.where(np.isfinite(ref), ref, 1.0)), np.finfo(np.float64).tiny)
    return {"max_abs": float(np.nanmax(d)), "max_rel": float(np.nanmax(rel)), "mean_abs": float(np.nanmean(d)),
            "rmse": float(np.sqrt(np.nanmean(d * d)))}


# Objectives whose Booster.predict() output is a class probability.
_LGB_PROBA = {"binary", "multiclass", "multiclassova", "cross_entropy", "xentropy"}
_XGB_PROBA = {"binary:logistic", "multi:softprob"}


class _NativeBoosterReference:
    """Expose a native LightGBM/XGBoost Booster under scikit-learn method names.

    Every output comes from the booster itself. ``Booster.predict`` returns probabilities
    (or values), not labels, so it is mapped to ``predict_proba`` (binary: columns
    ``[1 - p, p]``) and the raw score to ``decision_function``. Labels are derived from those
    probabilities with argmax, as the libraries' scikit-learn wrappers do, and are compared only
    where the framework defines them.
    """

    def __init__(self, model: Any, kind: str, task: Optional[str], classes):
        self._m, self._kind, self._task = model, kind, task
        self._classes = None if classes is None else np.asarray(classes)
        if kind == "lightgbm":
            self._objective = str(model.dump_model().get("objective", "")).split(" ")[0]
            self._proba = self._objective in _LGB_PROBA
        else:
            import json
            self._objective = json.loads(model.save_config())["learner"]["objective"]["name"]
            self._proba = self._objective in _XGB_PROBA

    def _out(self, X, raw: bool):
        if self._kind == "lightgbm":
            return np.asarray(self._m.predict(X, raw_score=raw))
        import xgboost
        return np.asarray(self._m.predict(xgboost.DMatrix(X), output_margin=raw))

    def methods(self):
        out = {"decision_function": lambda X: self._out(X, True)}
        if self._task != "classification":
            out["predict"] = lambda X: self._out(X, False)
            return out
        if self._proba:
            def proba(X):
                p = self._out(X, False)
                return np.column_stack([1.0 - p, p]) if p.ndim == 1 else p
            out["predict_proba"] = proba

            def labels(X):
                idx = np.argmax(proba(X), axis=1)
                return self._classes[idx] if self._classes is not None else idx
            out["predict"] = labels
        elif self._objective == "multi:softmax":
            out["predict"] = lambda X: self._out(X, False).astype(np.int64)
        return out


def _reference_methods(model: Any, sess) -> Dict[str, Any]:
    mod = type(model).__module__.split(".")[0]
    if type(model).__name__ == "Booster" and mod in ("lightgbm", "xgboost"):
        return _NativeBoosterReference(model, mod, sess.metadata.task, sess.metadata.classes).methods()
    return {m: getattr(model, m) for m in sess.metadata.methods if hasattr(model, m)}


def compare_with_framework(model: Any, path, X, rtol: Optional[float] = None, atol: Optional[float] = None,
                           provider: str = "auto") -> Dict[str, Any]:
    """Run every method declared in the artifact on both sides and report deviations."""
    from ..api import load
    sess = load(path, provider=provider)
    report: Dict[str, Any] = {"provider": sess.provider, "methods": {}, "passed": True}
    try:
        reference = _reference_methods(model, sess)
        for method in sess.metadata.methods:
            if method not in reference:
                continue
            ref = reference[method](X)
            got = getattr(sess, method)(X)
            if hasattr(ref, "toarray"):
                ref = ref.toarray()
            ref = np.asarray(ref)
            entry: Dict[str, Any] = {}
            if method == "predict" and sess.metadata.task in ("classification", "clustering"):
                agree = float(np.mean(ref == got)) if ref.shape == got.shape else 0.0
                entry = {"agreement": agree, "exact": bool(agree == 1.0)}
                ok = agree == 1.0
            else:
                entry = error_stats(ref, got)
                r, a = tolerance_for(ref, rtol, atol)
                ok = "shape_mismatch" not in entry and bool(np.allclose(got, ref, rtol=r, atol=a, equal_nan=True))
                entry.update(within_tolerance=ok, rtol=r, atol=a, reference_dtype=str(ref.dtype))
            report["methods"][method] = entry
            report["passed"] &= ok
    finally:
        sess.close()
    return report
