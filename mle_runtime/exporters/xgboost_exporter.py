"""XGBoost and LightGBM -> MLE-IR converters (native TreeEnsemble execution).

Semantics reproduced:

* XGBoost: inputs are compared as float32 (``x < split_condition`` goes left);
  missing values follow ``default_left``; margin = base_margin + sum of leaves;
  objective transforms (logistic, softmax, exp) applied on the margin.
* LightGBM: double comparisons ``x <= threshold``; NaN handling per node
  ``missing_type`` (``None``/``Zero``: NaN treated as 0.0; ``NaN``: default_left).

Categorical splits, multi-target leaves and linear trees raise UnsupportedModelError.
CatBoost is not implemented.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..errors import UnsupportedModelError
from ..ir.graph import GraphBuilder
from ..ops.registry import MODE_LEQ, MODE_LT
from .base import (Adapter, Conversion, TreeEnsembleBuilder, add_classifier_outputs, classes_metadata,
                   json_safe, register_adapter)

F64 = np.float64


def _finish_regression(b, raw, link: str):
    if link == "exp":
        raw = b.op("Exp", [raw])
    elif link == "sigmoid":
        raw = b.op("Sigmoid", [raw])
    y = b.op("Reshape", [raw], shape=[-1])
    b.rename(y, "prediction")
    b.output("prediction", "float64", ["N"])
    return {"predict": {"output": "prediction"}}


def _binary_proba(b, raw, scale: float = 1.0):
    z = raw if scale == 1.0 else b.op("Mul", [raw, b.const(np.asarray(scale, F64))])
    p = b.op("Sigmoid", [z])
    return b.op("Concat", [b.op("Sub", [b.const(np.asarray(1.0, F64)), p]), p], axis=1)


# =================================================================== XGBoost
_XGB_LINK = {
    "reg:squarederror": "identity", "reg:squaredlogerror": "identity", "reg:pseudohubererror": "identity",
    "reg:absoluteerror": "identity", "reg:quantileerror": "identity", "reg:linear": "identity",
    "reg:logistic": "sigmoid", "binary:logistic": "sigmoid", "binary:logitraw": "identity",
    "count:poisson": "exp", "reg:gamma": "exp", "reg:tweedie": "exp",
    "multi:softprob": "softmax", "multi:softmax": "softmax",
}


def _xgb_base_margin(objective: str, base_score: List[float]) -> np.ndarray:
    link = _XGB_LINK[objective]
    bs = np.asarray(base_score, dtype=F64)
    if link == "sigmoid" and objective != "binary:logitraw":
        bs = np.clip(bs, 1e-16, 1 - 1e-16)
        return np.log(bs / (1 - bs))
    if link == "exp":
        return np.log(bs)
    return bs


def _parse_base_score(s: str) -> List[float]:
    s = s.strip()
    if s.startswith("["):
        s = s[1:-1]
    return [float(v) for v in s.split(",") if v.strip()]


def convert_xgboost(model, n_features: Optional[int] = None, **_):
    import xgboost as xgb
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    cfg = json.loads(booster.save_raw("json"))
    learner = cfg["learner"]
    gb = learner["gradient_booster"]
    if gb.get("name") != "gbtree":
        raise UnsupportedModelError(f"XGBoost booster '{gb.get('name')}' is not supported (only gbtree)")
    mdl = gb["model"]
    objective = learner["objective"]["name"]
    if objective not in _XGB_LINK:
        raise UnsupportedModelError(f"XGBoost objective '{objective}' is not supported")
    lmp = learner["learner_model_param"]
    n_class = int(lmp.get("num_class", "0"))
    n_target = int(lmp.get("num_target", "1"))
    if n_target > 1:
        raise UnsupportedModelError("multi-target XGBoost models are not supported")
    n_feat = int(lmp["num_feature"])
    if n_features is not None and n_features != n_feat:
        raise UnsupportedModelError(f"n_features={n_features} but the booster has {n_feat}")
    k = max(1, n_class)
    trees = mdl["trees"]
    tree_info = mdl["tree_info"]
    # Respect early stopping like the sklearn wrapper's predict() does.
    best = booster.attr("best_iteration")
    indptr = mdl.get("iteration_indptr")
    n_trees = len(trees)
    if best is not None and indptr is not None:
        n_trees = int(indptr[int(best) + 1])
    tb = TreeEnsembleBuilder(k, MODE_LT)
    for t, cls in zip(trees[:n_trees], tree_info[:n_trees]):
        if any(int(v) != 0 for v in t.get("split_type", [])):
            raise UnsupportedModelError("XGBoost categorical splits are not supported")
        if int(t["tree_param"].get("size_leaf_vector", "1")) > 1:
            raise UnsupportedModelError("XGBoost vector-leaf trees are not supported")
        left = np.asarray(t["left_children"], dtype=np.int64)
        right = np.asarray(t["right_children"], dtype=np.int64)
        cond = np.asarray(t["split_conditions"], dtype=np.float32).astype(F64)
        tb.add_tree(left, right, np.asarray(t["split_indices"], np.int64), cond, cond.reshape(-1, 1),
                    missing_left=np.asarray(t["default_left"], dtype=bool), target_offset=int(cls))
    base = _xgb_base_margin(objective, _parse_base_score(lmp["base_score"]))
    base = np.broadcast_to(base, (k,)) if base.size in (1, k) else base[:k]
    b = GraphBuilder()
    x = b.input("X", "float64", ["N", n_feat])
    raw = tb.emit(b, x, cast_input_float32=True, base_values=base)
    link = _XGB_LINK[objective]
    is_clf = hasattr(model, "classes_") or objective.startswith(("binary:", "multi:"))
    meta: Dict[str, Any] = {"source": {"framework": "xgboost", "framework_version": xgb.__version__,
                                       "model_type": type(model).__name__, "objective": objective},
                            "n_features": n_feat}
    if is_clf:
        classes = getattr(model, "classes_", None)
        if classes is None:
            classes = np.arange(max(2, k))
        if k == 1:
            proba = _binary_proba(b, raw) if link == "sigmoid" else None
            methods = add_classifier_outputs(b, raw, proba=proba, label_from="gt0", decision=raw, decision_ravel=True)
        else:
            proba = b.op("Softmax", [raw], axis=1)
            methods = add_classifier_outputs(b, raw, proba=proba, label_from="argmax", decision=raw)
        meta.update(task="classification", methods=methods, **classes_metadata(classes))
    else:
        meta.update(task="regression", methods=_finish_regression(b, raw, link))
    return Conversion(b.graph, json_safe(meta))


# ================================================================== LightGBM
_LGB_LINK = {"regression": "identity", "regression_l2": "identity", "regression_l1": "identity",
             "l1": "identity", "l2": "identity", "huber": "identity", "fair": "identity", "quantile": "identity",
             "mape": "identity", "poisson": "exp", "gamma": "exp", "tweedie": "exp", "binary": "sigmoid",
             "cross_entropy": "sigmoid", "xentropy": "sigmoid", "multiclass": "softmax", "softmax": "softmax",
             "multiclassova": "ovr", "lambdarank": "identity", "rank_xendcg": "identity"}


def _flatten_lgb_tree(root) -> Tuple[List[int], List[int], List[int], List[float], List[float], List[bool]]:
    left, right, feat, thr, val, miss = [], [], [], [], [], []
    # Preorder assignment of ids
    nodes = []

    def visit(node):
        idx = len(nodes)
        nodes.append(node)
        left.append(-1)
        right.append(-1)
        feat.append(-1)
        thr.append(0.0)
        val.append(0.0)
        miss.append(False)
        if "leaf_value" in node and "split_feature" not in node:
            val[idx] = float(node["leaf_value"])
            return idx
        if node.get("decision_type", "<=") != "<=":
            raise UnsupportedModelError("LightGBM categorical splits are not supported")
        t = float(node["threshold"])
        mt = node.get("missing_type", "None")
        if mt == "NaN":
            ml = bool(node.get("default_left", True))
        elif mt == "None":
            ml = 0.0 <= t  # LightGBM replaces NaN by 0.0 before comparing
        elif mt == "Zero":
            dl = bool(node.get("default_left", True))
            if dl != (0.0 <= t) or abs(t) <= 1e-35:
                raise UnsupportedModelError(
                    "LightGBM missing_type='Zero' split whose default direction differs from the comparison "
                    "for 0.0 is not supported")
            ml = dl
        else:
            raise UnsupportedModelError(f"LightGBM missing_type '{mt}' is not supported")
        feat[idx] = int(node["split_feature"])
        thr[idx] = t
        miss[idx] = ml
        l = visit(node["left_child"])
        r = visit(node["right_child"])
        left[idx], right[idx] = l, r
        return idx

    import sys
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 10000))
    try:
        visit(root)
    finally:
        sys.setrecursionlimit(old)
    return left, right, feat, thr, val, miss


def convert_lightgbm(model, n_features: Optional[int] = None, **_):
    import lightgbm as lgb
    booster = model.booster_ if hasattr(model, "booster_") else model
    best = getattr(booster, "best_iteration", 0) or 0
    dump = booster.dump_model(num_iteration=best if best > 0 else None)
    obj_tokens = str(dump.get("objective", "regression")).split()
    obj = obj_tokens[0]
    if obj not in _LGB_LINK:
        raise UnsupportedModelError(f"LightGBM objective '{obj}' is not supported")
    sig_scale = 1.0
    for tok in obj_tokens[1:]:
        if tok.startswith("sigmoid:"):
            sig_scale = float(tok.split(":", 1)[1])
    k = int(dump.get("num_tree_per_iteration", 1))
    n_feat = int(dump["max_feature_idx"]) + 1
    if n_features is not None and n_features != n_feat:
        raise UnsupportedModelError(f"n_features={n_features} but the booster has {n_feat}")
    infos = dump["tree_info"]
    n_iter = max(1, len(infos) // k)
    weight = 1.0 / n_iter if dump.get("average_output") else 1.0
    tb = TreeEnsembleBuilder(k, MODE_LEQ)
    for i, ti in enumerate(infos):
        if ti.get("num_cat", 0):
            raise UnsupportedModelError("LightGBM categorical splits are not supported")
        if "leaf_coeff" in json.dumps(ti["tree_structure"]):
            raise UnsupportedModelError("LightGBM linear trees are not supported")
        left, right, feat, thr, val, miss = _flatten_lgb_tree(ti["tree_structure"])
        tb.add_tree(left, right, feat, thr, np.asarray(val).reshape(-1, 1), missing_left=miss,
                    weight=weight, target_offset=i % k)
    b = GraphBuilder()
    x = b.input("X", "float64", ["N", n_feat])
    raw = tb.emit(b, x, cast_input_float32=False)
    link = _LGB_LINK[obj]
    meta: Dict[str, Any] = {"source": {"framework": "lightgbm", "framework_version": lgb.__version__,
                                       "model_type": type(model).__name__, "objective": obj},
                            "n_features": n_feat}
    is_clf = hasattr(model, "classes_") or link in ("softmax", "ovr") or obj == "binary"
    if is_clf:
        classes = getattr(model, "classes_", None)
        if classes is None:
            classes = np.arange(max(2, k))
        if link == "sigmoid":
            proba = _binary_proba(b, raw, sig_scale)
        elif link == "softmax":
            proba = b.op("Softmax", [raw], axis=1)
        elif link == "ovr":
            z = raw if sig_scale == 1.0 else b.op("Mul", [raw, b.const(np.asarray(sig_scale, F64))])
            proba = b.op("Sigmoid", [z])
        else:
            raise UnsupportedModelError(f"LightGBM objective '{obj}' cannot be used for classification")
        methods = add_classifier_outputs(b, proba, proba=proba, label_from="argmax",
                                         decision=raw, decision_ravel=(k == 1))
        meta.update(task="classification", methods=methods, **classes_metadata(classes))
    else:
        if sig_scale != 1.0 and link == "sigmoid":
            raw = b.op("Mul", [raw, b.const(np.asarray(sig_scale, F64))])
        meta.update(task="regression", methods=_finish_regression(b, raw, link))
    return Conversion(b.graph, json_safe(meta))


# =================================================================== adapters
def _is_xgb(m) -> bool:
    return type(m).__module__.split(".")[0] == "xgboost" and (hasattr(m, "get_booster") or
                                                              type(m).__name__ == "Booster")


def _is_lgb(m) -> bool:
    return type(m).__module__.split(".")[0] == "lightgbm" and (hasattr(m, "booster_") or
                                                               type(m).__name__ == "Booster")


register_adapter(Adapter("xgboost", "xgboost", "boosting", "3.4.1", _is_xgb, convert_xgboost,
                         lambda: ["XGBClassifier", "XGBRegressor", "Booster (gbtree)"], "beta"))
register_adapter(Adapter("lightgbm", "lightgbm", "boosting", "4.7.0", _is_lgb, convert_lightgbm,
                         lambda: ["LGBMClassifier", "LGBMRegressor", "Booster"], "beta"))


def export_xgboost_model(model, output_path, input_shape=None, **kwargs):
    """Legacy 2.x entry point; performs a real conversion."""
    from ..api import export
    return export(model, output_path, **kwargs)


def export_lightgbm_model(model, output_path, input_shape=None, **kwargs):
    """Legacy 2.x entry point; performs a real conversion."""
    from ..api import export
    return export(model, output_path, **kwargs)


def export_catboost_model(model, output_path, input_shape=None, **kwargs):
    """CatBoost conversion is not implemented (2.x returned fabricated results)."""
    raise UnsupportedModelError("CatBoost conversion is not implemented yet (planned for a later 3.x release)")
