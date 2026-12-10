"""scikit-learn -> MLE-IR converters (native execution, no pickle).

Each converter reproduces the *inference* semantics of the estimator as
implemented in scikit-learn 1.2–1.9 (verified by tests/parity). Estimator
settings whose semantics cannot be reproduced exactly raise
UnsupportedModelError instead of producing approximate results.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ..errors import UnsupportedModelError
from ..ir.graph import GraphBuilder
from ..ops.registry import MODE_LEQ
from .base import (Adapter, Conversion, TreeEnsembleBuilder, add_classifier_outputs, classes_metadata,
                   json_safe, register_adapter)

F64 = np.float64

# ----------------------------------------------------------------- registry
_TRANSFORMERS: Dict[str, Callable] = {}
_ESTIMATORS: Dict[str, Callable] = {}


def transformer(*names):
    def deco(fn):
        for n in names:
            _TRANSFORMERS[n] = fn
        return fn
    return deco


def estimator(*names):
    def deco(fn):
        for n in names:
            _ESTIMATORS[n] = fn
        return fn
    return deco


def _name(m) -> str:
    return type(m).__name__


def _c(b: GraphBuilder, v, hint="c"):
    return b.const(np.asarray(v, dtype=F64), hint)


def _n_features(model) -> int:
    n = getattr(model, "n_features_in_", None)
    if n is None:
        raise UnsupportedModelError(f"{_name(model)} is not fitted (missing n_features_in_)")
    return int(n)


# ============================================================ transformers
# Signature: fn(b, x, model, n_in) -> (value_name, n_out)

@transformer("StandardScaler")
def _std(b, x, m, n):
    if getattr(m, "mean_", None) is not None and m.with_mean:
        x = b.op("Sub", [x, _c(b, m.mean_, "mean")])
    if getattr(m, "scale_", None) is not None and m.with_std:
        x = b.op("Div", [x, _c(b, m.scale_, "scale")])
    return x, n


@transformer("MinMaxScaler")
def _minmax(b, x, m, n):
    x = b.op("Mul", [x, _c(b, m.scale_, "scale")])
    x = b.op("Add", [x, _c(b, m.min_, "min")])
    if getattr(m, "clip", False):
        lo, hi = m.feature_range
        x = b.op("Clip", [x], min=float(lo), max=float(hi))
    return x, n


@transformer("MaxAbsScaler")
def _maxabs(b, x, m, n):
    return b.op("Div", [x, _c(b, m.scale_, "scale")]), n


@transformer("RobustScaler")
def _robust(b, x, m, n):
    if m.with_centering and m.center_ is not None:
        x = b.op("Sub", [x, _c(b, m.center_, "center")])
    if m.with_scaling and m.scale_ is not None:
        x = b.op("Div", [x, _c(b, m.scale_, "scale")])
    return x, n


@transformer("Normalizer")
def _normalizer(b, x, m, n):
    if m.norm == "l2":
        norms = b.op("Sqrt", [b.op("ReduceSum", [b.op("Mul", [x, x])], axes=[1], keepdims=1)])
    elif m.norm == "l1":
        norms = b.op("ReduceSum", [b.op("Abs", [x])], axes=[1], keepdims=1)
    elif m.norm == "max":
        norms = b.op("ReduceMax", [b.op("Abs", [x])], axes=[1], keepdims=1)
    else:
        raise UnsupportedModelError(f"Normalizer norm={m.norm!r}")
    zero = b.op("Equal", [norms, _c(b, 0.0)])
    norms = b.op("Where", [zero, _c(b, 1.0), norms])
    return b.op("Div", [x, norms]), n


@transformer("Binarizer")
def _binarizer(b, x, m, n):
    return b.op("Cast", [b.op("Greater", [x, _c(b, float(m.threshold))])], to=2), n


@transformer("SimpleImputer")
def _imputer(b, x, m, n):
    mv = m.missing_values
    if not (isinstance(mv, float) and np.isnan(mv)):
        raise UnsupportedModelError("SimpleImputer: only missing_values=np.nan is supported")
    stats = np.asarray(m.statistics_, dtype=F64)
    keep = ~np.isnan(stats)
    if getattr(m, "keep_empty_features", False):
        keep[:] = True
    filled = b.op("Where", [b.op("IsNaN", [x]), _c(b, np.where(np.isnan(stats), 0.0 if
                                                                getattr(m, "keep_empty_features", False) else np.nan, stats)), x])
    out, n_out = filled, n
    if not keep.all():
        out = b.op("Gather", [filled, b.const(np.flatnonzero(keep).astype(np.int64), "cols")], axis=1)
        n_out = int(keep.sum())
    if getattr(m, "add_indicator", False) and m.indicator_ is not None:
        ind, n_ind = _missing_indicator(b, x, m.indicator_, n)
        out = b.op("Concat", [out, ind], axis=1)
        n_out += n_ind
    return out, n_out


@transformer("MissingIndicator")
def _missing_indicator(b, x, m, n):
    mv = m.missing_values
    if not (isinstance(mv, float) and np.isnan(mv)):
        raise UnsupportedModelError("MissingIndicator: only missing_values=np.nan is supported")
    if getattr(m, "error_on_new", True) and m.features == "missing-only":
        pass  # sklearn raises at predict time when a new feature has NaNs; we cannot raise in-graph
    feats = np.asarray(m.features_, dtype=np.int64)
    nan = b.op("IsNaN", [x])
    sel = b.op("Gather", [nan, b.const(feats, "cols")], axis=1)
    if getattr(m, "error_on_new", True) and m.features == "missing-only" and len(feats) < n:
        raise UnsupportedModelError("MissingIndicator(error_on_new=True, features='missing-only') raises at "
                                    "predict time for new missing features; set error_on_new=False to export")
    return b.op("Cast", [sel], to=2), len(feats)


@transformer("PolynomialFeatures")
def _poly(b, x, m, n):
    powers = np.asarray(m.powers_, dtype=F64)  # [n_out, n_in]
    xe = b.op("Unsqueeze", [x], axes=[1])
    p = b.op("Pow", [xe, _c(b, powers[None, :, :], "powers")])
    return b.op("ReduceProd", [p], axes=[2], keepdims=0), powers.shape[0]


@transformer("PCA", "IncrementalPCA")
def _pca(b, x, m, n):
    comps = np.asarray(m.components_, dtype=F64)
    bias = -(np.asarray(m.mean_, dtype=F64).reshape(1, -1) @ comps.T)
    y = b.op("Gemm", [x, _c(b, comps, "components"), _c(b, bias, "bias")], transB=1)
    if m.whiten:
        scale = np.sqrt(np.asarray(m.explained_variance_, dtype=F64))
        scale[scale < np.finfo(F64).eps] = np.finfo(F64).eps
        y = b.op("Div", [y, _c(b, scale, "whiten")])
    return y, comps.shape[0]


@transformer("TruncatedSVD")
def _tsvd(b, x, m, n):
    comps = np.asarray(m.components_, dtype=F64)
    return b.op("Gemm", [x, _c(b, comps, "components")], transB=1), comps.shape[0]


@transformer("VarianceThreshold", "SelectKBest", "SelectPercentile", "SelectFromModel", "SelectFpr",
             "SelectFdr", "SelectFwe", "GenericUnivariateSelect", "RFE", "RFECV", "SequentialFeatureSelector")
def _selector(b, x, m, n):
    idx = np.flatnonzero(m.get_support()).astype(np.int64)
    return b.op("Gather", [x, b.const(idx, "cols")], axis=1), len(idx)


@transformer("OneHotEncoder")
def _onehot(b, x, m, n):
    if m.handle_unknown not in ("ignore", "infrequent_if_exist"):
        raise UnsupportedModelError("OneHotEncoder(handle_unknown='error') raises at predict time on unknown "
                                    "categories, which cannot be reproduced in a graph; use handle_unknown='ignore'")
    if getattr(m, "drop_idx_", None) is not None:
        raise UnsupportedModelError("OneHotEncoder with drop=... is not supported yet")
    if getattr(m, "_infrequent_enabled", False):
        raise UnsupportedModelError("OneHotEncoder with infrequent categories is not supported yet")
    parts = []
    total = 0
    for j, cats in enumerate(m.categories_):
        cats = np.asarray(cats)
        if cats.dtype.kind not in "iuf":
            raise UnsupportedModelError("OneHotEncoder: only numeric categories are supported")
        if np.isnan(cats.astype(F64)).any():
            raise UnsupportedModelError("OneHotEncoder: NaN categories are not supported")
        col = b.op("Gather", [x, b.const(np.asarray([j], np.int64), "col")], axis=1)  # [N,1]
        eq = b.op("Equal", [col, _c(b, cats.astype(F64).reshape(1, -1), "cats")])
        parts.append(b.op("Cast", [eq], to=2))
        total += len(cats)
    return b.op("Concat", parts, axis=1), total


@transformer("FunctionTransformer")
def _function_transformer(b, x, m, n):
    # Only the identity form (func=None) is reproducible; it is also what ColumnTransformer
    # uses internally for remainder="passthrough". Arbitrary Python callables are not.
    if m.func is not None:
        raise UnsupportedModelError("FunctionTransformer with a Python function cannot be converted "
                                    "(only func=None, the identity, is supported)")
    return x, n


@transformer("ColumnTransformer")
def _column_transformer(b, x, m, n):
    parts = []
    total = 0
    names_in = list(getattr(m, "feature_names_in_", [])) if hasattr(m, "feature_names_in_") else None
    for name, trans, cols in m.transformers_:
        if trans == "drop":
            continue
        idx = _resolve_columns(cols, n, names_in)
        if len(idx) == 0:
            continue
        sub = b.op("Gather", [x, b.const(np.asarray(idx, np.int64), "cols")], axis=1)
        if trans == "passthrough":
            parts.append(sub)
            total += len(idx)
        else:
            y, k = convert_transformer(b, sub, trans, len(idx))
            parts.append(y)
            total += k
    if not parts:
        raise UnsupportedModelError("ColumnTransformer produces no columns")
    return (parts[0] if len(parts) == 1 else b.op("Concat", parts, axis=1)), total


def _resolve_columns(cols, n, names_in) -> List[int]:
    if isinstance(cols, slice):
        return list(range(n))[cols]
    arr = np.asarray(cols)
    if arr.dtype == bool:
        return list(np.flatnonzero(arr))
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.dtype.kind in "iu":
        return [int(c) % n for c in arr]
    if names_in is None:
        raise UnsupportedModelError("ColumnTransformer selects columns by name but feature names are unknown")
    out = []
    for c in arr:
        if c not in names_in:
            raise UnsupportedModelError(f"column {c!r} not found")
        out.append(names_in.index(c))
    return out


@transformer("FeatureUnion")
def _feature_union(b, x, m, n):
    parts, total = [], 0
    weights = getattr(m, "transformer_weights", None) or {}
    for name, trans in m.transformer_list:
        if trans == "drop" or trans is None:
            continue
        if trans == "passthrough":
            y, k = x, n
        else:
            y, k = convert_transformer(b, x, trans, n)
        if name in weights:
            y = b.op("Mul", [y, _c(b, float(weights[name]))])
        parts.append(y)
        total += k
    return b.op("Concat", parts, axis=1), total


@transformer("Pipeline")
def _pipeline_transform(b, x, m, n):
    for _, step in m.steps:
        if step is None or step == "passthrough":
            continue
        x, n = convert_transformer(b, x, step, n)
    return x, n


def convert_transformer(b, x, m, n):
    fn = _TRANSFORMERS.get(_name(m))
    if fn is None:
        raise UnsupportedModelError(
            f"transformer {_name(m)} is not supported. Supported transformers: {', '.join(sorted(_TRANSFORMERS))}")
    return fn(b, x, m, n)


# ============================================================== estimators
# Signature: fn(b, x, model, n_in) -> (methods: dict, extra_metadata: dict)

_LINEAR_REGRESSORS = ("LinearRegression", "Ridge", "RidgeCV", "Lasso", "LassoCV", "ElasticNet", "ElasticNetCV",
                      "LassoLars", "LassoLarsCV", "LassoLarsIC", "Lars", "LarsCV", "OrthogonalMatchingPursuit",
                      "SGDRegressor", "BayesianRidge", "ARDRegression", "HuberRegressor", "TheilSenRegressor",
                      "LinearSVR", "PassiveAggressiveRegressor", "QuantileRegressor",
                      "MultiTaskLasso", "MultiTaskElasticNet")


@estimator(*_LINEAR_REGRESSORS)
def _linear_regressor(b, x, m, n):
    coef = np.asarray(m.coef_, dtype=F64)
    intercept = np.asarray(getattr(m, "intercept_", 0.0), dtype=F64)
    single = coef.ndim == 1
    W = coef.reshape(1, -1) if single else coef
    bias = np.broadcast_to(intercept, (W.shape[0],)).copy()
    y = b.op("Gemm", [x, _c(b, W, "coef"), _c(b, bias, "intercept")], transB=1)
    if single:
        y = b.op("Reshape", [y], shape=[-1])
    b.rename(y, "prediction")
    b.output("prediction", "float64", ["N"] if single else ["N", W.shape[0]])
    return {"predict": {"output": "prediction"}}, {"task": "regression"}


_LINEAR_CLASSIFIERS = ("LogisticRegression", "LogisticRegressionCV", "SGDClassifier", "Perceptron",
                       "RidgeClassifier", "RidgeClassifierCV", "LinearSVC", "PassiveAggressiveClassifier",
                       "LinearDiscriminantAnalysis")


@estimator(*_LINEAR_CLASSIFIERS)
def _linear_classifier(b, x, m, n):
    coef = np.atleast_2d(np.asarray(m.coef_, dtype=F64))  # binary RidgeClassifier stores a 1-D coef_
    intercept = np.asarray(m.intercept_, dtype=F64).reshape(-1)
    classes = m.classes_
    scores = b.op("Gemm", [x, _c(b, coef, "coef"), _c(b, intercept, "intercept")], transB=1)  # [N, k]
    binary = coef.shape[0] == 1
    name = _name(m)
    proba = None
    if name in ("LogisticRegression", "LogisticRegressionCV", "LinearDiscriminantAnalysis") or \
            (name == "SGDClassifier" and m.loss == "log_loss"):
        if binary:
            p = b.op("Sigmoid", [scores])
            proba = b.op("Concat", [b.op("Sub", [_c(b, 1.0), p]), p], axis=1)
        elif name in ("LogisticRegression", "LogisticRegressionCV"):
            ovr = _logreg_is_ovr(m)
            proba = _ovr_normalize(b, b.op("Sigmoid", [scores]), coef.shape[0]) if ovr else b.op("Softmax", [scores], axis=1)
        elif name == "LinearDiscriminantAnalysis":
            proba = b.op("Softmax", [scores], axis=1)
        else:  # SGDClassifier log_loss multiclass: OvR normalized expit
            proba = _ovr_normalize(b, b.op("Sigmoid", [scores]), coef.shape[0])
    methods = add_classifier_outputs(b, scores, proba=proba, label_from="gt0" if binary else "argmax",
                                     decision=scores, decision_ravel=binary)
    return methods, {"task": "classification", **classes_metadata(classes)}


def _logreg_is_ovr(m) -> bool:
    mc = getattr(m, "multi_class", "deprecated")
    if mc == "ovr":
        return True
    if mc == "multinomial":
        return False
    import sklearn
    major, minor = (int(v) for v in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 8):
        return False  # sklearn >= 1.8 always uses softmax for multiclass predict_proba
    return getattr(m, "solver", "lbfgs") == "liblinear"


def _ovr_normalize(b, prob, k):
    s = b.op("ReduceSum", [prob], axes=[1], keepdims=1)
    zero = b.op("Equal", [s, _c(b, 0.0)])
    prob = b.op("Where", [zero, _c(b, 1.0), prob])
    s = b.op("Where", [zero, _c(b, float(k)), s])
    return b.op("Div", [prob, s])


# ---------------------------------------------------------------- trees
def _tree_arrays(tree):
    t = tree.tree_
    missing = getattr(t, "missing_go_to_left", None)
    return t.children_left, t.children_right, t.feature, t.threshold, np.asarray(t.value, dtype=F64), missing


def _add_sklearn_tree(builder, est, mode, weight=1.0, target_offset=0, normalize=False, output=None):
    left, right, feat, thr, value, missing = _tree_arrays(est)
    if est.tree_.n_outputs > 1 and normalize:
        raise UnsupportedModelError("multi-output classification trees are not supported")
    if normalize:
        v = value[:, 0, :]
        s = v.sum(axis=1, keepdims=True)
        s[s == 0.0] = 1.0
        vals = v / s
    elif output is not None:
        vals = value[:, output, 0:1]
    else:
        vals = value[:, :, 0]  # regression: [n_nodes, n_outputs]
    builder.add_tree(left, right, feat, thr, vals, missing_left=missing, weight=weight,
                     target_offset=target_offset)


@estimator("DecisionTreeClassifier", "ExtraTreeClassifier", "RandomForestClassifier", "ExtraTreesClassifier")
def _forest_classifier(b, x, m, n):
    trees = getattr(m, "estimators_", None) or [m]
    if getattr(m, "n_outputs_", 1) != 1:
        raise UnsupportedModelError("multi-output classifiers are not supported")
    k = len(m.classes_)
    tb = TreeEnsembleBuilder(k, MODE_LEQ)
    for t in trees:
        _add_sklearn_tree(tb, t, MODE_LEQ, normalize=True)
    proba = tb.emit(b, x, aggregate=1, cast_input_float32=True)
    methods = add_classifier_outputs(b, proba, proba=proba, label_from="argmax")
    return methods, {"task": "classification", **classes_metadata(m.classes_)}


@estimator("DecisionTreeRegressor", "ExtraTreeRegressor", "RandomForestRegressor", "ExtraTreesRegressor")
def _forest_regressor(b, x, m, n):
    trees = getattr(m, "estimators_", None) or [m]
    n_out = int(getattr(m, "n_outputs_", 1))
    tb = TreeEnsembleBuilder(n_out, MODE_LEQ)
    for t in trees:
        _add_sklearn_tree(tb, t, MODE_LEQ)
    y = tb.emit(b, x, aggregate=1, cast_input_float32=True)
    if n_out == 1:
        y = b.op("Reshape", [y], shape=[-1])
    b.rename(y, "prediction")
    b.output("prediction", "float64", ["N"] if n_out == 1 else ["N", n_out])
    return {"predict": {"output": "prediction"}}, {"task": "regression"}


def _gb_baseline(m, n):
    init = m.init_
    if init == "zero":
        return np.zeros(m.estimators_.shape[1])
    if _name(init) not in ("DummyClassifier", "DummyRegressor"):
        raise UnsupportedModelError("GradientBoosting with a custom init estimator is not supported")
    return np.asarray(m._raw_predict_init(np.zeros((1, n), dtype=np.float32)), dtype=F64).ravel()


@estimator("GradientBoostingRegressor")
def _gbr(b, x, m, n):
    base = _gb_baseline(m, n)
    tb = TreeEnsembleBuilder(1, MODE_LEQ)
    for stage in m.estimators_:
        _add_sklearn_tree(tb, stage[0], MODE_LEQ, weight=m.learning_rate)
    y = tb.emit(b, x, cast_input_float32=True, base_values=base)
    y = b.op("Reshape", [y], shape=[-1])
    b.rename(y, "prediction")
    b.output("prediction", "float64", ["N"])
    return {"predict": {"output": "prediction"}}, {"task": "regression"}


@estimator("GradientBoostingClassifier")
def _gbc(b, x, m, n):
    loss = getattr(m, "loss", "log_loss")
    if loss not in ("log_loss", "deviance"):
        raise UnsupportedModelError(f"GradientBoostingClassifier(loss={loss!r}) is not supported")
    k = m.estimators_.shape[1]
    base = _gb_baseline(m, n)
    tb = TreeEnsembleBuilder(k, MODE_LEQ)
    for stage in m.estimators_:
        for j, t in enumerate(stage):
            _add_sklearn_tree(tb, t, MODE_LEQ, weight=m.learning_rate, target_offset=j)
    raw = tb.emit(b, x, cast_input_float32=True, base_values=base)
    if k == 1:
        p = b.op("Sigmoid", [raw])
        proba = b.op("Concat", [b.op("Sub", [_c(b, 1.0), p]), p], axis=1)
        methods = add_classifier_outputs(b, raw, proba=proba, label_from="ge0", decision=raw, decision_ravel=True)
    else:
        proba = b.op("Softmax", [raw], axis=1)
        methods = add_classifier_outputs(b, raw, proba=proba, label_from="argmax", decision=raw)
    return methods, {"task": "classification", **classes_metadata(m.classes_)}


def _hgb_trees(b, x, m, n_out):
    if getattr(m, "is_categorical_", None) is not None and np.any(m.is_categorical_):
        raise UnsupportedModelError("HistGradientBoosting with categorical features is not supported yet")
    tb = TreeEnsembleBuilder(n_out, MODE_LEQ)
    for it in m._predictors:
        for j, pred in enumerate(it):
            nodes = pred.nodes
            if np.any(nodes["is_categorical"]):
                raise UnsupportedModelError("categorical splits are not supported yet")
            leaf = nodes["is_leaf"].astype(bool)
            tb.add_tree(np.where(leaf, -1, nodes["left"].astype(np.int64)), nodes["right"].astype(np.int64),
                        nodes["feature_idx"], nodes["num_threshold"], nodes["value"].reshape(-1, 1),
                        missing_left=nodes["missing_go_to_left"].astype(bool), target_offset=j, is_leaf=leaf)
    base = np.asarray(m._baseline_prediction, dtype=F64).ravel()
    return tb.emit(b, x, cast_input_float32=False, base_values=base)


@estimator("HistGradientBoostingRegressor")
def _hgbr(b, x, m, n):
    raw = _hgb_trees(b, x, m, 1)
    link = type(m._loss.link).__name__
    if link == "LogLink":
        raw = b.op("Exp", [raw])
    elif link != "IdentityLink":
        raise UnsupportedModelError(f"HistGradientBoostingRegressor with link {link} is not supported")
    y = b.op("Reshape", [raw], shape=[-1])
    b.rename(y, "prediction")
    b.output("prediction", "float64", ["N"])
    return {"predict": {"output": "prediction"}}, {"task": "regression"}


@estimator("HistGradientBoostingClassifier")
def _hgbc(b, x, m, n):
    k = int(m.n_trees_per_iteration_)
    raw = _hgb_trees(b, x, m, k)
    if k == 1:
        p = b.op("Sigmoid", [raw])
        proba = b.op("Concat", [b.op("Sub", [_c(b, 1.0), p]), p], axis=1)
        methods = add_classifier_outputs(b, raw, proba=proba, label_from="gt0", decision=raw, decision_ravel=True)
    else:
        proba = b.op("Softmax", [raw], axis=1)
        methods = add_classifier_outputs(b, proba, proba=proba, label_from="argmax", decision=raw)
    return methods, {"task": "classification", **classes_metadata(m.classes_)}


@estimator("KMeans", "MiniBatchKMeans")
def _kmeans(b, x, m, n):
    d2 = b.op("SquaredEuclidean", [x, _c(b, m.cluster_centers_, "centers")])
    label = b.op("ArgMin", [d2], axis=1, keepdims=0)
    b.rename(label, "label")
    b.output("label", "int64", ["N"])
    dist = b.op("Sqrt", [d2])
    b.rename(dist, "distances")
    b.output("distances", "float64", ["N", int(m.n_clusters)])
    return ({"predict": {"output": "label"}, "transform": {"output": "distances"}},
            {"task": "clustering"})


@estimator("GaussianNB")
def _gnb(b, x, m, n):
    theta = np.asarray(m.theta_, dtype=F64)
    var = np.asarray(m.var_, dtype=F64)
    log_prior = np.log(np.asarray(m.class_prior_, dtype=F64))
    a = -0.5 * np.sum(np.log(2.0 * np.pi * var), axis=1)  # [C]
    d = b.op("Sub", [b.op("Unsqueeze", [x], axes=[1]), _c(b, theta[None], "theta")])  # [N,C,F]
    q = b.op("ReduceSum", [b.op("Div", [b.op("Mul", [d, d]), _c(b, var[None], "var")])], axes=[2], keepdims=0)
    nij = b.op("Sub", [_c(b, a, "a"), b.op("Mul", [_c(b, 0.5), q])])
    jll = b.op("Add", [_c(b, log_prior, "log_prior"), nij])
    logp = b.op("LogSoftmax", [jll], axis=1)
    proba = b.op("Exp", [logp])
    methods = add_classifier_outputs(b, jll, proba=proba, label_from="argmax")
    return methods, {"task": "classification", **classes_metadata(m.classes_)}


@estimator("VotingRegressor")
def _voting_regressor(b, x, m, n):
    preds = []
    w = np.asarray(m.weights if m.weights is not None else np.ones(len(m.estimators_)), dtype=F64)
    for est in m.estimators_:
        meths, _ = _convert_estimator_into(b, x, est, n, prefix=b.fresh("v"))
        preds.append(meths["predict"]["output"])
    stacked = b.op("Concat", [b.op("Unsqueeze", [p], axes=[1]) for p in preds], axis=1)  # [N, E]
    avg = b.op("Div", [b.op("ReduceSum", [b.op("Mul", [stacked, _c(b, w)])], axes=[1], keepdims=0),
                       _c(b, w.sum())])
    b.rename(avg, "prediction")
    b.output("prediction", "float64", ["N"])
    return {"predict": {"output": "prediction"}}, {"task": "regression"}


def _convert_estimator_into(b, x, est, n, prefix):
    """Convert a sub-estimator, renaming its outputs with ``prefix`` and removing them from graph outputs."""
    fn = _ESTIMATORS.get(_name(est))
    if fn is None:
        raise UnsupportedModelError(f"estimator {_name(est)} is not supported")
    n_outputs_before = len(b.graph.outputs)
    methods, extra = fn(b, x, est, n)
    new_outs = b.graph.outputs[n_outputs_before:]
    del b.graph.outputs[n_outputs_before:]
    renamed = {}
    for vi in new_outs:
        renamed[vi.name] = b.rename(vi.name, f"{prefix}_{vi.name}")
    for k, spec in methods.items():
        spec["output"] = renamed.get(spec["output"], spec["output"])
    return methods, extra


# ============================================================== top level
def _detect(model) -> bool:
    try:
        import sklearn.base
    except ImportError:
        return False
    return isinstance(model, sklearn.base.BaseEstimator)


def convert_sklearn(model, n_features: Optional[int] = None, feature_names=None, **_ignored) -> Conversion:
    import sklearn
    b = GraphBuilder()
    est = model
    pre = []
    if _name(model) == "Pipeline":
        steps = [s for _, s in model.steps if s is not None and s != "passthrough"]
        if not steps:
            raise UnsupportedModelError("empty Pipeline")
        pre, est = steps[:-1], steps[-1]
    n = n_features or _n_features(model)
    x = b.input("X", "float64", ["N", n])
    cur, k = x, n
    for step in pre:
        cur, k = convert_transformer(b, cur, step, k)
    name = _name(est)
    if name in _ESTIMATORS:
        methods, extra = _ESTIMATORS[name](b, cur, est, k)
    elif name in _TRANSFORMERS:
        out, k_out = convert_transformer(b, cur, est, k)
        if out == x:
            b.op("Identity", [x], outputs=["transformed"])
        else:
            b.rename(out, "transformed")
        b.output("transformed", "float64", ["N", k_out])
        methods, extra = {"transform": {"output": "transformed"}}, {"task": "transform"}
    else:
        raise UnsupportedModelError(
            f"scikit-learn estimator {name} is not supported. Supported estimators: "
            f"{', '.join(sorted(_ESTIMATORS))}; transformers: {', '.join(sorted(_TRANSFORMERS))}")
    fnames = feature_names
    if fnames is None and hasattr(model, "feature_names_in_"):
        fnames = [str(f) for f in model.feature_names_in_]
    meta = {
        "task": extra.pop("task"),
        "methods": methods,
        "n_features": n,
        "source": {"framework": "scikit-learn", "framework_version": sklearn.__version__,
                   "model_type": _name(model), "final_estimator": name},
        **extra,
    }
    if fnames is not None:
        meta["feature_names"] = list(fnames)
    return Conversion(b.graph, json_safe(meta))


def supported_types() -> List[str]:
    return sorted(set(_ESTIMATORS) | set(_TRANSFORMERS) | {"Pipeline"})


ADAPTER = register_adapter(Adapter(
    framework="scikit-learn", package="sklearn", extra="sklearn", tested_versions="1.9.1",
    detect=_detect, convert=convert_sklearn, supported_types=supported_types, status="beta"))


def export_sklearn_model(model, output_path, input_shape=None, **kwargs):
    """Legacy 2.x entry point. Now performs a real native conversion (no pickle)."""
    from ..api import export
    n = None
    if input_shape is not None:
        n = int(input_shape[-1]) if len(input_shape) else None
    return export(model, output_path, n_features=n, **kwargs)
