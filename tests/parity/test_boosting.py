"""XGBoost and LightGBM parity, including missing values and early stopping."""

import warnings

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression

import mle_runtime as mle

RTOL, ATOL = 1e-9, 1e-9


def _nan(X, frac=0.15, seed=0):
    X = X.copy()
    X[np.random.default_rng(seed).random(X.shape) < frac] = np.nan
    return X


def _clf(classes, n=400):
    X, y = make_classification(n_samples=n, n_features=10, n_informative=6, n_classes=classes, random_state=0)
    return _nan(X), y


def _reg(n=400):
    X, y = make_regression(n_samples=n, n_features=10, noise=3.0, random_state=0)
    return _nan(X), y


def _compare(m, X, path, provider, methods=("predict", "predict_proba")):
    with mle.load(path, provider=provider) as s:
        for meth in methods:
            if not hasattr(m, meth) or meth not in s.metadata.methods:
                continue
            ref, got = np.asarray(getattr(m, meth)(X)), getattr(s, meth)(X)
            if meth == "predict" and s.metadata.task == "classification":
                np.testing.assert_array_equal(got, ref)
            elif ref.dtype == np.float32:
                # XGBoost sums leaf values in float32; MLE sums the same (float32-exact) leaf values in
                # float64. float32 accumulation error is bounded by n_trees * eps32 * max|partial sum|, so
                # compare relative to the output scale rather than element-wise near zero.
                scale = max(1.0, float(np.max(np.abs(ref))))
                np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6 * scale)
            else:
                np.testing.assert_allclose(got, ref, rtol=RTOL, atol=ATOL)


xgb = pytest.importorskip("xgboost")
lgb = pytest.importorskip("lightgbm")


@pytest.mark.parametrize("classes", [2, 4])
def test_xgboost_classifier(tmp_mle, provider, classes):
    X, y = _clf(classes)
    m = xgb.XGBClassifier(n_estimators=40, max_depth=4, learning_rate=0.2).fit(X, y)
    p = tmp_mle()
    mle.export(m, p)
    _compare(m, X, p, provider)


@pytest.mark.parametrize("objective", ["reg:squarederror", "reg:absoluteerror", "count:poisson"])
def test_xgboost_regressor(tmp_mle, provider, objective):
    X, y = _reg()
    if objective == "count:poisson":
        y = np.abs(y) / 10
    m = xgb.XGBRegressor(n_estimators=40, max_depth=4, objective=objective).fit(X, y)
    p = tmp_mle()
    mle.export(m, p)
    _compare(m, X, p, provider, methods=("predict",))


def test_xgboost_early_stopping_uses_best_iteration(tmp_mle):
    X, y = _clf(2, n=600)
    m = xgb.XGBClassifier(n_estimators=300, early_stopping_rounds=5, learning_rate=0.3)
    m.fit(X[:400], y[:400], eval_set=[(X[400:], y[400:])], verbose=False)
    assert m.best_iteration < 299
    p = tmp_mle()
    mle.export(m, p)
    _compare(m, X, p, "auto")


@pytest.mark.parametrize("classes", [2, 3])
def test_lightgbm_classifier(tmp_mle, provider, classes):
    X, y = _clf(classes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = lgb.LGBMClassifier(n_estimators=40, num_leaves=15, verbose=-1).fit(X, y)
    p = tmp_mle()
    mle.export(m, p)
    _compare(m, X, p, provider)


@pytest.mark.parametrize("objective", ["regression", "huber", "poisson"])
def test_lightgbm_regressor(tmp_mle, provider, objective):
    X, y = _reg()
    if objective == "poisson":
        y = np.abs(y) / 10
    m = lgb.LGBMRegressor(n_estimators=40, num_leaves=15, objective=objective, verbose=-1).fit(X, y)
    p = tmp_mle()
    mle.export(m, p)
    _compare(m, X, p, provider, methods=("predict",))


def test_lightgbm_zero_as_missing_is_rejected_or_exact(tmp_mle):
    X, y = _clf(2)
    X = np.nan_to_num(X)
    m = lgb.LGBMClassifier(n_estimators=10, zero_as_missing=True, verbose=-1).fit(X, y)
    p = tmp_mle()
    try:
        mle.export(m, p)
    except mle.UnsupportedModelError:
        return  # refusing is acceptable; silently approximating is not
    _compare(m, X, p, "auto")


def test_catboost_is_explicitly_unsupported(tmp_mle):
    with pytest.raises(mle.UnsupportedModelError):
        mle.export_catboost_model(object(), tmp_mle())


def test_export_validation_handles_float32_frameworks(tmp_mle):
    X, y = _clf(3)
    m = xgb.XGBClassifier(n_estimators=50, max_depth=5).fit(X, y)
    info = mle.export(m, tmp_mle(), example_inputs=X)
    proba = info["validation"]["methods"]["predict_proba"]
    assert info["validation"]["passed"] and proba["reference_dtype"] == "float32"
    assert proba["max_abs"] < 1e-6


@pytest.mark.parametrize("objective", ["binary:logistic", "binary:logitraw", "multi:softprob", "multi:softmax"])
def test_xgboost_booster_objectives(tmp_mle, objective):
    X, y = _clf(2 if objective.startswith("binary") else 3)
    params = {"objective": objective, "max_depth": 4}
    if objective.startswith("multi"):
        params["num_class"] = 3
    booster = xgb.train(params, xgb.DMatrix(X, label=y), num_boost_round=30)
    p = tmp_mle()
    info = mle.export(booster, p, example_inputs=X[:200])  # validated against the booster's own outputs
    assert info["validation"]["passed"] and "decision_function" in info["validation"]["methods"]
    margin = booster.predict(xgb.DMatrix(X), output_margin=True)
    with mle.load(p) as s:
        got = s.decision_function(X)
        scale = max(1.0, float(np.abs(margin).max()))
        np.testing.assert_allclose(got, margin, rtol=1e-6, atol=1e-6 * scale)
        if objective == "multi:softmax":
            np.testing.assert_array_equal(s.predict(X), booster.predict(xgb.DMatrix(X)).astype(np.int64))


@pytest.mark.parametrize("objective", ["binary", "multiclass", "regression"])
def test_lightgbm_native_booster(tmp_mle, objective):
    if objective == "regression":
        X, y = make_regression(n_samples=400, n_features=8, random_state=3)
        params = {"objective": "regression"}
    else:
        k = 2 if objective == "binary" else 3
        X, y = _clf(k)
        params = {"objective": objective, **({"num_class": k} if k > 2 else {})}
    booster = lgb.train({**params, "verbose": -1, "num_leaves": 15}, lgb.Dataset(X, y), num_boost_round=40)
    p = tmp_mle()
    mle.export(booster, p, example_inputs=X[:200])
    with mle.load(p) as s:
        out = s.predict_proba(X) if objective != "regression" else s.predict(X)
        ref = booster.predict(X)
        if objective == "binary":
            ref = np.column_stack([1 - ref, ref])
        np.testing.assert_allclose(out, ref, rtol=1e-9, atol=1e-9)
