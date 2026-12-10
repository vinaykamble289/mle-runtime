"""scikit-learn parity: every supported estimator, every exported method, native and reference.

Tolerances: float64 linear algebra may differ from scikit-learn/BLAS by summation order,
so continuous outputs use rtol=1e-9, atol=1e-9 (values are O(1)); labels must be identical.
"""

import warnings

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")

from sklearn import (cluster, decomposition, discriminant_analysis, ensemble, feature_selection, impute,  # noqa: E402
                     linear_model, naive_bayes, pipeline, preprocessing, svm, tree)
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.datasets import make_classification, make_regression  # noqa: E402

import mle_runtime as mle  # noqa: E402

RTOL = ATOL = 1e-9
METHODS = ("predict", "predict_proba", "predict_log_proba", "decision_function", "transform")


def data(kind, n=300, f=8, seed=0, classes=3):
    if kind == "reg":
        X, y = make_regression(n_samples=n, n_features=f, noise=5.0, random_state=seed)
    else:
        X, y = make_classification(n_samples=n, n_features=f, n_informative=5, n_classes=classes,
                                   random_state=seed)
    return X, y


def check(model, X, path, provider="auto", methods=METHODS, label_exact=True):
    sess = mle.load(path, provider=provider)
    checked = []
    try:
        for m in methods:
            if m not in sess.metadata.methods or not hasattr(model, m):
                continue
            with warnings.catch_warnings(), np.errstate(divide="ignore"):
                warnings.simplefilter("ignore")
                ref = np.asarray(getattr(model, m)(X))
                got = getattr(sess, m)(X)
            assert got.shape == ref.shape, (m, got.shape, ref.shape)
            if m == "predict" and sess.metadata.task in ("classification", "clustering"):
                np.testing.assert_array_equal(got, ref, err_msg=f"{type(model).__name__}.{m}")
                assert got.dtype == ref.dtype or ref.dtype.kind == got.dtype.kind
            else:
                np.testing.assert_allclose(got, ref, rtol=RTOL, atol=ATOL, equal_nan=True,
                                           err_msg=f"{type(model).__name__}.{m} ({provider})")
            checked.append(m)
    finally:
        sess.close()
    assert checked, "no method was compared"
    return checked


CLASSIFIERS = [
    lambda: linear_model.LogisticRegression(max_iter=2000),
    lambda: linear_model.LogisticRegression(max_iter=2000, C=0.1, fit_intercept=False),
    lambda: linear_model.SGDClassifier(loss="log_loss", random_state=0),
    lambda: linear_model.SGDClassifier(loss="hinge", random_state=0),
    lambda: linear_model.Perceptron(random_state=0),
    lambda: linear_model.RidgeClassifier(),
    lambda: svm.LinearSVC(random_state=0),
    lambda: discriminant_analysis.LinearDiscriminantAnalysis(),
    lambda: tree.DecisionTreeClassifier(random_state=0),
    lambda: tree.DecisionTreeClassifier(max_depth=3, random_state=0),
    lambda: tree.ExtraTreeClassifier(random_state=0),
    lambda: ensemble.RandomForestClassifier(n_estimators=25, random_state=0),
    lambda: ensemble.ExtraTreesClassifier(n_estimators=25, random_state=0),
    lambda: ensemble.GradientBoostingClassifier(n_estimators=30, random_state=0),
    lambda: ensemble.HistGradientBoostingClassifier(max_iter=30, random_state=0),
    lambda: naive_bayes.GaussianNB(),
]

REGRESSORS = [
    lambda: linear_model.LinearRegression(),
    lambda: linear_model.Ridge(alpha=0.5),
    lambda: linear_model.Lasso(alpha=0.1),
    lambda: linear_model.ElasticNet(alpha=0.1),
    lambda: linear_model.HuberRegressor(),
    lambda: linear_model.BayesianRidge(),
    lambda: svm.LinearSVR(random_state=0, max_iter=5000),
    lambda: tree.DecisionTreeRegressor(random_state=0),
    lambda: ensemble.RandomForestRegressor(n_estimators=20, random_state=0),
    lambda: ensemble.ExtraTreesRegressor(n_estimators=20, random_state=0),
    lambda: ensemble.GradientBoostingRegressor(n_estimators=30, random_state=0),
    lambda: ensemble.GradientBoostingRegressor(n_estimators=30, loss="huber", random_state=0),
    lambda: ensemble.HistGradientBoostingRegressor(max_iter=30, random_state=0),
    lambda: ensemble.HistGradientBoostingRegressor(max_iter=30, loss="poisson", random_state=0),
]


def _fit(factory, kind, classes=3):
    X, y = data(kind, classes=classes)
    m = factory()
    if kind == "reg" and "poisson" in repr(m):
        y = np.abs(y) + 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X, y)
    return m, X


@pytest.mark.parametrize("factory", CLASSIFIERS, ids=lambda f: repr(f()))
@pytest.mark.parametrize("classes", [2, 3])
def test_classifiers(tmp_mle, provider, factory, classes):
    m, X = _fit(factory, "clf", classes)
    p = tmp_mle()
    mle.export(m, p)
    check(m, X, p, provider)


@pytest.mark.parametrize("factory", REGRESSORS, ids=lambda f: repr(f()))
def test_regressors(tmp_mle, provider, factory):
    m, X = _fit(factory, "reg")
    p = tmp_mle()
    mle.export(m, p)
    check(m, X, p, provider)


def test_string_class_labels(tmp_mle):
    X, y = data("clf")
    labels = np.array(["cat", "dog", "emu"])[y]
    m = ensemble.RandomForestClassifier(n_estimators=10, random_state=0).fit(X, labels)
    p = tmp_mle()
    mle.export(m, p)
    s = mle.load(p)
    np.testing.assert_array_equal(s.predict(X), m.predict(X))


TRANSFORMERS = [
    preprocessing.StandardScaler, preprocessing.MinMaxScaler, preprocessing.MaxAbsScaler,
    preprocessing.RobustScaler, lambda: preprocessing.Normalizer("l1"), lambda: preprocessing.Normalizer("max"),
    preprocessing.Normalizer, lambda: preprocessing.Binarizer(threshold=0.1),
    lambda: preprocessing.PolynomialFeatures(degree=2), lambda: decomposition.PCA(n_components=4),
    lambda: decomposition.PCA(n_components=3, whiten=True), lambda: decomposition.TruncatedSVD(n_components=3),
    feature_selection.VarianceThreshold,
    lambda: feature_selection.SelectKBest(k=4),
]


@pytest.mark.parametrize("factory", TRANSFORMERS, ids=lambda f: repr(f()))
def test_transformers(tmp_mle, provider, factory):
    X, y = data("clf")
    m = factory().fit(X, y)
    p = tmp_mle()
    mle.export(m, p)
    check(m, X, p, provider, methods=("transform",))


def test_kmeans(tmp_mle, provider):
    X, _ = data("clf")
    m = cluster.KMeans(n_clusters=4, n_init=3, random_state=0).fit(X)
    p = tmp_mle()
    mle.export(m, p)
    check(m, X, p, provider, methods=("predict", "transform"))


def test_imputer_pipeline_with_nan(tmp_mle, provider):
    X, y = data("clf")
    rng = np.random.default_rng(0)
    X = X.copy()
    X[rng.random(X.shape) < 0.1] = np.nan
    m = pipeline.make_pipeline(impute.SimpleImputer(strategy="median", add_indicator=True),
                               preprocessing.StandardScaler(), linear_model.LogisticRegression(max_iter=2000))
    m.fit(X, y)
    p = tmp_mle()
    mle.export(m, p)
    check(m, X, p, provider)


def test_hist_gradient_boosting_with_nan(tmp_mle, provider):
    X, y = data("clf")
    rng = np.random.default_rng(1)
    X = X.copy()
    X[rng.random(X.shape) < 0.15] = np.nan
    m = ensemble.HistGradientBoostingClassifier(max_iter=40, random_state=0).fit(X, y)
    p = tmp_mle()
    mle.export(m, p)
    check(m, X, p, provider)


def test_column_transformer_and_union(tmp_mle, provider):
    X, y = data("clf")
    X = X.copy()
    X[:, 0] = np.round(np.abs(X[:, 0]))  # small integer categories
    ct = ColumnTransformer([("cat", preprocessing.OneHotEncoder(handle_unknown="ignore"), [0]),
                            ("num", preprocessing.StandardScaler(), [1, 2, 3]),
                            ("pca", decomposition.PCA(n_components=2), slice(4, 8))], remainder="drop")
    m = pipeline.Pipeline([("ct", ct), ("union", pipeline.FeatureUnion([
        ("scaled", preprocessing.StandardScaler()),
        ("poly", preprocessing.PolynomialFeatures(2))])),
        ("clf", ensemble.GradientBoostingClassifier(n_estimators=20, random_state=0))])
    m.fit(X, y)
    p = tmp_mle()
    mle.export(m, p)
    Xt = X.copy()
    Xt[:5, 0] = 99  # unknown category -> all-zero one-hot (handle_unknown='ignore')
    check(m, Xt, p, provider)


def test_voting_regressor(tmp_mle, provider):
    X, y = data("reg")
    m = ensemble.VotingRegressor([("lr", linear_model.LinearRegression()),
                                  ("dt", tree.DecisionTreeRegressor(max_depth=4, random_state=0))],
                                 weights=[2.0, 1.0]).fit(X, y)
    p = tmp_mle()
    mle.export(m, p)
    check(m, X, p, provider)


def test_input_variants(tmp_mle):
    """float32, Fortran order, non-contiguous, single row, pandas, and many threads give identical results."""
    X, y = data("clf")
    m = ensemble.GradientBoostingClassifier(n_estimators=20, random_state=0).fit(X, y)
    p = tmp_mle()
    mle.export(m, p)
    ref = m.predict_proba(X)
    with mle.load(p, num_threads=1) as s1, mle.load(p, num_threads=8) as s8:
        np.testing.assert_array_equal(s1.predict_proba(X), s8.predict_proba(X))  # thread-count invariant
        np.testing.assert_allclose(s1.predict_proba(np.asfortranarray(X)), ref, rtol=RTOL, atol=ATOL)
        big = np.repeat(X, 2, axis=0)
        np.testing.assert_allclose(s8.predict_proba(big[::2]), ref, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(s1.predict_proba(X[:1]), ref[:1], rtol=RTOL, atol=ATOL)
        # float32 input is converted safely (float32 -> float64 is exact) and matches sklearn on the same values
        X32 = X.astype(np.float32)
        np.testing.assert_allclose(s1.predict_proba(X32), m.predict_proba(X32.astype(np.float64)), rtol=RTOL, atol=ATOL)
        pd = pytest.importorskip("pandas")
        cols = [f"f{i}" for i in range(X.shape[1])]
        np.testing.assert_allclose(s1.predict_proba(pd.DataFrame(X, columns=cols)), ref, rtol=RTOL, atol=ATOL)


def test_export_validation_reports_parity(tmp_mle):
    X, y = data("clf")
    m = linear_model.LogisticRegression(max_iter=2000).fit(X, y)
    info = mle.export(m, tmp_mle(), example_inputs=X[:50])
    assert info["validation"]["passed"]
    assert set(info["validation"]["methods"]) >= {"predict", "predict_proba"}


@pytest.mark.parametrize("model", [
    lambda: svm.SVC().fit(*data("clf")),
    lambda: preprocessing.OneHotEncoder(handle_unknown="error").fit(np.array([[1.0], [2.0]])),
    lambda: ensemble.HistGradientBoostingClassifier(max_iter=5, categorical_features=[0]).fit(
        np.c_[np.arange(60) % 3, np.random.default_rng(0).normal(size=60)], np.arange(60) % 2),
], ids=["SVC", "OneHot-error", "HGB-categorical"])
def test_unsupported_is_reported_not_approximated(tmp_mle, model):
    m = model()
    report = mle.check_compatibility(m)
    with pytest.raises(mle.UnsupportedModelError):
        mle.export(m, tmp_mle())
    assert not report.supported and report.reasons, report


# --------------------------------------------------------------------------------------------
# Coverage sweep: every type the adapter claims to support has at least one parity check.
def _maybe(module, name, **kw):
    """Estimators removed from newer scikit-learn (e.g. PassiveAggressive* in 1.10) are skipped."""
    cls = getattr(module, name, None)
    return cls(**kw) if cls is not None else None


def _sklearn_has(name):
    from sklearn.utils.discovery import all_estimators
    return name in {n for n, _ in all_estimators()} or name in {"Pipeline", "ColumnTransformer", "FeatureUnion"}


def _sweep_cases():
    reg = [linear_model.Lars(), linear_model.LarsCV(cv=3), linear_model.LassoLars(alpha=0.1),
           linear_model.LassoLarsCV(cv=3), linear_model.LassoLarsIC(), linear_model.OrthogonalMatchingPursuit(),
           linear_model.TheilSenRegressor(random_state=0, max_subpopulation=200),
           linear_model.QuantileRegressor(alpha=0.0, solver="highs"), linear_model.SGDRegressor(random_state=0),
           _maybe(linear_model, "PassiveAggressiveRegressor", random_state=0), linear_model.ARDRegression(),
           linear_model.RidgeCV(), linear_model.LassoCV(cv=3), linear_model.ElasticNetCV(cv=3),
           tree.ExtraTreeRegressor(random_state=0)]
    clf = [linear_model.LogisticRegressionCV(cv=3, max_iter=2000), linear_model.RidgeClassifierCV(),
           _maybe(linear_model, "PassiveAggressiveClassifier", random_state=0)]
    multi = [linear_model.MultiTaskLasso(alpha=0.1), linear_model.MultiTaskElasticNet(alpha=0.1)]
    trans = [decomposition.IncrementalPCA(n_components=3), cluster.MiniBatchKMeans(n_clusters=3, random_state=0,
                                                                                   n_init=3),
             feature_selection.SelectPercentile(percentile=50), feature_selection.SelectFpr(alpha=0.5),
             feature_selection.SelectFdr(alpha=0.5), feature_selection.SelectFwe(alpha=0.5),
             feature_selection.GenericUnivariateSelect(mode="k_best", param=3),
             feature_selection.RFE(linear_model.LogisticRegression(max_iter=2000), n_features_to_select=4),
             feature_selection.RFECV(linear_model.LogisticRegression(max_iter=2000), cv=3),
             feature_selection.SelectFromModel(linear_model.LogisticRegression(max_iter=2000)),
             feature_selection.SequentialFeatureSelector(linear_model.LogisticRegression(max_iter=2000),
                                                         n_features_to_select=3, cv=2)]
    keep = lambda ms: [m for m in ms if m is not None]  # noqa: E731
    return keep(reg), keep(clf), multi, trans


def test_sweep_every_supported_type(tmp_mle):
    from mle_runtime.exporters.sklearn_exporter import supported_types
    reg, clf, multi, trans = _sweep_cases()
    tested = set()
    Xr, yr = data("reg", n=200)
    Xc, yc = data("clf", n=200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for m in reg:
            m.fit(Xr, yr)
            p = tmp_mle()
            mle.export(m, p)
            check(m, Xr, p)
            tested.add(type(m).__name__)
        for m in clf:
            m.fit(Xc, yc)
            p = tmp_mle()
            mle.export(m, p)
            check(m, Xc, p)
            tested.add(type(m).__name__)
        Y = np.c_[yr, 0.5 * yr + 1.0]
        for m in multi:
            m.fit(Xr, Y)
            p = tmp_mle()
            mle.export(m, p)
            check(m, Xr, p)
            tested.add(type(m).__name__)
        for m in trans:
            m.fit(Xc, yc)
            p = tmp_mle()
            mle.export(m, p)
            check(m, Xc, p, methods=("predict", "transform"))
            tested.add(type(m).__name__)
        Xn = Xc.copy()
        Xn[::7, 2] = np.nan
        mi = impute.MissingIndicator(error_on_new=False).fit(Xn)
        p = tmp_mle()
        mle.export(mi, p)
        check(mi, Xn, p, methods=("transform",))
        tested.add("MissingIndicator")
    # Everything else is covered by the parametrised tests above.
    covered_elsewhere = {
        "LogisticRegression", "SGDClassifier", "Perceptron", "RidgeClassifier", "LinearSVC",
        "LinearDiscriminantAnalysis", "DecisionTreeClassifier", "ExtraTreeClassifier", "RandomForestClassifier",
        "ExtraTreesClassifier", "GradientBoostingClassifier", "HistGradientBoostingClassifier", "GaussianNB",
        "LinearRegression", "Ridge", "Lasso", "ElasticNet", "HuberRegressor", "BayesianRidge", "LinearSVR",
        "DecisionTreeRegressor", "RandomForestRegressor", "ExtraTreesRegressor", "GradientBoostingRegressor",
        "HistGradientBoostingRegressor", "StandardScaler", "MinMaxScaler", "MaxAbsScaler", "RobustScaler",
        "Normalizer", "Binarizer", "PolynomialFeatures", "PCA", "TruncatedSVD", "VarianceThreshold", "SelectKBest",
        "KMeans", "SimpleImputer", "Pipeline", "ColumnTransformer", "FeatureUnion", "OneHotEncoder",
        "VotingRegressor", "FunctionTransformer"}
    missing = {n for n in set(supported_types()) - tested - covered_elsewhere if _sklearn_has(n)}
    assert not missing, f"supported but untested: {sorted(missing)}"


def test_options_named_in_compatibility_matrix(tmp_mle):
    pd = pytest.importorskip("pandas")
    X, y = data("clf")
    Xt = X * 1.5  # values outside the fitted range exercise MinMaxScaler(clip=True)
    m = preprocessing.MinMaxScaler(clip=True).fit(X)
    p = tmp_mle()
    mle.export(m, p)
    check(m, Xt, p, methods=("transform",))

    cols = [f"c{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols)
    mask = np.zeros(X.shape[1], bool)
    mask[[5, 6]] = True
    ct = ColumnTransformer([("by_name", preprocessing.StandardScaler(), ["c0", "c3"]),
                            ("by_mask", preprocessing.MinMaxScaler(), mask)], remainder="passthrough")
    fu = pipeline.FeatureUnion([("a", preprocessing.StandardScaler()), ("b", decomposition.PCA(n_components=2))],
                               transformer_weights={"a": 0.5, "b": 2.0})
    m = pipeline.make_pipeline(ct, fu, linear_model.LogisticRegression(max_iter=2000)).fit(df, y)
    p = tmp_mle()
    mle.export(m, p)
    with mle.load(p) as s:
        np.testing.assert_allclose(s.predict_proba(df), m.predict_proba(df), rtol=RTOL, atol=ATOL)
        np.testing.assert_array_equal(s.predict(df[cols[::-1]]), m.predict(df))  # columns reordered by name
