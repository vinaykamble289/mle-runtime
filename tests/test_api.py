"""Public API, providers/fallback, 2.x compatibility shims and migration."""

import importlib
import json
import pickle
import struct
import subprocess
import sys
import warnings

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import mle_runtime as mle
from mle_runtime import _native


@pytest.fixture(scope="module")
def iris():
    return load_iris(return_X_y=True)


@pytest.fixture
def rf_path(tmp_mle, iris):
    X, y = iris
    p = tmp_mle()
    mle.export(RandomForestClassifier(10, random_state=0).fit(X, y), p)
    return p


def test_import_does_not_import_frameworks():
    code = ("import sys, mle_runtime; bad=[m for m in ('sklearn','xgboost','lightgbm','onnx','torch','pandas') "
            "if m in sys.modules]; print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_version_is_consistent():
    assert mle.__version__ == importlib.import_module("mle_runtime._version").__version__
    if _native.available():
        assert _native.core().__version__ == mle.__version__


def test_session_basics(rf_path, iris):
    X, _ = iris
    with mle.load(rf_path) as s:
        assert s.metadata.framework == "scikit-learn"
        assert s.metadata.model_type == "RandomForestClassifier"
        assert s.inputs[0]["name"] == "X"
        assert set(s.metadata.methods) >= {"predict", "predict_proba"}
        assert s.predict(X).shape == (150,)
        with pytest.raises(mle.MLEError):
            s.transform(X)  # not exported for classifiers
        with pytest.raises(mle.InferenceError):
            s.predict(X[:, :3])  # wrong feature count


def test_unsafe_input_cast_is_rejected(tmp_mle, iris):
    X, y = iris
    p = tmp_mle()
    b = mle.export(LogisticRegression(max_iter=500).fit(X, y), p)
    with mle.load(p) as s:
        with pytest.raises((TypeError, mle.InferenceError, ValueError)):
            s.predict(X.astype(np.complex128))
        Xi = np.round(X * 10).astype(np.int64)  # int64 -> float64 is a safe cast
        np.testing.assert_array_equal(s.predict(Xi), s.predict(Xi.astype(np.float64)))


def test_reference_provider_is_explicit(rf_path, iris):
    X, _ = iris
    with mle.load(rf_path, provider="reference") as r, mle.load(rf_path, provider="cpu") as c:
        assert r.provider == "reference" and c.provider == "cpu"
        np.testing.assert_array_equal(r.predict_proba(X), c.predict_proba(X))


def test_fallback_requires_opt_in_and_warns(rf_path, monkeypatch):
    def unavailable():
        raise mle.NativeRuntimeUnavailableError("simulated")
    monkeypatch.setattr(_native, "core", unavailable)
    monkeypatch.setattr(_native, "available", lambda: False)
    with pytest.raises(mle.NativeRuntimeUnavailableError):
        mle.load(rf_path)
    with pytest.warns(RuntimeWarning, match="reference"):
        s = mle.load(rf_path, allow_fallback=True)
    assert s.provider == "reference"
    s.close()


def test_unknown_provider_rejected(rf_path):
    with pytest.raises(ValueError):
        mle.load(rf_path, provider="cuda")


def test_inspect_and_validate(rf_path):
    info = mle.inspect(rf_path)
    assert info["format_version"] == "3.0" and info["integrity"] == "verified"
    assert [s["name"] for s in info["sections"]][:4] == ["metadata", "graph", "tensor_index", "tensor_data"]
    rep = mle.validate(rf_path)
    assert rep["valid"] and "graph" in rep["checks"]


def test_compressed_artifacts_load_and_match(tmp_mle, iris):
    X, y = iris
    m = RandomForestClassifier(10, random_state=0).fit(X, y)
    a, b = tmp_mle(), tmp_mle()
    mle.export(m, a)
    mle.export(m, b, compress=True)
    with mle.load(a) as sa, mle.load(b) as sb:
        np.testing.assert_array_equal(sa.predict_proba(X), sb.predict_proba(X))


def test_signed_export_and_verified_load(tmp_mle, iris):
    pytest.importorskip("cryptography")
    from mle_runtime.security.signing import generate_keypair
    X, y = iris
    priv, pub = generate_keypair()
    p = tmp_mle()
    mle.export(LogisticRegression(max_iter=500).fit(X, y), p, signing_key=priv)
    with mle.load(p, public_key=pub) as s:
        assert s.predict(X).shape == (150,)
    _, other = generate_keypair()
    with pytest.raises(mle.SignatureError):
        mle.load(p, public_key=other)


def test_optimization_levels_preserve_outputs(tmp_mle, iris):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = iris
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X, y)
    outs = []
    for level in (0, 1, 2, 3):
        p = tmp_mle()
        mle.export(m, p, optimization_level=level)
        with mle.load(p) as s:
            outs.append(s.predict_proba(X))
    for o in outs[1:]:
        np.testing.assert_allclose(o, outs[0], rtol=1e-12, atol=1e-15)


def test_check_compatibility(iris):
    X, y = iris
    assert mle.check_compatibility(LogisticRegression(max_iter=500).fit(X, y)).supported
    rep = mle.check_compatibility(object())
    assert not rep.supported and rep.reasons


def test_supported_frameworks_and_providers():
    names = {f["framework"] for f in mle.supported_frameworks()}
    assert {"scikit-learn", "xgboost", "lightgbm", "onnx"} <= names
    provs = {p["name"]: p for p in mle.available_providers()}
    assert provs["reference"]["available"]


def test_legacy_api_works(tmp_path, iris):
    X, y = iris
    path = str(tmp_path / "legacy_api.mle")
    info = mle.export_model(LogisticRegression(max_iter=500).fit(X, y), path, input_shape=(1, 4))
    assert info["file_size_bytes"] > 0
    rt = mle.load_model(path)
    out = rt.run([X])
    assert len(out) >= 1
    bench = rt.benchmark([X], num_runs=5)
    assert bench["mean_time_ms"] > 0
    assert "Gemm" in mle.get_supported_operators()


def test_fake_2x_exporters_now_raise(tmp_mle):
    with pytest.raises(mle.UnsupportedModelError, match="ONNX"):
        mle.export_pytorch_model(object(), tmp_mle())
    with pytest.raises(mle.UnsupportedModelError, match="ONNX"):
        mle.export_tensorflow_model(object(), tmp_mle())


def _legacy_pickle_file(path, model):
    meta = json.dumps({"model_type": type(model).__name__, "framework": "scikit-learn"}).encode()
    payload = pickle.dumps(model)
    with open(path, "wb") as f:
        f.write(struct.pack("<IIQQ", 0x00454C4D, 2, len(meta), len(payload)) + meta + payload)


def test_legacy_files_are_never_unpickled_implicitly(tmp_path, iris):
    X, y = iris
    old = tmp_path / "old.mle"
    _legacy_pickle_file(old, LogisticRegression(max_iter=500).fit(X, y))
    with pytest.raises(mle.LegacyFormatError):
        mle.load(str(old))
    assert mle.inspect(str(old))["format"] == "legacy-2.x"
    from mle_runtime.migrate import load_legacy_model
    with pytest.raises(mle.LegacyFormatError, match="trust_pickle"):
        load_legacy_model(str(old))


def test_trusted_migration_produces_native_artifact(tmp_path, iris):
    from mle_runtime.migrate import migrate
    X, y = iris
    model = LogisticRegression(max_iter=500).fit(X, y)
    old, new = tmp_path / "old.mle", tmp_path / "new.mle"
    _legacy_pickle_file(old, model)
    with pytest.warns(UserWarning, match="arbitrary code"):
        info = migrate(str(old), str(new), trust_pickle=True, example_inputs=X)
    assert info["validation"]["passed"]
    assert b"sklearn" not in new.read_bytes().split(b"\n")[0]  # header is native, not a pickle
    with mle.load(str(new)) as s:
        np.testing.assert_array_equal(s.predict(X), model.predict(X))


def test_concurrent_runs_on_one_session(rf_path, iris):
    from concurrent.futures import ThreadPoolExecutor
    X, _ = iris
    with mle.load(rf_path) as s:
        ref = s.predict_proba(X)
        with ThreadPoolExecutor(8) as ex:
            results = list(ex.map(lambda _: s.predict_proba(X), range(64)))
    for r in results:
        np.testing.assert_array_equal(r, ref)


def test_memory_limit_is_enforced(tmp_mle):
    from mle_runtime.format import write_model
    from mle_runtime.ir.graph import GraphBuilder
    b = GraphBuilder()
    x = b.input("X", "float64", ["N", 64])
    y = b.op("MatMul", [x, b.op("Transpose", [x], perm=[1, 0])])  # N x N intermediate
    b.rename(y, "y")
    b.output("y", "float64", ["N", "N"])
    p = tmp_mle()
    write_model(p, b.graph, {"task": "graph", "methods": {}})
    with mle.load(p, memory_limit_bytes=1 << 20) as s:
        s.run(None, {"X": np.ones((100, 64))})  # 80 KB: fine
        with pytest.raises(mle.ResourceLimitError):
            s.run(None, {"X": np.ones((2000, 64))})  # 32 MB intermediate


def test_session_after_close_raises(rf_path, iris):
    s = mle.load(rf_path)
    s.close()
    with pytest.raises(mle.MLEError):
        s.predict(iris[0])


@pytest.mark.skipif(not _native.available(), reason="native extension not built")
def test_uncompressed_models_are_memory_mapped(tmp_mle, iris):
    X, y = iris
    m = RandomForestClassifier(10, random_state=0).fit(X, y)
    a, b = tmp_mle(), tmp_mle()
    mle.export(m, a)
    mle.export(m, b, compress=True)
    with mle.load(a) as sa, mle.load(b) as sb:
        assert sa._native_model.memory_mapped  # tensors are views into the mapping
        assert not sb._native_model.memory_mapped  # compressed: expanded into memory first
        assert sa._native_model.checksums_verified
