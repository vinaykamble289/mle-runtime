"""The `mle` command line: exit codes, JSON output, safety flags."""

import json
import pickle
import subprocess
import sys

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.ensemble import GradientBoostingClassifier


def mle_cli(*args, cwd=None):
    return subprocess.run([sys.executable, "-m", "mle_runtime", *map(str, args)], capture_output=True, text=True,
                          cwd=cwd)


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    import mle_runtime as mle
    d = tmp_path_factory.mktemp("cli")
    X, y = load_iris(return_X_y=True)
    m = GradientBoostingClassifier(n_estimators=10, random_state=0).fit(X, y)
    np.save(d / "X.npy", X)
    mle.export(m, d / "gb.mle")
    with open(d / "gb.pkl", "wb") as f:
        pickle.dump(m, f)
    return d


def test_version_and_info():
    r = mle_cli("--version")
    assert r.returncode == 0 and "mle-runtime" in r.stdout
    r = mle_cli("info", "--json")
    assert r.returncode == 0 and "mle_runtime" in json.loads(r.stdout)


def test_doctor_passes():
    r = mle_cli("doctor", "--json")
    rep = json.loads(r.stdout)
    assert r.returncode == 0 and rep["ok"], rep


def test_inspect_validate_graph(workdir):
    r = mle_cli("inspect", workdir / "gb.mle", "--json")
    assert r.returncode == 0 and json.loads(r.stdout)["integrity"] == "verified"
    assert mle_cli("validate", workdir / "gb.mle").returncode == 0
    r = mle_cli("graph", workdir / "gb.mle", "--format", "dot")
    assert r.returncode == 0 and "TreeEnsemble" in r.stdout


def test_run_matches_python(workdir):
    out = workdir / "proba.npy"
    r = mle_cli("run", workdir / "gb.mle", "--input", workdir / "X.npy", "--method", "predict_proba",
                "--output", out)
    assert r.returncode == 0, r.stderr
    with open(workdir / "gb.pkl", "rb") as f:
        ref = pickle.load(f).predict_proba(np.load(workdir / "X.npy"))
    np.testing.assert_allclose(np.load(out), ref, rtol=1e-9, atol=1e-12)


def test_benchmark_and_compare(workdir):
    r = mle_cli("benchmark", workdir / "gb.mle", "--input", workdir / "X.npy", "--runs", "20", "--json")
    assert r.returncode == 0, r.stderr
    res = json.loads(r.stdout)
    assert res["runs"] == 20 and res["p50_ms"] > 0
    r = mle_cli("compare", workdir / "gb.mle", "--input", workdir / "X.npy", "--json")
    assert r.returncode == 0 and json.loads(r.stdout)["passed"]


def test_export_requires_trust_flag(workdir):
    r = mle_cli("export", workdir / "gb.pkl", "-o", workdir / "x.mle")
    assert r.returncode == 2 and "arbitrary code" in r.stderr
    assert not (workdir / "x.mle").exists()
    r = mle_cli("export", workdir / "gb.pkl", "-o", workdir / "x.mle", "--trust-pickle",
                "--example-input", workdir / "X.npy", "--json")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["validation"]["passed"]


def test_corrupted_file_exit_code(workdir):
    data = bytearray((workdir / "gb.mle").read_bytes())
    data[-5] ^= 0xFF
    bad = workdir / "bad.mle"
    bad.write_bytes(bytes(data))
    r = mle_cli("validate", bad)
    assert r.returncode == 4 and "error" in r.stderr


def test_unsupported_and_missing_files(workdir):
    assert mle_cli("inspect", workdir / "nope.mle").returncode == 1
    r = mle_cli("convert", workdir / "X.npy", "-o", workdir / "y.mle")
    assert r.returncode == 3


def test_keygen_sign_verify(workdir):
    pytest.importorskip("cryptography")
    priv, pub = workdir / "k.key", workdir / "k.pub"
    assert mle_cli("keygen", "--private", priv, "--public", pub, "--force").returncode == 0
    assert mle_cli("validate", workdir / "gb.mle", "--public-key", pub).returncode == 4  # unsigned
