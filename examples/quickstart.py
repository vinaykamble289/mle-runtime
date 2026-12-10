"""End-to-end example: train, export with parity check, sign, load, predict, benchmark.

    pip install --pre "mle-runtime[sklearn,security]"
    python examples/quickstart.py
"""

import tempfile
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

import mle_runtime as mle
from mle_runtime.security import generate_keypair

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
model = HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(X_train, y_train)

print("compatible:", mle.check_compatibility(model).supported)

with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "model.mle"
    private_key, public_key = generate_keypair()

    # Converts to native MLE-IR, writes a signed artifact, then reloads it and compares every
    # method with scikit-learn on the example inputs (raises if they disagree).
    info = mle.export(model, path, example_inputs=X_test, signing_key=private_key)
    print(f"wrote {info['file_size_bytes']:,} bytes; parity passed: {info['validation']['passed']}")

    # Loading verifies the signature against the key we trust.
    with mle.load(path, public_key=public_key) as session:
        proba = session.predict_proba(X_test)
        labels = session.predict(X_test)
        assert np.array_equal(labels, model.predict(X_test))
        print("accuracy:", float(np.mean(labels == y_test)))
        print("max |Δproba| vs scikit-learn:", float(np.abs(proba - model.predict_proba(X_test)).max()))
        r = session.benchmark(X_test[:1], runs=200)
        print(f"batch-1 latency p50 {r.p50_ms:.3f} ms ({r.provider}, {r.kernel_isa})")
