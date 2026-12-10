# MLE Runtime 3.0 alpha: ship the model, not the training stack

*Launch post for the blog, dev.to, Medium or the GitHub release notes. Every number in it comes from
`benchmarks/results/benchmark-20261211-002428.md`. If you re-run the benchmarks, update the numbers here.*

---

Most classical ML models reach production the same way: `joblib.dump(model)` in a notebook, and
`joblib.load()` in a service. That works until it doesn't. The service has to install the whole
training stack at compatible versions. Cold starts take seconds. And loading a pickle runs whatever
code is inside it, so a model file is effectively an executable.

**MLE Runtime 3.0** takes a different approach. You export the model once, and get a single `.mle` file
that contains only a computation graph, tensors and JSON metadata. A small C++ engine runs that file.
In production you need `numpy` and `mle-runtime`, and nothing else.

```python
import mle_runtime as mle

mle.export(model, "model.mle", example_inputs=X_val)   # converts, then checks parity
session = mle.load("model.mle")                        # memory-mapped, no pickle
session.predict_proba(X)
```

## What's in 3.0

- **Converters for the models people actually ship:** 76 scikit-learn types, including whole `Pipeline`s
  and `ColumnTransformer`s, plus XGBoost and LightGBM. A subset of ONNX is also supported, which covers
  PyTorch and TensorFlow MLPs.
- **Parity checks built into export.** Pass `example_inputs` and MLE reloads the new file, runs every
  method, and compares the results with your original model. If they disagree, no file is written. In
  the test suite, float64 models match to within 1e-9.
- **A loader built for hostile files.** Offsets are bounds-checked, the graph is validated, and CRC-32s
  plus a SHA-256 manifest detect corruption. The test suite flips every byte of a reference file and
  expects each change to be caught. The loader is also fuzz-tested.
- **Signed models.** Optional Ed25519 signatures, using the `cryptography` package. Load with your
  public key, and any modified file is refused.
- **A command line for operations:** `mle inspect`, `validate`, `run`, `benchmark`, `compare`,
  `convert`, `keygen` and `doctor`.
- **A stable C ABI** for embedding the engine outside Python.

## Numbers

Measured on one Windows 11 machine (Intel x86-64, AVX2, 12 threads, Python 3.15). Latency is the median
`predict_proba` time for one row:

| model | framework | MLE | |
|---|---:|---:|---:|
| RandomForest, 100 trees | 39.9 ms | 1.03 ms | 39× |
| HistGradientBoosting, 100 | 15.4 ms | 0.16 ms | 98× |
| LogisticRegression pipeline | 0.63 ms | 0.04 ms | 17× |
| XGBoost, 200 trees | 2.5 ms | 0.35 ms | 7× |
| LightGBM, 200 trees | 1.7 ms | 0.33 ms | 5× |

Cold start (new process, import, load) took about 0.25 s, against 2.8–3.8 s with joblib, because
neither scikit-learn nor XGBoost has to be imported.

One place MLE is slower: XGBoost at batch 1,000 (34.4 ms vs 14.9 ms). XGBoost's own predictor is
very good at large batches. Speeding up MLE's tree kernel is the first item on the roadmap.

## Why "alpha"

3.0 is a rewrite. Version 2.x stored pickled objects inside `.mle` files, and that is exactly what
3.0 exists to get rid of. The new engine has a large test suite: framework parity, operator
conformance, hostile inputs, sanitizers and fuzzing. Still, the file format may change before 3.0.0
final, and there has been no external security review yet. Please try it, compare it on your own
models, and tell us what breaks.

```bash
pip install --pre "mle-runtime[all]"
```

- Docs: https://vinaykamble289.github.io/mle-runtime/
- Code: https://github.com/vinaykamble289/mle-runtime (MIT)
