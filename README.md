# MLE Runtime

**Native, pickle-free inference for classical machine-learning models.**

MLE Runtime converts trained scikit-learn, XGBoost and LightGBM models, and a subset of ONNX
graphs, into a compact `.mle` artifact. A C++ engine then executes the artifact without the
original training framework installed.

> **Status: 3.0.0a1 (alpha).** The engine, file format and adapters are tested, but 3.0 is a
> ground-up rewrite. The `.mle` v3 format may still change before 3.0.0 final. Development
> testing covered Windows x86-64 and Linux x86-64; the release wheels for Linux, macOS and
> Windows are each built and tested in CI. Read [AUDIT.md](https://github.com/vinaykamble289/mle-runtime/blob/main/AUDIT.md) for what changed from 2.x,
> and why.
>
> **Website, user guide, FAQ:** https://vinaykamble289.github.io/mle-runtime/

```python
import mle_runtime as mle

info = mle.export(model, "model.mle", example_inputs=X_val[:256])  # converts + verifies parity
session = mle.load("model.mle")            # memory-mapped, integrity-checked, native C++
session.predict(X)                         # same results as model.predict(X)
session.predict_proba(X)
```

## Why

* **No pickle.** A `.mle` file holds a computation graph, tensors and JSON metadata. Loading
  it never executes code from the file. MLE 2.x files contained pickled Python objects;
  3.0 refuses to open them unless you explicitly migrate a file you trust.
* **No training framework at inference time.** Production needs only `numpy` and the
  compiled engine. Importing `mle_runtime` imports no ML framework.
* **Parity is tested, not assumed.** Every supported estimator is compared against its own
  framework in the test suite. `export(..., example_inputs=X)` repeats that check on your
  model and refuses to write a non-matching artifact.
* **Hostile files are expected.** The loader bounds-checks everything. A header CRC, a
  section-table CRC, per-section CRCs and a SHA-256 manifest detect corruption. Optional
  Ed25519 signatures detect tampering. The loader has been fuzzed (smoke level).

## Installation

```bash
pip install --pre mle-runtime            # core: numpy only
pip install --pre "mle-runtime[sklearn]" # + scikit-learn adapter
pip install --pre "mle-runtime[all]"     # + XGBoost, LightGBM, ONNX, signing
```

3.0.0a1 is a pre-release, so pip needs `--pre`. Python 3.10 or newer is required. Without binary wheels for your platform,
pip builds from source. That needs CMake ≥ 3.18 and a C++17 compiler; see
[CONTRIBUTING.md](https://github.com/vinaykamble289/mle-runtime/blob/main/CONTRIBUTING.md).

## What is supported

| framework | status | notes |
|---|---|---|
| scikit-learn 1.2+ (tested 1.9.1) | beta, parity-tested | linear models, trees, forests, (Hist)GradientBoosting, GaussianNB, KMeans, PCA/SVD, scalers, imputers, encoders, feature selection, `Pipeline`, `ColumnTransformer`, `FeatureUnion`, `VotingRegressor` |
| XGBoost (tested 3.4.1) | beta, parity-tested | `gbtree`; binary/multiclass/regression/Poisson/Gamma/Tweedie; missing values; early stopping |
| LightGBM (tested 4.7.0) | beta, parity-tested | binary/multiclass/OvA/regression/Poisson; missing values |
| ONNX (tested onnx 1.23.2) | partial | about 50 default-domain operators (MLPs, normalisation, reshaping); no Conv/RNN/control flow |
| PyTorch, TensorFlow/Keras | via ONNX | export with the framework's ONNX exporter, then `mle.convert("model.onnx", "model.mle")` |
| CatBoost | not supported | planned |
| GPUs, quantization, LLMs | not supported | planned; no GPU code ships in 3.0.0a1 |

The full list, with unsupported options and their error messages, is in
[COMPATIBILITY_MATRIX.md](https://github.com/vinaykamble289/mle-runtime/blob/main/COMPATIBILITY_MATRIX.md). The machine-readable status of every
feature is in [features.json](https://github.com/vinaykamble289/mle-runtime/blob/main/features.json). Unsupported models raise
`UnsupportedModelError` with the reason; nothing is approximated silently.

```python
report = mle.check_compatibility(model)   # dry run: supported? if not, why?
```

## Performance

Measured on one machine: Windows 11, Intel x86-64 CPU (family 6 model 154, 12 logical CPUs, AVX2), Python 3.15,
scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0. Times are p50 of `predict_proba`
(`benchmarks/results/benchmark-20261211-002428.md`). These are indicative numbers from a
single machine, not guarantees. Run `python benchmarks/run_benchmarks.py` on your own hardware.

| model | file size: pickle → .mle | cold load: joblib → mle | batch 1: framework → mle | batch 1000: framework → mle |
|---|---|---|---|---|
| LogisticRegression pipeline | 2.6 KB → 3.2 KB | 2925 → 248 ms | 0.63 → 0.04 ms | 1.04 → 0.80 ms |
| RandomForest (100 trees) | 20.3 MB → 9.2 MB | 2840 → 247 ms | 39.9 → 1.03 ms | 65.7 → 12.6 ms |
| GradientBoosting (100) | 395 KB → 153 KB | 3600 → 219 ms | 1.21 → 0.06 ms | 7.5 → 4.5 ms |
| HistGradientBoosting (100) | 1.13 MB → 0.60 MB | 2918 → 253 ms | 15.4 → 0.16 ms | 23.1 → 8.7 ms |
| XGBoost (200) | 2.1 MB → 1.6 MB | 2887 → 325 ms | 2.5 → 0.35 ms | **14.9 → 34.4 ms** |
| LightGBM (200) | 2.1 MB → 1.2 MB | 3751 → 287 ms | 1.7 → 0.33 ms | 23.1 → 16.2 ms |

How to read the table:

* **Cold load** is a fresh Python process that imports the library and loads the model.
  joblib and pickle must import scikit-learn, XGBoost or LightGBM; MLE does not. Python
  start-up plus `import numpy` alone took 131 ms.
* **Batch-1 latency** gains come mostly from avoiding per-call framework overhead such as
  input validation and dispatch.
* **XGBoost at batch 1000 is slower in MLE.** XGBoost's own predictor is better optimised
  for large batches than MLE's tree-traversal kernel. Improving it is on the roadmap.
* Outputs agreed: labels were identical, and the maximum absolute probability difference
  was 1.1e-7 for XGBoost (float32 arithmetic) and ≤ 3.3e-16 for the others.

## Command line

```bash
mle doctor                                   # check the installation (runs a self-test)
mle inspect model.mle                        # header, sections, graph, metadata; nothing executed
mle validate model.mle --public-key pub.hex  # integrity, graph, operator support, signature
mle run model.mle --input X.npy --method predict_proba --output p.npy
mle benchmark model.mle --input X.npy
mle compare model.mle                        # native engine vs reference interpreter
mle convert model.onnx -o model.mle
mle keygen --private k.key --public k.pub    # Ed25519 signing keys
mle migrate old_2x.mle -o new.mle --trust-pickle   # only for 2.x files you trust
```

Every command accepts `--json`. Exit codes: 0 ok, 1 failure, 2 usage, 3 unsupported,
4 integrity or signature failure, 5 missing dependency.

## Security

* Loading a `.mle` file never deserialises code.
* Signatures are Ed25519, implemented by the `cryptography` package. MLE implements no
  cryptographic primitives itself. Verification uses a public key you supply, never the one
  embedded in the file.

```python
from mle_runtime.security import generate_keypair
priv, pub = generate_keypair()
mle.export(model, "model.mle", signing_key=priv)
mle.load("model.mle", public_key=pub)     # raises SignatureError unless signed by `priv`
```

See [SECURITY.md](https://github.com/vinaykamble289/mle-runtime/blob/main/SECURITY.md) and the [security model](https://github.com/vinaykamble289/mle-runtime/blob/main/docs/security-model.md).

## Using the engine without Python

The C++ core has a stable C ABI (`cpp_core/include/mle/c_api.h`, ABI version 1); see
[docs/c-api.md](https://github.com/vinaykamble289/mle-runtime/blob/main/docs/c-api.md). Bindings for other languages are planned.

## Upgrading from 2.x

2.x model files embed pickled objects and cannot be loaded by 3.0. Re-export models from
Python, or migrate 2.x files you trust with `mle migrate --trust-pickle`. Most 2.x function
names still work. See [docs/migration-2.x-to-3.0.md](https://github.com/vinaykamble289/mle-runtime/blob/main/docs/migration-2.x-to-3.0.md).

## Documentation

* [Format specification](https://github.com/vinaykamble289/mle-runtime/blob/main/docs/specifications/mle-format-v3.md) and
  [operator set](https://github.com/vinaykamble289/mle-runtime/blob/main/docs/specifications/operators.md)
* [Architecture](https://github.com/vinaykamble289/mle-runtime/blob/main/ARCHITECTURE.md), [compatibility matrix](https://github.com/vinaykamble289/mle-runtime/blob/main/COMPATIBILITY_MATRIX.md),
  [audit of 2.x](https://github.com/vinaykamble289/mle-runtime/blob/main/AUDIT.md), [roadmap](https://github.com/vinaykamble289/mle-runtime/blob/main/IMPLEMENTATION_PLAN.md), [progress log](https://github.com/vinaykamble289/mle-runtime/blob/main/PROGRESS.md)
* [Contributing](https://github.com/vinaykamble289/mle-runtime/blob/main/CONTRIBUTING.md), [changelog](https://github.com/vinaykamble289/mle-runtime/blob/main/CHANGELOG.md)

## License and citation

MIT © Vinay Kamble. Citation metadata is in [CITATION.cff](https://github.com/vinaykamble289/mle-runtime/blob/main/CITATION.cff).
