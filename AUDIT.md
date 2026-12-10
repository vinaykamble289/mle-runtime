# Audit of MLE Runtime 2.x (Phase 0)

Date: 2026-12-10. Scope: the repository at commit `8692002` ("v2.0.1 lauch", branch `main`)
and the published PyPI release **2.0.4** (wheel downloaded and inspected as data, never
executed). Every statement below was checked against the code, a build or a test run.

## Summary

MLE Runtime 2.x presented itself as a native, high-performance inference engine with a secure
binary format. The code did not match that description:

* The Python exporters for scikit-learn **pickled the whole model into the `.mle` file**.
  Loading **unpickled it**, which executes arbitrary code, and then called the original
  scikit-learn `predict`. In practice there was no native inference for any Python-exported
  model.
* The PyTorch, TensorFlow, XGBoost, LightGBM and CatBoost exporters **wrote no file** and
  returned fabricated statistics (for example `export_time_ms: 15.0`,
  `compression_ratio: 3.5`).
* The published 2.0.4 wheel contained a fallback engine that **fabricated predictions**:
  a "decision tree" computed as `tanh(Σ importance·x)` with a hard-coded threshold; a
  missing model file silently became a demo model; any exception returned
  `np.ones(...) * 0.1`.
* "Ed25519" signing was a placeholder: SHA-256 plus random bytes.
* Documentation claimed "10–100x faster", "Enterprise security", "100% test success rate"
  and "production-ready". No measurement or test in the repository supported these claims.

A separate C++ engine (`cpp_core/`) did exist and passed its own operator tests. However, no
Python binding to it existed in the repository, and its loader trusted the file layout.

## Repository facts

| item | finding |
|---|---|
| version | inconsistent: `__init__` 2.0.1, `get_version_info()` 2.0.0, `cpp_core/VERSION` 2.0.0; PyPI latest 2.0.4 |
| tags | only `mle_runtime` and `v0.1.0`; no tag for any 2.x release |
| packaging | `setup.py` and `pyproject.toml` conflicted; metadata referenced `README.md`, but the file was `readme.md` |
| entry points | `mle-export`, `mle-inspect`, `mle-benchmark` pointed at a nonexistent `mle_runtime.cli` module |
| 2.0.4 wheel vs repo | the wheel contained `cli.py`, `core_validation.py` and a 59 KB `mle_runtime.py` that are not in the repository |
| 2.0.4 wheel tag | `py3-none-any`, yet it bundled a Windows-only `_mle_core.pyd` that links `python311.dll` |

## Feature classification (2.x)

Vocabulary from the release directive: verified, partially implemented, broken, unverified,
unsupported, planned.

| feature (as advertised) | classification | evidence |
|---|---|---|
| scikit-learn export to `.mle` | **broken** (unsafe) | `exporters/sklearn_exporter.py` writes `pickle.dumps(model)` after a 24-byte header |
| `.mle` loading / inference from Python | **broken** (unsafe, delegated) | `mle_runtime.py::_run_python_fallback` unpickles and calls `model.predict`; on exception returns the inputs unchanged |
| PyTorch / TensorFlow export | **broken** (fake) | functions return hard-coded statistics and write nothing |
| XGBoost / LightGBM / CatBoost export | **broken** (fake) | same pattern |
| `core.Engine.run` | **broken** | returns its inputs ("Placeholder") |
| 2.0.4 PythonFallbackEngine | **broken** (fabricates outputs) | see Summary |
| Ed25519 signing (`SecurityUtils`) | **broken** | SHA-256 + `os.urandom`; not a signature |
| compression utilities | **broken** | `TestUtilityFunctions::test_compression_utils` fails |
| C++ operators (Linear, ReLU, Conv2D, pooling, attention, trees, SVM, KNN, …) | **partially implemented** | builds with MSVC except one test file (missing `<cassert>`); operator tests pass. SVM `gamma` hard-coded 0.1 and KNN `k` hard-coded 5 |
| C++ loader (`.mle` v2) | **partially implemented**, unsafe | packed structs reinterpreted straight from the mmap without bounds checks; fixed 16-slot arrays; header comment says 128 bytes, test prints 144 |
| C++ security module | **broken** (stub) | |
| GPU / CUDA | **unverified** | `ops_cuda.cu` and `Dockerfile.gpu` exist; never built or tested here; non-MSVC builds use `-march=native` (non-portable binaries) |
| Python ↔ C++ binding | **unsupported** in repo | no binding source in the repository; the 2.0.4 wheel shipped a prebuilt `.pyd` with no source |
| performance claims (10–100x) | **unverified** | no benchmark in the repository produces these numbers |
| CLI | **broken** | entry points reference a missing module |

## Baseline measurements (2026-12-10, before any change)

| check | result |
|---|---|
| legacy C++ build (CMake + Ninja, MSVC 14.44) | succeeded except `tests/test_format_v2.cpp` (missing `#include <cassert>`) |
| `test_operators_v2` | passed; Conv2D 699 ms, MaxPool2D 5,893 µs, Attention 794 ms per iteration |
| `test_all_operators` | 23 / 23 passed (wrote `test_report_v2.md` into the repo root, since removed) |
| `test_comprehensive` | 10 / 10 passed |
| Python `pytest` | 18 passed, 1 failed (`test_compression_utils`), 2 skipped. Several tests exercised the pickle path or returned values instead of asserting |

## Disposition in 3.0

| 2.x component | 3.0 action |
|---|---|
| pickle-based export/load | removed. Native conversion to MLE-IR; 2.x files are refused, with opt-in migration (`--trust-pickle`) |
| fake exporters | XGBoost and LightGBM are now real converters. PyTorch/TensorFlow raise `UnsupportedModelError`, with the ONNX route. CatBoost raises `UnsupportedModelError` |
| fabricated fallback engine | removed. The only fallback is the NumPy reference interpreter, and only with `allow_fallback=True` plus a warning |
| placeholder signing | replaced by Ed25519 from the `cryptography` package |
| legacy C++ engine | moved to `cpp_core/legacy/` with history preserved; not built and not shipped. A new core was written (see ARCHITECTURE.md) |
| `.mle` v2 format | replaced by v3, specified in `docs/specifications/mle-format-v3.md` |
| documentation with unsupported claims | `FINAL_DEPLOYMENT_SUMMARY.md`, `comprehensive_analysis/` and the 2.x `docs/` were removed (still in git history); README rewritten with measured numbers only |
| version drift | single source: `mle_runtime/_version.py`, also compiled into the native module and checked by tests |

Features of the legacy C++ engine **not carried into 3.0**: Conv2D, pooling, attention, SVM,
KNN and the CUDA kernels. They are listed as planned in IMPLEMENTATION_PLAN.md rather than
claimed.
