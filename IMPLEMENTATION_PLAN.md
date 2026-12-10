# Implementation plan and roadmap

The directive for 3.0 defines phases 0–12. This table shows where each phase stands for
3.0.0a1. Status uses the same vocabulary as `features.json`.

| phase | scope | 3.0.0a1 status |
|---|---|---|
| 0 | audit, baseline, planning documents | done (AUDIT.md) |
| 1 | build system: scikit-build-core + CMake, single version source, optional extras, editable/dev builds | done for Windows; Linux/macOS configured, not run |
| 2 | secure `.mle` v3 format + specification | done; draft spec until 3.0.0 |
| 3 | memory management: mmap, zero-copy initializers, last-use freeing, per-run limits | done |
| 4 | MLE-IR, opset `mle:1`, reference interpreter | done |
| 5 | classical ML and pipelines (scikit-learn) | done for the types in COMPATIBILITY_MATRIX.md |
| 6 | ONNX import | partial: core operator subset; no Conv/RNN/control flow/ML domain |
| 7 | other adapters | XGBoost and LightGBM done; CatBoost planned; PyTorch/TensorFlow via ONNX |
| 8 | CPU optimisation | AVX2+FMA dot kernels, thread pool, graph O1/O2. Tree-traversal kernel not yet optimised (slower than XGBoost at large batches) |
| 9 | quantization, accelerators | planned |
| 10 | LLM inference | planned |
| 11 | C ABI and bindings | C ABI v1 + Python done; other languages planned |
| 12 | parity, security, fuzzing, benchmarks, docs, CI | done at smoke level; continuous fuzzing and multi-platform CI not yet run |

## Before 3.0.0 final (beta criteria)

1. Run the CI matrix: Linux, macOS and Windows; CPython 3.10–3.15; sanitizer and fuzz jobs.
   Fix what it finds.
2. Freeze format v3.0. After that, a change requires a minor or major version bump.
3. Faster tree traversal: breadth-first node layout, row blocking, SIMD comparisons. Target:
   at least parity with XGBoost's predictor at batch ≥ 1,000 on the benchmark suite.
4. Parity tests for every XGBoost/LightGBM objective marked "implemented, not individually
   tested".
5. ONNX: per-operator parity tests for every translated operator.
6. Run a libFuzzer campaign of at least 24 CPU-hours with ASan/UBSan on the native loader,
   with no open findings.

## Later (3.x)

* Models: SVC/SVR (RBF, polynomial, linear kernels), k-nearest neighbours, MLP,
  IsolationForest, VotingClassifier and stacking, CatBoost, HistGradientBoosting categorical
  splits, OneHotEncoder for strings, and text vectorizers.
* ONNX: Conv/pooling, the `ai.onnx.ml` domain (TreeEnsemble, LinearClassifier, Scaler, ...),
  and control flow.
* Execution: INT8 quantization with per-channel scales and calibration, float16 storage
  compute, ARM NEON kernels, AVX-512.
* Accelerators: a provider interface first, then CUDA. Each needs its own CI hardware
  before it can be called validated.
* Bindings on the C ABI: C#, Java (JNI/Panama), Rust, JavaScript (WebAssembly).
* LLM/transformer support: only after the general operator coverage exists. Large weights
  must never download without explicit opt-in.

## Non-goals

* Training.
* Executing arbitrary Python or framework code at inference time.
* Silent approximation: an unsupported construct always raises an error that names it.
