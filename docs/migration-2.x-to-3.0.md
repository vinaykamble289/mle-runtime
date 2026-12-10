# Migrating from MLE Runtime 2.x to 3.0

3.0 is a rewrite. Most 2.x function names still exist, but **2.x model files are not loaded**.
They contain pickled Python objects, and 3.0 does not unpickle implicitly.

## Model files

Pick one of two routes:

1. **Re-export (recommended).** In the environment where the model was trained:

   ```python
   import mle_runtime as mle
   mle.export(model, "model.mle", example_inputs=X_val[:256])
   ```

2. **Migrate a 2.x file you trust.** Unpickling can execute arbitrary code, so do this only
   for files you created or fully trust. It needs the original framework installed.

   ```bash
   mle migrate old.mle                                   # describe only; nothing is unpickled
   mle migrate old.mle -o new.mle --trust-pickle --example-input X.npy
   ```

   ```python
   from mle_runtime.migrate import migrate
   migrate("old.mle", "new.mle", trust_pickle=True, example_inputs=X)
   ```

   Files written by the 2.x C++ toolchain (version-1 native layout) cannot be migrated;
   re-export the original model instead.

## API changes

| 2.x | 3.0 | notes |
|---|---|---|
| `export_model(model, path, input_shape=...)` | `export(model, path, example_inputs=...)` | `export_model` still works; `input_shape[-1]` is used as the feature count |
| `load_model(path)` → runtime with `.run([X])` | `load(path)` → `InferenceSession` with `.predict(X)`, `.predict_proba(X)`, `.run(None, {"X": X})` | `load_model` and `MLERuntime` still work |
| `runtime.benchmark(inputs, num_runs)` | `session.benchmark(X, runs=...)` → `BenchmarkResult` | the old dict keys are still returned by the shim |
| `inspect_model(path)` | `inspect(path)` | |
| `get_version_info()` | `get_system_info()` | |
| `export_pytorch_model`, `export_tensorflow_model` | raise `UnsupportedModelError` | 2.x returned fabricated results; export to ONNX and use `convert()` |
| `export_xgboost_model`, `export_lightgbm_model` | real conversions | 2.x returned fabricated results |
| `export_catboost_model` | raises `UnsupportedModelError` | |
| `SecurityUtils` | `mle_runtime.security.generate_keypair`, `export(signing_key=)`, `load(public_key=)` | 2.x "signatures" were not cryptographic |
| `CompressionUtils` | `export(compress=True)` | |
| `device="cuda"` | not available | only the `cpu` and `reference` providers exist in 3.0 |
| `mle-export`, `mle-inspect`, `mle-benchmark` | `mle export`, `mle inspect`, `mle benchmark` | old commands forward with a deprecation note |

## Behaviour changes to be aware of

* **Errors are raised, not hidden.** 2.x returned inputs, demo models or constant outputs
  when something failed; 3.0 raises a typed exception.
* **Unsupported models fail at export.** Use `mle.check_compatibility(model)` to find out
  beforehand.
* **Inputs are validated.** Wrong feature counts or unsafe dtype casts (for example
  float64 → int) raise `InferenceError` or `TypeError` instead of being coerced silently.
  Pass `allow_input_cast=True` to allow unsafe casts.
* **Python 3.10+** is required by the package metadata. Only CPython 3.11 and 3.15 (Windows
  x86-64) were tested for 3.0.0a1; see COMPATIBILITY_MATRIX.md.
