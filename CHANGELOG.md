# Changelog

## 3.0.0a1 (unreleased pre-release)

A ground-up rewrite. The audit that motivated it is in [AUDIT.md](AUDIT.md).

### Breaking

- New `.mle` format, version 3 ([specification](docs/specifications/mle-format-v3.md)).
  2.x files are refused: they contain pickled objects. Trusted 2.x pickle files can be
  migrated with `mle migrate --trust-pickle`.
- Models are executed natively. Loading never unpickles, and inference never calls the
  training framework.
- `export_pytorch_model` / `export_tensorflow_model` / `export_catboost_model` raise
  `UnsupportedModelError` instead of returning fabricated results.
- Errors are raised as typed exceptions instead of returning placeholder outputs.
- Python 3.10 or newer is required (3.9 reached end of life in October 2025).
- Packaging moved to scikit-build-core. `setup.py`, `requirements.txt` and `MANIFEST.in`
  were removed. Only NumPy is a required dependency; frameworks are extras.

### Added

- C++17 engine: memory-mapped, bounds-checked loader; graph validation and planning;
  deterministic thread pool; per-run memory limits; runtime-dispatched AVX2+FMA kernels.
- Opset `mle:1` (62 operators), each with a NumPy reference kernel and a native kernel.
- Converters: scikit-learn (76 estimator, transformer and composition types), XGBoost,
  LightGBM, and an ONNX importer for a core operator subset.
- `export(..., example_inputs=X)` checks parity before returning.
- SHA-256 integrity manifest and Ed25519 signatures (via `cryptography`).
- `mle` CLI: doctor, info, inspect, validate, run, benchmark, compare, convert, export,
  migrate, graph, optimize, keygen.
- Stable C ABI (version 1).
- Test suite: operator conformance, framework parity, hostile-input and fuzz tests, CLI;
  native CTest suite with a fuzz smoke test.
- Reproducible benchmark script with committed results.

### Fixed during development (regression-tested)

- Thread-pool race: a late-waking worker could run a stale job pointer and crash.
- Damage to a section-table entry could hide the integrity section. The table is now
  CRC-protected, and the header declares which protection sections exist.
- Scalar (0-d) constants were silently turned into 1-d arrays.
- `export(booster, ..., example_inputs=X)` on a native LightGBM/XGBoost `Booster` compared
  MLE labels with the booster's probabilities and always failed for classifiers. Validation
  now maps the booster's own outputs onto MLE's methods.

### Removed

- Documentation with unsupported performance and security claims
  (`FINAL_DEPLOYMENT_SUMMARY.md`, `comprehensive_analysis/`, the 2.x `docs/`).
- The 2.x C++ engine is no longer built or shipped. Its source is kept under
  `cpp_core/legacy/` for reference.

## 2.x history

The entries below were written for 2.x and are kept unchanged for the record. Several
features they describe were not implemented as stated (see [AUDIT.md](AUDIT.md)).

## Version 2.0.1 - Enhanced Features Release

### Added
- **New Neural Network Operators**:
  - Conv2D: 2D Convolutional layers with stride and padding support
  - MaxPool2D: 2D Max pooling with configurable kernel size
  - BatchNorm: Batch normalization for training stability
  - Attention: Multi-head self-attention mechanism

- **Enhanced Tree Ensemble Support**:
  - Improved Random Forest implementation
  - Better tree traversal algorithms
  - Support for multiple tree formats

- **Advanced SVM Support**:
  - RBF kernel implementation
  - Support for multi-class classification
  - Optimized kernel computations

### Enhanced
- **File Format (v2.0)**:
  - Extended header with feature flags
  - Compression support (LZ4, ZSTD, Brotli)
  - Integrity checking with CRC32 checksums
  - Digital signature support (ED25519)
  - Backward compatibility with v1.0 files

- **Memory Management**:
  - Improved memory mapping
  - Streaming decompression for large models
  - Better error handling and validation

### Technical Details
- Header size increased from 64 to 128 bytes
- Support for unlimited metadata size
- Feature flags for optional capabilities
- Comprehensive integrity verification

---

## Version 1.0.0 - Initial Release

### Added
- Basic MLE file format
- Core operators (Linear, ReLU, Softmax, etc.)
- Decision tree support
- Memory-mapped file loading
- Cross-platform compatibility