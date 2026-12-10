# Contributing

## Development setup

Requirements: Python ≥ 3.10, CMake ≥ 3.18, Ninja (recommended) and a C++17 compiler (MSVC
2019+, GCC 9+, or Clang 10+). On Windows, run the commands from a "x64 Native Tools" prompt,
or after calling `vcvars64.bat`.

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,all]" --no-build-isolation    # or: pip install pybind11 scikit-build-core ... first
python scripts/dev_build.py                         # (re)build the native extension in-tree
pytest                                              # Python tests
cmake -S cpp_core -B build/native -DMLE_BUILD_TESTS=ON -DMLE_BUILD_C_API=ON
cmake --build build/native && ctest --test-dir build/native   # native tests, fuzz smoke, C ABI
```

Sanitizers (GCC/Clang): `python scripts/dev_build.py --debug --sanitize address,undefined`, or
`-DMLE_SANITIZE=address,undefined` for the native tests.

## Rules for changes

* **Parity over speed.** A kernel or converter change needs a test comparing it with the
  reference kernel and, for converters, with the original framework. Do not loosen a
  tolerance to make a test pass. If a difference is inherent (for example float32 vs float64
  accumulation), document the bound and why it holds.
* **Fail loudly.** Unsupported models, options and operators raise `UnsupportedModelError`
  or `UnsupportedOperatorError` with a precise reason. Never approximate silently, and never
  delegate to the training framework at inference time.
* **New operators** need: a schema and reference kernel (`mle_runtime/ops/registry.py`), a
  native kernel (`cpp_core/src/kernels.cpp`), tests in `tests/unit/test_operators.py`, and a
  regenerated table (`python scripts/gen_operator_docs.py`).
* **Format changes** must update `docs/specifications/mle-format-v3.md`, both readers, and the
  hostile-input tests, and follow the versioning rules in the specification.
* **Features and claims.** Update `scripts/gen_feature_manifest.py` (then run it) and
  COMPATIBILITY_MATRIX.md. A feature is "verified" only with tests listed as evidence.
  Benchmark numbers in documentation must come from `benchmarks/run_benchmarks.py` output
  committed under `benchmarks/results/`.
* Dependencies: only NumPy is mandatory. Framework imports must stay lazy (there is a test
  for this).

## Releases

Version numbers live only in `mle_runtime/_version.py`; the native module and `cpp_core/VERSION`
must match (a test checks this). Publishing to PyPI happens only through the release workflow,
which requires a maintainer-approved environment.
