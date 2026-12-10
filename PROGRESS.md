# Progress log — MLE Runtime 3.0

Purpose: let anyone (or any agent) resume the 3.0 work. It records what is done, how it was
verified, and what is next. Newest entries first.

## Current state (2026-12-11)

* Work done on `dev/3.0` (from `main` @ `8692002`), committed and merged into `main`.
* Release route: tag `v3.0.0a1` → `.github/workflows/release.yml` builds and tests all wheels and
  the sdist, then publishes to PyPI with trusted publishing (environment `pypi`).
* Website: `web/`, deployed to GitHub Pages by `.github/workflows/pages.yml`.
* Version `3.0.0a1`. Sources: `mle_runtime/_version.py`, `cpp_core/VERSION`,
  `cpp_core/include/mle/runtime.hpp`, `CITATION.cff`; `tests/test_docs.py` checks they agree.

### Verification results

| check | environment | result |
|---|---|---|
| Python test suite (`pytest`, in-tree build) | Windows 11, CPython 3.15.0, MSVC 14.44, NumPy 2.5.4, sklearn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, onnx 1.23.2 | **381 passed**, 0 failed, 0 skipped |
| native CTest (native tests, scalar-forced tests, fuzz smoke 20k, C ABI test) | same, Ninja + MSVC `/W4` | 4 / 4 passed |
| wheel + sdist build (`python -m build`) | CPython 3.15 | built `mle_runtime-3.0.0a1-cp315-cp315-win_amd64.whl` (320 KB) and the sdist |
| clean-venv install of the built `cp311` wheel + full test suite, run outside the source tree (verified the installed package and extension were imported) | CPython 3.11.9, NumPy 2.4.6, sklearn 1.9.1, XGBoost 3.2.0, LightGBM 4.7.0, onnx 1.23.2 | **374 passed**, 0 failed, 0 skipped |
| benchmarks | `benchmarks/results/benchmark-20261211-002428.md` | completed; all exports passed the parity check |
| Linux: native build (`-Wall -Wextra`, no warnings) + CTest; ASan/UBSan build + CTest; wheel built, installed in a venv and the full suite run outside the source tree | Ubuntu on WSL2, GCC 15.2, CPython 3.14.4, NumPy 2.5.5, sklearn 1.10.0, XGBoost 3.4.1, LightGBM 4.7.0, onnx 1.23.2 | CTest 4/4, sanitizers 4/4, **381 passed** |
| sdist + wheel metadata (`twine check --strict`) | CPython 3.15 | passed; sdist contains no build output, caches or model files |
| macOS, Linux aarch64, CPython 3.10/3.12/3.13 | — | not run locally: covered by CI and by the release workflow (each wheel is tested) |

### Bugs found and fixed during 3.0 development (each regression-tested)

1. **Thread-pool race** (crash). A worker waking after a `parallel_for` finished could take
   chunks of the next call while holding a null job pointer. Found when the CLI benchmark
   segfaulted. Test: `test_thread_pool_generations`, which crashed 3/3 runs before the fix.
2. **Integrity section could be hidden** by changing its table entry's `kind` to an
   "optional" value. Fixed with a section-table CRC in the header plus header feature bits
   that must match the sections present. Test:
   `test_protection_sections_cannot_be_hidden_by_table_damage`.
3. **0-d constants became 1-d**, because `np.ascontiguousarray` promotes rank 0 to rank 1.
   Replaced everywhere with `dtypes.c_contiguous`. Found by an ONNX Clip test.
4. `read_model` leaked the mapping and masked the real error (`BufferError`) when validation
   failed. Test: `test_failed_read_does_not_leak_mapping`.
5. `Gelu(approximate="tanh")` lost relative precision for large negative inputs
   (cancellation). Both implementations now use `x·sigmoid(2u)`.
6. XGBoost/LightGBM estimators were picked up by the scikit-learn adapter, because they
   subclass `BaseEstimator`. Adapter choice now prefers the model's own package.
7. Binary `RidgeClassifier` (1-D `coef_`); `mle.load` on 2.x files raised the wrong error
   type; using a closed session raised `AttributeError`.
8. `export(booster, example_inputs=X)` for native LightGBM/XGBoost `Booster` classifiers always
   failed validation, because MLE labels were compared with the booster's probabilities. Tests:
   `test_lightgbm_native_booster`, `test_xgboost_booster_objectives`.
9. Coverage sweep crashed on scikit-learn 1.10, which removed `PassiveAggressive*` (found on Linux).
10. Sanitizer builds: programs linking only the C ABI lacked the sanitizer runtime (CMake).
11. `tests/unit/test_format.py` skipped all 16 format tests when `cryptography` was missing.

## Next steps

Ordered; see IMPLEMENTATION_PLAN.md for detail.

1. Watch the first CI run on `main` (macOS and aarch64 have never been compiled) and fix
   what it finds before tagging.
2. One-time setup by the maintainer: PyPI trusted publisher for `release.yml` / environment
   `pypi`; GitHub environment `pypi` (optionally with a required reviewer); GitHub Pages
   source = "GitHub Actions".
3. Tag `v3.0.0a1` and push the tag to publish.
4. Optimise the TreeEnsemble kernel. MLE is 2.3× slower than XGBoost at batch 1,000.
5. Fill the remaining test gaps listed in COMPATIBILITY_MATRIX.md ("implemented, not
   individually tested").

## Phase log

| phase | status | notes |
|---|---|---|
| 0 audit | done | AUDIT.md; the 2.0.4 wheel was inspected, never executed |
| 1 build | done (Windows, Linux) | scikit-build-core; `scripts/dev_build.py`; legacy C++ moved to `cpp_core/legacy/` |
| 2 format | done | spec in `docs/specifications/mle-format-v3.md` |
| 3 memory | done | mmap, zero-copy, last-use freeing, `memory_limit_bytes` |
| 4 IR/ops | done | 62 operators, reference + native |
| 5 sklearn | done | 76 types, all parity-tested (coverage sweep enforces it) |
| 6 ONNX | partial | core subset |
| 7 adapters | partial | XGBoost, LightGBM; CatBoost planned |
| 8 CPU opt | partial | AVX2 dot kernels, threading, O1/O2 |
| 9–10 quant/GPU/LLM | planned | — |
| 11 C ABI | done (v1) | other languages planned |
| 12 hardening/docs/CI | done at smoke level | long fuzzing pending; website + demo in `web/` |

## How to resume

```bash
# Windows: from a VS 2022 x64 developer prompt
python -m venv .venv && .venv\Scripts\activate
pip install numpy scikit-learn xgboost lightgbm onnx cryptography pandas pytest hypothesis pybind11 scikit-build-core build
python scripts/dev_build.py
pytest -q
cmake -S cpp_core -B build/native -G Ninja -DMLE_BUILD_TESTS=ON -DMLE_BUILD_C_API=ON && cmake --build build/native && ctest --test-dir build/native
```
