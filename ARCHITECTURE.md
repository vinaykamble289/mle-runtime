# Architecture (3.0)

```
           training environment                         inference environment
 ┌──────────────────────────────────────┐   .mle    ┌───────────────────────────────────────┐
 │ scikit-learn / XGBoost / LightGBM    │  (v3)     │ mle_runtime (Python, numpy only)      │
 │ model ──► adapter ──► MLE-IR graph   │ ────────► │   InferenceSession ──► provider:      │
 │ ONNX file ──► importer ──┘   │       │           │      "cpu": _core (pybind11) ─┐       │
 │                  optimizer ◄─┘       │           │      "reference": NumPy kernels│      │
 │                  writer (+sign)      │           │ C ABI (libmle_c) ◄─────────────┤      │
 └──────────────────────────────────────┘           │ C++ core: Model ─ Session ─ kernels   │
                                                    └───────────────────────────────────────┘
```

## Layers

| layer | location | responsibility |
|---|---|---|
| adapters | `mle_runtime/exporters/` | translate a fitted framework model into an MLE-IR graph plus metadata. One adapter per framework, registered in `exporters/base.py`; frameworks are imported lazily |
| importers | `mle_runtime/importers/onnx_importer.py` | translate ONNX graphs, rejecting anything outside the supported subset with the node and the reason |
| MLE-IR | `mle_runtime/ir/graph.py` | `Graph`, `Node`, `ValueInfo`, `GraphBuilder`; validation (definitions, acyclicity, schemas) |
| opset | `mle_runtime/ops/registry.py` | operator schemas (arity, dtypes, attributes, type inference) and NumPy reference kernels, which define the semantics |
| optimizer | `mle_runtime/optimization/` | O1/O2 rewrites (dead nodes, identities, casts, CSE, constant folding) |
| format | `mle_runtime/format/` | v3 writer (deterministic, atomic, streaming tensors) and hardened reader |
| security | `mle_runtime/security/` | Ed25519 via `cryptography` |
| session | `mle_runtime/session.py` | provider selection, input conversion and validation, sklearn-style methods |
| native core | `cpp_core/src/` | mmap loader, graph planner, kernels, thread pool, memory accounting |
| bindings | `cpp_core/bindings/python_module.cpp`, `cpp_core/src/c_api.cpp` | pybind11 module `mle_runtime._core`; C ABI `libmle_c` |
| CLI | `mle_runtime/cli/main.py` | `mle` command |

## Key decisions

**One semantics, two implementations.** Each operator has a NumPy reference kernel and a C++
kernel. The reference is the specification, and the tests compare the two operator by
operator. Model-level parity tests then compare both against the original framework. A
semantic bug therefore has to slip past two independent implementations and the framework.

**Classical ML as graphs.** Tree ensembles use one generic `TreeEnsemble` operator (node
table, thresholds, leaf values, per-tree weights and target offsets, plus missing-value
direction). It covers scikit-learn trees, forests, (Hist)GradientBoosting, XGBoost and
LightGBM. Model-specific behaviour (link functions, class decoding, pipelines) is expressed
with ordinary operators, so new models rarely need new kernels.

**Comparison precision is explicit.** `cast_input_float32` reproduces frameworks that compare
features as float32 (scikit-learn trees, XGBoost). XGBoost's `x < t` and LightGBM's
`x <= t` are separate node modes.

**Model vs. session.** `Model` is immutable and memory-mapped; initializers are zero-copy
views into the mapping. `Session` holds the execution plan: topological order, kernel
binding, and a last-use analysis that frees intermediates early. `run` is `const` and safe to
call concurrently. Each run has its own `MemoryAccountant`, so memory limits apply per call.

**Threading.** A per-session pool splits the row or batch dimension into contiguous chunks.
Each output element is computed by exactly one thread in a fixed order, so results are
identical for any thread count (tested). A worker that wakes after its job has finished
cannot take chunks of the next job (regression-tested in `test_thread_pool_generations`).

**SIMD.** CPUID plus XGETBV select AVX2+FMA kernels at runtime. Only `kernels_avx2.cpp` is
compiled with AVX2 flags, so binaries run on any x86-64. `force_scalar` or
`MLE_FORCE_SCALAR=1` selects the portable path; the tests check both paths agree within
1e-12 relative.

**Errors.** C++ throws `mle::Error` with a code. The C ABI converts it to `mle_status` plus a
message, and no exception crosses the boundary. pybind11 maps the codes to Python exceptions
(`FormatError`, `IntegrityError`, `GraphValidationError`, `InferenceError`,
`ResourceLimitError`, ...).

**Optional dependencies.** Only NumPy is required. scikit-learn, XGBoost, LightGBM, ONNX and
`cryptography` are extras, imported only when used. A test asserts that importing
`mle_runtime` imports none of them.

## Data flow of `export`

1. `find_adapter(model)`: the adapter of the model's own package takes precedence. XGBoost
   and LightGBM estimators also subclass scikit-learn's `BaseEstimator`.
2. Adapter → `Conversion(graph, metadata)`, or `UnsupportedModelError`.
3. Optimizer (level 1 by default).
4. Writer: canonical JSON metadata, graph encoding, tensors sorted and 64-byte aligned,
   SHA-256 manifest, optional Ed25519 signature. Written atomically (temp file + `os.replace`).
5. Optional validation: load with the native provider and compare every declared method with
   the framework on `example_inputs`. On failure, raise instead of returning.

## Data flow of `load` / `predict`

1. If the file starts with the legacy magic → `LegacyFormatError` with migration guidance.
2. Native: `Model::load_file` maps the file and validates header, table, CRCs, layout, graph
   and tensor index. `Session` validates the graph (Kahn's algorithm, arity, attributes,
   tree tables) and builds the plan.
3. `predict(X)`: convert the input (pandas column order, safe casts only), run the method's
   output, decode class labels from metadata.
