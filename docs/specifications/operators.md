# Operator set `mle:1`

Every operator has two implementations:

* a **reference kernel** in NumPy (`mle_runtime/ops/registry.py`), which defines the semantics;
* a **native kernel** in C++ (`cpp_core/src/kernels.cpp`), which must match the reference.

`tests/unit/test_operators.py` checks the two against each other: on float64, float32, special
values (±0, ±∞, NaN, subnormal-adjacent, huge), broadcasting, non-contiguous inputs, and every
attribute combination listed in the test. The
[format specification](mle-format-v3.md) describes how graphs are stored.

## Common rules

* **Broadcasting** follows NumPy rules for all binary operators and `Where`.
* **Type promotion** is not implicit. Inputs of binary operators must have the same dtype;
  converters insert `Cast` explicitly. Comparison and logical operators return `bool`.
* **NaN propagation**: arithmetic, `Relu`, `Max`/`Min`, the reductions and `Clip` propagate
  NaN. `ArgMax`/`ArgMin` return the first NaN position if a NaN is present. Otherwise they
  return the first occurrence of the extreme value.
* **Numerical form**: `Sigmoid`, `Softplus`, `Softmax`/`LogSoftmax` and `Gelu(tanh)` use
  overflow-free formulations. `Gelu(tanh)` is evaluated as `x·sigmoid(2u)`, which equals
  `0.5·x·(1+tanh(u))` but has no cancellation for large negative `x`.
* **Integer indices** are int64. Negative axes and indices count from the end.
* **Accumulation**: float64 kernels accumulate in float64. float32 `Gemm`/`MatMul` accumulate
  in float32; float32 reductions (`ReduceSum`/`ReduceMean`/`ReduceProd`) accumulate in float64
  and round once at the end. AVX2+FMA kernels may differ from the scalar kernels by rounding only (tested
  < 1e-12 relative on float64).
* **Determinism**: results do not depend on the number of threads; work is partitioned so
  that each output element is computed by exactly one thread, in a fixed order.

## Tolerances used by the test suite

| comparison | tolerance |
|---|---|
| native vs. reference, float64 elementwise | rtol 1e-12 |
| native vs. reference, float32 transcendental | rtol 2e-6 |
| native vs. reference, `Gemm`/`MatMul`/`SquaredEuclidean` (float64) | rtol 1e-11 – 1e-12 |
| MLE vs. scikit-learn (float64) | rtol 1e-9, atol 1e-9; labels exact |
| MLE vs. XGBoost (float32 outputs) | rtol 1e-6, atol 1e-6 × max\|output\| |
| MLE vs. ONNX reference evaluator (float32) | rtol 1e-5, atol 1e-6 |

## `TreeEnsemble`

Inputs:

| # | name | type | shape | meaning |
|---|---|---|---|---|
| 0 | X | float32/float64 | [N, F] | features |
| 1 | nodes | int32 | [n, 5] | `(feature, left, right, flags, value_offset)` |
| 2 | thresholds | float64 | [n] | split thresholds |
| 3 | leaf_values | float64 | [v] | leaf outputs |
| 4 | trees | int32 | [t, 3] | `(root, target_offset, n_outputs)` |
| 5 | tree_weights | float64 | [t] | per-tree multiplier (e.g. learning rate) |

`flags`: bits 0–1 select the mode (0 leaf, 1 `x <= threshold` goes left, 2 `x < threshold`
goes left); bit 2 sends a missing value (NaN) left. Each child index must be greater than its
parent's. This makes traversal terminate, and it is validated when a session is created.

Output: float64 `[N, n_targets]`. For each row and tree, the leaf's `n_outputs` values,
multiplied by the tree weight, are added to targets `target_offset …`. With `aggregate=1`
the sum is divided by the number of trees. `base_values` is then added. With
`cast_input_float32=1`, features are rounded to float32 before comparison; this reproduces
scikit-learn trees and XGBoost, which compare float32 values.

## Operator reference

The table below is generated from the registry by `scripts/gen_operator_docs.py`. A test fails
if it is out of date.

<!-- BEGIN GENERATED OPERATOR TABLE -->
| operator | inputs | outputs | dtypes | attributes (default) | providers |
|---|---|---:|---|---|---|
| `Abs` | 1 | 1 | float32, float64, int64 | — | cpu, reference |
| `Add` | 2 | 1 | float32, float64, int64 | — | cpu, reference |
| `And` | 2 | 1 | bool | — | cpu, reference |
| `ArgMax` | 1 | 1 | float32, float64, int64 | `axis`: int (-1); `keepdims`: int (0) | cpu, reference |
| `ArgMin` | 1 | 1 | float32, float64, int64 | `axis`: int (-1); `keepdims`: int (0) | cpu, reference |
| `Cast` | 1 | 1 | all | `to`: int (required) | cpu, reference |
| `Ceil` | 1 | 1 | float32, float64 | — | cpu, reference |
| `Clip` | 1 | 1 | float32, float64 | `max`: float (inf); `min`: float (-inf) | cpu, reference |
| `Concat` | 1–65536 | 1 | all | `axis`: int (required) | cpu, reference |
| `Div` | 2 | 1 | float32, float64, int64 | — | cpu, reference |
| `Elu` | 1 | 1 | float32, float64 | `alpha`: float (1.0) | cpu, reference |
| `Equal` | 2 | 1 | float32, float64, int64, bool | — | cpu, reference |
| `Erf` | 1 | 1 | float32, float64 | — | cpu, reference |
| `Exp` | 1 | 1 | float32, float64 | — | cpu, reference |
| `Flatten` | 1 | 1 | all | `axis`: int (1) | cpu, reference |
| `Floor` | 1 | 1 | float32, float64 | — | cpu, reference |
| `Gather` | 2 | 1 | all | `axis`: int (0) | cpu, reference |
| `Gelu` | 1 | 1 | float32, float64 | `approximate`: string ('none') | cpu, reference |
| `Gemm` | 2–3 | 1 | float32, float64 | `alpha`: float (1.0); `beta`: float (1.0); `transA`: int (0); `transB`: int (0) | cpu, reference |
| `Greater` | 2 | 1 | float32, float64, int64 | — | cpu, reference |
| `GreaterOrEqual` | 2 | 1 | float32, float64, int64 | — | cpu, reference |
| `Identity` | 1 | 1 | all | — | cpu, reference |
| `IsInf` | 1 | 1 | float32, float64 | — | cpu, reference |
| `IsNaN` | 1 | 1 | float32, float64 | — | cpu, reference |
| `LeakyRelu` | 1 | 1 | float32, float64 | `alpha`: float (0.01) | cpu, reference |
| `Less` | 2 | 1 | float32, float64, int64 | — | cpu, reference |
| `LessOrEqual` | 2 | 1 | float32, float64, int64 | — | cpu, reference |
| `Log` | 1 | 1 | float32, float64 | — | cpu, reference |
| `LogSoftmax` | 1 | 1 | float32, float64 | `axis`: int (-1) | cpu, reference |
| `MatMul` | 2 | 1 | float32, float64 | — | cpu, reference |
| `Max` | 2 | 1 | float32, float64, int64 | — | cpu, reference |
| `Min` | 2 | 1 | float32, float64, int64 | — | cpu, reference |
| `Mish` | 1 | 1 | float32, float64 | — | cpu, reference |
| `Mul` | 2 | 1 | float32, float64, int64 | — | cpu, reference |
| `Neg` | 1 | 1 | float32, float64, int64 | — | cpu, reference |
| `Not` | 1 | 1 | bool | — | cpu, reference |
| `Or` | 2 | 1 | bool | — | cpu, reference |
| `Pow` | 2 | 1 | float32, float64 | — | cpu, reference |
| `Reciprocal` | 1 | 1 | float32, float64 | — | cpu, reference |
| `ReduceMax` | 1 | 1 | float32, float64, int64 | `axes`: ints (()); `keepdims`: int (1) | cpu, reference |
| `ReduceMean` | 1 | 1 | float32, float64 | `axes`: ints (()); `keepdims`: int (1) | cpu, reference |
| `ReduceMin` | 1 | 1 | float32, float64, int64 | `axes`: ints (()); `keepdims`: int (1) | cpu, reference |
| `ReduceProd` | 1 | 1 | float32, float64, int64 | `axes`: ints (()); `keepdims`: int (1) | cpu, reference |
| `ReduceSum` | 1 | 1 | float32, float64, int64 | `axes`: ints (()); `keepdims`: int (1) | cpu, reference |
| `Relu` | 1 | 1 | float32, float64 | — | cpu, reference |
| `Reshape` | 1–2 | 1 | all | `shape`: ints (()) | cpu, reference |
| `Selu` | 1 | 1 | float32, float64 | `alpha`: float (1.6732632423543772); `gamma`: float (1.0507009873554805) | cpu, reference |
| `Shape` | 1 | 1 | all | — | cpu, reference |
| `Sigmoid` | 1 | 1 | float32, float64 | — | cpu, reference |
| `Silu` | 1 | 1 | float32, float64 | — | cpu, reference |
| `Slice` | 1 | 1 | all | `axes`: ints (()); `ends`: ints (required); `starts`: ints (required); `steps`: ints (()) | cpu, reference |
| `Softmax` | 1 | 1 | float32, float64 | `axis`: int (-1) | cpu, reference |
| `Softplus` | 1 | 1 | float32, float64 | — | cpu, reference |
| `Sqrt` | 1 | 1 | float32, float64 | — | cpu, reference |
| `SquaredEuclidean` | 2 | 1 | float32, float64 | — | cpu, reference |
| `Squeeze` | 1 | 1 | all | `axes`: ints (()) | cpu, reference |
| `Sub` | 2 | 1 | float32, float64, int64 | — | cpu, reference |
| `Tanh` | 1 | 1 | float32, float64 | — | cpu, reference |
| `Transpose` | 1 | 1 | all | `perm`: ints (()) | cpu, reference |
| `TreeEnsemble` | 6 | 1 | float32, float64 | `aggregate`: int (0); `base_values`: floats (()); `cast_input_float32`: int (0); `n_targets`: int (required) | cpu, reference |
| `Unsqueeze` | 1 | 1 | all | `axes`: ints (required) | cpu, reference |
| `Where` | 3 | 1 | all | — | cpu, reference |
<!-- END GENERATED OPERATOR TABLE -->
