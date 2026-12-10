"""Native kernels vs. the NumPy reference interpreter, operator by operator.

The reference kernels define the semantics (docs/specifications/operators.md); the
native provider must match them within the stated tolerance.
"""

import numpy as np
import pytest

from mle_runtime import _native
from mle_runtime.format import write_model
from mle_runtime.ir.graph import GraphBuilder
from mle_runtime.ops.registry import all_schemas
from mle_runtime.session import InferenceSession

pytestmark = pytest.mark.skipif(not _native.available(), reason="native extension not built")

SPECIAL = np.array([0.0, -0.0, 1.0, -1.0, 0.5, -2.5, 3.0, 1e-300, -1e300, np.inf, -np.inf, np.nan])


def run_both(tmp_mle, build, feeds, out_dtype=None):
    b = GraphBuilder()
    ins = []
    for name, arr in feeds.items():
        ins.append(b.input(name, arr.dtype.name, ["d%d" % i if i == 0 else int(s) for i, s in enumerate(arr.shape)]))
    y = build(b, *ins)
    b.rename(y, "y")
    b.output("y", out_dtype or "float64", [None])
    from mle_runtime.ops.registry import infer_types
    types = infer_types(b.graph)
    b.graph.outputs[0].dtype = types["y"][0]
    b.graph.outputs[0].shape = [None] * len(types["y"][1]) if types["y"][1] is not None else [None]
    p = tmp_mle()
    write_model(p, b.graph, {"task": "graph", "methods": {}})
    with InferenceSession(p, provider="cpu") as a, InferenceSession(p, provider="reference") as r:
        return a.run(["y"], feeds)[0], r.run(["y"], feeds)[0]


def assert_same(native, ref, rtol=1e-12, atol=1e-300):
    assert native.dtype == ref.dtype, (native.dtype, ref.dtype)
    assert native.shape == ref.shape, (native.shape, ref.shape)
    if native.dtype.kind in "fc":
        np.testing.assert_allclose(native, ref, rtol=rtol, atol=atol, equal_nan=True)
        # NaN positions and signs of infinities must match exactly
        np.testing.assert_array_equal(np.isnan(native), np.isnan(ref))
    else:
        np.testing.assert_array_equal(native, ref)


UNARY = ["Neg", "Abs", "Exp", "Log", "Sqrt", "Reciprocal", "Floor", "Ceil", "Relu", "Sigmoid", "Tanh", "Erf",
         "Softplus", "Silu", "Mish", "IsNaN", "IsInf"]


@pytest.mark.parametrize("op", UNARY)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_unary(tmp_mle, op, dtype):
    with np.errstate(all="ignore"):  # 1e300 overflows to inf in float32, intentionally
        x = np.concatenate([SPECIAL, np.linspace(-30, 30, 52)]).astype(dtype).reshape(8, 8)
        got, ref = run_both(tmp_mle, lambda b, x: b.op(op, [x]), {"x": x})
    tol = 1e-12 if dtype == "float64" else 2e-6
    assert_same(got, ref, rtol=tol)


@pytest.mark.parametrize("op,attrs", [("LeakyRelu", {"alpha": 0.1}), ("Elu", {"alpha": 0.7}), ("Selu", {}),
                                      ("Gelu", {"approximate": "none"}), ("Gelu", {"approximate": "tanh"}),
                                      ("Clip", {"min": -1.5, "max": 2.0})])
def test_parametric_unary(tmp_mle, op, attrs):
    x = np.concatenate([SPECIAL, np.linspace(-8, 8, 52)]).reshape(8, 8)
    with np.errstate(all="ignore"):
        got, ref = run_both(tmp_mle, lambda b, x: b.op(op, [x], **attrs), {"x": x})
    assert_same(got, ref)


BINARY = ["Add", "Sub", "Mul", "Div", "Pow", "Max", "Min", "Greater", "Less", "Equal", "GreaterOrEqual",
          "LessOrEqual"]


@pytest.mark.parametrize("op", BINARY)
@pytest.mark.parametrize("shapes", [((4, 3), (4, 3)), ((4, 3), (3,)), ((4, 1), (1, 3)), ((2, 1, 3), (4, 1))])
def test_binary_broadcast(tmp_mle, rng, op, shapes):
    a = rng.normal(size=shapes[0]) * 3
    c = rng.normal(size=shapes[1]) * 3
    a.flat[0] = np.nan
    c.flat[-1] = np.inf
    with np.errstate(all="ignore"):
        got, ref = run_both(tmp_mle, lambda b, x, y: b.op(op, [x, y]), {"a": a, "c": c})
    assert_same(got, ref)


def test_logical_ops(tmp_mle, rng):
    a = rng.random((5, 4)) > 0.5
    c = rng.random((4,)) > 0.5
    for op in ("And", "Or"):
        got, ref = run_both(tmp_mle, lambda b, x, y: b.op(op, [x, y]), {"a": a, "c": c})
        assert_same(got, ref)
    got, ref = run_both(tmp_mle, lambda b, x: b.op("Not", [x]), {"a": a})
    assert_same(got, ref)


def test_where(tmp_mle, rng):
    cond = rng.random((5, 4)) > 0.5
    a, c = rng.normal(size=(5, 4)), rng.normal(size=(4,))
    got, ref = run_both(tmp_mle, lambda b, k, x, y: b.op("Where", [k, x, y]), {"k": cond, "a": a, "c": c})
    assert_same(got, ref)


@pytest.mark.parametrize("to", [1, 2, 5, 8, 9, 10])
def test_cast(tmp_mle, to):
    x = np.array([[0.0, -0.0, 1.5, -1.5, 2.7, -2.7, 100.0, 0.25]])
    got, ref = run_both(tmp_mle, lambda b, v: b.op("Cast", [v], to=to), {"x": x})
    assert_same(got, ref)


@pytest.mark.parametrize("ta,tb", [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_gemm(tmp_mle, rng, ta, tb):
    A = rng.normal(size=(7, 5) if not ta else (5, 7))
    B = rng.normal(size=(5, 3) if not tb else (3, 5))
    C = rng.normal(size=(3,))
    got, ref = run_both(tmp_mle, lambda b, a, bb, c: b.op("Gemm", [a, bb, c], transA=ta, transB=tb, alpha=0.7,
                                                          beta=1.3), {"A": A, "B": B, "C": C})
    assert_same(got, ref, rtol=1e-12)


@pytest.mark.parametrize("sa,sb", [((6, 5), (5, 4)), ((3, 6, 5), (5, 4)), ((2, 3, 6, 5), (3, 5, 2)), ((5,), (5, 3)),
                                   ((6, 5), (5,))])
def test_matmul(tmp_mle, rng, sa, sb):
    got, ref = run_both(tmp_mle, lambda b, x, y: b.op("MatMul", [x, y]),
                        {"a": rng.normal(size=sa), "c": rng.normal(size=sb)})
    assert_same(got, ref, rtol=1e-12)


def test_matmul_large_uses_simd_and_matches(tmp_mle, rng):
    got, ref = run_both(tmp_mle, lambda b, x, y: b.op("MatMul", [x, y]),
                        {"a": rng.normal(size=(257, 129)), "c": rng.normal(size=(129, 67))})
    assert_same(got, ref, rtol=1e-11)


@pytest.mark.parametrize("op", ["Softmax", "LogSoftmax"])
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_softmax(tmp_mle, rng, op, axis):
    x = rng.normal(size=(6, 5)) * 50
    x[0, 0] = -np.inf
    got, ref = run_both(tmp_mle, lambda b, v: b.op(op, [v], axis=axis), {"x": x})
    assert_same(got, ref)


@pytest.mark.parametrize("op", ["ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd"])
@pytest.mark.parametrize("axes,keep", [([1], 1), ([0], 0), ([0, 2], 1), ([], 0), ([-1], 0)])
def test_reductions(tmp_mle, rng, op, axes, keep):
    x = rng.normal(size=(3, 4, 5))
    x[1, 2, 3] = np.nan
    got, ref = run_both(tmp_mle, lambda b, v: b.op(op, [v], axes=axes, keepdims=keep), {"x": x})
    assert_same(got, ref, rtol=1e-12)


@pytest.mark.parametrize("op", ["ArgMax", "ArgMin"])
@pytest.mark.parametrize("axis,keep", [(0, 1), (1, 0), (-1, 1)])
def test_arg_reductions(tmp_mle, op, axis, keep):
    x = np.array([[1.0, 3.0, 3.0, 0.0], [np.nan, 1.0, 2.0, np.nan], [-1.0, -1.0, -5.0, -5.0]])
    got, ref = run_both(tmp_mle, lambda b, v: b.op(op, [v], axis=axis, keepdims=keep), {"x": x})
    assert_same(got, ref)


def test_shape_ops(tmp_mle, rng):
    x = rng.normal(size=(2, 3, 4))
    cases = [
        lambda b, v: b.op("Reshape", [v], shape=[0, -1]),
        lambda b, v: b.op("Flatten", [v], axis=-1),
        lambda b, v: b.op("Transpose", [v], perm=[2, 0, 1]),
        lambda b, v: b.op("Unsqueeze", [v], axes=[0, -1]),
        lambda b, v: b.op("Squeeze", [b.op("Unsqueeze", [v], axes=[1])], axes=[1]),
        lambda b, v: b.op("Concat", [v, v], axis=-1),
        lambda b, v: b.op("Slice", [v], starts=[0, -1], ends=[2, -4], axes=[0, 2], steps=[1, -1]),
        lambda b, v: b.op("Gather", [v, b.const(np.array([2, 0, -1], np.int64), "i")], axis=1),
        lambda b, v: b.op("Shape", [v]),
    ]
    for build in cases:
        got, ref = run_both(tmp_mle, build, {"x": x})
        assert_same(got, ref)


def test_squared_euclidean(tmp_mle, rng):
    got, ref = run_both(tmp_mle, lambda b, x, y: b.op("SquaredEuclidean", [x, y]),
                        {"a": rng.normal(size=(9, 4)), "c": rng.normal(size=(5, 4))})
    assert_same(got, ref, rtol=1e-11, atol=1e-12)


def test_non_contiguous_and_float32_inputs(tmp_mle, rng):
    base = rng.normal(size=(10, 8))
    x = base[::2, ::2]  # non-contiguous view
    assert not x.flags.c_contiguous
    got, ref = run_both(tmp_mle, lambda b, v: b.op("Sigmoid", [v]), {"x": x})
    assert_same(got, ref)
    np.testing.assert_allclose(got, 1 / (1 + np.exp(-x)), rtol=1e-12)


def test_every_registered_operator_is_native():
    native_ops = set(_native.core().supported_operators())
    missing = set(all_schemas()) - native_ops
    assert not missing, f"operators without a native kernel: {sorted(missing)}"
