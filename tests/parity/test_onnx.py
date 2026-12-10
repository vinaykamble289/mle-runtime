"""ONNX import parity against onnx.reference.ReferenceEvaluator (ONNX Runtime is not used)."""

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto as T  # noqa: E402
from onnx import helper as h  # noqa: E402
from onnx import numpy_helper as nh  # noqa: E402
from onnx.reference import ReferenceEvaluator  # noqa: E402

import mle_runtime as mle  # noqa: E402


def make_model(nodes, inputs, outputs, inits=(), opset=17):
    g = h.make_graph(nodes, "g", inputs, outputs, [nh.from_array(a, n) for n, a in inits])
    m = h.make_model(g, opset_imports=[h.make_opsetid("", opset)])
    m.ir_version = 8
    return m


def convert_and_compare(tmp_path, model, feeds, provider, rtol=1e-5, atol=1e-6):
    src = tmp_path / "m.onnx"
    dst = tmp_path / "m.mle"
    onnx.save(model, str(src))
    mle.convert(str(src), str(dst))
    ref = ReferenceEvaluator(model).run(None, feeds)
    with mle.load(str(dst), provider=provider) as s:
        got = s.run(None, feeds)
    assert len(got) == len(ref)
    for g_, r_ in zip(got, ref):
        assert g_.dtype == r_.dtype and g_.shape == r_.shape
        if r_.dtype.kind == "f":
            np.testing.assert_allclose(g_, r_, rtol=rtol, atol=atol)
        else:
            np.testing.assert_array_equal(g_, r_)


def test_mlp_with_batchnorm(tmp_path, provider, rng):
    W1 = rng.normal(size=(6, 12)).astype(np.float32)
    b1 = rng.normal(size=12).astype(np.float32)
    W2 = rng.normal(size=(12, 3)).astype(np.float32)
    bn = [rng.uniform(0.5, 2, 12).astype(np.float32), rng.normal(size=12).astype(np.float32),
          rng.normal(size=12).astype(np.float32), rng.uniform(0.5, 2, 12).astype(np.float32)]
    nodes = [h.make_node("MatMul", ["x", "W1"], ["a"]), h.make_node("Add", ["a", "b1"], ["b"]),
             h.make_node("BatchNormalization", ["b", "s", "bb", "mu", "var"], ["c"]),
             h.make_node("Relu", ["c"], ["d"]), h.make_node("Gemm", ["d", "W2"], ["z"]),
             h.make_node("Softmax", ["z"], ["p"], axis=1), h.make_node("ArgMax", ["p"], ["y"], axis=1, keepdims=0)]
    m = make_model(nodes, [h.make_tensor_value_info("x", T.FLOAT, ["N", 6])],
                   [h.make_tensor_value_info("p", T.FLOAT, ["N", 3]), h.make_tensor_value_info("y", T.INT64, ["N"])],
                   [("W1", W1), ("b1", b1), ("W2", W2), ("s", bn[0]), ("bb", bn[1]), ("mu", bn[2]), ("var", bn[3])])
    convert_and_compare(tmp_path, m, {"x": rng.normal(size=(32, 6)).astype(np.float32)}, provider)


def test_shape_manipulation_ops(tmp_path, provider, rng):
    shape = np.array([0, -1], np.int64)
    axes = np.array([1], np.int64)
    starts, ends = np.array([1], np.int64), np.array([5], np.int64)
    nodes = [h.make_node("Transpose", ["x"], ["t"], perm=[0, 2, 1]),
             h.make_node("Reshape", ["t", "shape"], ["r"]),
             h.make_node("Unsqueeze", ["r", "axes"], ["u"]),
             h.make_node("Squeeze", ["u", "axes"], ["q"]),
             h.make_node("Slice", ["q", "starts", "ends", "axes"], ["s"]),
             h.make_node("Concat", ["s", "s"], ["c"], axis=1),
             h.make_node("ReduceMean", ["c", "axes"], ["m"], keepdims=1),
             h.make_node("Sub", ["c", "m"], ["o"])]
    m = make_model(nodes, [h.make_tensor_value_info("x", T.FLOAT, ["N", 3, 4])],
                   [h.make_tensor_value_info("o", T.FLOAT, ["N", 8])],
                   [("shape", shape), ("axes", axes), ("starts", starts), ("ends", ends)], opset=18)
    convert_and_compare(tmp_path, m, {"x": rng.normal(size=(5, 3, 4)).astype(np.float32)}, provider)


def test_float64_graph_with_clip_where_cast(tmp_path, provider, rng):
    lo, hi = np.array(-0.5), np.array(0.75)
    zero = np.array(0.0)
    nodes = [h.make_node("Clip", ["x", "lo", "hi"], ["c"]), h.make_node("Greater", ["x", "zero"], ["g"]),
             h.make_node("Where", ["g", "c", "x"], ["w"]), h.make_node("Cast", ["g"], ["gi"], to=T.INT64),
             h.make_node("Tanh", ["w"], ["o"])]
    m = make_model(nodes, [h.make_tensor_value_info("x", T.DOUBLE, ["N", 4])],
                   [h.make_tensor_value_info("o", T.DOUBLE, ["N", 4]), h.make_tensor_value_info("gi", T.INT64, ["N", 4])],
                   [("lo", lo), ("hi", hi), ("zero", zero)])
    convert_and_compare(tmp_path, m, {"x": rng.normal(size=(7, 4))}, provider, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("node", [
    h.make_node("Conv", ["x", "x"], ["y"]),
    h.make_node("LSTM", ["x", "x", "x"], ["y"]),
    h.make_node("TopK", ["x", "x"], ["y", "z"]),
])
def test_unsupported_operator_is_named(tmp_path, node):
    m = make_model([node], [h.make_tensor_value_info("x", T.FLOAT, ["N", 4])],
                   [h.make_tensor_value_info(o, T.FLOAT, ["N", 4]) for o in node.output])
    src = tmp_path / "bad.onnx"
    onnx.save(m, str(src))
    with pytest.raises(mle.UnsupportedModelError, match=node.op_type):
        mle.convert(str(src), str(tmp_path / "bad.mle"))


def test_ml_domain_rejected(tmp_path):
    node = h.make_node("Normalizer", ["x"], ["y"], domain="ai.onnx.ml", norm="L2")
    g = h.make_graph([node], "g", [h.make_tensor_value_info("x", T.FLOAT, ["N", 4])],
                     [h.make_tensor_value_info("y", T.FLOAT, ["N", 4])])
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17), h.make_opsetid("ai.onnx.ml", 3)])
    m.ir_version = 8
    src = tmp_path / "ml.onnx"
    onnx.save(m, str(src))
    with pytest.raises(mle.UnsupportedModelError, match="ai.onnx.ml"):
        mle.convert(str(src), str(tmp_path / "ml.mle"))
