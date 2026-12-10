"""ONNX -> MLE-IR importer (native execution of a supported ONNX operator subset).

The ONNX graph is translated operator by operator into opset mle:1. Anything
outside the supported subset is reported with the operator name, node name and
reason; nothing is silently approximated. ONNX Runtime is *not* used.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np

from ..dtypes import DType, c_contiguous
from ..errors import MissingDependencyError, UnsupportedModelError
from ..exporters.base import Conversion, json_safe
from ..ir.graph import GraphBuilder

# ONNX TensorProto data type -> MLE dtype
_ONNX_DTYPE = {1: DType.FLOAT32, 2: DType.UINT8, 3: DType.INT8, 5: DType.INT16, 6: DType.INT32,
               7: DType.INT64, 9: DType.BOOL, 10: DType.FLOAT16, 11: DType.FLOAT64}

_SAME_NAME = {"Relu", "Sigmoid", "Tanh", "Exp", "Log", "Sqrt", "Abs", "Neg", "Reciprocal", "Floor", "Ceil", "Erf",
              "Softplus", "Mish", "Identity", "IsNaN", "Not", "MatMul", "Add", "Sub", "Mul", "Div", "Pow",
              "Equal", "Greater", "Less", "GreaterOrEqual", "LessOrEqual", "And", "Or", "Where", "Shape"}


def _onnx():
    try:
        import onnx
        from onnx import numpy_helper
    except ImportError:
        raise MissingDependencyError("onnx", "onnx", "importing ONNX models") from None
    return onnx, numpy_helper


class _Ctx:
    def __init__(self, b: GraphBuilder, opset: int, numpy_helper):
        self.b = b
        self.opset = opset
        self.nh = numpy_helper
        self.consts: Dict[str, np.ndarray] = {}
        self.ranks: Dict[str, int] = {}

    def const_value(self, name: str, node, what: str) -> np.ndarray:
        if name in self.consts:
            return self.consts[name]
        raise UnsupportedModelError(
            f"ONNX node '{node.name}' ({node.op_type}): input '{what}' must be a constant (got dynamic value '{name}')")


def _attrs(node) -> Dict[str, Any]:
    import onnx
    out = {}
    for a in node.attribute:
        out[a.name] = onnx.helper.get_attribute_value(a)
        if isinstance(out[a.name], bytes):
            out[a.name] = out[a.name].decode("utf-8")
    return out


def _unsupported(node, why: str):
    raise UnsupportedModelError(f"ONNX node '{node.name or '?'}' ({node.op_type}): {why}")


def _emit(ctx: _Ctx, node) -> None:
    b = ctx.b
    op = node.op_type
    a = _attrs(node)
    ins = list(node.input)
    outs = list(node.output)

    def out1(mle_op, inputs, **attrs):
        b.op(mle_op, inputs, outputs=[outs[0]], **attrs)

    if node.domain not in ("", "ai.onnx"):
        _unsupported(node, f"operator domain '{node.domain}' is not supported")
    if op == "Constant":
        if "value" not in a:
            _unsupported(node, "only Constant(value=tensor) is supported")
        arr = c_contiguous(ctx.nh.to_array(a["value"]))
        ctx.consts[outs[0]] = arr
        b.graph.initializers[outs[0]] = arr
        return
    if op in _SAME_NAME:
        if op == "Shape" and ("start" in a or "end" in a):
            _unsupported(node, "Shape with start/end is not supported")
        out1(op, ins)
        return
    if op in ("Max", "Min", "Sum"):
        mop = {"Max": "Max", "Min": "Min", "Sum": "Add"}[op]
        cur = ins[0]
        if len(ins) == 1:
            out1("Identity", [cur])
            return
        for i, x in enumerate(ins[1:]):
            if i == len(ins) - 2:
                out1(mop, [cur, x])
            else:
                cur = b.op(mop, [cur, x])
        return
    if op == "Gemm":
        out1("Gemm", ins, transA=int(a.get("transA", 0)), transB=int(a.get("transB", 0)),
             alpha=float(a.get("alpha", 1.0)), beta=float(a.get("beta", 1.0)))
        return
    if op in ("Softmax", "LogSoftmax"):
        axis = int(a.get("axis", -1 if ctx.opset >= 13 else 1))
        if ctx.opset < 13 and axis not in (1, -1):
            _unsupported(node, "Softmax with opset < 13 coerces the input to 2-D; only axis=1 on rank-2 inputs is supported")
        out1(op, ins, axis=axis)
        return
    if op == "LeakyRelu":
        out1("LeakyRelu", ins, alpha=float(a.get("alpha", 0.01)))
        return
    if op == "Elu":
        out1("Elu", ins, alpha=float(a.get("alpha", 1.0)))
        return
    if op == "Selu":
        out1("Selu", ins, alpha=float(a.get("alpha", 1.67326319217681884765625)),
             gamma=float(a.get("gamma", 1.05070102214813232421875)))
        return
    if op == "Gelu":
        out1("Gelu", ins, approximate=a.get("approximate", "none"))
        return
    if op == "HardSwish" or op == "HardSigmoid" or op == "PRelu":
        _unsupported(node, "operator not implemented yet")
    if op == "Cast":
        to = int(a["to"])
        if to not in _ONNX_DTYPE or _ONNX_DTYPE[to] in (DType.FLOAT16,):
            _unsupported(node, f"cast to ONNX type {to} is not supported")
        out1("Cast", ins, to=int(_ONNX_DTYPE[to]))
        return
    if op == "Reshape":
        if int(a.get("allowzero", 0)):
            _unsupported(node, "allowzero=1 is not supported")
        if ins[1] in ctx.consts:
            out1("Reshape", [ins[0]], shape=[int(v) for v in ctx.consts[ins[1]].ravel()])
        else:
            out1("Reshape", ins)
        return
    if op == "Flatten":
        out1("Flatten", ins, axis=int(a.get("axis", 1)))
        return
    if op == "Transpose":
        out1("Transpose", ins, perm=[int(v) for v in a.get("perm", [])])
        return
    if op == "Concat":
        out1("Concat", ins, axis=int(a["axis"]))
        return
    if op in ("Squeeze", "Unsqueeze"):
        if len(ins) > 1 and ins[1]:
            axes = [int(v) for v in ctx.const_value(ins[1], node, "axes").ravel()]
        else:
            axes = [int(v) for v in a.get("axes", [])]
        if op == "Unsqueeze" and not axes:
            _unsupported(node, "Unsqueeze requires axes")
        out1(op, [ins[0]], axes=axes)
        return
    if op == "Gather":
        out1("Gather", ins, axis=int(a.get("axis", 0)))
        return
    if op == "Slice":
        if ctx.opset < 10:
            out1("Slice", [ins[0]], starts=list(a["starts"]), ends=list(a["ends"]), axes=list(a.get("axes", [])))
            return
        vals = [ctx.const_value(x, node, nm).ravel().astype(np.int64).tolist() if x else []
                for x, nm in zip(ins[1:] + [""] * (4 - len(ins[1:])), ["starts", "ends", "axes", "steps"])]
        out1("Slice", [ins[0]], starts=vals[0], ends=vals[1], axes=vals[2], steps=vals[3])
        return
    if op in ("ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd"):
        if int(a.get("noop_with_empty_axes", 0)):
            _unsupported(node, "noop_with_empty_axes=1 is not supported")
        if len(ins) > 1 and ins[1]:
            axes = [int(v) for v in ctx.const_value(ins[1], node, "axes").ravel()]
        else:
            axes = [int(v) for v in a.get("axes", [])]
        out1(op, [ins[0]], axes=axes, keepdims=int(a.get("keepdims", 1)))
        return
    if op in ("ArgMax", "ArgMin"):
        if int(a.get("select_last_index", 0)):
            _unsupported(node, "select_last_index=1 is not supported")
        out1(op, ins, axis=int(a.get("axis", 0)), keepdims=int(a.get("keepdims", 1)))
        return
    if op == "Clip":
        lo, hi = float("-inf"), float("inf")
        if ctx.opset < 11:
            lo, hi = float(a.get("min", lo)), float(a.get("max", hi))
        else:
            if len(ins) > 1 and ins[1]:
                lo = float(ctx.const_value(ins[1], node, "min"))
            if len(ins) > 2 and ins[2]:
                hi = float(ctx.const_value(ins[2], node, "max"))
        out1("Clip", [ins[0]], min=lo, max=hi)
        return
    if op == "IsInf":
        if int(a.get("detect_negative", 1)) != 1 or int(a.get("detect_positive", 1)) != 1:
            _unsupported(node, "only IsInf with both signs is supported")
        out1("IsInf", ins)
        return
    if op == "Dropout":
        if len(outs) > 1 and outs[1]:
            _unsupported(node, "Dropout mask output is not supported")
        out1("Identity", [ins[0]])
        return
    if op == "BatchNormalization":
        if len([o for o in outs if o]) > 1:
            _unsupported(node, "training-mode BatchNormalization is not supported")
        eps = float(a.get("epsilon", 1e-5))
        scale, bias, mean, var = (ctx.const_value(x, node, nm) for x, nm in zip(ins[1:5], ["scale", "B", "mean", "var"]))
        x = ins[0]
        dt = scale.dtype
        mul = (scale / np.sqrt(var + dt.type(eps))).astype(dt)
        add = (bias - mean * mul).astype(dt)
        # Parameters broadcast along axis 1: reshape to [C, 1, 1, ...] relative to the input rank (rank >= 2).
        rank = ctx.ranks.get(x)
        if rank is None:
            _unsupported(node, "input rank must be known")
        shp = [-1] + [1] * (rank - 2)
        m = b.const(mul.reshape(shp), "bn_mul")
        c = b.const(add.reshape(shp), "bn_add")
        out1("Add", [b.op("Mul", [x, m]), c])
        return
    if op in ("If", "Loop", "Scan"):
        _unsupported(node, "control-flow subgraphs are not supported yet")
    _unsupported(node, "operator is not supported by the MLE ONNX importer")


def import_onnx(path_or_model) -> Conversion:
    onnx, nh = _onnx()
    model = onnx.load(path_or_model) if isinstance(path_or_model, (str, bytes)) or hasattr(path_or_model, "__fspath__") \
        else path_or_model
    onnx.checker.check_model(model)
    opset = max((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), default=0)
    if opset < 7:
        raise UnsupportedModelError(f"ONNX opset {opset} is too old (minimum 7)")
    for o in model.opset_import:
        if o.domain not in ("", "ai.onnx"):
            raise UnsupportedModelError(f"ONNX operator domain '{o.domain}' (e.g. ai.onnx.ml) is not supported yet")
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception:  # shape inference is optional: only used to learn ranks for BatchNormalization
        pass
    g = model.graph
    b = GraphBuilder(prefix="mle_")
    ctx = _Ctx(b, opset, nh)
    init_names = set()
    for t in g.initializer:
        arr = c_contiguous(nh.to_array(t))
        if arr.dtype == np.float16 or arr.dtype.kind not in "fiub":
            raise UnsupportedModelError(f"initializer '{t.name}' has unsupported dtype {arr.dtype}")
        b.graph.initializers[t.name] = arr
        ctx.consts[t.name] = arr
        ctx.ranks[t.name] = arr.ndim
        init_names.add(t.name)

    def vi_shape(vi):
        tt = vi.type.tensor_type
        if not tt.HasField("shape"):
            raise UnsupportedModelError(f"value '{vi.name}' has no static rank")
        dims = []
        for d in tt.shape.dim:
            if d.HasField("dim_value"):
                dims.append(int(d.dim_value))
            elif d.HasField("dim_param"):
                dims.append(d.dim_param)
            else:
                dims.append(None)
        return tt.elem_type, dims

    for vi in g.input:
        if vi.name in init_names:
            continue
        et, dims = vi_shape(vi)
        if et not in _ONNX_DTYPE:
            raise UnsupportedModelError(f"graph input '{vi.name}' has unsupported ONNX type {et}")
        b.input(vi.name, _ONNX_DTYPE[et], dims)
        ctx.ranks[vi.name] = len(dims)
    for vi in list(g.value_info) + list(g.output):
        try:
            _, dims = vi_shape(vi)
            ctx.ranks[vi.name] = len(dims)
        except UnsupportedModelError:
            pass
    for node in g.node:
        _emit(ctx, node)
    for vi in g.output:
        et, dims = vi_shape(vi)
        if et not in _ONNX_DTYPE:
            raise UnsupportedModelError(f"graph output '{vi.name}' has unsupported ONNX type {et}")
        if vi.name in ctx.consts and vi.name not in {o for n in b.graph.nodes for o in n.outputs}:
            raise UnsupportedModelError(f"graph output '{vi.name}' is a constant; constant outputs are not supported")
        b.output(vi.name, _ONNX_DTYPE[et], dims)
    # Drop Constant-node values that were folded into initializers but are unused.
    used = {x for n in b.graph.nodes for x in n.inputs} | {v.name for v in b.graph.outputs}
    for k in list(b.graph.initializers):
        if k not in used:
            del b.graph.initializers[k]
    b.graph.validate()
    meta = {
        "task": "graph",
        "methods": {},
        "source": {"framework": "onnx", "framework_version": onnx.__version__, "model_type": "onnx-graph",
                   "opset": opset, "producer_name": model.producer_name, "producer_version": model.producer_version,
                   "ir_version": model.ir_version},
    }
    return Conversion(b.graph, json_safe(meta))
