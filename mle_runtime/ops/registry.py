"""Operator schemas and NumPy reference kernels for opset ``mle:1``.

Every operator declares:

* input/output arity and which inputs are optional,
* attributes with types and defaults,
* permitted data types,
* type and shape inference (``infer``), and
* a NumPy *reference kernel* that defines its numerical semantics.

The native C++ provider implements the same semantics; the differential tests in
``tests/parity`` compare the two. See ``docs/specifications/operators.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..dtypes import DType, c_contiguous
from ..errors import GraphValidationError, InferenceError, UnsupportedOperatorError

F = (DType.FLOAT32, DType.FLOAT64)
FI = (DType.FLOAT32, DType.FLOAT64, DType.INT64)
NUM = (DType.FLOAT32, DType.FLOAT64, DType.INT32, DType.INT64)
ANY = tuple(DType)

Shape = Tuple[Any, ...]
TypeInfo = Tuple[Optional[DType], Optional[Shape]]


@dataclass
class Attr:
    kind: str  # int | float | string | ints | floats | strings
    default: Any = None
    required: bool = False


@dataclass
class OpSchema:
    name: str
    min_inputs: int
    max_inputs: int
    num_outputs: int
    dtypes: Tuple[DType, ...]
    attrs: Dict[str, Attr]
    reference: Callable[..., List[np.ndarray]]
    infer: Callable[[List[TypeInfo], Dict[str, Any]], List[TypeInfo]]
    doc: str = ""
    providers: Tuple[str, ...] = ("cpu", "reference")
    status: str = "stable"

    def resolved_attrs(self, attrs: Dict[str, Any]) -> Dict[str, Any]:
        out = {}
        for k, spec in self.attrs.items():
            if k in attrs:
                out[k] = attrs[k]
            elif spec.required:
                raise GraphValidationError(f"{self.name}: missing required attribute '{k}'")
            else:
                out[k] = spec.default
        return out

    def check_node(self, node) -> None:
        n_in = len(node.inputs)
        if not (self.min_inputs <= n_in <= self.max_inputs):
            raise GraphValidationError(
                f"{self.name}: expected {self.min_inputs}..{self.max_inputs} inputs, got {n_in}")
        for i in range(self.min_inputs):
            if not node.inputs[i]:
                raise GraphValidationError(f"{self.name}: required input {i} is empty")
        if len(node.outputs) != self.num_outputs:
            raise GraphValidationError(
                f"{self.name}: expected {self.num_outputs} outputs, got {len(node.outputs)}")
        for k, v in node.attrs.items():
            if k not in self.attrs:
                raise GraphValidationError(f"{self.name}: unknown attribute '{k}'")
            _check_attr_type(self.name, k, self.attrs[k].kind, v)
        self.resolved_attrs(node.attrs)


def _check_attr_type(op: str, name: str, kind: str, v: Any) -> None:
    ok = {
        "int": lambda x: isinstance(x, (int, np.integer)) and not isinstance(x, bool),
        "float": lambda x: isinstance(x, (float, int, np.floating, np.integer)) and not isinstance(x, bool),
        "string": lambda x: isinstance(x, str),
        "ints": lambda x: isinstance(x, (list, tuple, np.ndarray)) and all(isinstance(e, (int, np.integer)) for e in x),
        "floats": lambda x: isinstance(x, (list, tuple, np.ndarray)) and all(isinstance(e, (float, int, np.floating, np.integer)) for e in x),
        "strings": lambda x: isinstance(x, (list, tuple)) and all(isinstance(e, str) for e in x),
    }[kind]
    if not ok(v):
        raise GraphValidationError(f"{op}: attribute '{name}' must be of type {kind}")


_REGISTRY: Dict[str, OpSchema] = {}


def register(schema: OpSchema) -> OpSchema:
    _REGISTRY[schema.name] = schema
    return schema


def get_schema(op_type: str) -> OpSchema:
    try:
        return _REGISTRY[op_type]
    except KeyError:
        raise UnsupportedOperatorError(
            f"operator '{op_type}' is not part of opset mle:1. "
            f"Supported operators: {', '.join(sorted(_REGISTRY))}") from None


def all_schemas() -> Dict[str, OpSchema]:
    return dict(_REGISTRY)


# ----------------------------------------------------------------- helpers
def _req_dtype(op: str, x: np.ndarray, allowed: Sequence[DType]) -> None:
    try:
        d = DType.from_numpy(x.dtype)
    except Exception:
        raise InferenceError(f"{op}: unsupported dtype {x.dtype}") from None
    if d not in allowed:
        raise InferenceError(f"{op}: dtype {d.name.lower()} not supported (allowed: "
                             f"{', '.join(a.name.lower() for a in allowed)})")


def _same_dtype(op: str, *xs: np.ndarray) -> None:
    if len({x.dtype for x in xs}) > 1:
        raise InferenceError(f"{op}: inputs must share one dtype, got {[str(x.dtype) for x in xs]}")


def broadcast_shapes(op: str, a: Shape, b: Shape) -> Shape:
    """NumPy broadcasting for possibly-symbolic shapes (None = unknown)."""
    if a is None or b is None:
        return None
    ra, rb = list(a)[::-1], list(b)[::-1]
    out = []
    for i in range(max(len(ra), len(rb))):
        x = ra[i] if i < len(ra) else 1
        y = rb[i] if i < len(rb) else 1
        if x == 1:
            out.append(y)
        elif y == 1 or x == y:
            out.append(x)
        elif isinstance(x, int) and isinstance(y, int):
            raise GraphValidationError(f"{op}: shapes {tuple(a)} and {tuple(b)} are not broadcastable")
        else:
            out.append(x if isinstance(x, int) else (y if isinstance(y, int) else x))
    return tuple(out[::-1])


def _norm_axis(axis: int, rank: int, op: str) -> int:
    if not -rank <= axis < max(rank, 1):
        raise InferenceError(f"{op}: axis {axis} out of range for rank {rank}")
    return axis % max(rank, 1)


def _same(ins, attrs):
    return [ins[0]]


# ---------------------------------------------------------- elementwise ops
def _unary(name, fn, dtypes=F, doc="", out_dtype=None):
    def ref(x, **a):
        _req_dtype(name, x, dtypes)
        with np.errstate(all="ignore"):
            y = fn(x, **a)
        return [np.asarray(y, dtype=out_dtype.numpy if out_dtype else x.dtype)]

    def infer(ins, attrs):
        return [(out_dtype or ins[0][0], ins[0][1])]
    return ref, infer


def _stable_sigmoid(x):
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def _erf(x):
    from math import erf
    return np.vectorize(erf, otypes=[np.float64])(x.astype(np.float64)).astype(x.dtype)


def _gelu_exact(x, approximate="none"):
    t = x.dtype.type
    if approximate == "tanh":
        # 0.5*x*(1 + tanh(u)) == x * sigmoid(2u); the latter avoids cancellation for x << 0.
        c = t(np.sqrt(2.0 / np.pi))
        with np.errstate(over="ignore", invalid="ignore"):
            return x * _stable_sigmoid(t(2.0) * c * (x + t(0.044715) * x * x * x))
    return t(0.5) * x * (t(1.0) + _erf(x / t(np.sqrt(2.0))))


def _softplus(x):
    # log(1 + exp(x)) computed stably
    return np.where(x > 0, x + np.log1p(np.exp(-np.abs(x))), np.log1p(np.exp(x)))


_UNARY = {
    "Neg": (lambda x: -x, FI, {}), "Abs": (np.abs, FI, {}),
    "Exp": (np.exp, F, {}), "Log": (np.log, F, {}), "Sqrt": (np.sqrt, F, {}),
    "Reciprocal": (lambda x: x.dtype.type(1) / x, F, {}),
    "Floor": (np.floor, F, {}), "Ceil": (np.ceil, F, {}),
    "Relu": (lambda x: np.maximum(x, x.dtype.type(0)), F, {}),  # NaN propagates
    "Sigmoid": (_stable_sigmoid, F, {}), "Tanh": (np.tanh, F, {}),
    "Erf": (_erf, F, {}),
    "Gelu": (_gelu_exact, F, {"approximate": Attr("string", "none")}),
    "LeakyRelu": (lambda x, alpha=0.01: np.where(x >= 0, x, x * x.dtype.type(alpha)), F, {"alpha": Attr("float", 0.01)}),
    "Elu": (lambda x, alpha=1.0: np.where(x > 0, x, x.dtype.type(alpha) * np.expm1(x)), F, {"alpha": Attr("float", 1.0)}),
    "Selu": (lambda x, alpha=1.6732632423543772, gamma=1.0507009873554805:
             x.dtype.type(gamma) * np.where(x > 0, x, x.dtype.type(alpha) * np.expm1(x)), F,
             {"alpha": Attr("float", 1.6732632423543772), "gamma": Attr("float", 1.0507009873554805)}),
    "Softplus": (_softplus, F, {}),
    "Silu": (lambda x: x * _stable_sigmoid(x), F, {}),
    "Mish": (lambda x: x * np.tanh(_softplus(x)), F, {}),
    "Clip": (lambda x, min=float("-inf"), max=float("inf"): np.minimum(np.maximum(x, x.dtype.type(min)), x.dtype.type(max)),
             F, {"min": Attr("float", float("-inf")), "max": Attr("float", float("inf"))}),
}

for _name, (_fn, _dts, _attrs) in _UNARY.items():
    _ref, _inf = _unary(_name, _fn, _dts)
    register(OpSchema(_name, 1, 1, 1, _dts, _attrs, _ref, _inf))

for _name, _fn in {"IsNaN": np.isnan, "IsInf": np.isinf}.items():
    _ref, _inf = _unary(_name, _fn, F, out_dtype=DType.BOOL)
    register(OpSchema(_name, 1, 1, 1, F, {}, _ref, _inf))


def _ref_not(x):
    _req_dtype("Not", x, (DType.BOOL,))
    return [np.logical_not(x)]


register(OpSchema("Not", 1, 1, 1, (DType.BOOL,), {}, _ref_not, _same))


def _binary(name, fn, dtypes, out_bool=False):
    def ref(a, b):
        _req_dtype(name, a, dtypes)
        _same_dtype(name, a, b)
        with np.errstate(all="ignore"):
            y = fn(a, b)
        return [np.asarray(y, dtype=np.bool_ if out_bool else a.dtype)]

    def infer(ins, attrs):
        (da, sa), (db, sb) = ins
        if da is not None and db is not None and da != db:
            raise GraphValidationError(f"{name}: input dtypes differ ({da.name}, {db.name})")
        return [(DType.BOOL if out_bool else da, broadcast_shapes(name, sa, sb))]
    return ref, infer


def _int_div(a, b):
    if a.dtype.kind == "i":
        if np.any(b == 0):
            raise InferenceError("Div: integer division by zero")
        return np.trunc(a / b).astype(a.dtype)
    return a / b


_BINARY = {
    "Add": (np.add, FI, False), "Sub": (np.subtract, FI, False), "Mul": (np.multiply, FI, False),
    "Div": (_int_div, FI, False), "Pow": (np.power, F, False),
    "Max": (np.maximum, FI, False), "Min": (np.minimum, FI, False),
    "Greater": (np.greater, FI, True), "Less": (np.less, FI, True), "Equal": (np.equal, FI + (DType.BOOL,), True),
    "GreaterOrEqual": (np.greater_equal, FI, True), "LessOrEqual": (np.less_equal, FI, True),
    "And": (np.logical_and, (DType.BOOL,), True), "Or": (np.logical_or, (DType.BOOL,), True),
}
for _name, (_fn, _dts, _ob) in _BINARY.items():
    _ref, _inf = _binary(_name, _fn, _dts, _ob)
    register(OpSchema(_name, 2, 2, 1, _dts, {}, _ref, _inf))


def _ref_where(c, a, b):
    _req_dtype("Where", c, (DType.BOOL,))
    _same_dtype("Where", a, b)
    return [np.where(c, a, b)]


def _inf_where(ins, attrs):
    s = broadcast_shapes("Where", broadcast_shapes("Where", ins[0][1], ins[1][1]), ins[2][1])
    return [(ins[1][0], s)]


register(OpSchema("Where", 3, 3, 1, ANY, {}, _ref_where, _inf_where))


# -------------------------------------------------------------------- Cast
def _ref_cast(x, to):
    dt = DType(int(to))
    if x.dtype.kind == "f" and dt.numpy.kind in "iub":
        if not np.all(np.isfinite(x)):
            raise InferenceError("Cast: cannot cast NaN/Inf to an integer type")
        info = np.iinfo(dt.numpy) if dt != DType.BOOL else None
        if info is not None and (np.any(x < info.min) or np.any(x > info.max)):
            raise InferenceError("Cast: value out of range of the target integer type")
        if dt == DType.BOOL:
            return [x != 0]
        return [np.trunc(x).astype(dt.numpy)]
    if dt == DType.BOOL:
        return [x != 0]
    return [x.astype(dt.numpy)]


register(OpSchema("Cast", 1, 1, 1, ANY, {"to": Attr("int", required=True)}, _ref_cast,
                  lambda ins, a: [(DType(int(a["to"])), ins[0][1])]))
register(OpSchema("Identity", 1, 1, 1, ANY, {}, lambda x: [x.copy()], _same))


# ------------------------------------------------------------- linear algebra
def _ref_gemm(a, b, c=None, transA=0, transB=0, alpha=1.0, beta=1.0):
    _req_dtype("Gemm", a, F)
    _same_dtype("Gemm", a, b, *( [c] if c is not None else []))
    if a.ndim != 2 or b.ndim != 2:
        raise InferenceError("Gemm: A and B must be rank 2")
    A = a.T if transA else a
    B = b.T if transB else b
    if A.shape[1] != B.shape[0]:
        raise InferenceError(f"Gemm: inner dimensions differ ({A.shape} x {B.shape})")
    t = a.dtype.type
    y = A @ B
    if alpha != 1.0:
        y = y * t(alpha)
    if c is not None:
        y = y + (c * t(beta) if beta != 1.0 else c)
    return [c_contiguous(y, dtype=a.dtype)]


def _inf_gemm(ins, a):
    (da, sa), (db, sb) = ins[0], ins[1]
    if sa is None or sb is None:
        return [(da, None)]
    m = sa[1] if a.get("transA") else sa[0]
    n = sb[0] if a.get("transB") else sb[1]
    return [(da, (m, n))]


register(OpSchema("Gemm", 2, 3, 1, F, {"transA": Attr("int", 0), "transB": Attr("int", 0),
                                         "alpha": Attr("float", 1.0), "beta": Attr("float", 1.0)},
                  _ref_gemm, _inf_gemm, doc="Y = alpha * op(A) @ op(B) + beta * C (C broadcast to [M, N])"))


def _ref_matmul(a, b):
    _req_dtype("MatMul", a, F)
    _same_dtype("MatMul", a, b)
    if a.ndim == 0 or b.ndim == 0:
        raise InferenceError("MatMul: scalars are not allowed")
    try:
        return [c_contiguous(np.matmul(a, b))]
    except ValueError as e:
        raise InferenceError(f"MatMul: {e}") from None


def _inf_matmul(ins, a):
    (da, sa), (db, sb) = ins
    if sa is None or sb is None:
        return [(da, None)]
    if len(sa) >= 2 and len(sb) >= 2:
        batch = broadcast_shapes("MatMul", sa[:-2], sb[:-2])
        return [(da, tuple(batch) + (sa[-2], sb[-1]))]
    return [(da, None)]


register(OpSchema("MatMul", 2, 2, 1, F, {}, _ref_matmul, _inf_matmul, doc="NumPy matmul semantics"))


def _ref_sqdist(a, b):
    _req_dtype("SquaredEuclidean", a, F)
    _same_dtype("SquaredEuclidean", a, b)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise InferenceError("SquaredEuclidean: expects A[N,D], B[M,D]")
    d = a[:, None, :] - b[None, :, :]
    return [c_contiguous(np.sum(d * d, axis=2), dtype=a.dtype)]


register(OpSchema("SquaredEuclidean", 2, 2, 1, F, {}, _ref_sqdist,
                  lambda ins, a: [(ins[0][0], None if ins[0][1] is None or ins[1][1] is None
                                  else (ins[0][1][0], ins[1][1][0]))],
                  doc="D[i,j] = sum_k (A[i,k] - B[j,k])^2, computed directly (no expansion)"))


# --------------------------------------------------------- softmax & reductions
def _ref_softmax(x, axis=-1, log=False):
    _req_dtype("Softmax", x, F)
    ax = _norm_axis(axis, x.ndim, "Softmax")
    m = np.max(x, axis=ax, keepdims=True)
    with np.errstate(all="ignore"):
        e = np.exp(x - m)
        s = np.sum(e, axis=ax, keepdims=True)
        y = (x - m) - np.log(s) if log else e / s
    return [y.astype(x.dtype)]


register(OpSchema("Softmax", 1, 1, 1, F, {"axis": Attr("int", -1)}, lambda x, axis=-1: _ref_softmax(x, axis), _same))
register(OpSchema("LogSoftmax", 1, 1, 1, F, {"axis": Attr("int", -1)},
                  lambda x, axis=-1: _ref_softmax(x, axis, True), _same))


def _arg(name, fn):
    def ref(x, axis=-1, keepdims=0):
        _req_dtype(name, x, FI)
        ax = _norm_axis(axis, x.ndim, name)
        if x.shape[ax] == 0:
            raise InferenceError(f"{name}: reduction over an empty axis")
        y = fn(x, axis=ax)
        if keepdims:
            y = np.expand_dims(y, ax)
        return [y.astype(np.int64)]

    def infer(ins, a):
        d, s = ins[0]
        if s is None:
            return [(DType.INT64, None)]
        ax = a["axis"] % len(s)
        s2 = list(s)
        if a["keepdims"]:
            s2[ax] = 1
        else:
            del s2[ax]
        return [(DType.INT64, tuple(s2))]
    return ref, infer


for _name, _fn in {"ArgMax": np.argmax, "ArgMin": np.argmin}.items():
    _r, _i = _arg(_name, _fn)
    register(OpSchema(_name, 1, 1, 1, FI, {"axis": Attr("int", -1), "keepdims": Attr("int", 0)}, _r, _i,
                      doc="index of first extreme value; NaN counts as extreme (NumPy semantics)"))


def _reduce(name, fn, dtypes):
    def ref(x, axes=(), keepdims=1):
        _req_dtype(name, x, dtypes)
        ax = tuple(sorted(_norm_axis(a, x.ndim, name) for a in axes)) if len(axes) else tuple(range(x.ndim))
        if name in ("ReduceMax", "ReduceMin") and any(x.shape[a] == 0 for a in ax):
            raise InferenceError(f"{name}: reduction over an empty axis")
        y = fn(x, axis=ax, keepdims=bool(keepdims))
        return [np.asarray(y, dtype=x.dtype)]

    def infer(ins, a):
        d, s = ins[0]
        if s is None:
            return [(d, None)]
        ax = {x % len(s) for x in a["axes"]} if len(a["axes"]) else set(range(len(s)))
        s2 = [1 if i in ax else v for i, v in enumerate(s)] if a["keepdims"] else [v for i, v in enumerate(s) if i not in ax]
        return [(d, tuple(s2))]
    return ref, infer


for _name, _fn, _d in [("ReduceSum", np.sum, FI), ("ReduceMean", np.mean, F),
                       ("ReduceMax", np.max, FI), ("ReduceMin", np.min, FI), ("ReduceProd", np.prod, FI)]:
    _r, _i = _reduce(_name, _fn, _d)
    register(OpSchema(_name, 1, 1, 1, _d, {"axes": Attr("ints", ()), "keepdims": Attr("int", 1)}, _r, _i))


# --------------------------------------------------------------- shape ops
def _resolve_reshape(in_shape, shape):
    shape = [int(s) for s in shape]
    out = []
    infer_at = -1
    for i, s in enumerate(shape):
        if s == 0:
            if i >= len(in_shape):
                raise InferenceError("Reshape: 0 refers to a missing input dimension")
            out.append(in_shape[i])
        elif s == -1:
            if infer_at >= 0:
                raise InferenceError("Reshape: more than one -1")
            infer_at = i
            out.append(1)
        elif s < 0:
            raise InferenceError(f"Reshape: invalid dimension {s}")
        else:
            out.append(s)
    total = int(np.prod(in_shape, dtype=np.int64))
    known = int(np.prod(out, dtype=np.int64))
    if infer_at >= 0:
        if known == 0 or total % known:
            raise InferenceError(f"Reshape: cannot reshape {tuple(in_shape)} to {tuple(shape)}")
        out[infer_at] = total // known
    elif known != total:
        raise InferenceError(f"Reshape: cannot reshape {tuple(in_shape)} to {tuple(shape)}")
    return tuple(out)


def _ref_reshape(x, shape_t=None, shape=()):
    target = shape_t.tolist() if shape_t is not None else list(shape)
    if shape_t is not None:
        _req_dtype("Reshape", shape_t, (DType.INT64,))
    return [x.reshape(_resolve_reshape(x.shape, target)).copy()]


register(OpSchema("Reshape", 1, 2, 1, ANY, {"shape": Attr("ints", ())}, _ref_reshape,
                  lambda ins, a: [(ins[0][0], None)],
                  doc="target shape from input 1 (int64) if present, else attribute 'shape'; 0 copies, -1 infers"))


def _ref_flatten(x, axis=1):
    ax = axis + x.ndim if axis < 0 else axis
    if not 0 <= ax <= x.ndim:
        raise InferenceError(f"Flatten: axis {axis} out of range for rank {x.ndim}")
    a = int(np.prod(x.shape[:ax], dtype=np.int64))
    return [x.reshape(a, -1 if x.size else int(np.prod(x.shape[ax:], dtype=np.int64))).copy()]


register(OpSchema("Flatten", 1, 1, 1, ANY, {"axis": Attr("int", 1)}, _ref_flatten,
                  lambda ins, a: [(ins[0][0], None)]))


def _ref_transpose(x, perm=()):
    p = list(perm) if len(perm) else list(range(x.ndim))[::-1]
    if sorted(p) != list(range(x.ndim)):
        raise InferenceError(f"Transpose: invalid permutation {p} for rank {x.ndim}")
    return [c_contiguous(np.transpose(x, p))]


register(OpSchema("Transpose", 1, 1, 1, ANY, {"perm": Attr("ints", ())}, _ref_transpose,
                  lambda ins, a: [(ins[0][0], None if ins[0][1] is None else tuple(
                      ins[0][1][i] for i in (a["perm"] or range(len(ins[0][1]))[::-1])))]))


def _ref_concat(*xs, axis=0):
    if len({x.dtype for x in xs}) > 1:
        raise InferenceError("Concat: inputs must share one dtype")
    if len({x.ndim for x in xs}) > 1:
        raise InferenceError("Concat: inputs must share one rank")
    ax = _norm_axis(axis, xs[0].ndim, "Concat")
    try:
        return [np.concatenate(xs, axis=ax)]
    except ValueError as e:
        raise InferenceError(f"Concat: {e}") from None


register(OpSchema("Concat", 1, 1 << 16, 1, ANY, {"axis": Attr("int", required=True)}, _ref_concat,
                  lambda ins, a: [(ins[0][0], None)]))


def _ref_unsqueeze(x, axes=()):
    r = x.ndim + len(axes)
    ax = sorted(_norm_axis(a, r, "Unsqueeze") for a in axes)
    if len(set(ax)) != len(ax):
        raise InferenceError("Unsqueeze: duplicate axes")
    y = x
    for a in ax:
        y = np.expand_dims(y, a)
    return [y.copy()]


def _ref_squeeze(x, axes=()):
    ax = tuple(_norm_axis(a, x.ndim, "Squeeze") for a in axes) if len(axes) else tuple(i for i, s in enumerate(x.shape) if s == 1)
    for a in ax:
        if x.shape[a] != 1:
            raise InferenceError(f"Squeeze: dimension {a} has size {x.shape[a]}, not 1")
    return [np.squeeze(x, axis=ax).copy()]


register(OpSchema("Unsqueeze", 1, 1, 1, ANY, {"axes": Attr("ints", required=True)}, _ref_unsqueeze,
                  lambda ins, a: [(ins[0][0], None)]))
register(OpSchema("Squeeze", 1, 1, 1, ANY, {"axes": Attr("ints", ())}, _ref_squeeze,
                  lambda ins, a: [(ins[0][0], None)]))


def _ref_gather(data, idx, axis=0):
    _req_dtype("Gather", idx, (DType.INT64, DType.INT32))
    ax = _norm_axis(axis, data.ndim, "Gather")
    n = data.shape[ax]
    if idx.size and (np.any(idx < -n) or np.any(idx >= n)):
        raise InferenceError(f"Gather: index out of range for axis of size {n}")
    return [c_contiguous(np.take(data, np.where(idx < 0, idx + n, idx), axis=ax))]


register(OpSchema("Gather", 2, 2, 1, ANY, {"axis": Attr("int", 0)}, _ref_gather,
                  lambda ins, a: [(ins[0][0], None)]))


def _ref_shape(x):
    return [np.asarray(x.shape, dtype=np.int64)]


register(OpSchema("Shape", 1, 1, 1, ANY, {}, _ref_shape,
                  lambda ins, a: [(DType.INT64, None if ins[0][1] is None else (len(ins[0][1]),))]))


def _ref_slice(x, starts=(), ends=(), axes=(), steps=()):
    if len(starts) != len(ends):
        raise InferenceError("Slice: starts and ends differ in length")
    ax = list(axes) if len(axes) else list(range(len(starts)))
    st = list(steps) if len(steps) else [1] * len(starts)
    if len(ax) != len(starts) or len(st) != len(starts):
        raise InferenceError("Slice: axes/steps length mismatch")
    sl = [slice(None)] * x.ndim
    for s, e, a, k in zip(starts, ends, ax, st):
        if k == 0:
            raise InferenceError("Slice: step 0")
        a = _norm_axis(a, x.ndim, "Slice")
        big = 1 << 62
        sl[a] = slice(int(max(min(s, big), -big)), int(max(min(e, big), -big)), int(k))
    return [c_contiguous(x[tuple(sl)])]


register(OpSchema("Slice", 1, 1, 1, ANY, {"starts": Attr("ints", required=True), "ends": Attr("ints", required=True),
                                           "axes": Attr("ints", ()), "steps": Attr("ints", ())},
                  _ref_slice, lambda ins, a: [(ins[0][0], None)]))


# ------------------------------------------------------------- tree ensemble
MODE_LEAF, MODE_LEQ, MODE_LT = 0, 1, 2
FLAG_MISSING_LEFT = 4


def tree_ensemble_reference(x, nodes, thresholds, leaf_values, trees, tree_weights,
                            n_targets, aggregate=0, cast_input_float32=0, base_values=()):
    """Reference semantics of the TreeEnsemble operator (see operators.md)."""
    _req_dtype("TreeEnsemble", x, F)
    if x.ndim != 2:
        raise InferenceError("TreeEnsemble: input must be rank 2 [N, F]")
    X = x.astype(np.float32).astype(np.float64) if cast_input_float32 else x.astype(np.float64)
    n, nf = X.shape
    out = np.zeros((n, n_targets), dtype=np.float64)
    max_feat = int(nodes[:, 0].max()) if len(nodes) else -1
    if max_feat >= nf:
        raise InferenceError(f"TreeEnsemble: model uses feature {max_feat} but input has {nf} columns")
    for t in range(trees.shape[0]):
        root, toff, nout = (int(v) for v in trees[t])
        w = tree_weights[t]
        for i in range(n):
            k = root
            while True:
                feat, left, right, flags, voff = (int(v) for v in nodes[k])
                mode = flags & 3
                if mode == MODE_LEAF:
                    out[i, toff:toff + nout] += w * leaf_values[voff:voff + nout]
                    break
                v = X[i, feat]
                if np.isnan(v):
                    go_left = bool(flags & FLAG_MISSING_LEFT)
                elif mode == MODE_LEQ:
                    go_left = v <= thresholds[k]
                else:
                    go_left = v < thresholds[k]
                k = left if go_left else right
    if aggregate == 1 and trees.shape[0] > 0:
        out /= trees.shape[0]
    if len(base_values):
        out += np.asarray(base_values, dtype=np.float64)
    return [out]


def _ref_tree(x, nodes, thresholds, leaf_values, trees, tree_weights, **a):
    return tree_ensemble_reference(x, nodes, thresholds, leaf_values, trees, tree_weights, **a)


register(OpSchema(
    "TreeEnsemble", 6, 6, 1, F,
    {"n_targets": Attr("int", required=True), "aggregate": Attr("int", 0),
     "cast_input_float32": Attr("int", 0), "base_values": Attr("floats", ())},
    _ref_tree,
    lambda ins, a: [(DType.FLOAT64, None if ins[0][1] is None else (ins[0][1][0], a["n_targets"]))],
    doc="Decision-tree ensemble; inputs: X, nodes(int32[n,5]), thresholds(f64[n]), leaf_values(f64), "
        "trees(int32[t,3]), tree_weights(f64[t]). Output float64 [N, n_targets]."))


# ---------------------------------------------------------- type inference
def infer_types(graph) -> Dict[str, TypeInfo]:
    """Propagate dtypes and (possibly symbolic) shapes through ``graph``."""
    env: Dict[str, TypeInfo] = {}
    for vi in graph.inputs:
        env[vi.name] = (vi.dtype, tuple(vi.shape))
    for k, arr in graph.initializers.items():
        env[k] = (DType.from_numpy(arr.dtype), tuple(arr.shape))
    for idx in graph.topological_order():
        n = graph.nodes[idx]
        schema = get_schema(n.op_type)
        ins = [env.get(x, (None, None)) if x else (None, None) for x in n.inputs]
        for x, (d, _) in zip(n.inputs, ins):
            if x and d is not None and d not in schema.dtypes and n.op_type not in ("TreeEnsemble",):
                if n.op_type in ("Gather", "Reshape", "Where", "Cast", "Identity", "Concat", "Shape",
                                 "Flatten", "Transpose", "Squeeze", "Unsqueeze", "Slice"):
                    continue
                raise GraphValidationError(
                    f"node {idx} ({n.op_type}): input '{x}' has dtype {d.name.lower()}, which the operator does not accept")
        try:
            outs = schema.infer(ins, schema.resolved_attrs(n.attrs))
        except GraphValidationError:
            raise
        except Exception:
            outs = [(None, None)] * len(n.outputs)
        for o, t in zip(n.outputs, outs):
            if o:
                env[o] = t
    return env
