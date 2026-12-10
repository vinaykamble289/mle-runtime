"""MLE-IR: an explicit, typed, framework-independent computational graph.

A :class:`Graph` is a list of :class:`Node` objects operating on *named values*.
Values are produced by graph inputs, initializers (constant tensors stored in the
artifact) or node outputs. Each name is produced exactly once (SSA form).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..dtypes import DType, c_contiguous
from ..errors import GraphValidationError

Dim = Union[int, str, None]  # int = static, str = symbolic name, None = unknown

OPSET_DOMAIN = "mle"
OPSET_VERSION = 1


@dataclass
class ValueInfo:
    name: str
    dtype: DType
    shape: Tuple[Dim, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "dtype": self.dtype.name.lower(), "shape": list(self.shape)}


@dataclass
class Node:
    op_type: str
    inputs: List[str]
    outputs: List[str]
    attrs: Dict[str, Any] = field(default_factory=dict)
    name: str = ""


@dataclass
class Graph:
    inputs: List[ValueInfo] = field(default_factory=list)
    outputs: List[ValueInfo] = field(default_factory=list)
    nodes: List[Node] = field(default_factory=list)
    initializers: Dict[str, np.ndarray] = field(default_factory=dict)
    opset_domain: str = OPSET_DOMAIN
    opset_version: int = OPSET_VERSION

    # ------------------------------------------------------------------ queries
    def producers(self) -> Dict[str, int]:
        """Map each node-produced value name to the index of its producing node."""
        out: Dict[str, int] = {}
        for i, n in enumerate(self.nodes):
            for o in n.outputs:
                out[o] = i
        return out

    def op_types(self) -> List[str]:
        return sorted({n.op_type for n in self.nodes})

    # -------------------------------------------------------------- validation
    def validate(self) -> None:
        """Check SSA naming, references, schemas and acyclicity. Raises GraphValidationError."""
        from ..ops.registry import get_schema  # local import: avoid cycle

        defined: Dict[str, str] = {}

        def define(name: str, what: str) -> None:
            if not name:
                raise GraphValidationError(f"{what} has an empty name")
            if name in defined:
                raise GraphValidationError(f"value '{name}' defined twice ({defined[name]} and {what})")
            defined[name] = what

        for vi in self.inputs:
            define(vi.name, "graph input")
        for name, arr in self.initializers.items():
            define(name, "initializer")
            DType.from_numpy(arr.dtype)  # raises for unsupported dtypes
        for i, n in enumerate(self.nodes):
            schema = get_schema(n.op_type)  # raises UnsupportedOperatorError
            schema.check_node(n)
            for o in n.outputs:
                if o:  # empty name = unused optional output
                    define(o, f"output of node {i} ({n.op_type})")
        for i, n in enumerate(self.nodes):
            for name in n.inputs:
                if name and name not in defined:
                    raise GraphValidationError(
                        f"node {i} ({n.op_type}) reads undefined value '{name}'")
        for vi in self.outputs:
            if vi.name not in defined:
                raise GraphValidationError(f"graph output '{vi.name}' is never produced")
        self.topological_order()  # raises on cycles

    def topological_order(self) -> List[int]:
        """Kahn's algorithm; stable w.r.t. the stored node order. Raises on cycles."""
        prod = self.producers()
        deps: List[set] = []
        users: Dict[int, List[int]] = {i: [] for i in range(len(self.nodes))}
        for i, n in enumerate(self.nodes):
            d = {prod[x] for x in n.inputs if x in prod}
            deps.append(d)
            for j in d:
                users[j].append(i)
        indeg = [len(d) for d in deps]
        ready = [i for i, k in enumerate(indeg) if k == 0]
        order: List[int] = []
        import heapq
        heapq.heapify(ready)
        while ready:
            i = heapq.heappop(ready)
            order.append(i)
            for u in users[i]:
                indeg[u] -= 1
                if indeg[u] == 0:
                    heapq.heappush(ready, u)
        if len(order) != len(self.nodes):
            cyc = [self.nodes[i].op_type for i in range(len(self.nodes)) if indeg[i] > 0]
            raise GraphValidationError(f"graph contains a cycle through nodes: {cyc[:10]}")
        return order

    def sorted(self) -> "Graph":
        order = self.topological_order()
        g = Graph(list(self.inputs), list(self.outputs), [self.nodes[i] for i in order],
                  dict(self.initializers), self.opset_domain, self.opset_version)
        return g

    # ------------------------------------------------------------ presentation
    def summary(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for n in self.nodes:
            counts[n.op_type] = counts.get(n.op_type, 0) + 1
        return {
            "inputs": [v.to_dict() for v in self.inputs],
            "outputs": [v.to_dict() for v in self.outputs],
            "num_nodes": len(self.nodes),
            "num_initializers": len(self.initializers),
            "initializer_bytes": int(sum(a.nbytes for a in self.initializers.values())),
            "op_counts": dict(sorted(counts.items())),
            "opset": f"{self.opset_domain}:{self.opset_version}",
        }

    def to_dot(self) -> str:
        """Graphviz DOT rendering of the graph (initializers shown as boxes)."""
        def q(s: str) -> str:
            return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'
        lines = ["digraph mle {", "  rankdir=TB;", "  node [fontname=Helvetica,fontsize=10];"]
        for vi in self.inputs:
            lines.append(f"  {q('v:' + vi.name)} [label={q(vi.name + chr(10) + str(list(vi.shape)))},shape=oval,style=filled,fillcolor=\"#dbeafe\"];")
        for i, n in enumerate(self.nodes):
            nid = q(f"n{i}")
            lines.append(f"  {nid} [label={q(n.op_type)},shape=box,style=rounded];")
            for x in n.inputs:
                if not x:
                    continue
                if x in self.initializers:
                    a = self.initializers[x]
                    lines.append(f"  {q('c:' + x)} [label={q(x + chr(10) + str(list(a.shape)))},shape=note,fontsize=8];")
                    lines.append(f"  {q('c:' + x)} -> {nid};")
                else:
                    lines.append(f"  {q('v:' + x)} -> {nid};")
            for o in n.outputs:
                if o:
                    lines.append(f"  {nid} -> {q('v:' + o)};")
                    lines.append(f"  {q('v:' + o)} [label={q(o)},shape=plaintext];")
        for vi in self.outputs:
            lines.append(f"  {q('v:' + vi.name)} [style=filled,fillcolor=\"#dcfce7\",shape=oval];")
        lines.append("}")
        return "\n".join(lines)


class GraphBuilder:
    """Convenience builder producing unique names and SSA-form graphs."""

    def __init__(self, prefix: str = "") -> None:
        self.graph = Graph()
        self._counter = 0
        self._prefix = prefix

    def fresh(self, hint: str = "t") -> str:
        self._counter += 1
        return f"{self._prefix}{hint}_{self._counter}"

    def input(self, name: str, dtype: Union[DType, str], shape: Sequence[Dim]) -> str:
        self.graph.inputs.append(ValueInfo(name, DType.parse(dtype), tuple(shape)))
        return name

    def const(self, value, hint: str = "c", dtype=None) -> str:
        arr = c_contiguous(np.asarray(value, dtype=dtype))
        if arr.dtype == np.float16 or arr.dtype.kind not in "fiub":
            raise GraphValidationError(f"unsupported constant dtype {arr.dtype}")
        name = self.fresh(hint)
        self.graph.initializers[name] = arr
        return name

    def op(self, op_type: str, inputs: Iterable[str], n_out: int = 1, hint: Optional[str] = None,
           outputs: Optional[Sequence[str]] = None, **attrs: Any) -> Union[str, List[str]]:
        outs = list(outputs) if outputs else [self.fresh(hint or op_type.lower()) for _ in range(n_out)]
        self.graph.nodes.append(Node(op_type, list(inputs), outs, dict(attrs), name=f"{op_type}_{len(self.graph.nodes)}"))
        return outs[0] if len(outs) == 1 else outs

    def output(self, name: str, dtype: Union[DType, str], shape: Sequence[Dim]) -> None:
        self.graph.outputs.append(ValueInfo(name, DType.parse(dtype), tuple(shape)))

    def rename(self, old: str, new: str) -> str:
        """Rename an already-produced value (used to give graph outputs stable names)."""
        for n in self.graph.nodes:
            n.inputs = [new if x == old else x for x in n.inputs]
            n.outputs = [new if x == old else x for x in n.outputs]
        if old in self.graph.initializers:
            self.graph.initializers[new] = self.graph.initializers.pop(old)
        return new
