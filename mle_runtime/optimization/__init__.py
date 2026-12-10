"""Graph optimization passes.

Levels
  O0  no changes (reference/debugging)
  O1  exact, semantics-preserving rewrites: dead-node elimination, identity
      elimination, redundant-cast elimination
  O2  O1 + common-subexpression elimination + constant folding. Constant folding
      evaluates subgraphs with the NumPy reference kernels; results can differ from
      native kernels in the last unit of precision (documented as numerically
      sensitive).
  O3  currently identical to O2. Kernel fusion and layout passes are planned and
      will be added here first, as experimental.
"""

from __future__ import annotations

import copy
import json
from typing import Dict, List

import numpy as np

from ..dtypes import DType, c_contiguous
from ..ir.graph import Graph, Node

MAX_FOLD_BYTES = 64 << 20


def optimize_graph(graph: Graph, level: int = 1, report: List[str] = None) -> Graph:
    if level <= 0:
        return graph
    if level > 3:
        raise ValueError("optimization level must be 0..3")
    g = Graph(list(graph.inputs), list(graph.outputs), [copy.deepcopy(n) for n in graph.nodes],
              dict(graph.initializers), graph.opset_domain, graph.opset_version)
    log = report if report is not None else []
    changed = True
    while changed:
        changed = False
        changed |= eliminate_identity(g, log)
        changed |= eliminate_redundant_casts(g, log)
        if level >= 2:
            changed |= eliminate_common_subexpressions(g, log)
            changed |= fold_constants(g, log)
        changed |= eliminate_dead_nodes(g, log)
    g.validate()
    return g


def _rewire(g: Graph, old: str, new: str) -> None:
    for n in g.nodes:
        n.inputs = [new if x == old else x for x in n.inputs]


def eliminate_dead_nodes(g: Graph, log) -> bool:
    live = {v.name for v in g.outputs}
    keep: List[Node] = []
    for n in reversed(g.nodes):
        if any(o in live for o in n.outputs if o):
            keep.append(n)
            live.update(x for x in n.inputs if x)
    removed = len(g.nodes) - len(keep)
    g.nodes = keep[::-1]
    dead_consts = [k for k in g.initializers if k not in live]
    for k in dead_consts:
        del g.initializers[k]
    if removed or dead_consts:
        log.append(f"dead-node elimination: removed {removed} nodes, {len(dead_consts)} constants")
    return bool(removed or dead_consts)


def eliminate_identity(g: Graph, log) -> bool:
    outs = {v.name for v in g.outputs}
    changed = False
    for n in list(g.nodes):
        if n.op_type == "Identity" and n.outputs[0] not in outs:
            _rewire(g, n.outputs[0], n.inputs[0])
            g.nodes.remove(n)
            changed = True
    if changed:
        log.append("identity elimination")
    return changed


def eliminate_redundant_casts(g: Graph, log) -> bool:
    from ..ops.registry import infer_types
    types = infer_types(g)
    outs = {v.name for v in g.outputs}
    changed = False
    for n in list(g.nodes):
        if n.op_type == "Cast" and n.outputs[0] not in outs:
            d, _ = types.get(n.inputs[0], (None, None))
            if d is not None and int(d) == int(n.attrs["to"]):
                _rewire(g, n.outputs[0], n.inputs[0])
                g.nodes.remove(n)
                changed = True
    if changed:
        log.append("redundant-cast elimination")
    return changed


def eliminate_common_subexpressions(g: Graph, log) -> bool:
    seen: Dict[str, str] = {}
    outs = {v.name for v in g.outputs}
    changed = False
    for n in list(g.nodes):
        if len(n.outputs) != 1 or n.outputs[0] in outs:
            continue
        key = json.dumps([n.op_type, n.inputs, sorted((k, repr(v)) for k, v in n.attrs.items())])
        if key in seen:
            _rewire(g, n.outputs[0], seen[key])
            g.nodes.remove(n)
            changed = True
        else:
            seen[key] = n.outputs[0]
    if changed:
        log.append("common-subexpression elimination")
    return changed


def fold_constants(g: Graph, log) -> bool:
    from ..ops.registry import get_schema
    outs = {v.name for v in g.outputs}
    folded = 0
    for n in list(g.nodes):
        if not n.inputs or any(x and x not in g.initializers for x in n.inputs):
            continue
        if any(o in outs for o in n.outputs):
            continue
        schema = get_schema(n.op_type)
        args = [g.initializers[x] if x else None for x in n.inputs]
        attrs = schema.resolved_attrs(n.attrs)
        try:
            if n.op_type == "Reshape":
                res = schema.reference(args[0], args[1] if len(args) > 1 else None, **attrs)
            elif n.op_type == "Gemm":
                res = schema.reference(args[0], args[1], args[2] if len(args) > 2 else None, **attrs)
            else:
                res = schema.reference(*args, **attrs)
        except Exception:
            continue  # leave failing nodes to report errors at run time
        if sum(r.nbytes for r in res) > MAX_FOLD_BYTES:
            continue
        for o, r in zip(n.outputs, res):
            if o:
                g.initializers[o] = c_contiguous(r)
        g.nodes.remove(n)
        folded += 1
    if folded:
        log.append(f"constant folding: {folded} nodes")
    return folded > 0
