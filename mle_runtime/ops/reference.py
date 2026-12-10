"""Pure NumPy reference interpreter for MLE-IR graphs.

This is the *specification* executor used for differential testing of native
kernels. It is exposed as the explicitly-named ``"reference"`` provider and is
never selected silently in place of the native provider.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from ..errors import InferenceError
from .registry import get_schema


def run_reference(graph, feeds: Mapping[str, np.ndarray],
                  output_names: Optional[Sequence[str]] = None) -> List[np.ndarray]:
    env: Dict[str, np.ndarray] = dict(graph.initializers)
    for vi in graph.inputs:
        if vi.name not in feeds:
            raise InferenceError(f"missing input '{vi.name}'")
        arr = np.asarray(feeds[vi.name])
        if arr.dtype != vi.dtype.numpy:
            raise InferenceError(f"input '{vi.name}' must have dtype {vi.dtype.name.lower()}, got {arr.dtype}")
        if len(vi.shape) != arr.ndim:
            raise InferenceError(f"input '{vi.name}' must have rank {len(vi.shape)}, got {arr.ndim}")
        for want, got in zip(vi.shape, arr.shape):
            if isinstance(want, int) and want >= 0 and want != got:
                raise InferenceError(f"input '{vi.name}' has shape {arr.shape}, expected {vi.shape}")
        env[vi.name] = arr
    for idx in graph.topological_order():
        node = graph.nodes[idx]
        schema = get_schema(node.op_type)
        args = [env[x] if x else None for x in node.inputs]
        attrs = schema.resolved_attrs(node.attrs)
        if node.op_type == "Reshape":
            outs = schema.reference(args[0], args[1] if len(args) > 1 else None, **attrs)
        elif node.op_type == "Gemm":
            outs = schema.reference(args[0], args[1], args[2] if len(args) > 2 else None, **attrs)
        else:
            outs = schema.reference(*args, **attrs)
        for name, val in zip(node.outputs, outs):
            if name:
                env[name] = val
    names = list(output_names) if output_names else [v.name for v in graph.outputs]
    return [env[n] for n in names]
