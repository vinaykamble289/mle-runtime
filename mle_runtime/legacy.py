"""Compatibility layer for the 2.x Python API.

2.x names are kept where they can be given real semantics. Features that were
fabricated in 2.x (signing that was not Ed25519, compression utilities that did
nothing, placeholder engines) are not reproduced.
"""

from __future__ import annotations

import warnings
from enum import Enum
from typing import Any, Dict, List

import numpy as np

from .session import InferenceSession, SessionOptions


class Device(Enum):
    CPU = "cpu"
    AUTO = "auto"


class MLERuntime:
    """2.x-style wrapper: ``rt = MLERuntime(); rt.load_model(p); rt.run([X])``."""

    def __init__(self, device: str = "cpu"):
        if str(device).lower() not in ("cpu", "auto"):
            raise ValueError(f"device '{device}' is not available; MLE Runtime 3.0 provides the 'cpu' provider")
        self.session: InferenceSession = None  # type: ignore[assignment]

    def load_model(self, path, **kwargs) -> Dict[str, Any]:
        self.session = InferenceSession(path, SessionOptions(**kwargs))
        return {"metadata": self.session.metadata.raw, "success": True}

    def run(self, inputs: List[np.ndarray]) -> List[np.ndarray]:
        if self.session is None:
            raise ValueError("No model loaded")
        if len(inputs) != len(self.session.inputs):
            raise ValueError(f"expected {len(self.session.inputs)} inputs, got {len(inputs)}")
        feeds = {spec["name"]: x for spec, x in zip(self.session.inputs, inputs)}
        return self.session.run(None, feeds)

    def benchmark(self, inputs: List[np.ndarray], num_runs: int = 100) -> Dict[str, float]:
        if self.session is None:
            raise ValueError("No model loaded")
        r = self.session.benchmark(inputs[0], runs=num_runs)
        return {"mean_time_ms": r.mean_ms, "median_time_ms": r.p50_ms, "min_time_ms": r.min_ms,
                "max_time_ms": r.max_ms, "std_time_ms": r.std_ms, "p95_time_ms": r.p95_ms,
                "throughput_samples_per_sec": r.throughput_samples_per_s}

    def get_model_info(self) -> Dict[str, Any]:
        if self.session is None:
            raise ValueError("No model loaded")
        from .api import inspect
        return inspect(self.session.path)


def load_model(path, device: str = "cpu", **kwargs) -> MLERuntime:
    rt = MLERuntime(device)
    rt.load_model(path, **kwargs)
    return rt


def inspect_model(path) -> Dict[str, Any]:
    from .api import inspect
    return inspect(path)


def benchmark_model(model_path, inputs, num_runs: int = 100) -> Dict[str, float]:
    return load_model(model_path).benchmark(inputs if isinstance(inputs, list) else [inputs], num_runs)


def get_supported_operators() -> List[str]:
    from .ops.registry import all_schemas
    return sorted(all_schemas())


def get_version_info() -> Dict[str, Any]:
    from .api import get_system_info
    return get_system_info()
