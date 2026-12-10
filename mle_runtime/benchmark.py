"""Latency/throughput measurement for sessions (used by the API, CLI and benchmarks/)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class BenchmarkResult:
    runs: int
    batch_size: int
    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    throughput_samples_per_s: float
    provider: str
    kernel_isa: str
    threads: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def measure(fn, runs: int, warmup: int) -> np.ndarray:
    for _ in range(warmup):
        fn()
    times = np.empty(runs)
    for i in range(runs):
        t0 = time.perf_counter()
        fn()
        times[i] = time.perf_counter() - t0
    return times * 1e3


def summarize(times_ms: np.ndarray, batch: int, **extra) -> Dict[str, float]:
    return dict(runs=len(times_ms), batch_size=batch, mean_ms=float(times_ms.mean()), std_ms=float(times_ms.std()),
                min_ms=float(times_ms.min()), max_ms=float(times_ms.max()),
                p50_ms=float(np.percentile(times_ms, 50)), p95_ms=float(np.percentile(times_ms, 95)),
                p99_ms=float(np.percentile(times_ms, 99)),
                throughput_samples_per_s=float(batch / (times_ms.mean() / 1e3)) if times_ms.mean() > 0 else 0.0,
                **extra)


def benchmark_session(session, X, runs: int = 100, warmup: int = 10, method: Optional[str] = None) -> BenchmarkResult:
    if runs < 1:
        raise ValueError("runs must be >= 1")
    if method is None:
        fn = lambda: session.run(None, X)  # noqa: E731
    else:
        f = getattr(session, method)
        fn = lambda: f(X)  # noqa: E731
    times = measure(fn, runs, warmup)
    batch = int(np.shape(X)[0]) if np.ndim(X) else 1
    threads = getattr(session._native_session, "num_threads", 1) if session._native_session is not None else 1
    return BenchmarkResult(**summarize(times, batch), provider=session.provider, kernel_isa=session.kernel_isa,
                           threads=threads)
