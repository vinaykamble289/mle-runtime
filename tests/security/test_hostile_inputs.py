"""Hostile artifacts: random and mutated bytes must raise typed errors, never crash or hang.

The native loader is exercised in-process; a crash here fails the whole test run,
which is the intended signal.
"""

import numpy as np
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from mle_runtime import _native  # noqa: E402
from mle_runtime.errors import MLEError  # noqa: E402
from mle_runtime.format import write_model  # noqa: E402
from mle_runtime.format.reader import parse_buffer  # noqa: E402
from mle_runtime.ir.graph import GraphBuilder  # noqa: E402

EXPECTED = (MLEError, OSError)


def _seed_image(tmp_path_factory):
    b = GraphBuilder()
    x = b.input("X", "float64", ["N", 4])
    y = b.op("Softmax", [b.op("Gemm", [x, b.const(np.eye(4), "w"), b.const(np.zeros(4), "b")])], axis=1)
    b.rename(y, "y")
    b.output("y", "float64", ["N", 4])
    p = tmp_path_factory.mktemp("seed") / "seed.mle"
    write_model(p, b.graph, {"task": "graph", "methods": {}})
    return p.read_bytes()


@pytest.fixture(scope="module")
def seed(tmp_path_factory):
    return _seed_image(tmp_path_factory)


def _try_all(data: bytes):
    try:
        parse_buffer(data).close()
    except EXPECTED:
        pass
    if _native.available():
        try:
            _native.core().Model.from_bytes(data, True)
        except EXPECTED:
            pass


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.binary(max_size=4096))
def test_random_bytes(data):
    _try_all(data)


@settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.data())
def test_structured_mutations(seed, data):
    buf = bytearray(seed)
    for _ in range(data.draw(st.integers(1, 8))):
        kind = data.draw(st.sampled_from(["flip", "set", "insert", "delete", "u32"]))
        pos = data.draw(st.integers(0, len(buf) - 1))
        if kind == "flip":
            buf[pos] ^= data.draw(st.integers(1, 255))
        elif kind == "set":
            buf[pos] = data.draw(st.sampled_from([0, 0xFF, 0x7F, 0x80]))
        elif kind == "insert":
            buf[pos:pos] = data.draw(st.binary(min_size=1, max_size=16))
        elif kind == "delete" and len(buf) > 1:
            del buf[pos:pos + data.draw(st.integers(1, 16))]
        elif kind == "u32" and pos + 4 <= len(buf):
            buf[pos:pos + 4] = data.draw(st.sampled_from([0, 0xFFFFFFFF, 0x7FFFFFFF, 0x80000000])).to_bytes(4, "little")
    _try_all(bytes(buf))


def test_seed_is_valid(seed):
    parse_buffer(seed).close()
    if _native.available():
        _native.core().Model.from_bytes(seed, True)
