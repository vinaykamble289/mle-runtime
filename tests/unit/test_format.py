"""MLE v3 container: round trip, determinism, integrity, signatures, limits, hostile input."""
import importlib.util
import os
import struct
import zlib

import numpy as np
import pytest

from mle_runtime import _native
from mle_runtime.errors import (FormatError, IntegrityError, LegacyFormatError, MLEError, SignatureError,
                                UnsupportedFormatVersionError)
from mle_runtime.format import constants as C
from mle_runtime.format import read_model, write_model
from mle_runtime.format.reader import ReaderLimits, parse_buffer, sniff
from mle_runtime.ir.graph import GraphBuilder


def small_graph():
    b = GraphBuilder()
    x = b.input("X", "float64", ["N", 3])
    w = b.const(np.arange(6, dtype=np.float64).reshape(3, 2) / 7.0, "w")
    bias = b.const(np.array([0.5, -0.25]), "b")
    y = b.op("Softmax", [b.op("Add", [b.op("MatMul", [x, w]), bias])], axis=1)
    b.rename(y, "y")
    b.output("y", "float64", ["N", 2])
    return b.graph


META = {"task": "graph", "methods": {}, "note": "unicode ✓"}


def test_round_trip_preserves_graph_and_tensors(tmp_mle):
    p = tmp_mle()
    g = small_graph()
    write_model(p, g, META)
    art = read_model(p)
    try:
        assert art.integrity_verified
        assert art.metadata == META
        assert [n.op_type for n in art.graph.nodes] == [n.op_type for n in g.nodes]
        for k, v in g.initializers.items():
            np.testing.assert_array_equal(art.graph.initializers[k], v)
        for t in art.tensors:
            assert t.offset % 64 == 0
    finally:
        art.close()


def test_writer_is_deterministic(tmp_mle):
    a, b = tmp_mle(), tmp_mle()
    write_model(a, small_graph(), META)
    write_model(b, small_graph(), dict(reversed(list(META.items()))))
    assert open(a, "rb").read() == open(b, "rb").read()


def test_compressed_round_trip(tmp_mle):
    p = tmp_mle()
    write_model(p, small_graph(), META, compress=True)
    art = read_model(p)
    try:
        assert art.header.required_features & C.REQ_FEATURE_COMPRESSED_SECTIONS
        ref = small_graph().initializers
        assert sorted(art.graph.initializers) == sorted(ref)
        for k, v in ref.items():
            np.testing.assert_array_equal(art.graph.initializers[k], v)
    finally:
        art.close()


def test_every_single_byte_corruption_is_detected(tmp_mle):
    p = tmp_mle()
    write_model(p, small_graph(), META)
    data = bytearray(open(p, "rb").read())
    undetected = []
    for i in range(len(data)):
        mutated = bytearray(data)
        mutated[i] ^= 0x5A
        try:
            art = parse_buffer(bytes(mutated), verify_integrity=True)
            art.close()
            undetected.append(i)
        except MLEError:
            pass
    assert undetected == []


@pytest.mark.skipif(not _native.available(), reason="native extension not built")
def test_native_loader_detects_corruption(tmp_mle):
    core = _native.core()
    p = tmp_mle()
    write_model(p, small_graph(), META)
    data = bytearray(open(p, "rb").read())
    rng = np.random.default_rng(0)
    for i in rng.choice(len(data), size=200, replace=False):
        mutated = bytearray(data)
        mutated[int(i)] ^= 0xFF
        with pytest.raises((MLEError, OSError)):
            core.Model.from_bytes(bytes(mutated), True)


def test_truncation_is_rejected(tmp_mle):
    p = tmp_mle()
    write_model(p, small_graph(), META)
    data = open(p, "rb").read()
    for cut in (0, 7, 63, 64, 100, len(data) // 2, len(data) - 1):
        with pytest.raises(MLEError):
            parse_buffer(data[:cut])


def test_trailing_bytes_rejected(tmp_mle):
    p = tmp_mle()
    write_model(p, small_graph(), META)
    with pytest.raises(FormatError):
        parse_buffer(open(p, "rb").read() + b"\0")


def test_legacy_magic_is_identified_not_loaded():
    legacy = b"MLE\x00" + struct.pack("<IQQ", 2, 2, 3) + b"{}" + b"abc"
    assert sniff(legacy[:8]) == "legacy"
    with pytest.raises(LegacyFormatError):
        parse_buffer(legacy)


def _patch_header(data: bytes, offset: int, fmt: str, value) -> bytes:
    b = bytearray(data)
    struct.pack_into(fmt, b, offset, value)
    struct.pack_into("<I", b, 56, 0)
    struct.pack_into("<I", b, 56, zlib.crc32(bytes(b[:64])) & 0xFFFFFFFF)
    return bytes(b)


def test_future_major_version_rejected(tmp_mle):
    p = tmp_mle()
    write_model(p, small_graph(), META)
    data = _patch_header(open(p, "rb").read(), 8, "<H", 4)
    with pytest.raises(UnsupportedFormatVersionError):
        parse_buffer(data)


def test_unknown_required_feature_rejected(tmp_mle):
    p = tmp_mle()
    write_model(p, small_graph(), META)
    data = _patch_header(open(p, "rb").read(), 44, "<I", 1 << 30)
    with pytest.raises(UnsupportedFormatVersionError):
        parse_buffer(data)


def test_limits_are_enforced(tmp_mle):
    p = tmp_mle()
    write_model(p, small_graph(), META)
    data = open(p, "rb").read()
    with pytest.raises(FormatError):
        parse_buffer(data, limits=ReaderLimits(max_nodes=1))


def test_decompression_bomb_rejected(tmp_mle):
    b = GraphBuilder()
    x = b.input("X", "float64", ["N", 1])
    z = b.const(np.zeros((4 << 20,), dtype=np.float64), "zeros")  # 32 MiB of zeros compresses tiny
    y = b.op("Add", [x, b.op("ReduceSum", [z], axes=[0], keepdims=1)])
    b.rename(y, "y")
    b.output("y", "float64", ["N", 1])
    p = tmp_mle()
    write_model(p, b.graph, META, compress=True)
    assert os.path.getsize(p) < 1 << 20
    with pytest.raises(FormatError):
        read_model(p, limits=ReaderLimits(max_decompressed=1 << 20))


needs_cryptography = pytest.mark.skipif(importlib.util.find_spec("cryptography") is None,
                                        reason="signing needs the optional 'cryptography' package")


@needs_cryptography
def test_signature_valid_and_tamper_detected(tmp_mle):
    from mle_runtime.security.signing import generate_keypair
    priv, pub = generate_keypair()
    _, other_pub = generate_keypair()
    p = tmp_mle()
    write_model(p, small_graph(), META, signing_key=priv)
    art = read_model(p, public_key=pub)
    assert art.signature_present
    art.close()
    with pytest.raises(SignatureError):
        read_model(p, public_key=other_pub)
    unsigned = tmp_mle()
    write_model(unsigned, small_graph(), META)
    with pytest.raises(SignatureError):
        read_model(unsigned, public_key=pub)
    with pytest.raises(SignatureError):
        read_model(p, require_signature=True)  # no trusted key given


@needs_cryptography
def test_metadata_tamper_breaks_signature_and_integrity(tmp_mle):
    from mle_runtime.security.signing import generate_keypair
    priv, pub = generate_keypair()
    p = tmp_mle()
    write_model(p, small_graph(), {"task": "graph", "methods": {}, "owner": "aaaa"}, signing_key=priv)
    data = open(p, "rb").read()
    tampered = data.replace(b'"aaaa"', b'"bbbb"')
    assert tampered != data
    with pytest.raises((IntegrityError, SignatureError)):
        parse_buffer(tampered, public_key=pub)


def test_protection_sections_cannot_be_hidden_by_table_damage(tmp_mle):
    """Changing a table entry's kind (e.g. integrity -> unknown optional) must be detected."""
    p = tmp_mle()
    write_model(p, small_graph(), META)
    data = bytearray(open(p, "rb").read())
    art = parse_buffer(bytes(data))
    idx = [s.kind for s in art.sections].index(C.SEC_INTEGRITY)
    art.close()
    entry = C.HEADER_SIZE + idx * C.SECTION_ENTRY_SIZE
    struct.pack_into("<I", data, entry, 0x9000)  # pretend it is an optional section
    with pytest.raises(IntegrityError):
        parse_buffer(bytes(data))
    # Even with a recomputed table checksum, the header feature bits still expose it.
    tbl_end = C.HEADER_SIZE + len(art.sections) * C.SECTION_ENTRY_SIZE
    patched = _patch_header(bytes(data), C.HEADER_TABLE_CRC_OFFSET, "<I",
                            zlib.crc32(bytes(data[C.HEADER_SIZE:tbl_end])) & 0xFFFFFFFF)
    with pytest.raises(IntegrityError):
        parse_buffer(patched)


def test_failed_read_does_not_leak_mapping(tmp_mle):
    p = tmp_mle()
    write_model(p, small_graph(), META)
    data = bytearray(open(p, "rb").read())
    data[-1] ^= 0xFF
    open(p, "wb").write(bytes(data))
    for _ in range(3):
        with pytest.raises(IntegrityError):
            read_model(p)
    os.remove(p)  # on Windows this fails if a mapping is still open
