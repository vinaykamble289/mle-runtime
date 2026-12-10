"""Bounds-checked reader and validator for MLE format v3 (pure Python).

The native runtime has its own independent C++ reader; this one is used for
inspection, validation, migration, the reference provider and for expanding
compressed artifacts before native loading. Every length and offset read from the
file is checked before use; malformed input raises :class:`FormatError`.
"""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from ..dtypes import DType
from ..errors import (FormatError, IntegrityError, LegacyFormatError, MLEError, SignatureError,
                      UnsupportedFormatVersionError)
from ..ir.graph import Graph, Node, ValueInfo
from . import constants as C


@dataclass
class ReaderLimits:
    max_string: int = C.DEFAULT_MAX_STRING
    max_rank: int = C.DEFAULT_MAX_RANK
    max_nodes: int = C.DEFAULT_MAX_NODES
    max_tensors: int = C.DEFAULT_MAX_TENSORS
    max_attr_elems: int = C.DEFAULT_MAX_ATTR_ELEMS
    max_sections: int = C.DEFAULT_MAX_SECTIONS
    max_decompressed: int = C.DEFAULT_MAX_DECOMPRESSED


@dataclass
class Section:
    kind: int
    flags: int
    offset: int
    stored_size: int
    uncompressed_size: int
    crc32: int
    alignment: int

    @property
    def name(self) -> str:
        return C.SECTION_NAMES.get(self.kind, f"unknown-{self.kind:#x}")

    @property
    def compression(self) -> int:
        return self.flags & C.COMPRESSION_MASK


@dataclass
class Header:
    major: int
    minor: int
    header_size: int
    flags: int
    section_count: int
    table_offset: int
    file_size: int
    required_features: int
    optional_features: int


@dataclass
class TensorEntry:
    name: str
    dtype: DType
    shape: Tuple[int, ...]
    offset: int
    nbytes: int


@dataclass
class Artifact:
    path: Optional[str]
    header: Header
    sections: List[Section]
    metadata: Dict[str, Any]
    graph: Graph
    tensors: List[TensorEntry]
    integrity_verified: bool = False
    signature_present: bool = False
    _buffers: List[Any] = field(default_factory=list, repr=False)

    def close(self) -> None:
        for b in self._buffers:
            try:
                b.close()
            except Exception:
                pass
        self._buffers.clear()


class _Cursor:
    def __init__(self, data, limits: ReaderLimits, what: str):
        self.d = data
        self.p = 0
        self.lim = limits
        self.what = what

    def need(self, n: int) -> None:
        if n < 0 or self.p + n > len(self.d):
            raise FormatError(f"{self.what}: truncated (need {n} bytes at offset {self.p}, have {len(self.d) - self.p})")

    def unpack(self, fmt: str):
        n = struct.calcsize(fmt)
        self.need(n)
        v = struct.unpack_from(fmt, self.d, self.p)
        self.p += n
        return v

    def u8(self) -> int: return self.unpack("<B")[0]
    def u32(self) -> int: return self.unpack("<I")[0]
    def u64(self) -> int: return self.unpack("<Q")[0]
    def i64(self) -> int: return self.unpack("<q")[0]

    def string(self) -> str:
        n = self.u32()
        if n > self.lim.max_string:
            raise FormatError(f"{self.what}: string length {n} exceeds limit {self.lim.max_string}")
        self.need(n)
        b = bytes(self.d[self.p:self.p + n])
        self.p += n
        try:
            return b.decode("utf-8")
        except UnicodeDecodeError:
            raise FormatError(f"{self.what}: invalid UTF-8 string") from None

    def count(self, limit: int, item_min_bytes: int, what: str) -> int:
        n = self.u32()
        if n > limit:
            raise FormatError(f"{self.what}: {what} count {n} exceeds limit {limit}")
        if n * item_min_bytes > len(self.d) - self.p:
            raise FormatError(f"{self.what}: {what} count {n} larger than remaining data")
        return n

    def done(self) -> None:
        if self.p != len(self.d):
            raise FormatError(f"{self.what}: {len(self.d) - self.p} trailing bytes")


def sniff(prefix: bytes) -> str:
    """Return 'v3', 'legacy' or 'unknown' for the first bytes of a file."""
    if prefix[:8] == C.MAGIC:
        return "v3"
    if prefix[:4] == C.LEGACY_MAGIC:
        return "legacy"
    return "unknown"


def _parse_header(buf, limits: ReaderLimits) -> Header:
    if len(buf) < C.HEADER_SIZE:
        kind = sniff(bytes(buf[:8]))
        if kind == "legacy":
            raise LegacyFormatError("this is a legacy MLE 1.x/2.x file; see `mle migrate --help`")
        raise FormatError(f"file too small ({len(buf)} bytes) to be an MLE artifact")
    head = bytes(buf[:C.HEADER_SIZE])
    kind = sniff(head)
    if kind == "legacy":
        raise LegacyFormatError(
            "this is a legacy MLE 1.x/2.x file. MLE 2.x Python exports contain pickled objects, "
            "which are never loaded implicitly. If you trust the file, convert it with "
            "`mle migrate --trust-pickle OLD.mle NEW.mle`.")
    if kind != "v3":
        raise FormatError("not an MLE artifact (bad magic number)")
    (magic, major, minor, hsize, flags, nsec, toff, fsize, bom, req, opt, table_crc, crc, reserved) = \
        struct.unpack("<8sHHIIIQQIIIIII", head)
    if bom != C.BYTE_ORDER_MARK:
        raise FormatError(f"byte-order mark {bom:#x} invalid; only little-endian artifacts are defined")
    if major != C.FORMAT_MAJOR:
        raise UnsupportedFormatVersionError(f"format version {major}.{minor} is not supported (reader: {C.FORMAT_MAJOR}.x)")
    check = bytearray(head)
    struct.pack_into("<I", check, 56, 0)
    if zlib.crc32(bytes(check)) & 0xFFFFFFFF != crc:
        raise IntegrityError("header checksum mismatch")
    if hsize != C.HEADER_SIZE:
        raise FormatError(f"header size {hsize} invalid")
    if req & ~C.KNOWN_REQUIRED_FEATURES:
        raise UnsupportedFormatVersionError(f"artifact requires unknown features {req & ~C.KNOWN_REQUIRED_FEATURES:#x}")
    if flags != 0:
        raise FormatError("header flags must be zero in format 3.0")
    if reserved != 0:
        raise FormatError("header reserved field must be zero")
    if fsize != len(buf):
        raise FormatError(f"file size mismatch: header says {fsize}, actual {len(buf)} (truncated or appended data)")
    if nsec == 0 or nsec > limits.max_sections:
        raise FormatError(f"section count {nsec} out of range")
    if toff != C.HEADER_SIZE:
        raise FormatError("section table must immediately follow the header")
    if toff + nsec * C.SECTION_ENTRY_SIZE > fsize:
        raise FormatError("section table extends past end of file")
    if zlib.crc32(bytes(buf[toff:toff + nsec * C.SECTION_ENTRY_SIZE])) & 0xFFFFFFFF != table_crc:
        raise IntegrityError("section table checksum mismatch")
    return Header(major, minor, hsize, flags, nsec, toff, fsize, req, opt)


def _parse_sections(buf, h: Header) -> List[Section]:
    secs: List[Section] = []
    table_end = h.table_offset + h.section_count * C.SECTION_ENTRY_SIZE
    seen = set()
    for i in range(h.section_count):
        kind, flags, off, slen, ulen, crc, align = struct.unpack_from(
            "<IIQQQII", buf, h.table_offset + i * C.SECTION_ENTRY_SIZE)
        reserved = bytes(buf[h.table_offset + i * C.SECTION_ENTRY_SIZE + 40: h.table_offset + (i + 1) * C.SECTION_ENTRY_SIZE])
        if reserved != b"\x00" * 8:
            raise FormatError(f"section {i}: reserved bytes must be zero")
        if kind in seen:
            raise FormatError(f"section kind {kind} appears more than once")
        seen.add(kind)
        if kind not in C.SECTION_NAMES and kind < C.OPTIONAL_KIND_BASE:
            raise UnsupportedFormatVersionError(f"unknown required section kind {kind}")
        if align == 0 or align & (align - 1) or align > 4096:
            raise FormatError(f"section {i}: invalid alignment {align}")
        if off % align:
            raise FormatError(f"section {i}: offset {off} not aligned to {align}")
        if off < table_end or off > h.file_size or slen > h.file_size - off:
            raise FormatError(f"section {i} ({C.SECTION_NAMES.get(kind, kind)}): range [{off}, +{slen}) outside file")
        comp = flags & C.COMPRESSION_MASK
        if flags & ~C.COMPRESSION_MASK:
            raise FormatError(f"section {i}: unknown flags {flags:#x}")
        if comp not in (C.COMPRESSION_NONE, C.COMPRESSION_ZLIB):
            raise UnsupportedFormatVersionError(f"section {i}: unknown compression codec {comp}")
        if comp == C.COMPRESSION_NONE and ulen != slen:
            raise FormatError(f"section {i}: uncompressed size differs from stored size")
        if comp and not (h.required_features & C.REQ_FEATURE_COMPRESSED_SECTIONS):
            raise FormatError(f"section {i} is compressed but the header does not declare it")
        if comp and kind in (C.SEC_INTEGRITY, C.SEC_SIGNATURE):
            raise FormatError("integrity and signature sections must not be compressed")
        secs.append(Section(kind, flags, off, slen, ulen, crc, align))
    ordered = sorted(secs, key=lambda s: s.offset)
    for a, b in zip(ordered, ordered[1:]):
        if a.offset + a.stored_size > b.offset:
            raise FormatError(f"sections '{a.name}' and '{b.name}' overlap")
    pos = table_end
    for s in ordered:  # padding must be zero: no byte escapes validation
        if any(buf[pos:s.offset]):
            raise FormatError(f"non-zero padding before section '{s.name}'")
        pos = s.offset + s.stored_size
    if pos != h.file_size:
        raise FormatError("unaccounted trailing bytes after the last section")
    for k in C.REQUIRED_SECTIONS:
        if k not in seen:
            raise FormatError(f"required section '{C.SECTION_NAMES[k]}' missing")
    if C.SEC_SIGNATURE in seen and C.SEC_INTEGRITY not in seen:
        raise FormatError("signature section present without integrity section")
    # The (checksummed) header declares which protection sections exist, so a damaged
    # table entry cannot make an integrity or signature section disappear unnoticed.
    if bool(h.optional_features & C.OPT_FEATURE_INTEGRITY) != (C.SEC_INTEGRITY in seen):
        raise IntegrityError("integrity section presence does not match the header")
    if bool(h.optional_features & C.OPT_FEATURE_SIGNATURE) != (C.SEC_SIGNATURE in seen):
        raise IntegrityError("signature section presence does not match the header")
    return secs


def _section_bytes(buf, s: Section, limits: ReaderLimits):
    stored = memoryview(buf)[s.offset:s.offset + s.stored_size]
    if zlib.crc32(stored) & 0xFFFFFFFF != s.crc32:
        raise IntegrityError(f"section '{s.name}' checksum mismatch")
    if s.compression == C.COMPRESSION_ZLIB:
        if s.uncompressed_size > limits.max_decompressed:
            raise FormatError(f"section '{s.name}' declares {s.uncompressed_size} bytes uncompressed, "
                              f"over the limit {limits.max_decompressed}")
        d = zlib.decompressobj()
        out = d.decompress(stored, s.uncompressed_size + 1)  # bounded: decompression-bomb safe
        if len(out) != s.uncompressed_size or d.unconsumed_tail or not d.eof:
            raise FormatError(f"section '{s.name}' decompressed size does not match the declared size")
        return out
    return stored


def _decode_value_info(c: _Cursor) -> ValueInfo:
    name = c.string()
    dt, rank = c.unpack("<BB")
    if rank > c.lim.max_rank:
        raise FormatError(f"graph: value '{name}' rank {rank} exceeds limit")
    try:
        dtype = DType(dt)
    except ValueError:
        raise FormatError(f"graph: value '{name}' has unknown dtype code {dt}") from None
    dims = [c.i64() for _ in range(rank)]
    syms = [c.string() for _ in range(rank)]
    shape = []
    for d, s in zip(dims, syms):
        if d >= 0:
            shape.append(d)
        elif d == -1:
            shape.append(s or None)
        else:
            raise FormatError(f"graph: value '{name}' has invalid dimension {d}")
    return ValueInfo(name, dtype, tuple(shape))


def decode_graph(data, limits: ReaderLimits) -> Graph:
    c = _Cursor(data, limits, "graph")
    ver = c.u32()
    if ver != C.GRAPH_ENCODING_VERSION:
        raise UnsupportedFormatVersionError(f"graph encoding version {ver} not supported")
    domain = c.string()
    opver = c.u32()
    g = Graph(opset_domain=domain, opset_version=opver)
    g.inputs = [_decode_value_info(c) for _ in range(c.count(1 << 16, 6, "input"))]
    g.outputs = [_decode_value_info(c) for _ in range(c.count(1 << 16, 6, "output"))]
    for _ in range(c.count(limits.max_nodes, 20, "node")):
        op = c.string()
        name = c.string()
        ins = [c.string() for _ in range(c.count(1 << 16, 4, "node input"))]
        outs = [c.string() for _ in range(c.count(1 << 16, 4, "node output"))]
        attrs: Dict[str, Any] = {}
        for _ in range(c.count(1 << 16, 5, "attribute")):
            k = c.string()
            if k in attrs:
                raise FormatError(f"graph: node '{name}' repeats attribute '{k}'")
            t = c.u8()
            if t == C.ATTR_INT:
                attrs[k] = c.i64()
            elif t == C.ATTR_FLOAT:
                attrs[k] = c.unpack("<d")[0]
            elif t == C.ATTR_STRING:
                attrs[k] = c.string()
            elif t in (C.ATTR_INTS, C.ATTR_FLOATS):
                n = c.u32()
                if n > limits.max_attr_elems:
                    raise FormatError(f"graph: attribute '{k}' has too many elements")
                c.need(8 * n)
                arr = np.frombuffer(bytes(c.d[c.p:c.p + 8 * n]), dtype="<i8" if t == C.ATTR_INTS else "<f8")
                c.p += 8 * n
                attrs[k] = arr.tolist()
            elif t == C.ATTR_STRINGS:
                attrs[k] = [c.string() for _ in range(c.count(limits.max_attr_elems, 4, "string list"))]
            else:
                raise FormatError(f"graph: attribute '{k}' has unknown type code {t}")
        g.nodes.append(Node(op, ins, outs, attrs, name))
    c.done()
    return g


def decode_tensor_index(data, limits: ReaderLimits, data_len: int) -> List[TensorEntry]:
    c = _Cursor(data, limits, "tensor index")
    out = []
    names = set()
    for _ in range(c.count(limits.max_tensors, 24, "tensor")):
        name = c.string()
        if name in names:
            raise FormatError(f"tensor index: duplicate tensor '{name}'")
        names.add(name)
        dt, rank, res = c.unpack("<BBH")
        if res != 0:
            raise FormatError("tensor index: reserved field must be zero")
        if rank > limits.max_rank:
            raise FormatError(f"tensor '{name}': rank {rank} exceeds limit")
        try:
            dtype = DType(dt)
        except ValueError:
            raise FormatError(f"tensor '{name}': unknown dtype code {dt}") from None
        shape = tuple(c.u64() for _ in range(rank))
        off, nbytes = c.u64(), c.u64()
        # Checked arithmetic: Python ints do not overflow, but we cap to 2^63 like the C++ reader.
        count = 1
        for d in shape:
            count *= d
            if count > (1 << 62):
                raise FormatError(f"tensor '{name}': element count overflows")
        if count * dtype.itemsize != nbytes:
            raise FormatError(f"tensor '{name}': byte size {nbytes} does not match shape {shape} x {dtype.itemsize}")
        if off % C.TENSOR_ALIGNMENT:
            raise FormatError(f"tensor '{name}': offset {off} not {C.TENSOR_ALIGNMENT}-byte aligned")
        if off > data_len or nbytes > data_len - off:
            raise FormatError(f"tensor '{name}': data range [{off}, +{nbytes}) outside tensor section")
        out.append(TensorEntry(name, dtype, shape, off, nbytes))
    c.done()
    return out


def _verify_integrity(buf, secs: List[Section], section_data: Dict[int, Any], limits) -> Tuple[bytes, bool]:
    integ = next((s for s in secs if s.kind == C.SEC_INTEGRITY), None)
    if integ is None:
        return b"", False
    raw = bytes(_section_bytes(buf, integ, limits))
    c = _Cursor(raw, limits, "integrity")
    alg, n = c.unpack("<II")
    if alg != C.DIGEST_SHA256:
        raise UnsupportedFormatVersionError(f"integrity: unknown digest algorithm {alg}")
    covered = {}
    for _ in range(n):
        kind, res = c.unpack("<II")
        c.need(32)
        covered[kind] = bytes(c.d[c.p:c.p + 32])
        c.p += 32
    c.done()
    for s in secs:
        if s.kind in (C.SEC_INTEGRITY, C.SEC_SIGNATURE):
            continue
        if s.kind not in covered:
            raise IntegrityError(f"section '{s.name}' is not covered by the integrity manifest")
        stored = memoryview(buf)[s.offset:s.offset + s.stored_size]
        if hashlib.sha256(stored).digest() != covered[s.kind]:
            raise IntegrityError(f"section '{s.name}' SHA-256 digest mismatch")
    if set(covered) - {s.kind for s in secs}:
        raise IntegrityError("integrity manifest lists sections that are absent")
    return raw, True


def parse_buffer(buf, path: Optional[str] = None, *, limits: Optional[ReaderLimits] = None,
                 verify_integrity: bool = True, public_key=None, require_signature: bool = False,
                 load_tensors: bool = True) -> Artifact:
    limits = limits or ReaderLimits()
    h = _parse_header(buf, limits)
    secs = _parse_sections(buf, h)
    by_kind = {s.kind: s for s in secs}
    manifest, verified = (b"", False)
    if verify_integrity or public_key is not None or require_signature:
        manifest, verified = _verify_integrity(buf, secs, {}, limits)
    sig_present = C.SEC_SIGNATURE in by_kind
    if public_key is not None or require_signature:
        if not sig_present:
            raise SignatureError("artifact is not signed")
        if public_key is None:
            raise SignatureError("a trusted public key is required to verify the signature")
        from ..security.signing import verify_manifest
        verify_manifest(manifest, bytes(_section_bytes(buf, by_kind[C.SEC_SIGNATURE], limits)), public_key)

    meta_raw = bytes(_section_bytes(buf, by_kind[C.SEC_METADATA], limits))
    try:
        metadata = json.loads(meta_raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise FormatError(f"metadata section is not valid UTF-8 JSON: {e}") from None
    if not isinstance(metadata, dict):
        raise FormatError("metadata section must be a JSON object")
    graph = decode_graph(_section_bytes(buf, by_kind[C.SEC_GRAPH], limits), limits)
    tdata = _section_bytes(buf, by_kind[C.SEC_TENSOR_DATA], limits)
    tensors = decode_tensor_index(_section_bytes(buf, by_kind[C.SEC_TENSOR_INDEX], limits), limits, len(tdata))
    if load_tensors:
        for t in tensors:
            arr = np.frombuffer(tdata, dtype=t.dtype.numpy, count=t.nbytes // t.dtype.itemsize, offset=t.offset) \
                if t.nbytes else np.zeros(0, dtype=t.dtype.numpy)
            graph.initializers[t.name] = arr.reshape(t.shape)
    return Artifact(path, h, secs, metadata, graph, tensors, verified, sig_present)


def _close_quietly(mm) -> None:
    try:
        mm.close()
    except BufferError:
        pass  # views are still referenced; the mapping is released when they are collected


def read_model(path: Union[str, os.PathLike], **kwargs) -> Artifact:
    """Memory-map and parse ``path``. Tensors are zero-copy read-only views when uncompressed."""
    path = str(path)
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size == 0:
            raise FormatError("file is empty")
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        art = parse_buffer(mm, path, **kwargs)
    except MLEError as e:
        # Frames of the traceback hold memoryviews into the mapping; drop them so the
        # mapping can be closed now (validation errors carry descriptive messages).
        err = e.with_traceback(None)
        del e
        _close_quietly(mm)
        raise err from None
    except BaseException:
        _close_quietly(mm)
        raise
    art._buffers.append(mm)
    return art


def expand_to_uncompressed(path: Union[str, os.PathLike], limits: Optional[ReaderLimits] = None) -> bytes:
    """Return an equivalent uncompressed v3 image (in memory) for a compressed artifact.

    Used to feed compressed artifacts to the native loader, which only maps
    uncompressed sections. The result is not zero-copy.
    """
    from .writer import write_model  # noqa: F401  (kept for symmetry)
    art = read_model(path, limits=limits)
    try:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "expanded.mle"
            from .writer import write_model as _w
            _w(out, art.graph, art.metadata, compress=False, integrity=True)
            return out.read_bytes()
    finally:
        art.close()
