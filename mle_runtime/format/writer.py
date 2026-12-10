"""Deterministic writer for MLE format v3.

The writer never stores Python objects: metadata is canonical JSON, the graph and
tensor index use a fixed little-endian binary encoding, and tensor bytes are raw
little-endian arrays aligned to 64 bytes so they can be memory-mapped zero-copy.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from ..dtypes import DType, c_contiguous
from ..errors import FormatError, GraphValidationError
from . import constants as C


# --------------------------------------------------------------- encoders
def _s(buf: io.BytesIO, s: str) -> None:
    b = s.encode("utf-8")
    if len(b) > C.DEFAULT_MAX_STRING:
        raise FormatError(f"string too long for format ({len(b)} bytes)")
    buf.write(struct.pack("<I", len(b)))
    buf.write(b)


def _value_info(buf: io.BytesIO, vi) -> None:
    _s(buf, vi.name)
    if len(vi.shape) > C.DEFAULT_MAX_RANK:
        raise FormatError(f"rank {len(vi.shape)} exceeds the maximum of {C.DEFAULT_MAX_RANK}")
    buf.write(struct.pack("<BB", int(vi.dtype), len(vi.shape)))
    for d in vi.shape:
        buf.write(struct.pack("<q", d if isinstance(d, int) else -1))
    for d in vi.shape:
        _s(buf, d if isinstance(d, str) else "")


def _attr(buf: io.BytesIO, name: str, v: Any) -> None:
    _s(buf, name)
    if isinstance(v, bool):
        raise GraphValidationError(f"attribute '{name}': booleans must be stored as ints")
    if isinstance(v, (int, np.integer)):
        buf.write(struct.pack("<Bq", C.ATTR_INT, int(v)))
    elif isinstance(v, (float, np.floating)):
        buf.write(struct.pack("<Bd", C.ATTR_FLOAT, float(v)))
    elif isinstance(v, str):
        buf.write(struct.pack("<B", C.ATTR_STRING))
        _s(buf, v)
    elif isinstance(v, (list, tuple, np.ndarray)):
        seq = list(v.tolist() if isinstance(v, np.ndarray) else v)
        if seq and all(isinstance(e, str) for e in seq):
            buf.write(struct.pack("<BI", C.ATTR_STRINGS, len(seq)))
            for e in seq:
                _s(buf, e)
        elif all(isinstance(e, (int, np.integer)) and not isinstance(e, bool) for e in seq):
            buf.write(struct.pack("<BI", C.ATTR_INTS, len(seq)))
            buf.write(np.asarray(seq, dtype="<i8").tobytes())
        elif all(isinstance(e, (int, float, np.integer, np.floating)) for e in seq):
            buf.write(struct.pack("<BI", C.ATTR_FLOATS, len(seq)))
            buf.write(np.asarray(seq, dtype="<f8").tobytes())
        else:
            raise GraphValidationError(f"attribute '{name}': mixed or unsupported list element types")
    else:
        raise GraphValidationError(f"attribute '{name}': unsupported type {type(v).__name__}")


def encode_graph(graph) -> bytes:
    buf = io.BytesIO()
    buf.write(struct.pack("<I", C.GRAPH_ENCODING_VERSION))
    _s(buf, graph.opset_domain)
    buf.write(struct.pack("<I", graph.opset_version))
    buf.write(struct.pack("<I", len(graph.inputs)))
    for vi in graph.inputs:
        _value_info(buf, vi)
    buf.write(struct.pack("<I", len(graph.outputs)))
    for vi in graph.outputs:
        _value_info(buf, vi)
    buf.write(struct.pack("<I", len(graph.nodes)))
    for n in graph.nodes:
        _s(buf, n.op_type)
        _s(buf, n.name or "")
        buf.write(struct.pack("<I", len(n.inputs)))
        for x in n.inputs:
            _s(buf, x)
        buf.write(struct.pack("<I", len(n.outputs)))
        for x in n.outputs:
            _s(buf, x)
        buf.write(struct.pack("<I", len(n.attrs)))
        for k in sorted(n.attrs):  # sorted -> deterministic
            _attr(buf, k, n.attrs[k])
    return buf.getvalue()


def _align(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def _tensor_layout(initializers: Dict[str, np.ndarray]) -> Tuple[List[Tuple[str, np.ndarray, int]], int]:
    entries = []
    off = 0
    for name in sorted(initializers):  # deterministic order
        arr = c_contiguous(initializers[name])
        dt = DType.from_numpy(arr.dtype)
        if arr.dtype.byteorder == ">":
            arr = arr.astype(dt.numpy)
        if arr.ndim > C.DEFAULT_MAX_RANK:
            raise FormatError(f"tensor '{name}' rank {arr.ndim} exceeds {C.DEFAULT_MAX_RANK}")
        off = _align(off, C.TENSOR_ALIGNMENT)
        entries.append((name, arr, off))
        off += arr.nbytes
    return entries, off


def encode_tensor_index(entries) -> bytes:
    buf = io.BytesIO()
    buf.write(struct.pack("<I", len(entries)))
    for name, arr, off in entries:
        _s(buf, name)
        buf.write(struct.pack("<BBH", int(DType.from_numpy(arr.dtype)), arr.ndim, 0))
        for d in arr.shape:
            buf.write(struct.pack("<Q", d))
        buf.write(struct.pack("<QQ", off, arr.nbytes))
    return buf.getvalue()


def _canonical_json(obj: Dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


# ----------------------------------------------------------------- writer
def write_model(path: Union[str, os.PathLike], graph, metadata: Dict[str, Any], *,
                compress: bool = False, integrity: bool = True,
                signing_key=None) -> Dict[str, Any]:
    """Write ``graph`` + ``metadata`` to ``path`` atomically. Returns a summary dict.

    ``signing_key`` may be a ``cryptography`` Ed25519PrivateKey or 32 raw seed bytes.
    Signing implies ``integrity=True``.
    """
    graph.validate()
    if signing_key is not None:
        integrity = True
    meta_b = _canonical_json(metadata)
    graph_b = encode_graph(graph)
    entries, data_len = _tensor_layout(graph.initializers)
    index_b = encode_tensor_index(entries)

    # Build tensor data (stream into a temp file unless compressing)
    def iter_tensor_chunks():
        pos = 0
        for _, arr, off in entries:
            if off > pos:
                yield b"\x00" * (off - pos)
            mv = memoryview(arr).cast("B") if arr.nbytes else b""
            yield mv
            pos = off + arr.nbytes

    sections: List[Dict[str, Any]] = []

    def plan(kind, payload: Optional[bytes], length: int, align: int, comp: bool):
        sections.append({"kind": kind, "payload": payload, "raw_len": length, "align": align, "comp": comp})

    plan(C.SEC_METADATA, meta_b, len(meta_b), 8, compress)
    plan(C.SEC_GRAPH, graph_b, len(graph_b), 8, compress)
    plan(C.SEC_TENSOR_INDEX, index_b, len(index_b), 8, compress)
    if compress:
        data_b = b"".join(bytes(c) for c in iter_tensor_chunks())
        plan(C.SEC_TENSOR_DATA, data_b, len(data_b), C.TENSOR_ALIGNMENT, True)
    else:
        plan(C.SEC_TENSOR_DATA, None, data_len, C.TENSOR_ALIGNMENT, False)

    for s in sections:
        if s["comp"]:
            raw = s["payload"]
            s["stored"] = zlib.compress(raw, 9)
            s["flags"] = C.COMPRESSION_ZLIB
        else:
            s["stored"] = s["payload"]
            s["flags"] = C.COMPRESSION_NONE

    n_sec = len(sections) + (1 if integrity else 0) + (1 if signing_key is not None else 0)
    table_off = C.HEADER_SIZE
    pos = table_off + n_sec * C.SECTION_ENTRY_SIZE

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".mle-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w+b") as f:
            f.write(b"\x00" * pos)
            table = []
            digests = []
            for s in sections:
                off = _align(pos, s["align"])
                f.write(b"\x00" * (off - pos))
                h = hashlib.sha256()
                crc = 0
                if s["stored"] is not None:
                    stored_len = len(s["stored"])
                    f.write(s["stored"])
                    h.update(s["stored"])
                    crc = zlib.crc32(s["stored"])
                else:
                    stored_len = 0
                    for chunk in iter_tensor_chunks():
                        f.write(chunk)
                        h.update(chunk)
                        crc = zlib.crc32(chunk, crc)
                        stored_len += len(chunk)
                    if stored_len != s["raw_len"]:
                        raise FormatError("internal error: tensor data length mismatch")
                table.append((s["kind"], s["flags"], off, stored_len, s["raw_len"], crc & 0xFFFFFFFF, s["align"]))
                digests.append((s["kind"], h.digest()))
                pos = off + stored_len

            sig_info = None
            if integrity:
                ib = io.BytesIO()
                ib.write(struct.pack("<II", C.DIGEST_SHA256, len(digests)))
                for kind, d in digests:
                    ib.write(struct.pack("<II", kind, 0))
                    ib.write(d)
                integ = ib.getvalue()
                off = _align(pos, 8)
                f.write(b"\x00" * (off - pos))
                f.write(integ)
                table.append((C.SEC_INTEGRITY, 0, off, len(integ), len(integ), zlib.crc32(integ) & 0xFFFFFFFF, 8))
                pos = off + len(integ)
                if signing_key is not None:
                    from ..security.signing import sign_manifest
                    sig = sign_manifest(integ, signing_key)
                    off = _align(pos, 8)
                    f.write(b"\x00" * (off - pos))
                    f.write(sig)
                    table.append((C.SEC_SIGNATURE, 0, off, len(sig), len(sig), zlib.crc32(sig) & 0xFFFFFFFF, 8))
                    pos = off + len(sig)
                    sig_info = "ed25519"

            file_size = pos
            req = C.REQ_FEATURE_COMPRESSED_SECTIONS if compress else 0
            opt = (C.OPT_FEATURE_INTEGRITY if integrity else 0) | (C.OPT_FEATURE_SIGNATURE if sig_info else 0)
            tb = io.BytesIO()
            for kind, flags, off, slen, ulen, crc, align in table:
                tb.write(struct.pack("<IIQQQII8x", kind, flags, off, slen, ulen, crc, align))
            table_crc = zlib.crc32(tb.getvalue()) & 0xFFFFFFFF
            hdr = bytearray(struct.pack("<8sHHIIIQQIIIIII", C.MAGIC, C.FORMAT_MAJOR, C.FORMAT_MINOR,
                                        C.HEADER_SIZE, 0, len(table), table_off, file_size,
                                        C.BYTE_ORDER_MARK, req, opt, table_crc, 0, 0))
            assert len(hdr) == C.HEADER_SIZE
            struct.pack_into("<I", hdr, 56, zlib.crc32(bytes(hdr)) & 0xFFFFFFFF)
            f.seek(0)
            f.write(bytes(hdr))
            f.write(tb.getvalue())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return {"path": str(path), "file_size_bytes": file_size, "num_sections": len(table),
            "num_tensors": len(entries), "tensor_bytes": data_len, "compressed": compress,
            "integrity": integrity, "signature": sig_info}
