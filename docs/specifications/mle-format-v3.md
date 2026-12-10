# MLE artifact format, version 3.0

Status: **draft for 3.0.0a1**. The format may still change in incompatible ways before
3.0.0 final; any such change will increment the minor or major version as described in
[Versioning](#versioning).

The normative implementations are `mle_runtime/format/` (Python) and `cpp_core/src/model.cpp`
(C++). If this document and the code disagree, that is a bug; please report it.

## Design goals

* **No executable content.** An artifact holds a computation graph, tensors and JSON
  metadata. Nothing in it is deserialised into code (no pickle, no plugins).
* **Hostile input is expected.** Every offset, length, count and enum is validated before
  use. Sizes are bounded by configurable limits. Every byte of the file is either covered by a
  checksum or required to be zero.
* **Memory-mappable.** Uncompressed tensor data is 64-byte aligned, so readers can create
  zero-copy views.
* **Deterministic.** The same graph and metadata produce byte-identical files.

All integers are little-endian. "u32" means unsigned 32-bit, "i64" signed 64-bit, and so on.
CRC-32 is the IEEE 802.3 polynomial, as in zlib's `crc32`.

## File layout

```
+---------------------------+  offset 0
| header (64 bytes)         |
+---------------------------+  offset 64
| section table             |  section_count x 48 bytes
+---------------------------+
| zero padding / sections   |  each section aligned to its declared alignment
| ...                       |
+---------------------------+  file_size
```

Sections may not overlap. Bytes between the end of the table and the first section, and
between sections, must be zero. No bytes may follow the last section: `file_size` must equal
the actual file length.

## Header (64 bytes)

| offset | type | field | rule |
|---:|---|---|---|
| 0 | u8[8] | magic | `89 4D 4C 45 0D 0A 1A 0A` (`\x89MLE\r\n\x1a\n`) |
| 8 | u16 | major | `3`; other values are rejected |
| 10 | u16 | minor | `0`; readers accept higher minors (see Versioning) |
| 12 | u32 | header_size | `64` |
| 16 | u32 | flags | `0` |
| 20 | u32 | section_count | 1 to `max_sections` (default 64) |
| 24 | u64 | table_offset | `64` |
| 32 | u64 | file_size | must equal the file length |
| 40 | u32 | byte_order_mark | `0x01020304` |
| 44 | u32 | required_features | unknown bits are rejected |
| 48 | u32 | optional_features | bit 0: INTEGRITY present; bit 1: SIGNATURE present |
| 52 | u32 | table_crc32 | CRC-32 of the whole section table |
| 56 | u32 | header_crc32 | CRC-32 of these 64 bytes with this field set to 0 |
| 60 | u32 | reserved | `0` |

Required feature bits:

| bit | meaning |
|---:|---|
| 0 | at least one section is zlib-compressed |

Optional feature bits must match the sections actually present. Together, the header CRC,
the table CRC and the feature bits mean that damage to the table cannot make the INTEGRITY
or SIGNATURE section disappear without detection.

### Legacy files

Files that start with `4D 4C 45 00` (`MLE\0`) are MLE 1.x/2.x artifacts. Readers must not
load them; they report the legacy format instead. MLE 2.x Python exports contain a pickled
Python object. See the [migration guide](../migration-2.x-to-3.0.md).

## Section table entry (48 bytes)

| offset | type | field | rule |
|---:|---|---|---|
| 0 | u32 | kind | see below |
| 4 | u32 | flags | bits 0–3: compression (0 none, 1 zlib); other bits 0 |
| 8 | u64 | offset | `>= 64 + 48*section_count`, multiple of `alignment` |
| 16 | u64 | stored_size | bytes in the file |
| 24 | u64 | uncompressed_size | equals `stored_size` when uncompressed |
| 32 | u32 | crc32 | CRC-32 of the stored bytes |
| 36 | u32 | alignment | power of two, at most 4096 |
| 40 | u8[8] | reserved | zero |

Section kinds:

| kind | name | required | encoding |
|---:|---|---|---|
| 1 | METADATA | yes | UTF-8 canonical JSON object |
| 2 | GRAPH | yes | binary, see [Graph](#graph-section) |
| 3 | TENSOR_INDEX | yes | binary, see [Tensor index](#tensor-index-section) |
| 4 | TENSOR_DATA | yes | raw tensor bytes, alignment 64 |
| 5 | INTEGRITY | no (writers emit it by default) | SHA-256 manifest |
| 6 | SIGNATURE | no | Ed25519 signature of the manifest |
| 7 – 0x7FFF | reserved | — | rejected |
| ≥ 0x8000 | optional extensions | — | ignored by readers that do not know them |

Each kind may appear at most once. SIGNATURE requires INTEGRITY. INTEGRITY and SIGNATURE are
never compressed.

Compressed sections are inflated with a hard limit (`max_decompressed`, default 4 GiB per
section). The inflated size must equal `uncompressed_size` exactly. The native loader maps
only uncompressed files; the Python API expands compressed files in memory before passing
them to it.

## METADATA section

A JSON object, serialised with sorted keys, no insignificant whitespace, UTF-8, and no
`NaN`/`Infinity`. Writers include:

| key | meaning |
|---|---|
| `task` | `classification`, `regression`, `clustering`, `transform` or `graph` |
| `methods` | `{method: {"output": <graph output>, "post": "classes"?, "ravel": bool?}}` |
| `classes`, `classes_dtype` | class labels for `post: "classes"` |
| `feature_names`, `n_features` | input description |
| `source` | `{framework, framework_version, model_type, ...}` |
| `producer` | `{name: "mle-runtime", version}` |
| `format`, `opset`, `optimization_level` | informational |
| `user` | arbitrary user metadata passed to `export(metadata=...)` |

Metadata is descriptive. Readers never execute it.

## GRAPH section

```
u32  encoding_version            (1)
str  opset_domain                ("mle")
u32  opset_version               (1)
u32  n_inputs,  ValueInfo[n_inputs]
u32  n_outputs, ValueInfo[n_outputs]
u32  n_nodes,   Node[n_nodes]
```

`str` is a u32 byte length followed by UTF-8 bytes (at most `max_string`, default 64 KiB).

`ValueInfo`:

```
str  name
u8   dtype                       (see Data types)
u8   rank                        (<= max_rank, default 8)
i64  dims[rank]                  (-1 = dynamic)
str  dim_names[rank]             ("" when unnamed)
```

`Node`:

```
str  op_type
str  name
u32  n_inputs,  str inputs[n_inputs]     ("" = omitted optional input)
u32  n_outputs, str outputs[n_outputs]
u32  n_attrs,   Attr[n_attrs]            (sorted by name)
```

`Attr`: `str name`, `u8 type`, then by type:

| type | name | payload |
|---:|---|---|
| 1 | INT | i64 |
| 2 | FLOAT | f64 |
| 3 | STRING | str |
| 4 | INTS | u32 count, i64[count] |
| 5 | FLOATS | u32 count, f64[count] |
| 6 | STRINGS | u32 count, str[count] |

Graph rules, checked by both readers before execution:

* Every value is produced exactly once: as a graph input, an initializer or a node output.
* Every node input refers to a defined value.
* The graph is acyclic (Kahn's algorithm).
* Operator arity and attribute types match the operator schema
  ([operators](operators.md)).

## TENSOR_INDEX section

```
u32 n_tensors
repeat n_tensors:
    str  name
    u8   dtype
    u8   rank
    u16  reserved (0)
    u64  dims[rank]
    u64  offset        (into TENSOR_DATA, multiple of 64)
    u64  nbytes        (= product(dims) * itemsize, overflow-checked)
```

Tensors are stored C-contiguous, little-endian, sorted by name, each starting on a 64-byte
boundary within TENSOR_DATA. Ranges may not exceed the section.

## Data types

| code | type | | code | type |
|---:|---|---|---:|---|
| 1 | float32 | | 6 | uint8 |
| 2 | float64 | | 7 | int16 |
| 3 | float16 | | 8 | int32 |
| 4 | bfloat16 | | 9 | int64 |
| 5 | int8 | | 10 | bool (1 byte, 0 or 1) |

float16 and bfloat16 are defined for storage. No 3.0 kernel computes in them.

## INTEGRITY section

```
u32 algorithm      (1 = SHA-256)
u32 count
repeat count:
    u32 kind
    u32 reserved (0)
    u8  digest[32]   SHA-256 of the section's stored bytes
```

Every section except INTEGRITY and SIGNATURE must be listed exactly once. Readers that
verify integrity (the Python reader by default, or `verify_integrity=True` on a session)
reject any mismatch. The native loader always verifies every section's CRC-32 unless
`verify_checksums=False`.

## SIGNATURE section

```
u32 algorithm      (1 = Ed25519)
u32 reserved (0)
u8  public_key[32]
u8  signature[64]  Ed25519 over  b"MLE3-SIGNATURE-V1\x00" || INTEGRITY section bytes
```

The embedded public key identifies the signer only. Verification uses a public key supplied
by the caller (`public_key=`), never the embedded one. A file signed by a different key is
rejected. Signing and verification use the `cryptography` package; MLE Runtime implements no
cryptographic primitives itself.

## Reader limits

| limit | default | purpose |
|---|---:|---|
| `max_sections` | 64 | table size |
| `max_string` | 64 KiB | any string |
| `max_rank` | 8 | tensors and value infos |
| `max_nodes` | 1,048,576 | graph size |
| `max_tensors` | 1,048,576 | tensor index |
| `max_attr_elems` | 2^28 | attribute lists |
| `max_decompressed` | 4 GiB | per compressed section |

## Versioning

* **Major** (`3`): incompatible layout changes. Readers reject other majors.
* **Minor**: backwards-compatible additions, such as new optional sections (≥ 0x8000) or new
  optional feature bits. A 3.0 reader can load 3.x files that use no unknown *required*
  features.
* A new required capability (for example a new compression codec) uses a new
  `required_features` bit, so older readers fail clearly instead of misreading data.
* Operator semantics are versioned separately by the opset (`mle:1`).

## Verification status

The Python reader and native loader are tested against:

* every single-byte corruption of a reference file (all detected);
* truncation, appended bytes and patched versions/features;
* a decompression bomb;
* Hypothesis-generated random and structurally mutated files;
* a native libFuzzer-compatible harness (`cpp_core/tests/fuzz_model_loader.cpp`), run as a
  20,000-iteration smoke test in CTest.

Continuous fuzzing with sanitizers is configured in CI, but no long campaign has been run yet.
