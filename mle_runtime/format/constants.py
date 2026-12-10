"""Constants of the MLE binary format, version 3.0 (docs/specifications/mle-format-v3.md)."""

MAGIC = b"\x89MLE\r\n\x1a\n"          # 8 bytes; PNG-style, detects text-mode mangling
LEGACY_MAGIC = b"MLE\x00"             # 1.x / 2.x files (uint32 0x00454C4D little-endian)
FORMAT_MAJOR = 3
FORMAT_MINOR = 0
HEADER_SIZE = 64
SECTION_ENTRY_SIZE = 48
BYTE_ORDER_MARK = 0x01020304
TENSOR_ALIGNMENT = 64
GRAPH_ENCODING_VERSION = 1

# Section kinds. Kinds >= 0x8000 are optional and may be skipped by readers.
SEC_METADATA = 1
SEC_GRAPH = 2
SEC_TENSOR_INDEX = 3
SEC_TENSOR_DATA = 4
SEC_INTEGRITY = 5
SEC_SIGNATURE = 6
SECTION_NAMES = {1: "metadata", 2: "graph", 3: "tensor_index", 4: "tensor_data",
                 5: "integrity", 6: "signature"}
REQUIRED_SECTIONS = (SEC_METADATA, SEC_GRAPH, SEC_TENSOR_INDEX, SEC_TENSOR_DATA)
OPTIONAL_KIND_BASE = 0x8000

# Section flags (low 4 bits: compression codec)
COMPRESSION_NONE = 0
COMPRESSION_ZLIB = 1
COMPRESSION_MASK = 0xF

# Feature bits (header). Unknown *required* bits must cause rejection.
REQ_FEATURE_COMPRESSED_SECTIONS = 1 << 0
KNOWN_REQUIRED_FEATURES = REQ_FEATURE_COMPRESSED_SECTIONS
OPT_FEATURE_INTEGRITY = 1 << 0   # must be set iff an INTEGRITY section is present
OPT_FEATURE_SIGNATURE = 1 << 1   # must be set iff a SIGNATURE section is present
# Header field offsets
HEADER_TABLE_CRC_OFFSET = 52      # CRC-32 of the complete section table
HEADER_CRC_OFFSET = 56            # CRC-32 of the header with this field zeroed

# Attribute type codes inside the GRAPH section
ATTR_INT, ATTR_FLOAT, ATTR_STRING, ATTR_INTS, ATTR_FLOATS, ATTR_STRINGS = 1, 2, 3, 4, 5, 6

DIGEST_SHA256 = 1
SIGNATURE_ED25519 = 1
SIGNATURE_DOMAIN = b"MLE3-SIGNATURE-V1\x00"

# Default reader limits (overridable via ReaderLimits)
DEFAULT_MAX_STRING = 1 << 16
DEFAULT_MAX_RANK = 8
DEFAULT_MAX_NODES = 1 << 20
DEFAULT_MAX_TENSORS = 1 << 20
DEFAULT_MAX_ATTR_ELEMS = 1 << 28
DEFAULT_MAX_SECTIONS = 64
DEFAULT_MAX_DECOMPRESSED = 1 << 32  # 4 GiB per section
