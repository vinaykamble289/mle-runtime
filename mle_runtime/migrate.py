"""Migration of MLE Runtime 2.x artifacts to the 3.0 format.

2.x Python exporters wrote ``b"MLE\\0"`` + u32 version (2) + u64 metadata size +
u64 payload size, followed by JSON metadata and a **pickled model object**.
Unpickling executes arbitrary code embedded in the file, so migration requires
``trust_pickle=True`` and must only be used on files from a trusted source.
The unpickled model is then converted natively with :func:`mle_runtime.export`;
the resulting ``.mle`` file contains no pickle.

The older 2.x C++ layout (version 1, offset table + legacy graph) is detected and
rejected with an explanation: re-export the original model instead.
"""

from __future__ import annotations

import json
import struct
import warnings
from typing import Any, Dict

from .errors import LegacyFormatError, UnsupportedModelError

LEGACY_MAGIC = b"MLE\x00"
MAX_LEGACY_METADATA = 16 << 20

PICKLE_WARNING = ("Loading a legacy MLE 2.x file unpickles a Python object. Unpickling can execute arbitrary code: "
                  "only migrate files you created yourself or obtained from a source you trust.")


def describe_legacy(path) -> Dict[str, Any]:
    """Read only the header/metadata of a legacy file (never unpickles)."""
    with open(path, "rb") as f:
        head = f.read(24)
        if len(head) < 8 or head[:4] != LEGACY_MAGIC:
            raise LegacyFormatError(f"{path} is not an MLE 2.x file")
        version = struct.unpack_from("<I", head, 4)[0]
        size = f.seek(0, 2)
        if version == 2 and len(head) == 24:
            meta_size, payload_size = struct.unpack_from("<QQ", head, 8)
            if meta_size <= MAX_LEGACY_METADATA and 24 + meta_size + payload_size == size:
                f.seek(24)
                try:
                    meta = json.loads(f.read(meta_size).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    meta = None
                return {"layout": "python-pickle", "version": 2, "metadata": meta, "payload_bytes": payload_size,
                        "migratable": True}
        return {"layout": "legacy-native", "version": version, "metadata": None, "migratable": False}


def load_legacy_model(path, *, trust_pickle: bool = False):
    """Unpickle the model object stored in a 2.x Python-layout file. Requires ``trust_pickle=True``."""
    info = describe_legacy(path)
    if not info["migratable"]:
        raise UnsupportedModelError(
            f"{path} uses the 2.x native layout (version {info['version']}), which cannot be converted. "
            "Re-export the original model with mle_runtime.export().")
    if not trust_pickle:
        raise LegacyFormatError(f"{path} contains a pickled Python object. {PICKLE_WARNING} "
                                "Pass trust_pickle=True (CLI: --trust-pickle) to migrate it.")
    warnings.warn(PICKLE_WARNING, UserWarning, stacklevel=2)
    import pickle
    with open(path, "rb") as f:
        f.seek(24 + struct.unpack_from("<Q", f.read(24), 8)[0])
        return pickle.load(f)  # noqa: S301 - explicit, documented opt-in


def migrate(src, dst, *, trust_pickle: bool = False, example_inputs=None, **export_kwargs) -> Dict[str, Any]:
    """Convert a trusted 2.x pickle-layout file to a native 3.0 ``.mle`` file."""
    from .api import export
    model = load_legacy_model(src, trust_pickle=trust_pickle)
    info = export(model, dst, example_inputs=example_inputs, **export_kwargs)
    info["migrated_from"] = str(src)
    return info
