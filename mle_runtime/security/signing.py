"""Ed25519 signing of the integrity manifest, via the ``cryptography`` package.

The signature covers ``SIGNATURE_DOMAIN || integrity-section-bytes``. The integrity
section lists the SHA-256 digest of every other section, so a valid signature
authenticates the entire artifact content.

* Integrity (SHA-256 manifest) detects accidental or naive modification.
* Authenticity requires a signature *and* a public key you obtained out of band.
  The key embedded in the signature section is informational only and is never
  trusted by itself.
"""

from __future__ import annotations

import struct
from typing import Tuple, Union

from ..errors import MissingDependencyError, SignatureError
from ..format import constants as C


def _crypto():
    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519
        from cryptography.hazmat.primitives import serialization
        from cryptography.exceptions import InvalidSignature
    except ImportError:  # pragma: no cover - depends on environment
        raise MissingDependencyError("cryptography", "security", "Ed25519 signing") from None
    return ed25519, serialization, InvalidSignature


def generate_keypair() -> Tuple[bytes, bytes]:
    """Return ``(private_seed_32_bytes, public_key_32_bytes)``."""
    ed25519, serialization, _ = _crypto()
    sk = ed25519.Ed25519PrivateKey.generate()
    priv = sk.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                            serialization.NoEncryption())
    pub = sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return priv, pub


def _private_key(key):
    ed25519, _, _ = _crypto()
    if isinstance(key, ed25519.Ed25519PrivateKey):
        return key
    if isinstance(key, (bytes, bytearray)) and len(key) == 32:
        return ed25519.Ed25519PrivateKey.from_private_bytes(bytes(key))
    raise SignatureError("signing key must be an Ed25519PrivateKey or 32 raw seed bytes")


def _public_key(key):
    ed25519, _, _ = _crypto()
    if isinstance(key, ed25519.Ed25519PublicKey):
        return key
    if isinstance(key, (bytes, bytearray)) and len(key) == 32:
        return ed25519.Ed25519PublicKey.from_public_bytes(bytes(key))
    raise SignatureError("public key must be an Ed25519PublicKey or 32 raw bytes")


def sign_manifest(manifest: bytes, key) -> bytes:
    _, serialization, _ = _crypto()
    sk = _private_key(key)
    sig = sk.sign(C.SIGNATURE_DOMAIN + manifest)
    pub = sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return struct.pack("<II", C.SIGNATURE_ED25519, 0) + pub + sig


def verify_manifest(manifest: bytes, sig_section: bytes, public_key: Union[bytes, object]) -> None:
    _, serialization, InvalidSignature = _crypto()
    if len(sig_section) != 8 + 32 + 64:
        raise SignatureError("signature section has an invalid size")
    alg, _res = struct.unpack_from("<II", sig_section, 0)
    if alg != C.SIGNATURE_ED25519:
        raise SignatureError(f"unknown signature algorithm {alg}")
    embedded = sig_section[8:40]
    sig = sig_section[40:104]
    pk = _public_key(public_key)
    trusted = pk.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    if trusted != embedded:
        raise SignatureError("artifact was signed by a different key than the trusted public key")
    try:
        pk.verify(sig, C.SIGNATURE_DOMAIN + manifest)
    except InvalidSignature:
        raise SignatureError("signature does not verify") from None
