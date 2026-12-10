"""Model security: Ed25519 signing and verification (requires the ``cryptography`` package).

Signing keys are 32-byte Ed25519 seeds; public keys are 32 raw bytes. Nothing here is
imported until used, so ``cryptography`` stays optional.
"""


def generate_keypair():
    """Return ``(private_seed: bytes, public_key: bytes)``."""
    from .signing import generate_keypair as _gen
    return _gen()


__all__ = ["generate_keypair"]
