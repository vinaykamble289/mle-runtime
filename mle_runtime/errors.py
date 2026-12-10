"""Exception hierarchy for MLE Runtime.

Every error raised deliberately by the library derives from :class:`MLEError`, so
callers can catch library failures without catching unrelated exceptions.
"""

from __future__ import annotations


class MLEError(Exception):
    """Base class for all MLE Runtime errors."""


class FormatError(MLEError):
    """The artifact is not a valid ``.mle`` file (malformed, truncated, corrupt)."""


class UnsupportedFormatVersionError(FormatError):
    """The artifact uses a format version this reader cannot read."""


class LegacyFormatError(UnsupportedFormatVersionError):
    """The artifact is a 1.x/2.x file. 2.x Python exports embed pickle data and
    are never loaded implicitly; use ``mle migrate --trust-pickle`` on files you trust."""


class IntegrityError(FormatError):
    """A checksum or digest does not match the stored content."""


class SignatureError(MLEError):
    """A signature is missing, malformed, or does not verify against the trusted key."""


class GraphValidationError(MLEError):
    """The computational graph is structurally invalid."""


class UnsupportedModelError(MLEError):
    """The model (or one of its settings) cannot be converted to MLE."""


class UnsupportedOperatorError(MLEError):
    """An operator is not implemented by the requested execution provider."""


class InferenceError(MLEError):
    """Execution failed (shape mismatch, invalid input, resource limit)."""


class ResourceLimitError(MLEError):
    """A configured resource limit would be exceeded."""


class MissingDependencyError(MLEError, ImportError):
    """An optional dependency required for this operation is not installed."""

    def __init__(self, package: str, extra: str | None = None, purpose: str = ""):
        hint = f"pip install mle-runtime[{extra}]" if extra else f"pip install {package}"
        msg = f"'{package}' is required{(' for ' + purpose) if purpose else ''}. Install it with: {hint}"
        super().__init__(msg)
        self.package = package


class NativeRuntimeUnavailableError(MLEError, ImportError):
    """The compiled native extension could not be imported."""
