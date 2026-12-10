"""Access to the compiled native provider (``mle_runtime._core``)."""

from __future__ import annotations

from typing import Optional

from . import errors as E

_CODE_TO_ERROR = {
    1: E.FormatError, 2: E.IntegrityError, 3: E.UnsupportedFormatVersionError, 4: E.GraphValidationError,
    5: E.UnsupportedOperatorError, 6: E.InferenceError, 7: E.ResourceLimitError, 8: E.MLEError,
    9: E.InferenceError, 10: E.MLEError,
}


def make_error(code: int, message: str) -> Exception:
    """Called by the native module to translate ``mle::Error`` into Python exceptions."""
    if code == 8:
        return OSError(message)
    return _CODE_TO_ERROR.get(code, E.MLEError)(message)


_core = None
_import_error: Optional[BaseException] = None


def core():
    """Return the native module or raise NativeRuntimeUnavailableError."""
    global _core, _import_error
    if _core is not None:
        return _core
    if _import_error is None:
        try:
            from . import _core as mod  # type: ignore[attr-defined]
            _core = mod
            return mod
        except ImportError as e:  # pragma: no cover - depends on build
            _import_error = e
    raise E.NativeRuntimeUnavailableError(
        f"the native CPU provider is not available ({_import_error}). Reinstall a binary wheel of "
        "mle-runtime for this platform, or use provider='reference' explicitly.")


def available() -> bool:
    try:
        core()
        return True
    except E.NativeRuntimeUnavailableError:
        return False


def import_error() -> Optional[str]:
    """The reason the native module could not be imported, or None if it is available."""
    return None if available() else str(_import_error)
