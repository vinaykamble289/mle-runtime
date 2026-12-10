"""Tensor data types and their on-disk codes (MLE format v3, section 'Data types')."""

from __future__ import annotations

from enum import IntEnum

import numpy as np

from .errors import FormatError


class DType(IntEnum):
    FLOAT32 = 1
    FLOAT64 = 2
    FLOAT16 = 3
    BFLOAT16 = 4
    INT8 = 5
    UINT8 = 6
    INT16 = 7
    INT32 = 8
    INT64 = 9
    BOOL = 10

    @property
    def itemsize(self) -> int:
        return _ITEMSIZE[self]

    @property
    def numpy(self) -> np.dtype:
        if self is DType.BFLOAT16:
            raise FormatError("bfloat16 has no NumPy dtype; it is stored as raw uint16 data")
        return np.dtype(_TO_NUMPY[self])

    @classmethod
    def from_numpy(cls, dtype) -> "DType":
        dt = np.dtype(dtype)
        for k, v in _TO_NUMPY.items():
            if np.dtype(v) == dt:
                return k
        raise FormatError(f"NumPy dtype {dt} has no MLE equivalent")

    @classmethod
    def parse(cls, value) -> "DType":
        if isinstance(value, DType):
            return value
        if isinstance(value, str):
            try:
                return cls[value.upper()]
            except KeyError:
                pass
            return cls.from_numpy(value)
        return cls(int(value))


_ITEMSIZE = {
    DType.FLOAT32: 4, DType.FLOAT64: 8, DType.FLOAT16: 2, DType.BFLOAT16: 2,
    DType.INT8: 1, DType.UINT8: 1, DType.INT16: 2, DType.INT32: 4, DType.INT64: 8, DType.BOOL: 1,
}
_TO_NUMPY = {
    DType.FLOAT32: "<f4", DType.FLOAT64: "<f8", DType.FLOAT16: "<f2", DType.INT8: "i1",
    DType.UINT8: "u1", DType.INT16: "<i2", DType.INT32: "<i4", DType.INT64: "<i8", DType.BOOL: "?",
}


def c_contiguous(a, dtype=None) -> np.ndarray:
    """C-contiguous array with the same rank (``np.ascontiguousarray`` turns 0-d into 1-d)."""
    return np.require(a if dtype is None else np.asarray(a, dtype=dtype), requirements="C")
