from __future__ import annotations


class VectroError(Exception):
    pass


class VectroUnsupportedOpError(VectroError, NotImplementedError):
    pass


class VectroTypeError(VectroError, TypeError):
    pass


class VectroShapeError(VectroError, ValueError):
    pass


class VectroScopeError(VectroError, ValueError):
    pass


class VectroCompileError(VectroError, RuntimeError):
    pass


class VectroBoundsError(VectroError, IndexError):
    pass


__all__ = [
    "VectroError",
    "VectroUnsupportedOpError",
    "VectroTypeError",
    "VectroShapeError",
    "VectroScopeError",
    "VectroCompileError",
    "VectroBoundsError",
]
