from __future__ import annotations


class PDGCError(Exception):
    pass


class PDGCUnsupportedOpError(PDGCError, NotImplementedError):
    pass


class PDGCTypeError(PDGCError, TypeError):
    pass


class PDGCShapeError(PDGCError, ValueError):
    pass


class PDGCScopeError(PDGCError, ValueError):
    pass


class PDGCCompileError(PDGCError, RuntimeError):
    pass


class PDGCBoundsError(PDGCError, IndexError):
    pass


__all__ = [
    "PDGCError",
    "PDGCUnsupportedOpError",
    "PDGCTypeError",
    "PDGCShapeError",
    "PDGCScopeError",
    "PDGCCompileError",
    "PDGCBoundsError",
]
