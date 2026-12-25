from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from ...exceptions import VectroShapeError, VectroUnsupportedOpError
from .elementwise import emit_broadcast_to, emit_clip, emit_like, emit_where
from .indexing import (
    emit_gather,
    reduce_max,
    reduce_mean,
    reduce_min,
    reduce_sum,
    view_atleast_1d,
    view_atleast_2d,
    view_column_stack,
    view_concat,
    view_expand_dims,
    view_hstack,
    view_moveaxis,
    view_reshape,
    view_squeeze,
    view_stack,
    view_swapaxes,
    view_transpose,
    view_vstack,
)
from .linalg import (
    linalg_cholesky,
    linalg_cross,
    linalg_det,
    linalg_dot,
    linalg_inner,
    linalg_inv,
    linalg_matmul,
    linalg_norm,
    linalg_outer,
    linalg_solve,
    linalg_trace,
)

if TYPE_CHECKING:
    from ..graph_builder import GraphBuilder, TracedArray


def _reject_kw_and_call(ok: bool, desc: str, fn: Callable[[], Any]) -> Any:
    if not ok:
        raise VectroUnsupportedOpError(f"Unsupported argument in {desc}")
    return fn()


def _matrix_transpose(builder: GraphBuilder, x: Any) -> TracedArray:
    arr = builder.lift(x)
    if arr.ndim < 2:
        raise VectroShapeError(f"matrix_transpose requires ndim >= 2, got ndim={arr.ndim}")
    return view_swapaxes(builder, arr, -1, -2)


def _dispatch_take(
    builder: GraphBuilder,
    a: Any,
    indices: Any,
    *,
    axis: Any = None,
    out: Any = None,
    mode: str = "raise",
) -> TracedArray:
    if out is not None or mode != "raise":
        raise VectroUnsupportedOpError("Unsupported out=/mode= in np.take")
    arr = builder.lift(a)
    if axis is None:
        if arr.ndim != 1:
            raise VectroUnsupportedOpError("np.take with axis=None only supported for 1D arrays")
        return emit_gather(builder, arr, indices)
    if int(axis) != 0:
        raise VectroUnsupportedOpError("np.take only supports axis=0")
    return emit_gather(builder, arr, indices)


def dispatch_array_function(
    builder: GraphBuilder,
    func: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    b = builder
    for bad_kw in ("out", "where", "initial"):
        if kwargs.get(bad_kw) is not None and func not in (
            np.clip,
            np.matmul,
            np.dot,
            np.outer,
            np.trace,
        ):
            raise VectroUnsupportedOpError(
                f"Unsupported keyword argument '{bad_kw}=' for {func.__name__}"
            )
    dispatch: dict[Any, Callable[..., Any]] = {
        np.where: lambda *a, **kw: emit_where(b, *a, **kw),
        np.clip: lambda *a, **kw: emit_clip(b, *a, **kw),
        np.zeros_like: lambda a, dtype=None, order="K", subok=True, shape=None: emit_like(
            b, a, 0, dtype=dtype, shape=shape
        ),
        np.ones_like: lambda a, dtype=None, order="K", subok=True, shape=None: emit_like(
            b, a, 1, dtype=dtype, shape=shape
        ),
        np.full_like: lambda a, fill_value, dtype=None, order="K", subok=True, shape=None: (
            emit_like(b, a, fill_value, dtype=dtype, shape=shape)
        ),
        np.broadcast_to: lambda array, shape, subok=False: emit_broadcast_to(b, array, shape),
        np.copy: lambda a, order="K", subok=False: b.lift(a),
        np.reshape: lambda a, newshape=None, order="C", **kw: view_reshape(
            b, b.lift(a), kw["shape"] if "shape" in kw else newshape
        ),
        np.ravel: lambda a, order="C": view_reshape(b, b.lift(a), (-1,)),
        np.transpose: lambda a, axes=None: view_transpose(b, b.lift(a), axes=axes),
        np.swapaxes: lambda a, axis1, axis2: view_swapaxes(b, b.lift(a), axis1, axis2),
        np.moveaxis: lambda a, source, destination: view_moveaxis(
            b, b.lift(a), source, destination
        ),
        np.squeeze: lambda a, axis=None: view_squeeze(b, b.lift(a), axis=axis),
        np.expand_dims: lambda a, axis: view_expand_dims(b, b.lift(a), axis),
        np.concatenate: lambda arrays, axis=0, out=None, dtype=None, casting="same_kind": (
            _reject_kw_and_call(
                out is None and dtype is None,
                "np.concatenate out=/dtype=",
                lambda: view_concat(b, arrays, axis=axis, stack=False),
            )
        ),
        np.stack: lambda arrays, axis=0, out=None, dtype=None, casting="same_kind": (
            _reject_kw_and_call(
                out is None and dtype is None,
                "np.stack out=/dtype=",
                lambda: view_stack(b, arrays, axis=axis),
            )
        ),
        np.hstack: lambda tup, dtype=None, casting="same_kind": _reject_kw_and_call(
            dtype is None, "np.hstack dtype=", lambda: view_hstack(b, tup)
        ),
        np.vstack: lambda tup, dtype=None, casting="same_kind": _reject_kw_and_call(
            dtype is None, "np.vstack dtype=", lambda: view_vstack(b, tup)
        ),
        np.column_stack: lambda tup: view_column_stack(b, tup),
        np.atleast_1d: lambda *arys: view_atleast_1d(b, *arys),
        np.atleast_2d: lambda *arys: view_atleast_2d(b, *arys),
        np.take: lambda a, indices, axis=None, out=None, mode="raise": _dispatch_take(
            b, a, indices, axis=axis, out=out, mode=mode
        ),
        np.sum: lambda a, axis=None, dtype=None, out=None, keepdims=False, **kw: reduce_sum(
            b, a, axis=axis, dtype=dtype, keepdims=keepdims
        ),
        np.mean: lambda a, axis=None, dtype=None, out=None, keepdims=False, **kw: reduce_mean(
            b, a, axis=axis, dtype=dtype, keepdims=keepdims
        ),
        np.max: lambda a, axis=None, out=None, keepdims=False, **kw: reduce_max(
            b, a, axis=axis, keepdims=keepdims
        ),
        np.amax: lambda a, axis=None, out=None, keepdims=False, **kw: reduce_max(
            b, a, axis=axis, keepdims=keepdims
        ),
        np.min: lambda a, axis=None, out=None, keepdims=False, **kw: reduce_min(
            b, a, axis=axis, keepdims=keepdims
        ),
        np.amin: lambda a, axis=None, out=None, keepdims=False, **kw: reduce_min(
            b, a, axis=axis, keepdims=keepdims
        ),
        np.matmul: lambda x1, x2, out=None, **kw: linalg_matmul(b, x1, x2, out=out),
        np.dot: lambda a, b_rhs, out=None: linalg_dot(b, a, b_rhs, out=out),
        np.outer: lambda a, b_rhs, out=None: linalg_outer(b, a, b_rhs, out=out),
        np.inner: lambda a, b_rhs: linalg_inner(b, a, b_rhs),
        np.cross: lambda a, b_rhs, axisa=-1, axisb=-1, axisc=-1, axis=None: linalg_cross(
            b, a, b_rhs, axisa=axisa, axisb=axisb, axisc=axisc, axis=axis
        ),
        np.trace: lambda a, offset=0, axis1=0, axis2=1, dtype=None, out=None: linalg_trace(
            b, a, offset=offset, axis1=axis1, axis2=axis2, dtype=dtype, out=out
        ),
        np.linalg.norm: lambda x, ord=None, axis=None, keepdims=False: linalg_norm(
            b, x, ord=ord, axis=axis, keepdims=keepdims
        ),
        np.linalg.cholesky: lambda a, **kw: linalg_cholesky(
            b, a, upper=bool(kw.get("upper", False))
        ),
        np.linalg.solve: lambda a, b_rhs: linalg_solve(b, a, b_rhs),
        np.linalg.inv: lambda a: linalg_inv(b, a),
        np.linalg.det: lambda a: linalg_det(b, a),
    }
    np_mt = getattr(np, "matrix_transpose", None)
    if np_mt is not None:
        dispatch[np_mt] = lambda x: _matrix_transpose(b, x)
    linalg_mt = getattr(np.linalg, "matrix_transpose", None)
    if linalg_mt is not None:
        dispatch[linalg_mt] = lambda x: _matrix_transpose(b, x)
    np_astype = getattr(np, "astype", None)
    if np_astype is not None:
        dispatch[np_astype] = lambda x, dtype, copy=True: b.cast(x, dtype)
    handler = dispatch.get(func)
    if handler is None:
        raise VectroUnsupportedOpError(
            f"Unsupported NumPy function: {func.__module__}.{func.__qualname__}"
        )
    return handler(*args, **kwargs)


__all__ = ["dispatch_array_function"]
