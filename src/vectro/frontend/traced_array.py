from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np

from ..compiler.ir.tensor_ir import ScalarOp
from ..exceptions import VectroShapeError, VectroTypeError, VectroUnsupportedOpError
from ..typing.dtypes import is_bool_dtype, validate_dtype
from ..typing.pytree import tree_flatten
from ..typing.shapes import HybridShape, SymDim
from .ops.dispatch import dispatch_array_function
from .ops.elementwise import (
    dispatch_ufunc,
    emit_binary,
    emit_clip,
    emit_comparison,
    emit_floor_divide,
    emit_remainder,
    emit_unary,
)
from .ops.indexing import (
    emit_add_at,
    reduce_max,
    reduce_mean,
    reduce_min,
    reduce_sum,
    view_getitem,
    view_reshape,
    view_squeeze,
    view_swapaxes,
    view_transpose,
)
from .ops.linalg import linalg_dot, linalg_matmul

if TYPE_CHECKING:
    from .graph_builder import GraphBuilder


class TracedArray:
    __array_priority__ = 1000.0

    def __init__(
        self,
        builder: GraphBuilder,
        node_id: int,
        hybrid_shape: HybridShape,
        dtype: np.dtype,
        *,
        weak: bool = False,
    ) -> None:
        self.builder: GraphBuilder = builder
        self.node_id: int = node_id
        self.hybrid_shape: HybridShape = hybrid_shape
        self.dtype: np.dtype = validate_dtype(dtype)
        self.weak: bool = bool(weak)

    @property
    def ndim(self) -> int:
        return self.hybrid_shape.ndim

    @property
    def shape(self) -> tuple[int | SymDim, ...]:
        return self.builder.dims.resolve_shape(self.hybrid_shape).dims

    @property
    def size(self) -> int:
        resolved = self.builder.dims.resolve_shape(self.hybrid_shape)
        if not resolved.is_static:
            raise VectroShapeError(
                f"Cannot obtain static integer .size for dynamic shape {resolved.dims}"
            )
        return prod(resolved.inner_shape)

    @property
    def T(self) -> TracedArray:
        return view_transpose(self.builder, self, None)

    @property
    def mT(self) -> TracedArray:
        if self.ndim < 2:
            raise VectroShapeError(f".mT requires array with ndim >= 2, got ndim={self.ndim}")
        return view_swapaxes(self.builder, self, -1, -2)

    def __array__(self, dtype: Any = None, copy: Any = None) -> NoReturn:
        raise VectroTypeError("Cannot convert TracedArray to concrete numpy.ndarray during tracing")

    def __bool__(self) -> NoReturn:
        raise TypeError(
            "The truth value of a TracedArray is ambiguous; use vectro.cond or np.where"
        )

    def __int__(self) -> NoReturn:
        raise TypeError("Cannot convert TracedArray to Python int during tracing")

    def __float__(self) -> NoReturn:
        raise TypeError("Cannot convert TracedArray to Python float during tracing")

    def __index__(self) -> NoReturn:
        raise TypeError("Cannot use TracedArray as Python __index__ during tracing")

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("len() of unsized object")
        d0 = self.shape[0]
        if isinstance(d0, SymDim):
            return self.builder.dims.demote(d0, "len() requires static leading dimension")
        return d0

    def __getitem__(self, key: Any) -> TracedArray:
        items = key if isinstance(key, tuple) else (key,)
        target = self.builder.resolve_builder(*items)
        return view_getitem(target, self, key)

    def __setitem__(self, key: Any, value: Any) -> NoReturn:
        raise VectroUnsupportedOpError(
            "In-place item assignment is not supported on TracedArray; use scatter_add"
        )

    def astype(self, dtype: Any, copy: bool = True) -> TracedArray:
        return self.builder.cast(self, dtype)

    def copy(self) -> TracedArray:
        return self

    def reshape(self, *shape: Any) -> TracedArray:
        target = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        return view_reshape(self.builder, self, target)

    def flatten(self) -> TracedArray:
        return view_reshape(self.builder, self, (-1,))

    def ravel(self) -> TracedArray:
        return view_reshape(self.builder, self, (-1,))

    def transpose(self, *axes: Any) -> TracedArray:
        if not axes or (len(axes) == 1 and axes[0] is None):
            return view_transpose(self.builder, self, None)
        perm = axes[0] if len(axes) == 1 and isinstance(axes[0], (tuple, list)) else axes
        return view_transpose(self.builder, self, perm)

    def swapaxes(self, axis1: int, axis2: int) -> TracedArray:
        return view_swapaxes(self.builder, self, axis1, axis2)

    def squeeze(self, axis: Any = None) -> TracedArray:
        return view_squeeze(self.builder, self, axis=axis)

    def sum(self, axis: Any = None, dtype: Any = None, keepdims: bool = False) -> TracedArray:
        return reduce_sum(self.builder, self, axis=axis, dtype=dtype, keepdims=keepdims)

    def mean(self, axis: Any = None, dtype: Any = None, keepdims: bool = False) -> TracedArray:
        return reduce_mean(self.builder, self, axis=axis, dtype=dtype, keepdims=keepdims)

    def max(self, axis: Any = None, keepdims: bool = False) -> TracedArray:
        return reduce_max(self.builder, self, axis=axis, keepdims=keepdims)

    def min(self, axis: Any = None, keepdims: bool = False) -> TracedArray:
        return reduce_min(self.builder, self, axis=axis, keepdims=keepdims)

    def clip(self, min: Any = None, max: Any = None) -> TracedArray:
        return emit_clip(self.builder.resolve_builder(min, max), self, min, max)

    def dot(self, b: Any, out: Any = None) -> TracedArray:
        return linalg_dot(self.builder.resolve_builder(b), self, b, out=out)

    def __neg__(self) -> TracedArray:
        return emit_unary(self.builder, ScalarOp.NEG, self, numeric_only=True)

    def __pos__(self) -> TracedArray:
        if is_bool_dtype(self.dtype):
            raise VectroTypeError("Unary '+' requires numeric dtype, got bool")
        return self

    def __abs__(self) -> TracedArray:
        return emit_unary(self.builder, ScalarOp.ABS, self, numeric_only=True)

    def __invert__(self) -> TracedArray:
        return emit_unary(self.builder, ScalarOp.NOT, self, bool_only=True)

    def __add__(self, other: Any) -> TracedArray:
        return emit_binary(
            self.builder.resolve_builder(other), ScalarOp.ADD, self, other, numeric_only=True
        )

    def __radd__(self, other: Any) -> TracedArray:
        return emit_binary(
            self.builder.resolve_builder(other), ScalarOp.ADD, other, self, numeric_only=True
        )

    def __sub__(self, other: Any) -> TracedArray:
        return emit_binary(
            self.builder.resolve_builder(other), ScalarOp.SUB, self, other, numeric_only=True
        )

    def __rsub__(self, other: Any) -> TracedArray:
        return emit_binary(
            self.builder.resolve_builder(other), ScalarOp.SUB, other, self, numeric_only=True
        )

    def __mul__(self, other: Any) -> TracedArray:
        return emit_binary(
            self.builder.resolve_builder(other), ScalarOp.MUL, self, other, numeric_only=True
        )

    def __rmul__(self, other: Any) -> TracedArray:
        return emit_binary(
            self.builder.resolve_builder(other), ScalarOp.MUL, other, self, numeric_only=True
        )

    def __truediv__(self, other: Any) -> TracedArray:
        return emit_binary(
            self.builder.resolve_builder(other),
            ScalarOp.DIV,
            self,
            other,
            promote_int_to_float=True,
        )

    def __rtruediv__(self, other: Any) -> TracedArray:
        return emit_binary(
            self.builder.resolve_builder(other),
            ScalarOp.DIV,
            other,
            self,
            promote_int_to_float=True,
        )

    def __floordiv__(self, other: Any) -> TracedArray:
        return emit_floor_divide(self.builder.resolve_builder(other), self, other)

    def __rfloordiv__(self, other: Any) -> TracedArray:
        return emit_floor_divide(self.builder.resolve_builder(other), other, self)

    def __pow__(self, other: Any) -> TracedArray:
        return emit_binary(
            self.builder.resolve_builder(other), ScalarOp.POW, self, other, numeric_only=True
        )

    def __rpow__(self, other: Any) -> TracedArray:
        return emit_binary(
            self.builder.resolve_builder(other), ScalarOp.POW, other, self, numeric_only=True
        )

    def __mod__(self, other: Any) -> TracedArray:
        return emit_remainder(self.builder.resolve_builder(other), self, other)

    def __rmod__(self, other: Any) -> TracedArray:
        return emit_remainder(self.builder.resolve_builder(other), other, self)

    def __matmul__(self, other: Any) -> TracedArray:
        return linalg_matmul(self.builder.resolve_builder(other), self, other)

    def __rmatmul__(self, other: Any) -> TracedArray:
        return linalg_matmul(self.builder.resolve_builder(other), other, self)

    def __lt__(self, other: Any) -> TracedArray:
        return emit_comparison(self.builder.resolve_builder(other), ScalarOp.LT, self, other)

    def __le__(self, other: Any) -> TracedArray:
        return emit_comparison(self.builder.resolve_builder(other), ScalarOp.LE, self, other)

    def __gt__(self, other: Any) -> TracedArray:
        return emit_comparison(self.builder.resolve_builder(other), ScalarOp.GT, self, other)

    def __ge__(self, other: Any) -> TracedArray:
        return emit_comparison(self.builder.resolve_builder(other), ScalarOp.GE, self, other)

    def __eq__(self, other: Any) -> Any:
        return emit_comparison(
            self.builder.resolve_builder(other), ScalarOp.EQ, self, other, allow_bool=True
        )

    def __ne__(self, other: Any) -> Any:
        return emit_comparison(
            self.builder.resolve_builder(other), ScalarOp.NE, self, other, allow_bool=True
        )

    def __and__(self, other: Any) -> TracedArray:
        return emit_binary(
            self.builder.resolve_builder(other), ScalarOp.AND, self, other, bool_only=True
        )

    def __rand__(self, other: Any) -> TracedArray:
        return emit_binary(
            self.builder.resolve_builder(other), ScalarOp.AND, other, self, bool_only=True
        )

    def __or__(self, other: Any) -> TracedArray:
        return emit_binary(
            self.builder.resolve_builder(other), ScalarOp.OR, self, other, bool_only=True
        )

    def __ror__(self, other: Any) -> TracedArray:
        return emit_binary(
            self.builder.resolve_builder(other), ScalarOp.OR, other, self, bool_only=True
        )

    def __array_ufunc__(
        self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any
    ) -> Any:
        target = self.builder.resolve_builder(*inputs)
        if method == "__call__":
            if ufunc is np.matmul:
                out = kwargs.pop("out", None)
                if kwargs:
                    raise VectroUnsupportedOpError(f"Unsupported kwargs for np.matmul: {kwargs}")
                return linalg_matmul(target, inputs[0], inputs[1], out=out)
            return dispatch_ufunc(target, ufunc, inputs, kwargs)
        if method == "at" and ufunc is np.add:
            if kwargs:
                raise VectroUnsupportedOpError(f"Unsupported kwargs for np.add.at: {kwargs}")
            if len(inputs) != 3:
                raise TypeError("np.add.at expects 3 arguments (a, indices, b)")
            return emit_add_at(target, inputs[0], inputs[1], inputs[2])
        raise VectroUnsupportedOpError(f"Unsupported ufunc method {ufunc.__name__}.{method}")

    def __array_function__(
        self, func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        leaves, _ = tree_flatten((args, kwargs))
        target = self.builder.resolve_builder(*leaves)
        return dispatch_array_function(target, func, args, kwargs)


__all__ = ["TracedArray"]
