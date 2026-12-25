from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.linalg import solve_triangular

import vectro.frontend.graph_builder

from ...compiler.ir.tensor_ir import (
    CholeskyPayload,
    LuSolvePayload,
    MatmulPayload,
    ScalarOp,
    TensorOp,
    TrsmPayload,
)
from ...exceptions import (
    VectroScopeError,
    VectroShapeError,
    VectroTypeError,
    VectroUnsupportedOpError,
)
from ...typing.dtypes import is_float_dtype
from ...typing.shapes import HybridShape, SymDim
from .elementwise import emit_binary
from .indexing import (
    reduce_sum,
    view_expand_dims,
    view_getitem,
    view_moveaxis,
    view_reshape,
    view_stack,
    view_swapaxes,
)
from .linalg_products import (
    linalg_cross,
    linalg_dot_general,
    linalg_norm,
    linalg_outer,
    linalg_trace,
)

if TYPE_CHECKING:
    from ..graph_builder import GraphBuilder, TracedArray


def _find_traced_builder(*values: Any) -> GraphBuilder | None:
    traced_cls = vectro.frontend.graph_builder.TracedArray
    found: GraphBuilder | None = None
    for val in values:
        if isinstance(val, traced_cls):
            if found is None:
                found = val.builder
            elif val.builder is not found:
                raise VectroScopeError("Arguments belong to different GraphBuilders")
    return found


def _require_static_dim(builder: GraphBuilder, dim: int | SymDim, reason: str) -> int:
    resolved = builder.dims.resolve_dim(dim)
    if isinstance(resolved, SymDim):
        return builder.dims.demote(resolved, reason)
    return resolved


def linalg_matmul(builder: GraphBuilder, a: Any, b: Any, *, out: Any = None) -> TracedArray:
    if out is not None:
        raise VectroUnsupportedOpError("In-place 'out=' is not supported for matmul")
    lhs, rhs = builder.lift2(a, b)
    if not is_float_dtype(lhs.dtype):
        raise VectroTypeError(f"matmul requires float dtype, got {lhs.dtype}")
    sa = builder.dims.resolve_shape(lhs.hybrid_shape)
    sb = builder.dims.resolve_shape(rhs.hybrid_shape)
    if sa.ndim < 1 or sb.ndim < 1:
        raise VectroShapeError("matmul requires operands with at least 1 dimension")
    if sa.ndim == 1 and sb.ndim == 1:
        k = builder.dims.unify(sa.dims[0], sb.dims[0])
        if isinstance(k, SymDim):
            prod_ab = emit_binary(builder, ScalarOp.MUL, lhs, rhs, float_only=True)
            return reduce_sum(builder, prod_ab, axis=0)
        lhs_2d = view_reshape(builder, lhs, (1, k))
        rhs_2d = view_reshape(builder, rhs, (k, 1))
        nid = builder.emit(
            TensorOp.MATMUL,
            (lhs_2d.node_id, rhs_2d.node_id),
            HybridShape((1, 1)),
            lhs.dtype,
            MatmulPayload(),
        )
        return view_reshape(builder, builder.wrap(nid), ())
    if sa.ndim == 1 and sb.ndim >= 2:
        k = builder.dims.unify(sa.dims[0], sb.dims[-2])
        if isinstance(k, SymDim):
            if sb.ndim != 2:
                raise VectroShapeError(f"Cannot contract dynamic axis {k.name} in {sb.dims}")
            lhs_col = view_expand_dims(builder, lhs, 1)
            prod_ab = emit_binary(builder, ScalarOp.MUL, lhs_col, rhs, float_only=True)
            return reduce_sum(builder, prod_ab, axis=0)
        lhs_2d = view_reshape(builder, lhs, (1, k))
        res = linalg_matmul(builder, lhs_2d, rhs)
        res_shape = builder.dims.resolve_shape(res.hybrid_shape)
        return view_reshape(builder, res, res_shape.dims[:-2] + (res_shape.dims[-1],))
    if sa.ndim >= 2 and sb.ndim == 1:
        k = builder.dims.unify(sa.dims[-1], sb.dims[0])
        if isinstance(k, SymDim):
            prod_ab = emit_binary(builder, ScalarOp.MUL, lhs, rhs, float_only=True)
            return reduce_sum(builder, prod_ab, axis=-1)
        rhs_2d = view_reshape(builder, rhs, (k, 1))
        res = linalg_matmul(builder, lhs, rhs_2d)
        res_shape = builder.dims.resolve_shape(res.hybrid_shape)
        return view_reshape(builder, res, res_shape.dims[:-1])
    k = builder.dims.unify(sa.dims[-1], sb.dims[-2])
    sa = builder.dims.resolve_shape(lhs.hybrid_shape)
    sb = builder.dims.resolve_shape(rhs.hybrid_shape)
    if isinstance(k, SymDim):
        if sa.ndim == 2 and sa.dims[0] == 1 and sb.ndim == 2:
            lhs_col = view_reshape(builder, lhs, (k, 1))
            prod_ab = emit_binary(builder, ScalarOp.MUL, lhs_col, rhs, float_only=True)
            return reduce_sum(builder, prod_ab, axis=0, keepdims=True)
        k = _require_static_dim(builder, k, "matmul contracting dimension")
        sa = builder.dims.resolve_shape(lhs.hybrid_shape)
        sb = builder.dims.resolve_shape(rhs.hybrid_shape)
    m = sa.dims[-2]
    n = sb.dims[-1]
    if isinstance(m, SymDim) and sb.ndim == 2:
        lhs_3d = view_reshape(builder, lhs, sa.dims[:-1] + (1, k))
        res_3d = linalg_matmul(builder, lhs_3d, rhs)
        res_shape = builder.dims.resolve_shape(res_3d.hybrid_shape)
        return view_reshape(builder, res_3d, res_shape.dims[:-2] + (res_shape.dims[-1],))
    m_static = _require_static_dim(builder, m, "matmul row dimension")
    n_static = _require_static_dim(builder, n, "matmul column dimension")
    sa = builder.dims.resolve_shape(lhs.hybrid_shape)
    sb = builder.dims.resolve_shape(rhs.hybrid_shape)
    batch_shape = builder.dims.broadcast_shapes(
        HybridShape(sa.dims[:-2]), HybridShape(sb.dims[:-2])
    )
    out_shape = builder.dims.make_hybrid_shape(batch_shape.dims + (m_static, n_static))
    nid = builder.emit(
        TensorOp.MATMUL,
        (lhs.node_id, rhs.node_id),
        out_shape,
        lhs.dtype,
        MatmulPayload(),
    )
    return builder.wrap(nid)


def linalg_cholesky(builder: GraphBuilder, a: Any, *, upper: bool = False) -> TracedArray:
    arr = builder.lift(a)
    if not is_float_dtype(arr.dtype):
        raise VectroTypeError(f"cholesky requires float dtype, got {arr.dtype}")
    shape = builder.dims.resolve_shape(arr.hybrid_shape)
    if shape.ndim < 2:
        raise VectroShapeError("cholesky requires at least 2D array")
    m = _require_static_dim(builder, shape.dims[-2], "cholesky matrix dim")
    n = _require_static_dim(builder, shape.dims[-1], "cholesky matrix dim")
    if m != n or n < 1:
        raise VectroShapeError(f"cholesky requires non-empty square matrix, got ({m}, {n})")
    out_shape = builder.dims.resolve_shape(arr.hybrid_shape)
    nid = builder.emit(
        TensorOp.CHOLESKY,
        (arr.node_id,),
        out_shape,
        arr.dtype,
        CholeskyPayload(),
    )
    res = builder.wrap(nid)
    return view_swapaxes(builder, res, -1, -2) if upper else res


def _validate_linear_solve(
    builder: GraphBuilder, a: Any, b: Any, op_name: str
) -> tuple[TracedArray, TracedArray, HybridShape]:
    lhs, rhs = builder.lift2(a, b)
    if not is_float_dtype(lhs.dtype):
        raise VectroTypeError(f"{op_name} requires float dtype, got {lhs.dtype}")
    sa = builder.dims.resolve_shape(lhs.hybrid_shape)
    sb = builder.dims.resolve_shape(rhs.hybrid_shape)
    if sa.ndim < 2:
        raise VectroShapeError(f"{op_name}: 'a' must be at least 2D")
    if sb.ndim < 1:
        raise VectroShapeError(f"{op_name}: 'b' must be at least 1D")
    m = _require_static_dim(builder, sa.dims[-2], f"{op_name} matrix dim")
    n = _require_static_dim(builder, sa.dims[-1], f"{op_name} matrix dim")
    if m != n or n < 1:
        raise VectroShapeError(f"{op_name}: 'a' last 2 dims must be square, got ({m}, {n})")
    if sb.ndim == 1:
        b_n = builder.dims.unify(sb.dims[0], n)
        if b_n != n:
            raise VectroShapeError(f"{op_name}: RHS length {b_n} != {n}")
        sa = builder.dims.resolve_shape(lhs.hybrid_shape)
        out_shape = builder.dims.make_hybrid_shape(sa.dims[:-2] + (n,))
        return lhs, rhs, out_shape
    b_rows = builder.dims.unify(sb.dims[-2], n)
    if b_rows != n:
        raise VectroShapeError(f"{op_name}: RHS rows {b_rows} != {n}")
    k = _require_static_dim(builder, sb.dims[-1], f"{op_name} RHS cols")
    sa = builder.dims.resolve_shape(lhs.hybrid_shape)
    sb = builder.dims.resolve_shape(rhs.hybrid_shape)
    batch_shape = builder.dims.broadcast_shapes(
        HybridShape(sa.dims[:-2]), HybridShape(sb.dims[:-2])
    )
    out_shape = builder.dims.make_hybrid_shape(batch_shape.dims + (n, k))
    return lhs, rhs, out_shape


def trsm(a: Any, b: Any, *, lower: bool = True, trans: bool = False) -> Any:
    builder = _find_traced_builder(a, b)
    if builder is not None:
        lhs, rhs, out_shape = _validate_linear_solve(builder, a, b, "trsm")
        nid = builder.emit(
            TensorOp.TRSM,
            (lhs.node_id, rhs.node_id),
            out_shape,
            lhs.dtype,
            TrsmPayload(lower=bool(lower), trans=bool(trans)),
        )
        return builder.wrap(nid)
    arr_a = np.asarray(a)
    arr_b = np.asarray(b)
    if arr_a.ndim < 2 or arr_a.shape[-2] != arr_a.shape[-1]:
        raise VectroShapeError("trsm: 'a' must be at least 2D square")
    n = arr_a.shape[-1]
    trans_code = 1 if trans else 0
    if arr_b.ndim == 1:
        if arr_b.shape[0] != n:
            raise VectroShapeError(f"trsm: RHS length {arr_b.shape[0]} != {n}")
        batch = arr_a.shape[:-2]
        if not batch:
            return solve_triangular(arr_a, arr_b, lower=lower, trans=trans_code)
        out = np.empty(batch + (n,), dtype=np.result_type(arr_a.dtype, arr_b.dtype))
        for idx in np.ndindex(batch):
            out[idx] = solve_triangular(arr_a[idx], arr_b, lower=lower, trans=trans_code)
        return out
    if arr_b.ndim < 2 or arr_b.shape[-2] != n:
        raise VectroShapeError(f"trsm: incompatible RHS shape {arr_b.shape} for n={n}")
    k = arr_b.shape[-1]
    batch = np.broadcast_shapes(arr_a.shape[:-2], arr_b.shape[:-2])
    ba = np.broadcast_to(arr_a, batch + (n, n))
    bb = np.broadcast_to(arr_b, batch + (n, k))
    if not batch:
        return solve_triangular(ba, bb, lower=lower, trans=trans_code)
    out = np.empty(batch + (n, k), dtype=np.result_type(arr_a.dtype, arr_b.dtype))
    for idx in np.ndindex(batch):
        out[idx] = solve_triangular(ba[idx], bb[idx], lower=lower, trans=trans_code)
    return out


def linalg_solve(builder: GraphBuilder, a: Any, b: Any) -> TracedArray:
    lhs, rhs, out_shape = _validate_linear_solve(builder, a, b, "solve")
    nid = builder.emit(
        TensorOp.LU_SOLVE,
        (lhs.node_id, rhs.node_id),
        out_shape,
        lhs.dtype,
        LuSolvePayload(),
    )
    return builder.wrap(nid)


def linalg_det(builder: GraphBuilder, a: Any) -> TracedArray:
    arr = builder.lift(a)
    if not is_float_dtype(arr.dtype):
        raise VectroTypeError(f"det requires float dtype, got {arr.dtype}")
    shape = builder.dims.resolve_shape(arr.hybrid_shape)
    if shape.ndim < 2:
        raise VectroShapeError("det requires at least 2D array")
    m = _require_static_dim(builder, shape.dims[-2], "det matrix dim")
    n = _require_static_dim(builder, shape.dims[-1], "det matrix dim")
    if m != n or n < 1:
        raise VectroShapeError(f"det requires non-empty square matrix, got ({m}, {n})")
    if n == 1:
        return view_getitem(builder, arr, (Ellipsis, 0, 0))
    if n == 2:
        a00 = view_getitem(builder, arr, (Ellipsis, 0, 0))
        a01 = view_getitem(builder, arr, (Ellipsis, 0, 1))
        a10 = view_getitem(builder, arr, (Ellipsis, 1, 0))
        a11 = view_getitem(builder, arr, (Ellipsis, 1, 1))
        return a00 * a11 - a01 * a10
    if n == 3:
        e = [[view_getitem(builder, arr, (Ellipsis, i, j)) for j in range(3)] for i in range(3)]
        c0 = e[1][1] * e[2][2] - e[1][2] * e[2][1]
        c1 = e[1][0] * e[2][2] - e[1][2] * e[2][0]
        c2 = e[1][0] * e[2][1] - e[1][1] * e[2][0]
        return e[0][0] * c0 - e[0][1] * c1 + e[0][2] * c2
    mid = n // 2
    a11 = view_getitem(builder, arr, (Ellipsis, slice(0, mid), slice(0, mid)))
    a12 = view_getitem(builder, arr, (Ellipsis, slice(0, mid), slice(mid, n)))
    a21 = view_getitem(builder, arr, (Ellipsis, slice(mid, n), slice(0, mid)))
    a22 = view_getitem(builder, arr, (Ellipsis, slice(mid, n), slice(mid, n)))
    schur = a22 - linalg_matmul(builder, a21, linalg_solve(builder, a11, a12))
    return linalg_det(builder, a11) * linalg_det(builder, schur)


def linalg_inv(builder: GraphBuilder, a: Any) -> TracedArray:
    arr = builder.lift(a)
    if not is_float_dtype(arr.dtype):
        raise VectroTypeError(f"inv requires float dtype, got {arr.dtype}")
    shape = builder.dims.resolve_shape(arr.hybrid_shape)
    if shape.ndim < 2:
        raise VectroShapeError("inv requires at least 2D array")
    m = _require_static_dim(builder, shape.dims[-2], "inv matrix dim")
    n = _require_static_dim(builder, shape.dims[-1], "inv matrix dim")
    if m != n or n < 1:
        raise VectroShapeError(f"inv requires non-empty square matrix, got ({m}, {n})")
    if n == 1:
        return 1.0 / arr
    if n == 2:
        a00 = view_getitem(builder, arr, (Ellipsis, 0, 0))
        a01 = view_getitem(builder, arr, (Ellipsis, 0, 1))
        a10 = view_getitem(builder, arr, (Ellipsis, 1, 0))
        a11 = view_getitem(builder, arr, (Ellipsis, 1, 1))
        adj = view_stack(
            builder,
            [view_stack(builder, [a11, -a01], axis=-1), view_stack(builder, [-a10, a00], axis=-1)],
            axis=-2,
        )
        det = view_expand_dims(builder, view_expand_dims(builder, linalg_det(builder, arr), -1), -1)
        return adj / det
    if n == 3:
        e = [[view_getitem(builder, arr, (Ellipsis, i, j)) for j in range(3)] for i in range(3)]
        rows: list[TracedArray] = []
        for i in range(3):
            cols: list[TracedArray] = []
            for j in range(3):
                r_idx = [r for r in range(3) if r != j]
                c_idx = [c for c in range(3) if c != i]
                minor = (
                    e[r_idx[0]][c_idx[0]] * e[r_idx[1]][c_idx[1]]
                    - e[r_idx[0]][c_idx[1]] * e[r_idx[1]][c_idx[0]]
                )
                cols.append(-minor if (i + j) % 2 == 1 else minor)
            rows.append(view_stack(builder, cols, axis=-1))
        adj = view_stack(builder, rows, axis=-2)
        det = view_expand_dims(builder, view_expand_dims(builder, linalg_det(builder, arr), -1), -1)
        return adj / det
    eye = builder.const(np.eye(n, dtype=arr.dtype))
    return linalg_solve(builder, arr, eye)


def linalg_dot(builder: GraphBuilder, a: Any, b: Any, out: Any = None) -> TracedArray:
    if out is not None:
        raise VectroUnsupportedOpError("In-place 'out=' is not supported for np.dot")
    lhs, rhs = builder.lift2(a, b)
    if lhs.ndim == 0 or rhs.ndim == 0:
        return emit_binary(builder, ScalarOp.MUL, lhs, rhs, numeric_only=True)
    if lhs.ndim <= 2 and rhs.ndim <= 2:
        return linalg_matmul(builder, lhs, rhs)
    if rhs.ndim == 1 or lhs.ndim == 1:
        return linalg_matmul(builder, lhs, rhs)
    return linalg_dot_general(builder, lhs, rhs, linalg_matmul)


def linalg_inner(builder: GraphBuilder, a: Any, b: Any) -> TracedArray:
    lhs, rhs = builder.lift2(a, b)
    if lhs.ndim == 0 or rhs.ndim == 0:
        return emit_binary(builder, ScalarOp.MUL, lhs, rhs, numeric_only=True)
    if lhs.ndim == 1 and rhs.ndim == 1:
        return linalg_matmul(builder, lhs, rhs)
    if rhs.ndim >= 2:
        rhs = view_moveaxis(builder, rhs, -1, -2)
    return linalg_dot(builder, lhs, rhs)


__all__ = [
    "linalg_matmul",
    "linalg_cholesky",
    "trsm",
    "linalg_solve",
    "linalg_det",
    "linalg_inv",
    "linalg_norm",
    "linalg_trace",
    "linalg_cross",
    "linalg_dot",
    "linalg_outer",
    "linalg_inner",
]
