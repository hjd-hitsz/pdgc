from __future__ import annotations

import numpy as np

from ...exceptions import PDGCShapeError
from ...typing.shapes import HybridShape, broadcast_hybrid_shapes
from ..ir.tensor_ir import MatmulPayload, ScalarOp, TensorNode, TrsmPayload
from ._graph_ops import GraphEmitter
from ._shape_ops import reduce_to_shape, transpose_last2


def _classify_matmul(
    a_shape: HybridShape,
    b_shape: HybridShape,
    y_shape: HybridShape,
    trans_a: bool = False,
    trans_b: bool = False,
) -> tuple[str, int]:
    a_dims = a_shape.dims
    b_dims = b_shape.dims
    y_dims = y_shape.dims
    if (
        len(a_dims) >= 2
        and len(b_dims) >= 2
        and len(y_dims) >= 2
        and isinstance(a_dims[-2], int)
        and isinstance(a_dims[-1], int)
        and isinstance(b_dims[-2], int)
        and isinstance(b_dims[-1], int)
    ):
        a_m, a_k = (a_dims[-1], a_dims[-2]) if trans_a else (a_dims[-2], a_dims[-1])
        b_k, b_n = (b_dims[-1], b_dims[-2]) if trans_b else (b_dims[-2], b_dims[-1])
        if (
            a_k == b_k
            and y_dims[-2] == a_m
            and y_dims[-1] == b_n
            and broadcast_hybrid_shapes(HybridShape(a_dims[:-2]), HybridShape(b_dims[:-2])).dims
            == y_dims[:-2]
        ):
            return "mm", len(y_dims) - 2
    if (
        not trans_b
        and len(a_dims) >= 2
        and len(b_dims) >= 1
        and len(y_dims) >= 1
        and isinstance(a_dims[-2], int)
        and isinstance(a_dims[-1], int)
        and isinstance(b_dims[-1], int)
    ):
        a_m, a_k = (a_dims[-1], a_dims[-2]) if trans_a else (a_dims[-2], a_dims[-1])
        if (
            a_k == b_dims[-1]
            and y_dims[-1] == a_m
            and broadcast_hybrid_shapes(HybridShape(a_dims[:-2]), HybridShape(b_dims[:-1])).dims
            == y_dims[:-1]
        ):
            return "mv", len(y_dims) - 1
    if (
        not trans_a
        and len(a_dims) >= 1
        and len(b_dims) >= 2
        and len(y_dims) >= 1
        and isinstance(a_dims[-1], int)
        and isinstance(b_dims[-2], int)
        and isinstance(b_dims[-1], int)
    ):
        b_k, b_n = (b_dims[-1], b_dims[-2]) if trans_b else (b_dims[-2], b_dims[-1])
        if (
            a_dims[-1] == b_k
            and y_dims[-1] == b_n
            and broadcast_hybrid_shapes(HybridShape(a_dims[:-1]), HybridShape(b_dims[:-2])).dims
            == y_dims[:-1]
        ):
            return "vm", len(y_dims) - 1
    if (
        not trans_a
        and not trans_b
        and len(a_dims) >= 1
        and len(b_dims) >= 1
        and isinstance(a_dims[-1], int)
        and isinstance(b_dims[-1], int)
        and a_dims[-1] == b_dims[-1]
        and broadcast_hybrid_shapes(HybridShape(a_dims[:-1]), HybridShape(b_dims[:-1])).dims
        == y_dims
    ):
        return "vv", len(y_dims)
    raise PDGCShapeError(f"Invalid MATMUL shapes: {a_dims} @ {b_dims} -> {y_dims}")


def is_rhs_2d(a_shape: HybridShape, b_shape: HybridShape, y_shape: HybridShape) -> bool:
    n = a_shape.dims[-1]
    return (
        b_shape.ndim >= 2
        and y_shape.ndim >= 2
        and b_shape.dims[-2] == n
        and y_shape.dims[-2] == n
        and y_shape.dims[-1] == b_shape.dims[-1]
        and y_shape.ndim == max(a_shape.ndim, b_shape.ndim)
    )


def emit_matmul_vjp(
    em: GraphEmitter,
    node: TensorNode,
    dy: int,
    active: set[int],
) -> tuple[int | None, int | None]:
    payload = node.payload
    assert isinstance(payload, MatmulPayload)
    trans_a, trans_b = payload.trans_a, payload.trans_b
    a_id, b_id = node.args
    a_node = em.node(a_id)
    b_node = em.node(b_id)
    kind, bc_len = _classify_matmul(a_node.shape, b_node.shape, node.shape, trans_a, trans_b)
    bc = node.shape.dims[:bc_len]

    da: int | None = None
    db: int | None = None

    if kind == "mm":
        if trans_a:
            k, m = a_node.shape.inner_shape[-2], a_node.shape.inner_shape[-1]
        else:
            m, k = a_node.shape.inner_shape[-2], a_node.shape.inner_shape[-1]
        n = b_node.shape.inner_shape[-2] if trans_b else b_node.shape.inner_shape[-1]
        if a_id in active:
            if trans_a:
                raw_da = em.matmul(
                    b_id, dy, HybridShape((*bc, k, m)), trans_a=trans_b, trans_b=True
                )
            else:
                raw_da = em.matmul(
                    dy, b_id, HybridShape((*bc, m, k)), trans_a=False, trans_b=not trans_b
                )
            da = reduce_to_shape(em, raw_da, a_node.shape)
        if b_id in active:
            if trans_b:
                raw_db = em.matmul(
                    dy, a_id, HybridShape((*bc, n, k)), trans_a=True, trans_b=trans_a
                )
            else:
                raw_db = em.matmul(
                    a_id, dy, HybridShape((*bc, k, n)), trans_a=not trans_a, trans_b=False
                )
            db = reduce_to_shape(em, raw_db, b_node.shape)
        return (da, db)

    if kind == "mv":
        if trans_a:
            k, m = a_node.shape.inner_shape[-2], a_node.shape.inner_shape[-1]
        else:
            m, k = a_node.shape.inner_shape[-2], a_node.shape.inner_shape[-1]
        dy_col = em.reshape_inner(dy, HybridShape((*bc, m, 1)))
        if a_id in active:
            if trans_a:
                outer_shape = HybridShape((*bc, k, m))
                b_col = em.reshape_inner(b_id, HybridShape((*b_node.shape.dims[:-1], k, 1)))
                dy_row = em.reshape_inner(dy, HybridShape((*bc, 1, m)))
                raw_da = em.elem(
                    ScalarOp.MUL,
                    (em.broadcast(b_col, outer_shape), em.broadcast(dy_row, outer_shape)),
                )
            else:
                outer_shape = HybridShape((*bc, m, k))
                b_row = em.reshape_inner(b_id, HybridShape((*b_node.shape.dims[:-1], 1, k)))
                raw_da = em.elem(
                    ScalarOp.MUL,
                    (em.broadcast(dy_col, outer_shape), em.broadcast(b_row, outer_shape)),
                )
            da = reduce_to_shape(em, raw_da, a_node.shape)
        if b_id in active:
            raw_db_col = em.matmul(
                a_id, dy_col, HybridShape((*bc, k, 1)), trans_a=not trans_a, trans_b=False
            )
            raw_db = em.reshape_inner(raw_db_col, HybridShape((*bc, k)))
            db = reduce_to_shape(em, raw_db, b_node.shape)
        return (da, db)

    if kind == "vm":
        k = a_node.shape.inner_shape[-1]
        n = b_node.shape.inner_shape[-2] if trans_b else b_node.shape.inner_shape[-1]
        if a_id in active:
            dy_col = em.reshape_inner(dy, HybridShape((*bc, n, 1)))
            raw_da_col = em.matmul(
                b_id, dy_col, HybridShape((*bc, k, 1)), trans_a=trans_b, trans_b=False
            )
            raw_da = em.reshape_inner(raw_da_col, HybridShape((*bc, k)))
            da = reduce_to_shape(em, raw_da, a_node.shape)
        if b_id in active:
            if trans_b:
                outer_shape = HybridShape((*bc, n, k))
                dy_col = em.reshape_inner(dy, HybridShape((*bc, n, 1)))
                a_row = em.reshape_inner(a_id, HybridShape((*a_node.shape.dims[:-1], 1, k)))
                raw_db = em.elem(
                    ScalarOp.MUL,
                    (em.broadcast(dy_col, outer_shape), em.broadcast(a_row, outer_shape)),
                )
            else:
                outer_shape = HybridShape((*bc, k, n))
                a_col = em.reshape_inner(a_id, HybridShape((*a_node.shape.dims[:-1], k, 1)))
                dy_row = em.reshape_inner(dy, HybridShape((*bc, 1, n)))
                raw_db = em.elem(
                    ScalarOp.MUL,
                    (em.broadcast(a_col, outer_shape), em.broadcast(dy_row, outer_shape)),
                )
            db = reduce_to_shape(em, raw_db, b_node.shape)
        return (da, db)

    k = a_node.shape.inner_shape[-1]
    vec_shape = HybridShape((*bc, k))
    dy_exp = em.broadcast(em.reshape_inner(dy, HybridShape((*bc, 1))), vec_shape)
    if a_id in active:
        raw_da = em.elem(ScalarOp.MUL, (dy_exp, em.broadcast(b_id, vec_shape)))
        da = reduce_to_shape(em, raw_da, a_node.shape)
    if b_id in active:
        raw_db = em.elem(ScalarOp.MUL, (dy_exp, em.broadcast(a_id, vec_shape)))
        db = reduce_to_shape(em, raw_db, b_node.shape)
    return (da, db)


def emit_cholesky_vjp(
    em: GraphEmitter,
    node: TensorNode,
    dy: int,
    active: set[int],
) -> tuple[int | None]:
    a_id = node.args[0]
    if a_id not in active:
        return (None,)
    l_id = node.id
    shape = node.shape
    dtype = node.dtype
    n = shape.inner_shape[-1]
    phi_arr = np.tril(np.ones((n, n), dtype=dtype), -1) + np.asarray(0.5, dtype=dtype) * np.eye(
        n, dtype=dtype
    )
    phi_mask = em.broadcast(em.const_value(phi_arr, HybridShape((n, n)), dtype), shape)
    half = em.const_fill(0.5, shape, dtype)
    p_id = em.matmul(transpose_last2(em, l_id), dy, shape)
    s_id = em.elem(ScalarOp.MUL, (p_id, phi_mask))
    s_sym = em.elem(
        ScalarOp.MUL, (half, em.elem(ScalarOp.ADD, (s_id, transpose_last2(em, s_id))))
    )
    y_id = em.trsm(l_id, s_sym, shape, lower=True, trans=True)
    z_id = em.trsm(l_id, transpose_last2(em, y_id), shape, lower=True, trans=True)
    da = em.elem(ScalarOp.MUL, (half, em.elem(ScalarOp.ADD, (z_id, transpose_last2(em, z_id)))))
    return (da,)


def emit_trsm_vjp(
    em: GraphEmitter,
    node: TensorNode,
    dy: int,
    active: set[int],
) -> tuple[int | None, int | None]:
    payload = node.payload
    assert isinstance(payload, TrsmPayload)
    a_id, b_id = node.args
    a_node = em.node(a_id)
    b_node = em.node(b_id)
    if a_id not in active and b_id not in active:
        return (None, None)
    x_id = node.id
    dtype = node.dtype
    rhs_2d = is_rhs_2d(a_node.shape, b_node.shape, node.shape)
    g_id = em.trsm(a_id, dy, node.shape, lower=payload.lower, trans=not payload.trans)
    db = reduce_to_shape(em, g_id, b_node.shape) if b_id in active else None
    da: int | None = None
    if a_id in active:
        n = a_node.shape.inner_shape[-1]
        bc = node.shape.dims[:-2] if rhs_2d else node.shape.dims[:-1]
        mat_shape = HybridShape((*bc, n, n))
        if rhs_2d:
            if payload.trans:
                prod_id = em.matmul(x_id, transpose_last2(em, g_id), mat_shape)
            else:
                prod_id = em.matmul(g_id, transpose_last2(em, x_id), mat_shape)
        else:
            left_vec, right_vec = (x_id, g_id) if payload.trans else (g_id, x_id)
            left_col = em.broadcast(
                em.reshape_inner(left_vec, HybridShape((*bc, n, 1))), mat_shape
            )
            right_row = em.broadcast(
                em.reshape_inner(right_vec, HybridShape((*bc, 1, n))), mat_shape
            )
            prod_id = em.elem(ScalarOp.MUL, (left_col, right_row))
        neg_prod = em.elem(ScalarOp.NEG, (prod_id,))
        tri_arr = (
            np.tril(np.ones((n, n), dtype=dtype))
            if payload.lower
            else np.triu(np.ones((n, n), dtype=dtype))
        )
        tri_mask = em.broadcast(em.const_value(tri_arr, HybridShape((n, n)), dtype), mat_shape)
        masked = em.elem(ScalarOp.MUL, (neg_prod, tri_mask))
        da = reduce_to_shape(em, masked, a_node.shape)
    return (da, db)


def emit_lu_solve_vjp(
    em: GraphEmitter,
    node: TensorNode,
    dy: int,
    active: set[int],
) -> tuple[int | None, int | None]:
    a_id, b_id = node.args
    a_node = em.node(a_id)
    b_node = em.node(b_id)
    if a_id not in active and b_id not in active:
        return (None, None)
    x_id = node.id
    rhs_2d = is_rhs_2d(a_node.shape, b_node.shape, node.shape)
    g_id = em.lu_solve(transpose_last2(em, a_id), dy, node.shape)
    db = reduce_to_shape(em, g_id, b_node.shape) if b_id in active else None
    da: int | None = None
    if a_id in active:
        n = a_node.shape.inner_shape[-1]
        bc = node.shape.dims[:-2] if rhs_2d else node.shape.dims[:-1]
        mat_shape = HybridShape((*bc, n, n))
        if rhs_2d:
            prod_id = em.matmul(g_id, transpose_last2(em, x_id), mat_shape)
        else:
            g_col = em.broadcast(em.reshape_inner(g_id, HybridShape((*bc, n, 1))), mat_shape)
            x_row = em.broadcast(em.reshape_inner(x_id, HybridShape((*bc, 1, n))), mat_shape)
            prod_id = em.elem(ScalarOp.MUL, (g_col, x_row))
        da = reduce_to_shape(em, em.elem(ScalarOp.NEG, (prod_id,)), a_node.shape)
    return (da, db)


__all__ = [
    "is_rhs_2d",
    "emit_matmul_vjp",
    "emit_cholesky_vjp",
    "emit_trsm_vjp",
    "emit_lu_solve_vjp",
]
