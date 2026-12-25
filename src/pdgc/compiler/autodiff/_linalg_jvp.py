from __future__ import annotations

import numpy as np

from ...typing.shapes import HybridShape
from ..ir.tensor_ir import MatmulPayload, ScalarOp, TensorNode, TrsmPayload
from ._graph_ops import GraphEmitter
from ._linalg_vjp import is_rhs_2d
from ._shape_ops import transpose_last2


def emit_matmul_jvp(
    em: GraphEmitter,
    node: TensorNode,
    ta: int | None,
    tb: int | None,
) -> int | None:
    if ta is None and tb is None:
        return None
    payload = node.payload
    assert isinstance(payload, MatmulPayload)
    a_id, b_id = node.args
    term_a = (
        em.matmul(ta, b_id, node.shape, trans_a=payload.trans_a, trans_b=payload.trans_b)
        if ta is not None
        else None
    )
    term_b = (
        em.matmul(a_id, tb, node.shape, trans_a=payload.trans_a, trans_b=payload.trans_b)
        if tb is not None
        else None
    )
    if term_a is None:
        return term_b
    if term_b is None:
        return term_a
    return em.elem(ScalarOp.ADD, (term_a, term_b))


def emit_cholesky_jvp(
    em: GraphEmitter,
    node: TensorNode,
    ta: int | None,
) -> int | None:
    if ta is None:
        return None
    l_id = node.id
    shape = node.shape
    dtype = node.dtype
    n = shape.inner_shape[-1]
    phi_arr = np.tril(np.ones((n, n), dtype=dtype), -1) + np.asarray(0.5, dtype=dtype) * np.eye(
        n, dtype=dtype
    )
    phi_mask = em.broadcast(em.const_value(phi_arr, HybridShape((n, n)), dtype), shape)
    half = em.const_fill(0.5, shape, dtype)
    ta_sym = em.elem(ScalarOp.MUL, (half, em.elem(ScalarOp.ADD, (ta, transpose_last2(em, ta)))))
    u_id = em.trsm(l_id, ta_sym, shape, lower=True, trans=False)
    w_id = em.trsm(l_id, transpose_last2(em, u_id), shape, lower=True, trans=False)
    m_id = em.elem(ScalarOp.MUL, (w_id, phi_mask))
    return em.matmul(l_id, m_id, shape)


def emit_trsm_jvp(
    em: GraphEmitter,
    node: TensorNode,
    ta: int | None,
    tb: int | None,
) -> int | None:
    if ta is None and tb is None:
        return None
    payload = node.payload
    assert isinstance(payload, TrsmPayload)
    a_id, b_id = node.args
    a_node = em.node(a_id)
    b_node = em.node(b_id)
    x_id = node.id
    dtype = node.dtype
    rhs_2d = is_rhs_2d(a_node.shape, b_node.shape, node.shape)
    rhs: int | None = em.broadcast(tb, node.shape) if tb is not None else None
    if ta is not None:
        n = a_node.shape.inner_shape[-1]
        tri_arr = (
            np.tril(np.ones((n, n), dtype=dtype))
            if payload.lower
            else np.triu(np.ones((n, n), dtype=dtype))
        )
        tri_mask = em.broadcast(em.const_value(tri_arr, HybridShape((n, n)), dtype), a_node.shape)
        ta_masked = em.elem(ScalarOp.MUL, (ta, tri_mask))
        op_ta = transpose_last2(em, ta_masked) if payload.trans else ta_masked
        if rhs_2d:
            ta_x = em.matmul(op_ta, x_id, node.shape)
        else:
            bc = node.shape.dims[:-1]
            x_col = em.reshape_inner(x_id, HybridShape((*bc, n, 1)))
            ta_x = em.reshape_inner(
                em.matmul(op_ta, x_col, HybridShape((*bc, n, 1))), node.shape
            )
        rhs = (
            em.elem(ScalarOp.NEG, (ta_x,))
            if rhs is None
            else em.elem(ScalarOp.SUB, (rhs, ta_x))
        )
    assert rhs is not None
    return em.trsm(a_id, rhs, node.shape, lower=payload.lower, trans=payload.trans)


def emit_lu_solve_jvp(
    em: GraphEmitter,
    node: TensorNode,
    ta: int | None,
    tb: int | None,
) -> int | None:
    if ta is None and tb is None:
        return None
    a_id, b_id = node.args
    a_node = em.node(a_id)
    b_node = em.node(b_id)
    x_id = node.id
    rhs_2d = is_rhs_2d(a_node.shape, b_node.shape, node.shape)
    rhs: int | None = em.broadcast(tb, node.shape) if tb is not None else None
    if ta is not None:
        if rhs_2d:
            ta_x = em.matmul(ta, x_id, node.shape)
        else:
            n = a_node.shape.inner_shape[-1]
            bc = node.shape.dims[:-1]
            x_col = em.reshape_inner(x_id, HybridShape((*bc, n, 1)))
            ta_x = em.reshape_inner(
                em.matmul(ta, x_col, HybridShape((*bc, n, 1))), node.shape
            )
        rhs = (
            em.elem(ScalarOp.NEG, (ta_x,))
            if rhs is None
            else em.elem(ScalarOp.SUB, (rhs, ta_x))
        )
    assert rhs is not None
    return em.lu_solve(a_id, rhs, node.shape)


__all__ = [
    "emit_matmul_jvp",
    "emit_cholesky_jvp",
    "emit_trsm_jvp",
    "emit_lu_solve_jvp",
]
