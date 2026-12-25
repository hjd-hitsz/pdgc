from __future__ import annotations

import numpy as np

from ...exceptions import VectroUnsupportedOpError
from ...typing.dtypes import is_float_dtype
from ..ir.tensor_ir import ScalarOp, TensorNode
from ._graph_ops import GraphEmitter


def emit_scalar_vjp(
    em: GraphEmitter,
    node: TensorNode,
    scalar_op: ScalarOp,
    dy: int,
    active: set[int],
) -> tuple[int | None, ...]:
    shape = node.shape
    dtype = node.dtype
    bool_dt = np.dtype(np.bool_)

    if scalar_op in (
        ScalarOp.SIGN,
        ScalarOp.FLOOR,
        ScalarOp.CEIL,
        ScalarOp.LT,
        ScalarOp.LE,
        ScalarOp.GT,
        ScalarOp.GE,
        ScalarOp.EQ,
        ScalarOp.NE,
        ScalarOp.AND,
        ScalarOp.OR,
        ScalarOp.NOT,
    ):
        return tuple(None for _ in node.args)

    if scalar_op == ScalarOp.CAST:
        x_id = node.args[0]
        if x_id not in active:
            return (None,)
        x_node = em.node(x_id)
        if not is_float_dtype(x_node.dtype) or not is_float_dtype(dtype):
            return (None,)
        if x_node.dtype == dtype:
            return (dy,)
        return (em.elem(ScalarOp.CAST, (dy,), dtype=x_node.dtype),)

    if scalar_op == ScalarOp.NEG:
        x_id = node.args[0]
        return (em.elem(ScalarOp.NEG, (dy,)) if x_id in active else None,)

    if scalar_op == ScalarOp.ABS:
        x_id = node.args[0]
        if x_id not in active:
            return (None,)
        return (em.elem(ScalarOp.MUL, (dy, em.elem(ScalarOp.SIGN, (x_id,)))),)

    if scalar_op == ScalarOp.SQRT:
        x_id = node.args[0]
        if x_id not in active:
            return (None,)
        two = em.const_fill(2.0, shape, dtype)
        return (em.elem(ScalarOp.DIV, (dy, em.elem(ScalarOp.MUL, (two, node.id)))),)

    if scalar_op == ScalarOp.EXP:
        x_id = node.args[0]
        return (em.elem(ScalarOp.MUL, (dy, node.id)) if x_id in active else None,)

    if scalar_op == ScalarOp.EXPM1:
        x_id = node.args[0]
        if x_id not in active:
            return (None,)
        one = em.const_fill(1.0, shape, dtype)
        return (em.elem(ScalarOp.MUL, (dy, em.elem(ScalarOp.ADD, (node.id, one)))),)

    if scalar_op == ScalarOp.LOG:
        x_id = node.args[0]
        return (em.elem(ScalarOp.DIV, (dy, x_id)) if x_id in active else None,)

    if scalar_op == ScalarOp.LOG1P:
        x_id = node.args[0]
        if x_id not in active:
            return (None,)
        one = em.const_fill(1.0, shape, dtype)
        return (em.elem(ScalarOp.DIV, (dy, em.elem(ScalarOp.ADD, (one, x_id)))),)

    if scalar_op == ScalarOp.SIN:
        x_id = node.args[0]
        if x_id not in active:
            return (None,)
        return (em.elem(ScalarOp.MUL, (dy, em.elem(ScalarOp.COS, (x_id,)))),)

    if scalar_op == ScalarOp.COS:
        x_id = node.args[0]
        if x_id not in active:
            return (None,)
        neg_s = em.elem(ScalarOp.NEG, (em.elem(ScalarOp.SIN, (x_id,)),))
        return (em.elem(ScalarOp.MUL, (dy, neg_s)),)

    if scalar_op == ScalarOp.TAN:
        x_id = node.args[0]
        if x_id not in active:
            return (None,)
        one = em.const_fill(1.0, shape, dtype)
        sec2 = em.elem(ScalarOp.ADD, (one, em.elem(ScalarOp.MUL, (node.id, node.id))))
        return (em.elem(ScalarOp.MUL, (dy, sec2)),)

    if scalar_op in (ScalarOp.ARCSIN, ScalarOp.ARCCOS):
        x_id = node.args[0]
        if x_id not in active:
            return (None,)
        one = em.const_fill(1.0, shape, dtype)
        denom = em.elem(
            ScalarOp.SQRT, (em.elem(ScalarOp.SUB, (one, em.elem(ScalarOp.MUL, (x_id, x_id)))),)
        )
        grad = em.elem(ScalarOp.DIV, (dy, denom))
        return (em.elem(ScalarOp.NEG, (grad,)) if scalar_op == ScalarOp.ARCCOS else grad,)

    if scalar_op == ScalarOp.ARCTAN:
        x_id = node.args[0]
        if x_id not in active:
            return (None,)
        one = em.const_fill(1.0, shape, dtype)
        denom = em.elem(ScalarOp.ADD, (one, em.elem(ScalarOp.MUL, (x_id, x_id))))
        return (em.elem(ScalarOp.DIV, (dy, denom)),)

    if scalar_op == ScalarOp.TANH:
        x_id = node.args[0]
        if x_id not in active:
            return (None,)
        one = em.const_fill(1.0, shape, dtype)
        sech2 = em.elem(ScalarOp.SUB, (one, em.elem(ScalarOp.MUL, (node.id, node.id))))
        return (em.elem(ScalarOp.MUL, (dy, sech2)),)

    if scalar_op == ScalarOp.SINH:
        x_id = node.args[0]
        if x_id not in active:
            return (None,)
        return (em.elem(ScalarOp.MUL, (dy, em.elem(ScalarOp.COSH, (x_id,)))),)

    if scalar_op == ScalarOp.COSH:
        x_id = node.args[0]
        if x_id not in active:
            return (None,)
        return (em.elem(ScalarOp.MUL, (dy, em.elem(ScalarOp.SINH, (x_id,)))),)

    if scalar_op == ScalarOp.ASINH:
        x_id = node.args[0]
        if x_id not in active:
            return (None,)
        one = em.const_fill(1.0, shape, dtype)
        denom = em.elem(
            ScalarOp.SQRT, (em.elem(ScalarOp.ADD, (em.elem(ScalarOp.MUL, (x_id, x_id)), one)),)
        )
        return (em.elem(ScalarOp.DIV, (dy, denom)),)

    if scalar_op == ScalarOp.ACOSH:
        x_id = node.args[0]
        if x_id not in active:
            return (None,)
        one = em.const_fill(1.0, shape, dtype)
        xm1 = em.elem(ScalarOp.SUB, (x_id, one))
        xp1 = em.elem(ScalarOp.ADD, (x_id, one))
        denom = em.elem(ScalarOp.SQRT, (em.elem(ScalarOp.MUL, (xm1, xp1)),))
        return (em.elem(ScalarOp.DIV, (dy, denom)),)

    if scalar_op == ScalarOp.ATANH:
        x_id = node.args[0]
        if x_id not in active:
            return (None,)
        one = em.const_fill(1.0, shape, dtype)
        denom = em.elem(ScalarOp.SUB, (one, em.elem(ScalarOp.MUL, (x_id, x_id))))
        return (em.elem(ScalarOp.DIV, (dy, denom)),)

    if scalar_op == ScalarOp.ADD:
        a_id, b_id = node.args
        return (dy if a_id in active else None, dy if b_id in active else None)

    if scalar_op == ScalarOp.SUB:
        a_id, b_id = node.args
        return (
            dy if a_id in active else None,
            em.elem(ScalarOp.NEG, (dy,)) if b_id in active else None,
        )

    if scalar_op == ScalarOp.MUL:
        a_id, b_id = node.args
        da = em.elem(ScalarOp.MUL, (dy, b_id)) if a_id in active else None
        db = em.elem(ScalarOp.MUL, (dy, a_id)) if b_id in active else None
        return (da, db)

    if scalar_op == ScalarOp.DIV:
        a_id, b_id = node.args
        da = em.elem(ScalarOp.DIV, (dy, b_id)) if a_id in active else None
        db: int | None = None
        if b_id in active:
            dy_y = em.elem(ScalarOp.MUL, (dy, node.id))
            db = em.elem(ScalarOp.NEG, (em.elem(ScalarOp.DIV, (dy_y, b_id)),))
        return (da, db)

    if scalar_op == ScalarOp.POW:
        a_id, b_id = node.args
        zero = em.const_fill(0.0, shape, dtype)
        one = em.const_fill(1.0, shape, dtype)
        da = None
        if a_id in active:
            b_zero = em.elem(ScalarOp.EQ, (b_id, zero), dtype=bool_dt)
            safe_a = em.elem(ScalarOp.SELECT, (b_zero, one, a_id))
            bm1 = em.elem(ScalarOp.SUB, (b_id, one))
            raw_da = em.elem(ScalarOp.MUL, (b_id, em.elem(ScalarOp.POW, (safe_a, bm1))))
            da_factor = em.elem(ScalarOp.SELECT, (b_zero, zero, raw_da))
            da = em.elem(ScalarOp.MUL, (dy, da_factor))
        db = None
        if b_id in active:
            a_pos = em.elem(ScalarOp.GT, (a_id, zero), dtype=bool_dt)
            safe_a = em.elem(ScalarOp.SELECT, (a_pos, a_id, one))
            raw_db = em.elem(ScalarOp.MUL, (node.id, em.elem(ScalarOp.LOG, (safe_a,))))
            db_factor = em.elem(ScalarOp.SELECT, (a_pos, raw_db, zero))
            db = em.elem(ScalarOp.MUL, (dy, db_factor))
        return (da, db)

    if scalar_op == ScalarOp.FMOD:
        a_id, b_id = node.args
        da = dy if a_id in active else None
        db = None
        if b_id in active:
            zero = em.const_fill(0.0, shape, dtype)
            q = em.elem(ScalarOp.DIV, (a_id, b_id))
            q_nonneg = em.elem(ScalarOp.GE, (q, zero), dtype=bool_dt)
            trunc_q = em.elem(
                ScalarOp.SELECT,
                (q_nonneg, em.elem(ScalarOp.FLOOR, (q,)), em.elem(ScalarOp.CEIL, (q,))),
            )
            db = em.elem(ScalarOp.NEG, (em.elem(ScalarOp.MUL, (dy, trunc_q)),))
        return (da, db)

    if scalar_op in (ScalarOp.MAX, ScalarOp.MIN):
        a_id, b_id = node.args
        cmp_op = ScalarOp.GT if scalar_op == ScalarOp.MAX else ScalarOp.LT
        zero = em.const_fill(0.0, shape, dtype)
        half = em.const_fill(0.5, shape, dtype)
        half_dy = em.elem(ScalarOp.MUL, (half, dy))
        eq_ab = em.elem(ScalarOp.EQ, (a_id, b_id), dtype=bool_dt)
        da = None
        if a_id in active:
            a_wins = em.elem(cmp_op, (a_id, b_id), dtype=bool_dt)
            tie_or_zero = em.elem(ScalarOp.SELECT, (eq_ab, half_dy, zero))
            da = em.elem(ScalarOp.SELECT, (a_wins, dy, tie_or_zero))
        db = None
        if b_id in active:
            b_wins = em.elem(cmp_op, (b_id, a_id), dtype=bool_dt)
            tie_or_zero = em.elem(ScalarOp.SELECT, (eq_ab, half_dy, zero))
            db = em.elem(ScalarOp.SELECT, (b_wins, dy, tie_or_zero))
        return (da, db)

    if scalar_op == ScalarOp.HYPOT:
        a_id, b_id = node.args
        zero = em.const_fill(0.0, shape, dtype)
        one = em.const_fill(1.0, shape, dtype)
        nz = em.elem(ScalarOp.GT, (node.id, zero), dtype=bool_dt)
        safe_y = em.elem(ScalarOp.SELECT, (nz, node.id, one))
        scale = em.elem(ScalarOp.SELECT, (nz, em.elem(ScalarOp.DIV, (dy, safe_y)), zero))
        da = em.elem(ScalarOp.MUL, (scale, a_id)) if a_id in active else None
        db = em.elem(ScalarOp.MUL, (scale, b_id)) if b_id in active else None
        return (da, db)

    if scalar_op == ScalarOp.ATAN2:
        a_id, b_id = node.args
        zero = em.const_fill(0.0, shape, dtype)
        one = em.const_fill(1.0, shape, dtype)
        denom = em.elem(
            ScalarOp.ADD,
            (em.elem(ScalarOp.MUL, (a_id, a_id)), em.elem(ScalarOp.MUL, (b_id, b_id))),
        )
        nz = em.elem(ScalarOp.GT, (denom, zero), dtype=bool_dt)
        safe_denom = em.elem(ScalarOp.SELECT, (nz, denom, one))
        scale = em.elem(ScalarOp.SELECT, (nz, em.elem(ScalarOp.DIV, (dy, safe_denom)), zero))
        da = em.elem(ScalarOp.MUL, (scale, b_id)) if a_id in active else None
        db = None
        if b_id in active:
            db = em.elem(ScalarOp.NEG, (em.elem(ScalarOp.MUL, (scale, a_id)),))
        return (da, db)

    if scalar_op == ScalarOp.SELECT:
        cond_id, a_id, b_id = node.args
        zero = em.const_fill(0.0, shape, dtype)
        da = em.elem(ScalarOp.SELECT, (cond_id, dy, zero)) if a_id in active else None
        db = em.elem(ScalarOp.SELECT, (cond_id, zero, dy)) if b_id in active else None
        return (None, da, db)

    raise VectroUnsupportedOpError(f"Unsupported ScalarOp in VJP: {scalar_op}")


__all__ = ["emit_scalar_vjp"]
