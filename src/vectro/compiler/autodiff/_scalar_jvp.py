from __future__ import annotations

import numpy as np

from ...exceptions import VectroUnsupportedOpError
from ...typing.dtypes import is_float_dtype
from ..ir.tensor_ir import ScalarOp, TensorNode
from ._graph_ops import GraphEmitter


def emit_scalar_jvp(
    em: GraphEmitter,
    node: TensorNode,
    scalar_op: ScalarOp,
    arg_tangents: tuple[int | None, ...],
) -> int | None:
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
        return None

    if scalar_op == ScalarOp.CAST:
        tx = arg_tangents[0]
        if tx is None:
            return None
        x_node = em.node(node.args[0])
        if not is_float_dtype(x_node.dtype) or not is_float_dtype(dtype):
            return None
        if x_node.dtype == dtype:
            return tx
        return em.elem(ScalarOp.CAST, (tx,), dtype=dtype)

    if len(node.args) == 1:
        x_id = node.args[0]
        tx = arg_tangents[0]
        if tx is None:
            return None
        if scalar_op == ScalarOp.NEG:
            return em.elem(ScalarOp.NEG, (tx,))
        if scalar_op == ScalarOp.ABS:
            return em.elem(ScalarOp.MUL, (tx, em.elem(ScalarOp.SIGN, (x_id,))))
        if scalar_op == ScalarOp.SQRT:
            two = em.const_fill(2.0, shape, dtype)
            return em.elem(ScalarOp.DIV, (tx, em.elem(ScalarOp.MUL, (two, node.id))))
        if scalar_op == ScalarOp.EXP:
            return em.elem(ScalarOp.MUL, (tx, node.id))
        if scalar_op == ScalarOp.EXPM1:
            one = em.const_fill(1.0, shape, dtype)
            return em.elem(ScalarOp.MUL, (tx, em.elem(ScalarOp.ADD, (node.id, one))))
        if scalar_op == ScalarOp.LOG:
            return em.elem(ScalarOp.DIV, (tx, x_id))
        if scalar_op == ScalarOp.LOG1P:
            one = em.const_fill(1.0, shape, dtype)
            return em.elem(ScalarOp.DIV, (tx, em.elem(ScalarOp.ADD, (one, x_id))))
        if scalar_op == ScalarOp.SIN:
            return em.elem(ScalarOp.MUL, (tx, em.elem(ScalarOp.COS, (x_id,))))
        if scalar_op == ScalarOp.COS:
            prod_id = em.elem(ScalarOp.MUL, (tx, em.elem(ScalarOp.SIN, (x_id,))))
            return em.elem(ScalarOp.NEG, (prod_id,))
        if scalar_op == ScalarOp.TAN:
            one = em.const_fill(1.0, shape, dtype)
            sec2 = em.elem(ScalarOp.ADD, (one, em.elem(ScalarOp.MUL, (node.id, node.id))))
            return em.elem(ScalarOp.MUL, (tx, sec2))
        if scalar_op in (ScalarOp.ARCSIN, ScalarOp.ARCCOS):
            one = em.const_fill(1.0, shape, dtype)
            denom = em.elem(
                ScalarOp.SQRT, (em.elem(ScalarOp.SUB, (one, em.elem(ScalarOp.MUL, (x_id, x_id)))),)
            )
            out = em.elem(ScalarOp.DIV, (tx, denom))
            return em.elem(ScalarOp.NEG, (out,)) if scalar_op == ScalarOp.ARCCOS else out
        if scalar_op == ScalarOp.ARCTAN:
            one = em.const_fill(1.0, shape, dtype)
            denom = em.elem(ScalarOp.ADD, (one, em.elem(ScalarOp.MUL, (x_id, x_id))))
            return em.elem(ScalarOp.DIV, (tx, denom))
        if scalar_op == ScalarOp.TANH:
            one = em.const_fill(1.0, shape, dtype)
            sech2 = em.elem(ScalarOp.SUB, (one, em.elem(ScalarOp.MUL, (node.id, node.id))))
            return em.elem(ScalarOp.MUL, (tx, sech2))
        if scalar_op == ScalarOp.SINH:
            return em.elem(ScalarOp.MUL, (tx, em.elem(ScalarOp.COSH, (x_id,))))
        if scalar_op == ScalarOp.COSH:
            return em.elem(ScalarOp.MUL, (tx, em.elem(ScalarOp.SINH, (x_id,))))
        if scalar_op == ScalarOp.ASINH:
            one = em.const_fill(1.0, shape, dtype)
            denom = em.elem(
                ScalarOp.SQRT, (em.elem(ScalarOp.ADD, (em.elem(ScalarOp.MUL, (x_id, x_id)), one)),)
            )
            return em.elem(ScalarOp.DIV, (tx, denom))
        if scalar_op == ScalarOp.ACOSH:
            one = em.const_fill(1.0, shape, dtype)
            xm1 = em.elem(ScalarOp.SUB, (x_id, one))
            xp1 = em.elem(ScalarOp.ADD, (x_id, one))
            denom = em.elem(ScalarOp.SQRT, (em.elem(ScalarOp.MUL, (xm1, xp1)),))
            return em.elem(ScalarOp.DIV, (tx, denom))
        if scalar_op == ScalarOp.ATANH:
            one = em.const_fill(1.0, shape, dtype)
            denom = em.elem(ScalarOp.SUB, (one, em.elem(ScalarOp.MUL, (x_id, x_id))))
            return em.elem(ScalarOp.DIV, (tx, denom))
        raise VectroUnsupportedOpError(f"Unsupported unary ScalarOp in JVP: {scalar_op}")

    if scalar_op == ScalarOp.SELECT:
        cond_id, _, _ = node.args
        _, ta, tb = arg_tangents
        if ta is None and tb is None:
            return None
        zero = em.const_fill(0.0, shape, dtype)
        return em.elem(
            ScalarOp.SELECT,
            (cond_id, ta if ta is not None else zero, tb if tb is not None else zero),
        )

    a_id, b_id = node.args
    ta, tb = arg_tangents
    if ta is None and tb is None:
        return None

    if scalar_op == ScalarOp.ADD:
        if ta is None:
            return tb
        if tb is None:
            return ta
        return em.elem(ScalarOp.ADD, (ta, tb))

    if scalar_op == ScalarOp.SUB:
        if ta is None:
            assert tb is not None
            return em.elem(ScalarOp.NEG, (tb,))
        if tb is None:
            return ta
        return em.elem(ScalarOp.SUB, (ta, tb))

    if scalar_op == ScalarOp.MUL:
        term_a = em.elem(ScalarOp.MUL, (ta, b_id)) if ta is not None else None
        term_b = em.elem(ScalarOp.MUL, (a_id, tb)) if tb is not None else None
        if term_a is None:
            return term_b
        if term_b is None:
            return term_a
        return em.elem(ScalarOp.ADD, (term_a, term_b))

    if scalar_op == ScalarOp.DIV:
        if tb is None:
            assert ta is not None
            return em.elem(ScalarOp.DIV, (ta, b_id))
        tb_y = em.elem(ScalarOp.MUL, (tb, node.id))
        if ta is None:
            return em.elem(ScalarOp.NEG, (em.elem(ScalarOp.DIV, (tb_y, b_id)),))
        return em.elem(ScalarOp.DIV, (em.elem(ScalarOp.SUB, (ta, tb_y)), b_id))

    if scalar_op == ScalarOp.POW:
        zero = em.const_fill(0.0, shape, dtype)
        one = em.const_fill(1.0, shape, dtype)
        term_a = None
        if ta is not None:
            b_zero = em.elem(ScalarOp.EQ, (b_id, zero), dtype=bool_dt)
            safe_a = em.elem(ScalarOp.SELECT, (b_zero, one, a_id))
            bm1 = em.elem(ScalarOp.SUB, (b_id, one))
            raw_da = em.elem(ScalarOp.MUL, (b_id, em.elem(ScalarOp.POW, (safe_a, bm1))))
            da_factor = em.elem(ScalarOp.SELECT, (b_zero, zero, raw_da))
            term_a = em.elem(ScalarOp.MUL, (ta, da_factor))
        term_b = None
        if tb is not None:
            a_pos = em.elem(ScalarOp.GT, (a_id, zero), dtype=bool_dt)
            safe_a = em.elem(ScalarOp.SELECT, (a_pos, a_id, one))
            raw_db = em.elem(ScalarOp.MUL, (node.id, em.elem(ScalarOp.LOG, (safe_a,))))
            db_factor = em.elem(ScalarOp.SELECT, (a_pos, raw_db, zero))
            term_b = em.elem(ScalarOp.MUL, (tb, db_factor))
        if term_a is None:
            return term_b
        if term_b is None:
            return term_a
        return em.elem(ScalarOp.ADD, (term_a, term_b))

    if scalar_op == ScalarOp.FMOD:
        if tb is None:
            return ta
        zero = em.const_fill(0.0, shape, dtype)
        q = em.elem(ScalarOp.DIV, (a_id, b_id))
        q_nonneg = em.elem(ScalarOp.GE, (q, zero), dtype=bool_dt)
        trunc_q = em.elem(
            ScalarOp.SELECT,
            (q_nonneg, em.elem(ScalarOp.FLOOR, (q,)), em.elem(ScalarOp.CEIL, (q,))),
        )
        tb_part = em.elem(ScalarOp.MUL, (tb, trunc_q))
        if ta is None:
            return em.elem(ScalarOp.NEG, (tb_part,))
        return em.elem(ScalarOp.SUB, (ta, tb_part))

    if scalar_op in (ScalarOp.MAX, ScalarOp.MIN):
        cmp_op = ScalarOp.GT if scalar_op == ScalarOp.MAX else ScalarOp.LT
        zero = em.const_fill(0.0, shape, dtype)
        half = em.const_fill(0.5, shape, dtype)
        ta_val = ta if ta is not None else zero
        tb_val = tb if tb is not None else zero
        a_wins = em.elem(cmp_op, (a_id, b_id), dtype=bool_dt)
        b_wins = em.elem(cmp_op, (b_id, a_id), dtype=bool_dt)
        tie = em.elem(ScalarOp.MUL, (half, em.elem(ScalarOp.ADD, (ta_val, tb_val))))
        b_or_tie = em.elem(ScalarOp.SELECT, (b_wins, tb_val, tie))
        return em.elem(ScalarOp.SELECT, (a_wins, ta_val, b_or_tie))

    if scalar_op == ScalarOp.HYPOT:
        zero = em.const_fill(0.0, shape, dtype)
        one = em.const_fill(1.0, shape, dtype)
        nz = em.elem(ScalarOp.GT, (node.id, zero), dtype=bool_dt)
        safe_y = em.elem(ScalarOp.SELECT, (nz, node.id, one))
        term_a = em.elem(ScalarOp.MUL, (a_id, ta)) if ta is not None else None
        term_b = em.elem(ScalarOp.MUL, (b_id, tb)) if tb is not None else None
        if term_a is None:
            assert term_b is not None
            numer = term_b
        elif term_b is None:
            numer = term_a
        else:
            numer = em.elem(ScalarOp.ADD, (term_a, term_b))
        return em.elem(ScalarOp.SELECT, (nz, em.elem(ScalarOp.DIV, (numer, safe_y)), zero))

    if scalar_op == ScalarOp.ATAN2:
        zero = em.const_fill(0.0, shape, dtype)
        one = em.const_fill(1.0, shape, dtype)
        denom = em.elem(
            ScalarOp.ADD,
            (em.elem(ScalarOp.MUL, (a_id, a_id)), em.elem(ScalarOp.MUL, (b_id, b_id))),
        )
        nz = em.elem(ScalarOp.GT, (denom, zero), dtype=bool_dt)
        safe_denom = em.elem(ScalarOp.SELECT, (nz, denom, one))
        term_a = em.elem(ScalarOp.MUL, (b_id, ta)) if ta is not None else None
        term_b = em.elem(ScalarOp.MUL, (a_id, tb)) if tb is not None else None
        if term_a is None:
            assert term_b is not None
            numer = em.elem(ScalarOp.NEG, (term_b,))
        elif term_b is None:
            numer = term_a
        else:
            numer = em.elem(ScalarOp.SUB, (term_a, term_b))
        return em.elem(ScalarOp.SELECT, (nz, em.elem(ScalarOp.DIV, (numer, safe_denom)), zero))

    raise VectroUnsupportedOpError(f"Unsupported binary ScalarOp in JVP: {scalar_op}")


__all__ = ["emit_scalar_jvp"]
