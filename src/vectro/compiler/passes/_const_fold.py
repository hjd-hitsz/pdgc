from __future__ import annotations

from typing import Any

import numpy as np

from ...typing.dtypes import is_bool_dtype, is_float_dtype, is_int_dtype
from ..ir.tensor_ir import ScalarOp


def try_fold_scalar(op: ScalarOp, vals: list[Any], dtype: np.dtype) -> tuple[bool, Any]:
    if is_bool_dtype(dtype):
        if op == ScalarOp.NOT:
            return True, not bool(vals[0])
        if op == ScalarOp.AND:
            return True, bool(vals[0]) and bool(vals[1])
        if op == ScalarOp.OR:
            return True, bool(vals[0]) or bool(vals[1])
        if op == ScalarOp.SELECT:
            return True, bool(vals[1] if vals[0] else vals[2])
        if op == ScalarOp.EQ:
            return True, vals[0] == vals[1]
        if op == ScalarOp.NE:
            return True, vals[0] != vals[1]
        if op == ScalarOp.LT:
            return True, vals[0] < vals[1]
        if op == ScalarOp.LE:
            return True, vals[0] <= vals[1]
        if op == ScalarOp.GT:
            return True, vals[0] > vals[1]
        if op == ScalarOp.GE:
            return True, vals[0] >= vals[1]
        if op == ScalarOp.CAST:
            return True, bool(vals[0])
        return False, None
    if is_int_dtype(dtype):
        if op == ScalarOp.NEG:
            return True, int(-vals[0])
        if op == ScalarOp.ABS:
            return True, int(abs(vals[0]))
        if op == ScalarOp.ADD:
            return True, int(vals[0] + vals[1])
        if op == ScalarOp.SUB:
            return True, int(vals[0] - vals[1])
        if op == ScalarOp.MUL:
            return True, int(vals[0] * vals[1])
        if op == ScalarOp.MAX:
            return True, int(max(vals[0], vals[1]))
        if op == ScalarOp.MIN:
            return True, int(min(vals[0], vals[1]))
        if op == ScalarOp.SELECT:
            return True, int(vals[1] if vals[0] else vals[2])
        if op == ScalarOp.CAST:
            return True, int(vals[0])
        return False, None
    if is_float_dtype(dtype):
        a = float(vals[0])
        if op == ScalarOp.CAST:
            res = float(vals[0])
        elif op == ScalarOp.NEG:
            res = -a
        elif op == ScalarOp.ABS:
            res = abs(a)
        elif op == ScalarOp.ADD:
            res = a + float(vals[1])
        elif op == ScalarOp.SUB:
            res = a - float(vals[1])
        elif op == ScalarOp.MUL:
            res = a * float(vals[1])
        elif op == ScalarOp.DIV:
            b = float(vals[1])
            if b == 0.0:
                return False, None
            res = a / b
        elif op == ScalarOp.MAX:
            res = max(a, float(vals[1]))
        elif op == ScalarOp.MIN:
            res = min(a, float(vals[1]))
        elif op == ScalarOp.SELECT:
            res = float(vals[1] if vals[0] else vals[2])
        else:
            return False, None
        if not np.isfinite(res):
            return False, None
        return True, float(np.asarray(res, dtype=dtype).item())
    return False, None


__all__ = ["try_fold_scalar"]
