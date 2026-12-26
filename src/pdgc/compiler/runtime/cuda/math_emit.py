from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....exceptions import PDGCCompileError
from ...ir.tensor_ir import ScalarOp
from ._math_core import _NVPTXMathCore


class _NVPTXMathEmitter(_NVPTXMathCore):
    def asin_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_asin_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        atan2_fn = self.atan2_fn()
        fn, b = self._new_fn(fn_name, 1)
        x, one = fn.args[0], self._c(1.0)
        ax = b.call(self._unary_intr("llvm.fabs"), [x])
        prod = b.fmul(b.fsub(one, ax), b.fadd(one, ax))
        rad = b.call(self._binary_intr("llvm.maxnum"), [self._c(0.0), prod])
        res = b.call(atan2_fn, [x, b.call(self._unary_intr("llvm.sqrt"), [rad])])
        b.ret(b.select(b.fcmp_unordered(">", ax, one), self._c(float("nan")), res))
        return fn

    def acos_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_acos_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        atan2_fn = self.atan2_fn()
        fn, b = self._new_fn(fn_name, 1)
        x, one = fn.args[0], self._c(1.0)
        ax = b.call(self._unary_intr("llvm.fabs"), [x])
        prod = b.fmul(b.fsub(one, ax), b.fadd(one, ax))
        rad = b.call(self._binary_intr("llvm.maxnum"), [self._c(0.0), prod])
        res = b.call(atan2_fn, [b.call(self._unary_intr("llvm.sqrt"), [rad]), x])
        b.ret(b.select(b.fcmp_unordered(">", ax, one), self._c(float("nan")), res))
        return fn

    def sinh_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_sinh_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        exp_fn, expm1_fn = self.exp_fn(), self.expm1_fn()
        fn, b = self._new_fn(fn_name, 1)
        x, half, one = fn.args[0], self._c(0.5), self._c(1.0)
        is_nan = b.fcmp_unordered("uno", x, x)
        ax = b.call(self._unary_intr("llvm.fabs"), [x])
        is_huge = b.fcmp_ordered(">", ax, self._c(709.0 if self.is_f64 else 88.0))
        t = b.call(expm1_fn, [b.select(b.or_(is_nan, is_huge), self._c(0.0), ax)])
        med = b.fmul(half, b.fadd(t, b.fdiv(t, b.fadd(t, one))))
        h = b.call(exp_fn, [b.fmul(half, ax)])
        mag = b.select(is_huge, b.fmul(b.fmul(half, h), h), med)
        res = b.call(self._binary_intr("llvm.copysign"), [mag, x])
        b.ret(b.select(is_nan, self._c(float("nan")), res))
        return fn

    def cosh_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_cosh_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        exp_fn = self.exp_fn()
        fn, b = self._new_fn(fn_name, 1)
        x, half, one = fn.args[0], self._c(0.5), self._c(1.0)
        is_nan = b.fcmp_unordered("uno", x, x)
        ax = b.call(self._unary_intr("llvm.fabs"), [x])
        is_huge = b.fcmp_ordered(">", ax, self._c(709.0 if self.is_f64 else 88.0))
        t = b.call(exp_fn, [b.select(b.or_(is_nan, is_huge), self._c(0.0), ax)])
        med = b.fmul(half, b.fadd(t, b.fdiv(one, t)))
        h = b.call(exp_fn, [b.fmul(half, ax)])
        mag = b.select(is_huge, b.fmul(b.fmul(half, h), h), med)
        b.ret(b.select(is_nan, self._c(float("nan")), mag))
        return fn

    def tanh_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_tanh_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        expm1_fn = self.expm1_fn()
        fn, b = self._new_fn(fn_name, 1)
        x = fn.args[0]
        is_nan = b.fcmp_unordered("uno", x, x)
        ax = b.call(self._unary_intr("llvm.fabs"), [x])
        t = b.call(expm1_fn, [b.fmul(self._c(-2.0), ax)])
        mag = b.fdiv(b.fneg(t), b.fadd(t, self._c(2.0)))
        res = b.call(self._binary_intr("llvm.copysign"), [mag, x])
        b.ret(b.select(is_nan, self._c(float("nan")), res))
        return fn

    def asinh_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_asinh_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        log_fn, log1p_fn = self.log_fn(), self.log1p_fn()
        fn, b = self._new_fn(fn_name, 1)
        x, one = fn.args[0], self._c(1.0)
        is_nan = b.fcmp_unordered("uno", x, x)
        ax = b.call(self._unary_intr("llvm.fabs"), [x])
        is_big = b.fcmp_ordered(">", ax, self._c(1e8 if self.is_f64 else 1e4))
        ax_sm = b.select(b.or_(is_nan, is_big), self._c(0.0), ax)
        ax2 = b.fmul(ax_sm, ax_sm)
        den = b.fadd(one, b.call(self._unary_intr("llvm.sqrt"), [b.fadd(one, ax2)]))
        sm = b.call(log1p_fn, [b.fadd(ax_sm, b.fdiv(ax2, den))])
        bg = b.fadd(b.call(log_fn, [ax]), self._c(0.6931471805599453))
        res = b.call(self._binary_intr("llvm.copysign"), [b.select(is_big, bg, sm), x])
        b.ret(b.select(is_nan, self._c(float("nan")), res))
        return fn

    def acosh_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_acosh_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        log_fn, log1p_fn = self.log_fn(), self.log1p_fn()
        fn, b = self._new_fn(fn_name, 1)
        x, one = fn.args[0], self._c(1.0)
        is_bad = b.fcmp_unordered("<", x, one)
        is_big = b.fcmp_ordered(">", x, self._c(1e8 if self.is_f64 else 1e4))
        xc = b.select(b.or_(is_bad, is_big), one, x)
        d = b.fsub(xc, one)
        root = b.call(self._unary_intr("llvm.sqrt"), [b.fmul(d, b.fadd(xc, one))])
        sm = b.call(log1p_fn, [b.fadd(d, root)])
        bg = b.fadd(b.call(log_fn, [x]), self._c(0.6931471805599453))
        b.ret(b.select(is_bad, self._c(float("nan")), b.select(is_big, bg, sm)))
        return fn

    def atanh_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_atanh_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        log1p_fn = self.log1p_fn()
        fn, b = self._new_fn(fn_name, 1)
        x, one = fn.args[0], self._c(1.0)
        ax = b.call(self._unary_intr("llvm.fabs"), [x])
        is_oob = b.fcmp_unordered(">", ax, one)
        is_one = b.fcmp_ordered("==", ax, one)
        ax_c = b.select(b.or_(is_oob, is_one), self._c(0.0), ax)
        arg = b.fdiv(b.fadd(ax_c, ax_c), b.fsub(one, ax_c))
        mag = b.select(is_one, self._c(float("inf")), b.fmul(self._c(0.5), b.call(log1p_fn, [arg])))
        res = b.call(self._binary_intr("llvm.copysign"), [mag, x])
        b.ret(b.select(is_oob, self._c(float("nan")), res))
        return fn

    def hypot_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_hypot_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        fn, b = self._new_fn(fn_name, 2)
        x, y = fn.args[0], fn.args[1]
        fabs = self._unary_intr("llvm.fabs")
        zero, one, pos_inf = self._c(0.0), self._c(1.0), self._c(float("inf"))
        ax, ay = b.call(fabs, [x]), b.call(fabs, [y])
        is_inf = b.or_(b.fcmp_ordered("==", ax, pos_inf), b.fcmp_ordered("==", ay, pos_inf))
        is_nan = b.fcmp_unordered("uno", x, y)
        a = b.call(self._binary_intr("llvm.maxnum"), [ax, ay])
        s = b.call(self._binary_intr("llvm.minnum"), [ax, ay])
        is_zero = b.fcmp_ordered("==", a, zero)
        r = b.fdiv(s, b.select(b.or_(is_inf, b.or_(is_nan, is_zero)), one, a))
        res = b.fmul(a, b.call(self._unary_intr("llvm.sqrt"), [b.call(self._fma(), [r, r, one])]))
        res = b.select(is_nan, self._c(float("nan")), b.select(is_zero, zero, res))
        b.ret(b.select(is_inf, pos_inf, res))
        return fn

    def fmod_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_fmod_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        fn, b = self._new_fn(fn_name, 2)
        entry = b.block
        loop_hdr = fn.append_basic_block("loop_hdr")
        loop_body = fn.append_basic_block("loop_body")
        done = fn.append_basic_block("done")
        x, y = fn.args[0], fn.args[1]
        fabs, floor_fn = self._unary_intr("llvm.fabs"), self._unary_intr("llvm.floor")
        fma = self._fma()

        if self.is_f64:
            bias, mant_bits, gap = 1023, 52, 51
            min_norm, norm_scale, norm_exp = 2.2250738585072014e-308, 18014398509481984.0, -54
        else:
            bias, mant_bits, gap = 127, 23, 22
            min_norm, norm_scale, norm_exp = 1.1754943508222875e-38, 33554432.0, -25

        zero, pos_inf = self._c(0.0), self._c(float("inf"))
        ax0, ay = b.call(fabs, [x]), b.call(fabs, [y])
        is_bad = b.or_(
            b.fcmp_unordered("uno", x, y),
            b.or_(b.fcmp_ordered("==", ax0, pos_inf), b.fcmp_ordered("==", ay, zero)),
        )
        y_sub = b.fcmp_ordered("<", ay, self._c(min_norm))
        ay_n = b.select(y_sub, b.fmul(ay, self._c(norm_scale)), ay)
        bias_c, shift_c, izero = self._ic(bias), self._ic(mant_bits), self._ic(0)
        ey = b.add(
            b.sub(b.lshr(b.bitcast(ay_n, self.ity), shift_c), bias_c),
            b.select(y_sub, self._ic(norm_exp), izero),
        )
        b.cbranch(b.and_(b.not_(is_bad), b.fcmp_ordered(">=", ax0, ay)), loop_hdr, done)

        b.position_at_end(loop_hdr)
        ax_phi = b.phi(self.ty)
        ax_phi.add_incoming(ax0, entry)
        b.cbranch(b.fcmp_ordered(">=", ax_phi, ay), loop_body, done)

        b.position_at_end(loop_body)
        x_sub = b.fcmp_ordered("<", ax_phi, self._c(min_norm))
        ex = b.sub(b.lshr(b.bitcast(ax_phi, self.ity), shift_c), bias_c)
        raw_sh = b.sub(b.sub(ex, ey), self._ic(gap))
        shift = b.select(x_sub, izero, b.select(b.icmp_signed(">", raw_sh, izero), raw_sh, izero))
        s1 = b.ashr(shift, self._ic(1))
        s2 = b.sub(shift, s1)
        ay_s = b.fmul(
            b.fmul(ay, b.bitcast(b.shl(b.add(s1, bias_c), shift_c), self.ty)),
            b.bitcast(b.shl(b.add(s2, bias_c), shift_c), self.ty),
        )
        q = b.call(floor_fn, [b.fdiv(ax_phi, ay_s)])
        r = b.call(fma, [b.fneg(q), ay_s, ax_phi])
        r = b.select(b.fcmp_ordered("<", r, zero), b.fadd(r, ay_s), r)
        r = b.select(b.fcmp_ordered(">=", r, ay_s), b.fsub(r, ay_s), r)
        ax_phi.add_incoming(r, loop_body)
        b.branch(loop_hdr)

        b.position_at_end(done)
        rem = b.phi(self.ty)
        rem.add_incoming(ax0, entry)
        rem.add_incoming(ax_phi, loop_hdr)
        signed = b.call(self._binary_intr("llvm.copysign"), [rem, x])
        b.ret(b.select(is_bad, self._c(float("nan")), signed))
        return fn

    def pow_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_pow_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        if not self.is_f64:
            pow_f64 = _NVPTXMathEmitter(self.module, np.dtype(np.float64)).pow_fn()
            fn, b = self._new_fn(fn_name, 2)
            f64 = ir.DoubleType()
            out = b.call(pow_f64, [b.fpext(fn.args[0], f64), b.fpext(fn.args[1], f64)])
            b.ret(b.fptrunc(out, self.ty))
            return fn

        log_fn, exp_fn = self.log_fn(), self.exp_fn()
        fn, b = self._new_fn(fn_name, 2)
        x, y = fn.args[0], fn.args[1]
        fabs, floor_fn = self._unary_intr("llvm.fabs"), self._unary_intr("llvm.floor")
        fma, copysign = self._fma(), self._binary_intr("llvm.copysign")
        zero, one = self._c(0.0), self._c(1.0)
        pos_inf, nan_c = self._c(float("inf")), self._c(float("nan"))

        ax, ay = b.call(fabs, [x]), b.call(fabs, [y])
        y_zero, x_one = b.fcmp_ordered("==", y, zero), b.fcmp_ordered("==", x, one)
        any_nan = b.fcmp_unordered("uno", x, y)
        y_inf = b.fcmp_ordered("==", ay, pos_inf)
        x_zero, x_inf = b.fcmp_ordered("==", x, zero), b.fcmp_ordered("==", ax, pos_inf)
        y_pos, x_neg = b.fcmp_ordered(">", y, zero), b.fcmp_ordered("<", x, zero)

        y_int = b.and_(b.not_(y_inf), b.fcmp_ordered("==", y, b.call(floor_fn, [y])))
        half_y = b.call(floor_fn, [b.fmul(y, self._c(0.5))])
        y_odd = b.and_(y_int, b.fcmp_ordered("!=", b.fmul(half_y, self._c(2.0)), y))
        neg_nonint = b.and_(x_neg, b.not_(y_int))

        spec_a = b.or_(y_zero, b.or_(x_one, b.or_(any_nan, y_inf)))
        is_spec = b.or_(spec_a, b.or_(x_zero, b.or_(x_inf, neg_nonint)))
        lx = b.call(log_fn, [b.select(is_spec, one, ax)])
        yc = b.select(is_spec, zero, y)
        p_hi = b.fmul(yc, lx)
        p_lo = b.call(fma, [yc, lx, b.fneg(p_hi)])
        e = b.call(exp_fn, [p_hi])
        mag = b.select(b.fcmp_ordered("<", e, pos_inf), b.call(fma, [e, p_lo, e]), e)
        res = b.select(neg_nonint, nan_c, b.select(b.and_(x_neg, y_odd), b.fneg(mag), mag))

        xi_mag = b.select(y_pos, pos_inf, zero)
        res = b.select(x_inf, b.select(b.and_(x_neg, y_odd), b.fneg(xi_mag), xi_mag), res)
        xz_neg = b.select(y_odd, b.call(copysign, [pos_inf, x]), pos_inf)
        res = b.select(x_zero, b.select(y_pos, b.select(y_odd, x, zero), xz_neg), res)
        yi_gt1 = b.xor(b.fcmp_ordered(">", ax, one), b.fcmp_ordered("<", y, zero))
        yi_res = b.select(b.fcmp_ordered("==", ax, one), one, b.select(yi_gt1, pos_inf, zero))
        res = b.select(y_inf, yi_res, res)
        b.ret(b.select(b.or_(y_zero, x_one), one, b.select(any_nan, nan_c, res)))
        return fn


def needs_nvptx_math(op: ScalarOp) -> bool:
    return op in (
        ScalarOp.EXP, ScalarOp.EXPM1, ScalarOp.LOG, ScalarOp.LOG1P,
        ScalarOp.SIN, ScalarOp.COS, ScalarOp.TAN,
        ScalarOp.ARCSIN, ScalarOp.ARCCOS, ScalarOp.ARCTAN,
        ScalarOp.TANH, ScalarOp.SINH, ScalarOp.COSH,
        ScalarOp.ASINH, ScalarOp.ACOSH, ScalarOp.ATANH,
        ScalarOp.POW, ScalarOp.FMOD, ScalarOp.HYPOT, ScalarOp.ATAN2,
    )


def emit_nvptx_math_call(
    builder: Any,
    module: ir.Module,
    op: ScalarOp,
    dtype: np.dtype,
    args: Sequence[Any],
) -> Any:
    emitter = _NVPTXMathEmitter(module, dtype)
    if op in (ScalarOp.SIN, ScalarOp.COS, ScalarOp.TAN):
        if len(args) != 1:
            raise PDGCCompileError(f"NVPTX math op {op} expects 1 arg, got {len(args)}")
        pair = builder.call(emitter.sincos_fn(), [args[0]])
        if op == ScalarOp.SIN:
            return builder.extract_value(pair, 0)
        if op == ScalarOp.COS:
            return builder.extract_value(pair, 1)
        return builder.fdiv(builder.extract_value(pair, 0), builder.extract_value(pair, 1))

    unary_map = {
        ScalarOp.EXP: emitter.exp_fn, ScalarOp.EXPM1: emitter.expm1_fn,
        ScalarOp.LOG: emitter.log_fn, ScalarOp.LOG1P: emitter.log1p_fn,
        ScalarOp.ARCSIN: emitter.asin_fn, ScalarOp.ARCCOS: emitter.acos_fn,
        ScalarOp.ARCTAN: emitter.atan_fn, ScalarOp.SINH: emitter.sinh_fn,
        ScalarOp.COSH: emitter.cosh_fn, ScalarOp.TANH: emitter.tanh_fn,
        ScalarOp.ASINH: emitter.asinh_fn, ScalarOp.ACOSH: emitter.acosh_fn,
        ScalarOp.ATANH: emitter.atanh_fn,
    }
    if op in unary_map:
        if len(args) != 1:
            raise PDGCCompileError(f"NVPTX math op {op} expects 1 arg, got {len(args)}")
        return builder.call(unary_map[op](), [args[0]])

    binary_map = {
        ScalarOp.POW: emitter.pow_fn, ScalarOp.FMOD: emitter.fmod_fn,
        ScalarOp.HYPOT: emitter.hypot_fn, ScalarOp.ATAN2: emitter.atan2_fn,
    }
    if op in binary_map:
        if len(args) != 2:
            raise PDGCCompileError(f"NVPTX math op {op} expects 2 args, got {len(args)}")
        return builder.call(binary_map[op](), [args[0], args[1]])

    raise PDGCCompileError(f"Unsupported NVPTX math op: {op}")


__all__ = ["needs_nvptx_math", "emit_nvptx_math_call"]
