from __future__ import annotations

import math

import llvmlite.ir as ir
import numpy as np

from ....exceptions import PDGCCompileError


class _NVPTXMathCore:
    def __init__(self, module: ir.Module, dtype: np.dtype) -> None:
        self.module = module
        self.dtype = dtype
        if dtype == np.dtype(np.float64):
            self.is_f64 = True
            self.ty: ir.Type = ir.DoubleType()
            self.ity: ir.Type = ir.IntType(64)
            self.suf = "f64"
        elif dtype == np.dtype(np.float32):
            self.is_f64 = False
            self.ty = ir.FloatType()
            self.ity = ir.IntType(32)
            self.suf = "f32"
        else:
            raise PDGCCompileError(f"NVPTX math requires float32 or float64, got {dtype}")

    def _c(self, value: float) -> ir.Constant:
        return ir.Constant(self.ty, value)

    def _ic(self, value: int) -> ir.Constant:
        return ir.Constant(self.ity, value)

    def _new_fn(self, name: str, arity: int) -> tuple[ir.Function, ir.IRBuilder]:
        fn = ir.Function(self.module, ir.FunctionType(self.ty, [self.ty] * arity), name=name)
        fn.linkage = "internal"
        return fn, ir.IRBuilder(fn.append_basic_block("entry"))

    def _fma(self) -> ir.Function:
        ty = self.ty
        return self.module.declare_intrinsic("llvm.fma", [ty], ir.FunctionType(ty, [ty, ty, ty]))

    def _unary_intr(self, name: str) -> ir.Function:
        return self.module.declare_intrinsic(name, [self.ty])

    def _binary_intr(self, name: str) -> ir.Function:
        ty = self.ty
        return self.module.declare_intrinsic(name, [ty], ir.FunctionType(ty, [ty, ty]))

    def exp_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_exp_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        fn, b = self._new_fn(fn_name, 1)
        x = fn.args[0]
        fma, floor_fn = self._fma(), self._unary_intr("llvm.floor")

        if self.is_f64:
            hi_bound, lo_bound = 710.0, -746.0
            ln2_hi, ln2_lo = 0.6931471805599453, 2.3190468138462996e-17
            bias, mant_bits, deg = 1023, 52, 12
        else:
            hi_bound, lo_bound = 89.0, -105.0
            ln2_hi, ln2_lo = 0.6931471824645996, -1.9046542121259336e-09
            bias, mant_bits, deg = 127, 23, 7

        zero, one = self._c(0.0), self._c(1.0)
        is_nan = b.fcmp_unordered("uno", x, x)
        is_ovf = b.fcmp_ordered(">", x, self._c(hi_bound))
        is_udf = b.fcmp_ordered("<", x, self._c(lo_bound))
        xc = b.select(b.or_(is_nan, b.or_(is_ovf, is_udf)), zero, x)

        k_f = b.call(floor_fn, [b.call(fma, [xc, self._c(1.4426950408889634), self._c(0.5)])])
        neg_kf = b.fneg(k_f)
        r = b.call(fma, [neg_kf, self._c(ln2_hi), xc])
        r = b.call(fma, [neg_kf, self._c(ln2_lo), r])

        p = self._c(1.0 / math.factorial(deg))
        for k in range(deg - 1, 1, -1):
            p = b.call(fma, [r, p, self._c(1.0 / math.factorial(k))])
        poly = b.call(fma, [r, b.call(fma, [r, p, one]), one])

        k_i = b.fptosi(k_f, self.ity)
        k1 = b.ashr(k_i, self._ic(1))
        k2 = b.sub(k_i, k1)
        bias_c, shift_c = self._ic(bias), self._ic(mant_bits)
        s1 = b.bitcast(b.shl(b.add(k1, bias_c), shift_c), self.ty)
        s2 = b.bitcast(b.shl(b.add(k2, bias_c), shift_c), self.ty)
        scaled = b.fmul(b.fmul(poly, s1), s2)

        res = b.select(is_ovf, self._c(float("inf")), b.select(is_udf, zero, scaled))
        b.ret(b.select(is_nan, self._c(float("nan")), res))
        return fn

    def expm1_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_expm1_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        exp_fn = self.exp_fn()
        fn, b = self._new_fn(fn_name, 1)
        x = fn.args[0]
        fma, fabs = self._fma(), self._unary_intr("llvm.fabs")
        deg = 12 if self.is_f64 else 7

        is_small = b.fcmp_ordered("<", b.call(fabs, [x]), self._c(0.35))
        is_zero = b.fcmp_ordered("==", x, self._c(0.0))

        p = self._c(1.0 / math.factorial(deg))
        for k in range(deg - 1, 1, -1):
            p = b.call(fma, [x, p, self._c(1.0 / math.factorial(k))])
        small_res = b.call(fma, [b.fmul(x, x), p, x])
        large_res = b.fsub(b.call(exp_fn, [x]), self._c(1.0))
        b.ret(b.select(is_zero, x, b.select(is_small, small_res, large_res)))
        return fn

    def log_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_log_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        fn, b = self._new_fn(fn_name, 1)
        x = fn.args[0]
        fma = self._fma()

        if self.is_f64:
            ln2_hi, ln2_lo = 0.6931471805599453, 2.3190468138462996e-17
            min_norm, norm_scale, norm_exp = 2.2250738585072014e-308, 18014398509481984.0, -54
            bias, mant_bits, max_odd = 1023, 52, 19
        else:
            ln2_hi, ln2_lo = 0.6931471824645996, -1.9046542121259336e-09
            min_norm, norm_scale, norm_exp = 1.1754943508222875e-38, 33554432.0, -25
            bias, mant_bits, max_odd = 127, 23, 9

        zero, one, pos_inf = self._c(0.0), self._c(1.0), self._c(float("inf"))
        is_bad = b.fcmp_unordered("<", x, zero)
        is_zero = b.fcmp_ordered("==", x, zero)
        is_inf = b.fcmp_ordered("==", x, pos_inf)
        xc = b.select(b.or_(is_bad, b.or_(is_zero, is_inf)), one, x)

        is_sub = b.fcmp_ordered("<", xc, self._c(min_norm))
        xn = b.select(is_sub, b.fmul(xc, self._c(norm_scale)), xc)
        e_adj = b.select(is_sub, self._ic(norm_exp), self._ic(0))

        bits = b.bitcast(xn, self.ity)
        e = b.add(b.sub(b.lshr(bits, self._ic(mant_bits)), self._ic(bias)), e_adj)
        mant_mask = self._ic((1 << mant_bits) - 1)
        m = b.bitcast(b.or_(b.and_(bits, mant_mask), self._ic(bias << mant_bits)), self.ty)
        gt_s2 = b.fcmp_ordered(">", m, self._c(1.4142135623730951))
        m = b.select(gt_s2, b.fmul(m, self._c(0.5)), m)
        e = b.select(gt_s2, b.add(e, self._ic(1)), e)

        s = b.fdiv(b.fsub(m, one), b.fadd(m, one))
        w = b.fmul(s, s)
        p = self._c(1.0 / max_odd)
        for k in range(max_odd - 2, 1, -2):
            p = b.call(fma, [w, p, self._c(1.0 / k)])
        two_s = b.fadd(s, s)
        log_m = b.call(fma, [two_s, b.fmul(w, p), two_s])

        ef = b.sitofp(e, self.ty)
        res = b.call(fma, [ef, self._c(ln2_hi), b.call(fma, [ef, self._c(ln2_lo), log_m])])
        res = b.select(is_zero, self._c(float("-inf")), b.select(is_inf, pos_inf, res))
        b.ret(b.select(is_bad, self._c(float("nan")), res))
        return fn

    def log1p_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_log1p_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        log_fn = self.log_fn()
        fn, b = self._new_fn(fn_name, 1)
        x = fn.args[0]
        fma, fabs = self._fma(), self._unary_intr("llvm.fabs")
        max_odd = 19 if self.is_f64 else 9

        zero, one = self._c(0.0), self._c(1.0)
        neg_one, pos_inf = self._c(-1.0), self._c(float("inf"))
        is_bad = b.fcmp_unordered("<", x, neg_one)
        is_neg_one = b.fcmp_ordered("==", x, neg_one)
        is_inf = b.fcmp_ordered("==", x, pos_inf)
        is_zero = b.fcmp_ordered("==", x, zero)
        is_small = b.fcmp_ordered("<", b.call(fabs, [x]), self._c(0.29))

        x_sm = b.select(is_small, x, zero)
        u = b.fdiv(x_sm, b.fadd(self._c(2.0), x_sm))
        w = b.fmul(u, u)
        p = self._c(1.0 / max_odd)
        for k in range(max_odd - 2, 1, -2):
            p = b.call(fma, [w, p, self._c(1.0 / k)])
        two_u = b.fadd(u, u)
        small_res = b.call(fma, [two_u, b.fmul(w, p), two_u])

        x_lg = b.select(b.or_(is_bad, b.or_(is_neg_one, b.or_(is_inf, is_small))), one, x)
        y = b.fadd(one, x_lg)
        gt1 = b.fcmp_ordered(">", x_lg, one)
        corr = b.select(gt1, b.fsub(one, b.fsub(y, x_lg)), b.fsub(x_lg, b.fsub(y, one)))
        large_res = b.fadd(b.call(log_fn, [y]), b.fdiv(corr, y))

        res = b.select(is_zero, x, b.select(is_small, small_res, large_res))
        res = b.select(is_neg_one, self._c(float("-inf")), b.select(is_inf, pos_inf, res))
        b.ret(b.select(is_bad, self._c(float("nan")), res))
        return fn

    def sincos_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_sincos_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        ret_ty = ir.LiteralStructType([self.ty, self.ty])
        fn = ir.Function(self.module, ir.FunctionType(ret_ty, [self.ty]), name=fn_name)
        fn.linkage = "internal"
        b = ir.IRBuilder(fn.append_basic_block("entry"))
        x = fn.args[0]
        fma = self._fma()
        fabs, floor_fn = self._unary_intr("llvm.fabs"), self._unary_intr("llvm.floor")

        if self.is_f64:
            pio2 = (1.5707963267948966, 6.123233995736766e-17, -1.4973849048591698e-33)
            deg = 8
        else:
            pio2 = (1.5707963705062866, -4.371138828673793e-08, -1.7151245100058819e-15)
            deg = 4

        zero = self._c(0.0)
        is_finite = b.fcmp_ordered("<", b.call(fabs, [x]), self._c(float("inf")))
        xc = b.select(is_finite, x, zero)

        k_f = b.call(floor_fn, [b.call(fma, [xc, self._c(0.6366197723675814), self._c(0.5)])])
        neg_kf = b.fneg(k_f)
        r = b.call(fma, [neg_kf, self._c(pio2[0]), xc])
        r = b.call(fma, [neg_kf, self._c(pio2[1]), r])
        r = b.call(fma, [neg_kf, self._c(pio2[2]), r])
        r2 = b.fmul(r, r)

        ps = self._c(((-1.0) ** deg) / math.factorial(2 * deg + 1))
        pc = self._c(((-1.0) ** deg) / math.factorial(2 * deg))
        for k in range(deg - 1, 0, -1):
            ps = b.call(fma, [r2, ps, self._c(((-1.0) ** k) / math.factorial(2 * k + 1))])
            pc = b.call(fma, [r2, pc, self._c(((-1.0) ** k) / math.factorial(2 * k))])
        s = b.call(fma, [b.fmul(r, r2), ps, r])
        c = b.call(fma, [r2, pc, self._c(1.0)])

        q_turn = b.call(floor_fn, [b.fmul(k_f, self._c(0.25))])
        q_f = b.fsub(k_f, b.fmul(self._c(4.0), q_turn))
        i32 = ir.IntType(32)
        q = b.fptosi(q_f, i32)
        q0 = b.icmp_unsigned("!=", b.and_(q, ir.Constant(i32, 1)), ir.Constant(i32, 0))
        q1 = b.icmp_unsigned("!=", b.and_(q, ir.Constant(i32, 2)), ir.Constant(i32, 0))

        s_base, c_base = b.select(q0, c, s), b.select(q0, b.fneg(s), c)
        s_val = b.select(b.fcmp_ordered("==", xc, zero), xc, b.select(q1, b.fneg(s_base), s_base))
        c_val = b.select(q1, b.fneg(c_base), c_base)

        nan_c = self._c(float("nan"))
        agg = ir.Constant(ret_ty, ir.Undefined)
        agg = b.insert_value(agg, b.select(is_finite, s_val, nan_c), 0)
        agg = b.insert_value(agg, b.select(is_finite, c_val, nan_c), 1)
        b.ret(agg)
        return fn

    def atan_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_atan_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        fn, b = self._new_fn(fn_name, 1)
        x = fn.args[0]
        fma, fabs = self._fma(), self._unary_intr("llvm.fabs")
        copysign = self._binary_intr("llvm.copysign")

        if self.is_f64:
            pio2_hi, pio2_lo = 1.5707963267948966, 6.123233995736766e-17
            pio4_hi, pio4_lo = 0.7853981633974483, 3.061616997868383e-17
            coeffs: tuple[float, ...] = (
                0.013314612577355788, -0.03161242952033842, 0.044245182458186316,
                -0.051996265498177825, 0.05874285896416272, -0.06665975224341616,
                0.07692268331721544, -0.09090907658224728, 0.11111111080163202,
                -0.14285714285376447, 0.19999999999998824, -0.33333333333333337,
            )
        else:
            pio2_hi, pio2_lo = 1.5707963705062866, -4.371138828673793e-08
            pio4_hi, pio4_lo = 0.7853981852531433, -2.1855694143368964e-08
            coeffs = (
                0.050481385066647726, -0.08624676143267321, 0.11071365021622714,
                -0.14284151193612973, 0.19999977258687957, -0.333333332792548,
            )

        zero, one = self._c(0.0), self._c(1.0)
        is_nan = b.fcmp_unordered("uno", x, x)
        ax = b.call(fabs, [x])
        gt2 = b.fcmp_ordered(">", ax, self._c(2.4142135623730951))
        gt1 = b.fcmp_ordered(">", ax, self._c(0.41421356237309505))

        z_hi = b.fdiv(self._c(-1.0), ax)
        z_mid = b.fdiv(b.fsub(ax, one), b.fadd(ax, one))
        z = b.select(is_nan, zero, b.select(gt2, z_hi, b.select(gt1, z_mid, ax)))
        off_hi = b.select(gt2, self._c(pio2_hi), b.select(gt1, self._c(pio4_hi), zero))
        off_lo = b.select(gt2, self._c(pio2_lo), b.select(gt1, self._c(pio4_lo), zero))

        w = b.fmul(z, z)
        p = self._c(coeffs[0])
        for c in coeffs[1:]:
            p = b.call(fma, [w, p, self._c(c)])
        atan_z = b.call(fma, [b.fmul(z, w), p, z])
        signed = b.call(copysign, [b.fadd(off_hi, b.fadd(atan_z, off_lo)), x])
        b.ret(b.select(is_nan, self._c(float("nan")), signed))
        return fn

    def atan2_fn(self) -> ir.Function:
        fn_name = f"__pdgc_nvptx_atan2_{self.suf}"
        if isinstance(existing := self.module.globals.get(fn_name), ir.Function):
            return existing
        atan_fn = self.atan_fn()
        fn, b = self._new_fn(fn_name, 2)
        y, x = fn.args[0], fn.args[1]
        fabs, copysign = self._unary_intr("llvm.fabs"), self._binary_intr("llvm.copysign")
        zero, pos_inf, pi_c = self._c(0.0), self._c(float("inf")), self._c(3.141592653589793)

        any_nan = b.fcmp_unordered("uno", y, x)
        ay, ax = b.call(fabs, [y]), b.call(fabs, [x])
        y_zero = b.fcmp_ordered("==", y, zero)
        both_inf = b.and_(b.fcmp_ordered("==", ay, pos_inf), b.fcmp_ordered("==", ax, pos_inf))
        x_neg = b.icmp_signed("<", b.bitcast(x, self.ity), self._ic(0))

        is_spec = b.or_(any_nan, b.or_(y_zero, both_inf))
        ratio = b.fdiv(b.select(is_spec, zero, ay), b.select(is_spec, self._c(1.0), ax))
        a = b.call(atan_fn, [ratio])
        mag = b.select(x_neg, b.fsub(pi_c, a), a)
        inf_ang = b.select(x_neg, self._c(2.356194490192345), self._c(0.7853981633974483))
        mag = b.select(y_zero, b.select(x_neg, pi_c, zero), b.select(both_inf, inf_ang, mag))
        b.ret(b.select(any_nan, self._c(float("nan")), b.call(copysign, [mag, y])))
        return fn


__all__ = ["_NVPTXMathCore"]
