from __future__ import annotations

import ctypes
from collections.abc import Callable

import llvmlite.binding as llvm
import llvmlite.ir as ir
import numpy as np
import pytest

from pdgc.compiler.ir.tensor_ir import ScalarOp
from pdgc.compiler.runtime.cuda.driver import cuda_available
from pdgc.compiler.runtime.cuda.math_emit import emit_nvptx_math_call, needs_nvptx_math
from pdgc.exceptions import PDGCCompileError


class _CudaPTXRunner:
    def __init__(self) -> None:
        llvm.initialize_all_targets()
        llvm.initialize_all_asmprinters()
        self.lib = ctypes.CDLL("libcuda.so.1")
        self._bind_cuda()
        self._check(self.lib.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        self._check(self.lib.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        maj, minor = ctypes.c_int(), ctypes.c_int()
        self._check(self.lib.cuDeviceGetAttribute(ctypes.byref(maj), 75, dev), "attr_major")
        self._check(self.lib.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev), "attr_minor")
        self.ctx = ctypes.c_void_p()
        self._check(self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), dev), "ctx_retain")
        self._check(self.lib.cuCtxSetCurrent(self.ctx), "ctx_set")
        target = llvm.Target.from_triple("nvptx64-nvidia-cuda")
        arch = f"sm_{maj.value}{minor.value}"
        self.tm = target.create_target_machine(cpu=arch, features="", opt=3)

    def _bind_cuda(self) -> None:
        c_u32 = ctypes.c_uint32
        c_u64 = ctypes.c_uint64
        c_vp = ctypes.c_void_p
        c_i32 = ctypes.c_int
        self.lib.cuInit.argtypes = [c_u32]
        self.lib.cuInit.restype = c_i32
        self.lib.cuDeviceGet.argtypes = [ctypes.POINTER(c_i32), c_i32]
        self.lib.cuDeviceGet.restype = c_i32
        self.lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(c_i32), c_i32, c_i32]
        self.lib.cuDeviceGetAttribute.restype = c_i32
        self.lib.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(c_vp), c_i32]
        self.lib.cuDevicePrimaryCtxRetain.restype = c_i32
        self.lib.cuCtxSetCurrent.argtypes = [c_vp]
        self.lib.cuCtxSetCurrent.restype = c_i32
        self.lib.cuModuleLoadData.argtypes = [ctypes.POINTER(c_vp), ctypes.c_char_p]
        self.lib.cuModuleLoadData.restype = c_i32
        self.lib.cuModuleUnload.argtypes = [c_vp]
        self.lib.cuModuleUnload.restype = c_i32
        self.lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(c_vp), c_vp, ctypes.c_char_p]
        self.lib.cuModuleGetFunction.restype = c_i32
        self.lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(c_u64), ctypes.c_size_t]
        self.lib.cuMemAlloc_v2.restype = c_i32
        self.lib.cuMemFree_v2.argtypes = [c_u64]
        self.lib.cuMemFree_v2.restype = c_i32
        self.lib.cuMemcpyHtoD_v2.argtypes = [c_u64, c_vp, ctypes.c_size_t]
        self.lib.cuMemcpyHtoD_v2.restype = c_i32
        self.lib.cuMemcpyDtoH_v2.argtypes = [c_vp, c_u64, ctypes.c_size_t]
        self.lib.cuMemcpyDtoH_v2.restype = c_i32
        self.lib.cuLaunchKernel.argtypes = [
            c_vp, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32,
            c_vp, ctypes.POINTER(c_vp), c_vp,
        ]
        self.lib.cuLaunchKernel.restype = c_i32
        self.lib.cuCtxSynchronize.argtypes = []
        self.lib.cuCtxSynchronize.restype = c_i32

    def _check(self, code: int, label: str) -> None:
        if code != 0:
            raise RuntimeError(f"CUDA error in {label}: code={code}")

    def compile_ptx(self, op: ScalarOp, dtype: np.dtype, arity: int) -> str:
        mod = ir.Module(f"nvptx_math_{op.value}")
        mod.triple = "nvptx64-nvidia-cuda"
        mod.data_layout = str(self.tm.target_data)
        ty: ir.Type = ir.DoubleType() if dtype == np.dtype(np.float64) else ir.FloatType()
        i32, i64 = ir.IntType(32), ir.IntType(64)
        ptr_ty: ir.Type = ty.as_pointer()
        arg_tys: list[ir.Type] = [ptr_ty for _ in range(arity + 1)]
        arg_tys.append(i64)
        kfn = ir.Function(mod, ir.FunctionType(ir.VoidType(), arg_tys), name="math_kernel")
        kfn.calling_convention = "ptx_kernel"

        entry = kfn.append_basic_block("entry")
        body = kfn.append_basic_block("body")
        exit_bb = kfn.append_basic_block("exit")
        b = ir.IRBuilder(entry)

        sreg_ty = ir.FunctionType(i32, [])
        ctaid = mod.declare_intrinsic("llvm.nvvm.read.ptx.sreg.ctaid.x", [], sreg_ty)
        ntid = mod.declare_intrinsic("llvm.nvvm.read.ptx.sreg.ntid.x", [], sreg_ty)
        tid = mod.declare_intrinsic("llvm.nvvm.read.ptx.sreg.tid.x", [], sreg_ty)
        idx32 = b.add(b.mul(b.call(ctaid, []), b.call(ntid, [])), b.call(tid, []))
        idx = b.zext(idx32, i64)
        b.cbranch(b.icmp_signed("<", idx, kfn.args[arity + 1]), body, exit_bb)

        b.position_at_end(body)
        in_vals = [b.load(b.gep(kfn.args[k], [idx])) for k in range(arity)]
        out_val = emit_nvptx_math_call(b, mod, op, dtype, in_vals)
        b.store(out_val, b.gep(kfn.args[arity], [idx]))
        b.branch(exit_bb)

        b.position_at_end(exit_bb)
        b.ret_void()

        mod_ref = llvm.parse_assembly(str(mod))
        mod_ref.verify()
        ptx = self.tm.emit_assembly(mod_ref)
        assert ".extern" not in ptx, f"Unexpected external symbol in PTX for {op} ({dtype})"
        return ptx

    def run_op(self, op: ScalarOp, *arrays: np.ndarray) -> np.ndarray:
        dtype = arrays[0].dtype
        n = int(arrays[0].size)
        ptx = self.compile_ptx(op, dtype, len(arrays))
        out = np.empty(n, dtype=dtype)
        cu_mod = ctypes.c_void_p()
        cu_fn = ctypes.c_void_p()
        dev_ptrs: list[ctypes.c_uint64] = []
        try:
            ptx_bytes = ptx.encode("utf-8")
            self._check(self.lib.cuModuleLoadData(ctypes.byref(cu_mod), ptx_bytes), "load")
            self._check(
                self.lib.cuModuleGetFunction(ctypes.byref(cu_fn), cu_mod, b"math_kernel"),
                "fn",
            )
            for arr in arrays:
                c_arr = np.ascontiguousarray(arr)
                dptr = ctypes.c_uint64()
                self._check(self.lib.cuMemAlloc_v2(ctypes.byref(dptr), c_arr.nbytes), "alloc_in")
                dev_ptrs.append(dptr)
                src = ctypes.c_void_p(c_arr.ctypes.data)
                self._check(self.lib.cuMemcpyHtoD_v2(dptr, src, c_arr.nbytes), "htod")
            d_out = ctypes.c_uint64()
            self._check(self.lib.cuMemAlloc_v2(ctypes.byref(d_out), out.nbytes), "alloc_out")
            dev_ptrs.append(d_out)

            n_arg = ctypes.c_int64(n)
            raw_args = [ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in dev_ptrs]
            raw_args.append(ctypes.cast(ctypes.byref(n_arg), ctypes.c_void_p))
            param_arr = (ctypes.c_void_p * len(raw_args))(*raw_args)

            block_x = 128
            grid_x = (n + block_x - 1) // block_x
            self._check(
                self.lib.cuLaunchKernel(
                    cu_fn, grid_x, 1, 1, block_x, 1, 1, 0,
                    ctypes.c_void_p(0), param_arr, ctypes.c_void_p(0),
                ),
                "launch",
            )
            self._check(self.lib.cuCtxSynchronize(), "sync")
            self._check(
                self.lib.cuMemcpyDtoH_v2(ctypes.c_void_p(out.ctypes.data), d_out, out.nbytes),
                "dtoh",
            )
        finally:
            for dptr in dev_ptrs:
                self.lib.cuMemFree_v2(dptr)
            if cu_mod.value:
                self.lib.cuModuleUnload(cu_mod)
        return out


@pytest.fixture(scope="module")
def cuda_runner() -> _CudaPTXRunner:
    if not cuda_available():
        pytest.skip("CUDA GPU unavailable")
    return _CudaPTXRunner()


def _assert_parity(
    got: np.ndarray,
    ref: np.ndarray,
    dtype: np.dtype,
    check_zero_sign: bool = True,
) -> None:
    assert got.dtype == dtype
    assert np.array_equal(np.isnan(got), np.isnan(ref))
    assert np.array_equal(np.isposinf(got), np.isposinf(ref))
    assert np.array_equal(np.isneginf(got), np.isneginf(ref))
    fin = np.isfinite(ref)
    assert np.all(np.isfinite(got[fin]))
    rtol = 1e-12 if dtype == np.dtype(np.float64) else 1e-5
    atol = 1e-12 if dtype == np.dtype(np.float64) else 1e-5
    np.testing.assert_allclose(got[fin], ref[fin], rtol=rtol, atol=atol)
    if check_zero_sign:
        both_zero = fin & (ref == 0.0) & (got == 0.0)
        if np.any(both_zero):
            assert np.array_equal(np.signbit(got[both_zero]), np.signbit(ref[both_zero]))


def _unary_inputs(op: ScalarOp, dtype: np.dtype) -> np.ndarray:
    is_f64 = dtype == np.dtype(np.float64)
    inf, nan = float("inf"), float("nan")
    tiny = 1e-12 if is_f64 else 1e-6
    sub = 1e-315 if is_f64 else 1e-41

    if op in (ScalarOp.EXP, ScalarOp.EXPM1):
        vals = [
            -1000.0, -745.0 if is_f64 else -103.5, -740.0 if is_f64 else -100.0,
            -700.0 if is_f64 else -88.0, -50.0, -10.0, -1.0, -0.36, -0.34, -0.1,
            -1e-3, -1e-5, -tiny, -0.0, 0.0, tiny, 1e-5, 1e-3, 0.1, 0.34, 0.36,
            1.0, 10.0, 50.0, 709.0 if is_f64 else 88.5, 709.78 if is_f64 else 88.72,
            710.0 if is_f64 else 89.0, 1000.0, -inf, inf, nan,
        ]
        vals.extend(np.linspace(-20.0, 20.0, 200).tolist())
    elif op == ScalarOp.LOG:
        vals = [
            -10.0, -1.0, -0.0, 0.0, sub, 1e-300 if is_f64 else 1e-35, 1e-10, 1e-4,
            0.25, 0.5, 0.707, 0.708, 1.0 - tiny, 1.0, 1.0 + tiny, 1.414, 1.415,
            2.0, np.e, 10.0, 1e6, 1e300 if is_f64 else 1e35, inf, -inf, nan,
        ]
        vals.extend(np.geomspace(1e-6, 1e6, 200).tolist())
    elif op == ScalarOp.LOG1P:
        vals = [
            -2.0, -1.0001, -1.0, -0.9999, -0.5, -0.3, -0.28, -0.1, -1e-4, -tiny,
            -0.0, 0.0, tiny, 1e-4, 0.1, 0.28, 0.3, 0.5, 1.0, 2.0, 10.0, 1e6,
            1e300 if is_f64 else 1e35, inf, -inf, nan,
        ]
        vals.extend(np.linspace(-0.99, 20.0, 200).tolist())
    elif op in (ScalarOp.SIN, ScalarOp.COS, ScalarOp.TAN):
        vals = [
            -1e6, -1e4, -1000.0, -100.0, -10.0, -np.pi, -np.pi / 2, -np.pi / 4,
            -1.0, -1e-4, -tiny, -0.0, 0.0, tiny, 1e-4, 1.0, np.pi / 4,
            np.pi / 2, np.pi, 10.0, 100.0, 1000.0, 1e4, 1e6, -inf, inf, nan,
        ]
        for k in (1, 10, 1000, 636620):
            base = k * (np.pi / 2.0)
            vals.extend([base - 1e-6, base, base + 1e-6, -(base - 1e-6), -base, -(base + 1e-6)])
        vals.extend(np.linspace(-100.0, 100.0, 300).tolist())
    elif op in (ScalarOp.ARCSIN, ScalarOp.ARCCOS):
        vals = [
            -2.0, -1.001, -1.0, -1.0 + 1e-6, -0.99, -0.7, -0.5, -0.1, -tiny,
            -0.0, 0.0, tiny, 0.1, 0.5, 0.7, 0.99, 1.0 - 1e-6, 1.0, 1.001, 2.0,
            -inf, inf, nan,
        ]
        vals.extend(np.linspace(-1.0, 1.0, 200).tolist())
    elif op == ScalarOp.ARCTAN:
        vals = [
            -1e10, -100.0, -2.5, -2.4142, -1.0, -0.415, -0.414, -0.1, -tiny,
            -0.0, 0.0, tiny, 0.1, 0.414, 0.415, 1.0, 2.4142, 2.5, 100.0, 1e10,
            -inf, inf, nan,
        ]
        vals.extend(np.linspace(-10.0, 10.0, 200).tolist())
    elif op in (ScalarOp.SINH, ScalarOp.COSH):
        hi_fin = 710.0 if is_f64 else 89.0
        vals = [
            -1000.0, -hi_fin, -(709.0 if is_f64 else 88.0), -50.0, -10.0, -1.0,
            -1e-3, -tiny, -0.0, 0.0, tiny, 1e-3, 1.0, 10.0, 50.0,
            709.0 if is_f64 else 88.0, hi_fin, 1000.0, -inf, inf, nan,
        ]
        vals.extend(np.linspace(-20.0, 20.0, 200).tolist())
    elif op == ScalarOp.TANH:
        vals = [
            -1000.0, -50.0, -20.0, -5.0, -1.0, -1e-3, -tiny, -0.0, 0.0, tiny,
            1e-3, 1.0, 5.0, 20.0, 50.0, 1000.0, -inf, inf, nan,
        ]
        vals.extend(np.linspace(-10.0, 10.0, 200).tolist())
    elif op == ScalarOp.ASINH:
        vals = [
            -1e300 if is_f64 else -1e35, -1e9 if is_f64 else -1e5, -100.0, -1.0,
            -1e-4, -tiny, -0.0, 0.0, tiny, 1e-4, 1.0, 100.0,
            1e9 if is_f64 else 1e5, 1e300 if is_f64 else 1e35, -inf, inf, nan,
        ]
        vals.extend(np.linspace(-50.0, 50.0, 200).tolist())
    elif op == ScalarOp.ACOSH:
        vals = [
            -10.0, 0.0, 0.999, 1.0, 1.0 + tiny, 1.0 + 1e-5, 1.1, 2.0, 10.0, 1e5,
            1e9 if is_f64 else 1e5, 1e300 if is_f64 else 1e35, -inf, inf, nan,
        ]
        vals.extend(np.geomspace(1.0, 1e6, 200).tolist())
    elif op == ScalarOp.ATANH:
        vals = [
            -2.0, -1.001, -1.0, -1.0 + 1e-6, -0.99, -0.5, -1e-4, -tiny, -0.0,
            0.0, tiny, 1e-4, 0.5, 0.99, 1.0 - 1e-6, 1.0, 1.001, 2.0, -inf, inf, nan,
        ]
        vals.extend(np.linspace(-0.999, 0.999, 200).tolist())
    else:
        raise AssertionError(op)
    return np.asarray(vals, dtype=dtype)


def _binary_inputs(op: ScalarOp, dtype: np.dtype) -> tuple[np.ndarray, np.ndarray]:
    is_f64 = dtype == np.dtype(np.float64)
    inf, nan = float("inf"), float("nan")
    big = 1e300 if is_f64 else 1e30
    sub = 1e-310 if is_f64 else 1e-40

    if op == ScalarOp.POW:
        pairs = [
            (2.0, 3.0), (2.0, -3.0), (2.0, 0.5), (10.0, 30.0 if not is_f64 else 200.0),
            (1.0001, 1000.0), (0.5, 10.0), (3.5, 2.7), (0.1, -2.5),
            (-2.0, 3.0), (-2.0, 2.0), (-2.0, -3.0), (-2.0, -2.0), (-2.0, 0.5), (-2.0, -0.5),
            (0.0, 0.0), (-0.0, 0.0), (nan, 0.0), (inf, 0.0), (-inf, -0.0),
            (1.0, nan), (1.0, inf), (1.0, -inf), (-1.0, inf), (-1.0, -inf),
            (2.0, inf), (2.0, -inf), (0.5, inf), (0.5, -inf),
            (0.0, 3.0), (-0.0, 3.0), (-0.0, 2.0), (0.0, -3.0), (-0.0, -3.0), (-0.0, -2.0),
            (inf, 2.0), (inf, -2.0), (-inf, 3.0), (-inf, 2.0), (-inf, -3.0), (-inf, -2.0),
            (nan, 2.0), (2.0, nan), (1e-20, 2.0), (2.0, 1000.0 if is_f64 else 120.0),
            (1.0 + 1e-6, 1e6), (1.0 - 1e-6, 1e6), (10.0, 300.0 if is_f64 else 37.0),
        ]
        xs = [p[0] for p in pairs] + np.linspace(0.05, 5.0, 100).tolist()
        ys = [p[1] for p in pairs] + np.linspace(-4.0, 4.0, 100).tolist()
    elif op == ScalarOp.FMOD:
        pairs = [
            (5.5, 2.0), (-5.5, 2.0), (5.5, -2.0), (-5.5, -2.0),
            (4.0, 2.0), (-4.0, 2.0), (0.0, 2.0), (-0.0, 2.0),
            (1.5, 3.0), (-1.5, 3.0), (1000.0, 0.3), (-1000.0, 0.3),
            (1e20 if is_f64 else 1e10, 0.3), (big, 0.7), (big, sub), (sub * 7.5, sub * 2.0),
            (3.0, inf), (-3.0, inf), (3.0, -inf), (-3.0, -inf),
            (inf, 2.0), (-inf, 2.0), (2.0, 0.0), (2.0, -0.0), (0.0, 0.0),
            (nan, 2.0), (2.0, nan), (inf, inf),
        ]
        xs = [p[0] for p in pairs] + np.linspace(-50.0, 50.0, 100).tolist()
        ys = [p[1] for p in pairs] + np.linspace(0.1, 7.3, 100).tolist()
    elif op == ScalarOp.HYPOT:
        pairs = [
            (3.0, 4.0), (-3.0, 4.0), (3.0, -4.0), (-3.0, -4.0),
            (0.0, 0.0), (-0.0, -0.0), (0.0, 5.0), (5.0, 0.0),
            (big, big), (sub, sub), (1e-10, 1.0), (1.0, 1e-10),
            (inf, 0.0), (0.0, -inf), (inf, nan), (nan, -inf),
            (nan, 1.0), (1.0, nan), (nan, nan),
        ]
        xs = [p[0] for p in pairs] + np.linspace(-20.0, 20.0, 100).tolist()
        ys = [p[1] for p in pairs] + np.linspace(-20.0, 20.0, 100).tolist()
    elif op == ScalarOp.ATAN2:
        pairs = [
            (0.0, 0.0), (-0.0, 0.0), (0.0, -0.0), (-0.0, -0.0),
            (1.0, 0.0), (-1.0, 0.0), (1.0, -0.0), (-1.0, -0.0),
            (0.0, 1.0), (-0.0, 1.0), (0.0, -1.0), (-0.0, -1.0),
            (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0),
            (big, 1.0), (1.0, big), (big, -big), (sub, sub),
            (inf, 1.0), (-inf, 1.0), (inf, -1.0), (-inf, -1.0),
            (1.0, inf), (-1.0, inf), (1.0, -inf), (-1.0, -inf),
            (inf, inf), (-inf, inf), (inf, -inf), (-inf, -inf),
            (nan, 1.0), (1.0, nan), (nan, nan),
        ]
        ang = np.linspace(-np.pi, np.pi, 100)
        xs = [p[0] for p in pairs] + np.sin(ang).tolist()
        ys = [p[1] for p in pairs] + np.cos(ang).tolist()
    else:
        raise AssertionError(op)
    return np.asarray(xs, dtype=dtype), np.asarray(ys, dtype=dtype)


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("dtype", [np.dtype(np.float64), np.dtype(np.float32)])
@pytest.mark.parametrize(
    ("op", "np_fn"),
    [
        (ScalarOp.EXP, np.exp),
        (ScalarOp.EXPM1, np.expm1),
        (ScalarOp.LOG, np.log),
        (ScalarOp.LOG1P, np.log1p),
        (ScalarOp.SIN, np.sin),
        (ScalarOp.COS, np.cos),
        (ScalarOp.TAN, np.tan),
        (ScalarOp.ARCSIN, np.arcsin),
        (ScalarOp.ARCCOS, np.arccos),
        (ScalarOp.ARCTAN, np.arctan),
        (ScalarOp.TANH, np.tanh),
        (ScalarOp.SINH, np.sinh),
        (ScalarOp.COSH, np.cosh),
        (ScalarOp.ASINH, np.arcsinh),
        (ScalarOp.ACOSH, np.arccosh),
        (ScalarOp.ATANH, np.arctanh),
    ],
)
def test_cuda_unary_math_parity(
    cuda_runner: _CudaPTXRunner,
    op: ScalarOp,
    np_fn: Callable[[np.ndarray], np.ndarray],
    dtype: np.dtype,
) -> None:
    x = _unary_inputs(op, dtype)
    got = cuda_runner.run_op(op, x)
    with np.errstate(all="ignore"):
        ref = np.asarray(np_fn(x), dtype=dtype)
    _assert_parity(got, ref, dtype)


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("dtype", [np.dtype(np.float64), np.dtype(np.float32)])
@pytest.mark.parametrize(
    ("op", "np_fn"),
    [
        (ScalarOp.POW, np.power),
        (ScalarOp.FMOD, np.fmod),
        (ScalarOp.HYPOT, np.hypot),
        (ScalarOp.ATAN2, np.arctan2),
    ],
)
def test_cuda_binary_math_parity(
    cuda_runner: _CudaPTXRunner,
    op: ScalarOp,
    np_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    dtype: np.dtype,
) -> None:
    x, y = _binary_inputs(op, dtype)
    got = cuda_runner.run_op(op, x, y)
    with np.errstate(all="ignore"):
        ref = np.asarray(np_fn(x, y), dtype=dtype)
    _assert_parity(got, ref, dtype)


def test_needs_nvptx_math_and_error_contracts() -> None:
    expected_true = {
        ScalarOp.EXP, ScalarOp.EXPM1, ScalarOp.LOG, ScalarOp.LOG1P,
        ScalarOp.SIN, ScalarOp.COS, ScalarOp.TAN,
        ScalarOp.ARCSIN, ScalarOp.ARCCOS, ScalarOp.ARCTAN,
        ScalarOp.TANH, ScalarOp.SINH, ScalarOp.COSH,
        ScalarOp.ASINH, ScalarOp.ACOSH, ScalarOp.ATANH,
        ScalarOp.POW, ScalarOp.FMOD, ScalarOp.HYPOT, ScalarOp.ATAN2,
    }
    for op in ScalarOp:
        assert needs_nvptx_math(op) is (op in expected_true)

    mod = ir.Module("contract_test")
    fn = ir.Function(mod, ir.FunctionType(ir.DoubleType(), [ir.DoubleType()]), name="f")
    b = ir.IRBuilder(fn.append_basic_block("entry"))
    x = fn.args[0]

    v1 = emit_nvptx_math_call(b, mod, ScalarOp.EXP, np.dtype(np.float64), [x])
    v2 = emit_nvptx_math_call(b, mod, ScalarOp.EXP, np.dtype(np.float64), [v1])
    v3 = emit_nvptx_math_call(b, mod, ScalarOp.SIN, np.dtype(np.float64), [v2])
    v4 = emit_nvptx_math_call(b, mod, ScalarOp.COS, np.dtype(np.float64), [v3])
    v5 = emit_nvptx_math_call(b, mod, ScalarOp.TAN, np.dtype(np.float64), [v4])
    b.ret(v5)
    for helper_name in ("__pdgc_nvptx_exp_f64", "__pdgc_nvptx_sincos_f64"):
        helper = mod.globals[helper_name]
        assert isinstance(helper, ir.Function)
        assert helper.linkage == "internal"
        assert sum(1 for k in mod.globals if k.startswith(helper_name)) == 1

    with pytest.raises(PDGCCompileError):
        emit_nvptx_math_call(b, mod, ScalarOp.ADD, np.dtype(np.float64), [x, x])
    with pytest.raises(PDGCCompileError):
        emit_nvptx_math_call(b, mod, ScalarOp.EXP, np.dtype(np.int64), [x])
    with pytest.raises(PDGCCompileError):
        emit_nvptx_math_call(b, mod, ScalarOp.EXP, np.dtype(np.float64), [x, x])
    with pytest.raises(PDGCCompileError):
        emit_nvptx_math_call(b, mod, ScalarOp.POW, np.dtype(np.float64), [x])
