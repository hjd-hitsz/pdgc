from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import llvmlite.binding as llvm
import llvmlite.ir as ir
import numpy as np
import pytest

import vectro as vt
from vectro.compiler.ir import (
    BatchLoop,
    BufferSpec,
    CSCSparseAccum,
    DirectLoad,
    KernelIR,
    ScalarGraph,
    ScalarNode,
    ScalarOp,
)
from vectro.compiler.ir import tensor_ir as tir
from vectro.compiler.passes import optimize_and_lower
from vectro.compiler.runtime.llvm import _solver_common as sc
from vectro.compiler.runtime.llvm._ir_kit import WorkspaceLayoutBuilder, align64
from vectro.compiler.runtime.llvm._simd_emit import detect_simd_width
from vectro.compiler.runtime.llvm.engine import (
    LLVMJITEngine,
    compile_kernel_llvm,
    compile_module_function,
)
from vectro.compiler.runtime.llvm.kernel_emit import emit_kernel_module, has_range_entry
from vectro.compiler.runtime.parallel import dispatch_range_chunks, partition_aligned_ranges
from vectro.exceptions import VectroBoundsError
from vectro.typing.shapes import DimExpr, HybridShape, SymDim


def _add(
    nodes: list[tir.TensorNode],
    op: tir.TensorOp,
    args: tuple[int, ...],
    shape: HybridShape,
    dtype: np.dtype,
    payload: tir.OpPayload,
) -> int:
    nid = len(nodes)
    nodes.append(tir.TensorNode(nid, op, args, shape, dtype, payload))
    return nid


def _emit_opt_assembly(module: ir.Module, opt_level: int = 3) -> str:
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    llmod = llvm.parse_assembly(str(module))
    llmod.verify()
    tm = llvm.Target.from_default_triple().create_target_machine(
        cpu=llvm.get_host_cpu_name(),
        features=llvm.get_host_cpu_features().flatten(),
        opt=opt_level,
    )
    pto = llvm.create_pipeline_tuning_options(speed_level=opt_level)
    pb = llvm.create_pass_builder(tm, pto)
    pb.getModulePassManager().run(llmod, pb)
    return str(tm.emit_assembly(llmod))


def _assert_has_vector_instructions(asm: str) -> None:
    feats = llvm.get_host_cpu_features()
    if feats.get("avx512f") or feats.get("avx2") or feats.get("avx"):
        assert "ymm" in asm or "zmm" in asm
        assert any(
            op in asm
            for op in ("vfmadd", "vmulpd", "vaddpd", "vmulps", "vaddps", "vsubpd", "vsubps")
        )
    elif feats.get("neon") or llvm.get_default_triple().startswith(("aarch64", "arm64")):
        assert any(op in asm for op in (".2d", ".4s", "fmla", "fmul", "fadd"))
    elif feats.get("sse2"):
        assert "xmm" in asm


def _emit_solver_ops_module(fn_name: str, dt: np.dtype) -> ir.Module:
    mod = ir.Module(f"m_{fn_name}")
    ty = ir.DoubleType() if dt == np.dtype(np.float64) else ir.FloatType()
    pt = ty.as_pointer()
    fn = ir.Function(mod, ir.FunctionType(ty, [pt, pt, pt, pt, pt, ty, ir.IntType(64)]), fn_name)
    bld = ir.IRBuilder(fn.append_basic_block("entry"))
    a_p, b_p, out_p, lb_p, ub_p, alpha_v, n_v = fn.args
    sc.emit_vec_axpy(bld, b_p, alpha_v, a_p, n_v, "ax")
    sc.emit_vec_waxpy(bld, out_p, b_p, alpha_v, a_p, n_v, "wx")
    sc.emit_vec_sub(bld, out_p, out_p, a_p, n_v, "sb")
    sc.emit_vec_scale(bld, out_p, out_p, alpha_v, n_v, "sc")
    sc.emit_vec_clamp(bld, mod, out_p, lb_p, ub_p, n_v, dt, "cl")
    sc.emit_proj_step(bld, mod, out_p, out_p, alpha_v, a_p, lb_p, ub_p, n_v, dt, True, "ps")
    d_val = sc.emit_vec_dot(bld, a_p, out_p, n_v, dt, "dt")
    pg_val = sc.emit_proj_grad_norm(bld, mod, out_p, a_p, lb_p, ub_p, n_v, dt, True, "pg")
    bld.ret(bld.fadd(d_val, pg_val))
    return mod


def _build_fma_and_reduce_ir(dtype: np.dtype, name: str) -> tuple[KernelIR, SymDim]:
    b, ew, op = SymDim("B"), tir.ElementwisePayload, tir.TensorOp
    sh, sc_sh, nodes = HybridShape((b,)), HybridShape(()), []
    x = _add(nodes, op.INPUT, (), sh, dtype, tir.InputPayload("x", 0, 0))
    y = _add(nodes, op.INPUT, (), sh, dtype, tir.InputPayload("y", 1, 1))
    c = _add(nodes, op.INPUT, (), sc_sh, dtype, tir.InputPayload("c", 2, 2))
    prod_xy = _add(nodes, op.ELEMENTWISE, (x, y), sh, dtype, ew(ScalarOp.MUL))
    fma_out = _add(nodes, op.ELEMENTWISE, (prod_xy, c), sh, dtype, ew(ScalarOp.ADD))
    ax = _add(nodes, op.ELEMENTWISE, (fma_out,), sh, dtype, ew(ScalarOp.ABS))
    sq = _add(nodes, op.ELEMENTWISE, (ax,), sh, dtype, ew(ScalarOp.SQRT))
    z0 = _add(nodes, op.CONST, (), sc_sh, dtype, tir.ConstPayload(fill=0.0))
    pos = _add(nodes, op.ELEMENTWISE, (x, z0), sh, np.dtype(np.bool_), ew(ScalarOp.GT))
    sel = _add(nodes, op.ELEMENTWISE, (pos, sq, fma_out), sh, dtype, ew(ScalarOp.SELECT))
    rp = tir.ReducePayload((0,), False, 1)
    rsum = _add(nodes, op.BATCH_REDUCE_SUM, (prod_xy,), sc_sh, dtype, rp)
    return optimize_and_lower(tir.TensorGraph(nodes=nodes), (sel, rsum), name=name), b


@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_simd_assembly_and_parity_batch_matmul_and_solver_ops(np_dt: type[np.floating]) -> None:
    dt = np.dtype(np_dt)
    tol = 1e-13 if dt == np.dtype(np.float64) else 1e-5
    vt.reset_config()
    try:
        vt.config.update("enable_simd", True)
        assert detect_simd_width(dt) >= 2
        mod_sv = _emit_solver_ops_module("sv_ops", dt)
        _assert_has_vector_instructions(_emit_opt_assembly(mod_sv))
        kir_b, sym_b = _build_fma_and_reduce_ir(dt, f"simd_b_{dt.name}")
        _assert_has_vector_instructions(_emit_opt_assembly(emit_kernel_module(kir_b)))

        b_mm = SymDim("B")
        sh8 = HybridShape((b_mm, 8, 8))
        mm_n: list[tir.TensorNode] = []
        ma = _add(mm_n, tir.TensorOp.INPUT, (), sh8, dt, tir.InputPayload("a", 0, 0))
        mb = _add(mm_n, tir.TensorOp.INPUT, (), sh8, dt, tir.InputPayload("b", 1, 1))
        mc = _add(mm_n, tir.TensorOp.MATMUL, (ma, mb), sh8, dt, tir.MatmulPayload())
        kir_mm = optimize_and_lower(tir.TensorGraph(nodes=mm_n), (mc,), name=f"simd_mm_{dt.name}")
        _assert_has_vector_instructions(_emit_opt_assembly(emit_kernel_module(kir_mm)))

        k_b_simd, k_mm_simd = compile_kernel_llvm(kir_b), compile_kernel_llvm(kir_mm)
        addr_sv_simd, _h1 = compile_module_function(mod_sv, "sv_ops")

        vt.config.update("enable_simd", False)
        assert detect_simd_width(dt) == 1
        k_b_scalar, k_mm_scalar = compile_kernel_llvm(kir_b), compile_kernel_llvm(kir_mm)
        mod_sc = _emit_solver_ops_module("sv_ops_sc", dt)
        addr_sv_sc, _h2 = compile_module_function(mod_sc, "sv_ops_sc")

        c_ty = ctypes.c_double if dt == np.dtype(np.float64) else ctypes.c_float
        sig = ctypes.CFUNCTYPE(
            c_ty, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, c_ty, ctypes.c_int64,
        )
        cfn_simd, cfn_sc = sig(addr_sv_simd), sig(addr_sv_sc)

        rng = np.random.default_rng(7)
        for n in (0, 1, 3, 7, 16, 37, 259):
            x, y = rng.standard_normal(n).astype(dt), rng.standard_normal(n).astype(dt)
            c = np.array(0.75, dtype=dt)
            o_simd = k_b_simd.call([x, y, c], {sym_b: n})
            o_scal = k_b_scalar.call([x, y, c], {sym_b: n})
            np.testing.assert_allclose(o_simd[0], o_scal[0], rtol=tol, atol=tol)
            np.testing.assert_allclose(o_simd[1], o_scal[1], rtol=tol, atol=tol)

            a_v, b1 = rng.standard_normal(n).astype(dt), rng.standard_normal(n).astype(dt)
            b2, o1, o2 = b1.copy(), np.empty(n, dtype=dt), np.empty(n, dtype=dt)
            lb, ub = np.full(n, -0.5, dtype=dt), np.full(n, 0.5, dtype=dt)
            p1 = (a_v.ctypes.data, b1.ctypes.data, o1.ctypes.data, lb.ctypes.data, ub.ctypes.data)
            p2 = (a_v.ctypes.data, b2.ctypes.data, o2.ctypes.data, lb.ctypes.data, ub.ctypes.data)
            r1, r2 = float(cfn_simd(*p1, 0.3, n)), float(cfn_sc(*p2, 0.3, n))
            np.testing.assert_allclose(r1, r2, rtol=tol, atol=tol)
            np.testing.assert_allclose(o1, o2, rtol=tol, atol=tol)

        a_mm = rng.standard_normal((13, 8, 8)).astype(dt)
        b_mm_v = rng.standard_normal((13, 8, 8)).astype(dt)
        (mm1,) = k_mm_simd.call([a_mm, b_mm_v], {b_mm: 13})
        (mm2,) = k_mm_scalar.call([a_mm, b_mm_v], {b_mm: 13})
        np.testing.assert_allclose(mm1, mm2, rtol=tol, atol=tol)
        np.testing.assert_allclose(mm1, a_mm @ b_mm_v, rtol=tol, atol=tol)
    finally:
        vt.reset_config()


def test_multithreaded_range_dispatch_and_concurrent_same_kernel() -> None:
    b, f64, ew, op = SymDim("B"), np.dtype(np.float64), tir.ElementwisePayload, tir.TensorOp
    sh, sh6 = HybridShape((b,)), HybridShape((b, 6, 6))
    sh44, sh42 = HybridShape((b, 4, 4)), HybridShape((b, 4, 2))
    nodes: list[tir.TensorNode] = []
    x = _add(nodes, op.INPUT, (), sh, f64, tir.InputPayload("x", 0, 0))
    y = _add(nodes, op.INPUT, (), sh, f64, tir.InputPayload("y", 1, 1))
    p = _add(nodes, op.ELEMENTWISE, (x, y), sh, f64, ew(ScalarOp.MUL))
    s = _add(nodes, op.ELEMENTWISE, (p, x), sh, f64, ew(ScalarOp.ADD))
    kir = optimize_and_lower(tir.TensorGraph(nodes=nodes), (s,), name="mt_fma")

    mm_n: list[tir.TensorNode] = []
    ma = _add(mm_n, tir.TensorOp.INPUT, (), sh6, f64, tir.InputPayload("a", 0, 0))
    mb = _add(mm_n, tir.TensorOp.INPUT, (), sh6, f64, tir.InputPayload("b", 1, 1))
    mc = _add(mm_n, tir.TensorOp.MATMUL, (ma, mb), sh6, f64, tir.MatmulPayload())
    kir_mm = optimize_and_lower(tir.TensorGraph(nodes=mm_n), (mc,), name="mt_mm")

    lu_n: list[tir.TensorNode] = []
    la = _add(lu_n, tir.TensorOp.INPUT, (), sh44, f64, tir.InputPayload("a", 0, 0))
    lr = _add(lu_n, tir.TensorOp.INPUT, (), sh42, f64, tir.InputPayload("r", 1, 1))
    lo = _add(lu_n, tir.TensorOp.LU_SOLVE, (la, lr), sh42, f64, tir.LuSolvePayload())
    kir_lu = optimize_and_lower(tir.TensorGraph(nodes=lu_n), (lo,), name="mt_lu")

    ch_n: list[tir.TensorNode] = []
    ca = _add(ch_n, tir.TensorOp.INPUT, (), sh44, f64, tir.InputPayload("a", 0, 0))
    co = _add(ch_n, tir.TensorOp.CHOLESKY, (ca,), sh44, f64, tir.CholeskyPayload())
    kir_ch = optimize_and_lower(tir.TensorGraph(nodes=ch_n), (co,), name="mt_ch")
    assert all(has_range_entry(k) for k in (kir, kir_mm, kir_lu, kir_ch))

    vt.reset_config()
    try:
        k_fma, k_mm = compile_kernel_llvm(kir), compile_kernel_llvm(kir_mm)
        k_lu, k_ch = compile_kernel_llvm(kir_lu), compile_kernel_llvm(kir_ch)
        assert all(k.range_fn_address is not None for k in (k_fma, k_mm, k_lu, k_ch))

        rng = np.random.default_rng(123)
        for batch in (0, 1, 17, 255, 256, 1024, 4096):
            xv, yv = rng.standard_normal(batch), rng.standard_normal(batch)
            with vt.thread_limits(1):
                (r1,) = k_fma.call([xv, yv], {b: batch})
            with vt.thread_limits(4):
                (r4,) = k_fma.call([xv, yv], {b: batch})
            np.testing.assert_array_equal(r1, r4)
            np.testing.assert_allclose(r4, xv * yv + xv, rtol=1e-13, atol=1e-13)

        am, bm = rng.standard_normal((517, 6, 6)), rng.standard_normal((517, 6, 6))
        raw = rng.standard_normal((300, 4, 4))
        spd = np.einsum("bij,bkj->bik", raw, raw) + np.eye(4)[None] * 2.0
        rhs = rng.standard_normal((300, 4, 2))
        with vt.thread_limits(1):
            (mm1,) = k_mm.call([am, bm], {b: 517})
            (lu1,) = k_lu.call([spd, rhs], {b: 300})
            (ch1,) = k_ch.call([spd], {b: 300})
        with vt.thread_limits(4):
            (mm4,) = k_mm.call([am, bm], {b: 517})
            (lu4,) = k_lu.call([spd, rhs], {b: 300})
            (ch4,) = k_ch.call([spd], {b: 300})
        np.testing.assert_array_equal(mm1, mm4)
        np.testing.assert_array_equal(lu1, lu4)
        np.testing.assert_array_equal(ch1, ch4)

        def _worker(tid: int) -> bool:
            sz = 300 + tid * 37
            lrng = np.random.default_rng(1000 + tid)
            lx, ly = lrng.standard_normal(sz), lrng.standard_normal(sz)
            with vt.thread_limits(4):
                (res,) = k_fma.call([lx, ly], {b: sz})
            return bool(np.allclose(res, lx * ly + lx, rtol=1e-13, atol=1e-13))

        with ThreadPoolExecutor(max_workers=8) as ex:
            assert all(ex.map(_worker, range(8)))

        gn: list[tir.TensorNode] = []
        gtbl = _add(gn, tir.TensorOp.INPUT, (), sh, f64, tir.InputPayload("tbl", 0, 0))
        gidx = _add(
            gn, tir.TensorOp.INPUT, (), sh, np.dtype(np.int32), tir.InputPayload("idx", 1, 1)
        )
        gout = _add(gn, tir.TensorOp.GATHER, (gtbl, gidx), sh, f64, tir.GatherPayload())
        k_g = compile_kernel_llvm(
            optimize_and_lower(tir.TensorGraph(nodes=gn), (gout,), name="mt_g")
        )
        idx_arr = np.zeros(512, dtype=np.int32)
        idx_arr[450] = 512
        with vt.thread_limits(4), pytest.raises(VectroBoundsError):
            k_g.call([np.ones(512), idx_arr], {b: 512})

        assert partition_aligned_ranges(257, 4, 4) == [(0, 68), (68, 132), (132, 196), (196, 257)]
        with vt.thread_limits(4):
            assert dispatch_range_chunks(512, 4, lambda s, e: 2 if s > 0 else 0) == 2
    finally:
        vt.reset_config()


def test_disk_object_cache_hit_miss_and_default_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b, f64, ew, op = SymDim("B"), np.dtype(np.float64), tir.ElementwisePayload, tir.TensorOp
    sh, nodes = HybridShape((b,)), []
    x = _add(nodes, op.INPUT, (), sh, f64, tir.InputPayload("x", 0, 0))
    y = _add(nodes, op.INPUT, (), sh, f64, tir.InputPayload("y", 1, 1))
    s = _add(nodes, op.ELEMENTWISE, (x,), sh, f64, ew(ScalarOp.SIN))
    a = _add(nodes, op.ELEMENTWISE, (x, y), sh, f64, ew(ScalarOp.ATAN2))
    out = _add(nodes, op.ELEMENTWISE, (s, a), sh, f64, ew(ScalarOp.ADD))
    kir = optimize_and_lower(tir.TensorGraph(nodes=nodes), (out,), name="disk_cache_k")

    vt.reset_config()
    try:
        assert vt.config.get("compilation_cache_dir") is None
        k_off = LLVMJITEngine().compile_kernel(kir)
        assert not k_off.from_disk_cache and list(tmp_path.iterdir()) == []

        vt.config.update("compilation_cache_dir", str(tmp_path))
        vt.config.update("persistent_cache_min_compile_time_secs", 0.0)

        eng1 = LLVMJITEngine()
        k1 = eng1.compile_kernel(kir)
        st1 = eng1.disk_cache.stats
        assert not k1.from_disk_cache and (st1.hits, st1.misses, st1.writes) == (0, 1, 1)
        assert len(list(tmp_path.glob("*.o"))) == 1

        def _forbid_opt(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("LLVM pass builder must not run on disk .o cache hit")

        monkeypatch.setattr(llvm, "create_pass_builder", _forbid_opt)
        eng2 = LLVMJITEngine()
        k2 = eng2.compile_kernel(kir)
        st2 = eng2.disk_cache.stats
        assert k2.from_disk_cache and k2.range_fn_address is not None
        assert (st2.hits, st2.misses, st2.writes) == (1, 0, 0)

        rng = np.random.default_rng(99)
        xv, yv = rng.standard_normal(512), rng.standard_normal(512)
        with vt.thread_limits(1):
            (r1,), (r2,) = k1.call([xv, yv], {b: 512}), k2.call([xv, yv], {b: 512})
        with vt.thread_limits(4):
            (r2_mt,) = k2.call([xv, yv], {b: 512})
        np.testing.assert_array_equal(r1, r2)
        np.testing.assert_array_equal(r1, r2_mt)
    finally:
        vt.reset_config()


def test_csc_sparse_accum_and_workspace_layout_builder() -> None:
    nnz, e = SymDim("NNZ"), SymDim("E")
    f64, i32 = np.dtype(np.float64), np.dtype(np.int32)
    body = ScalarGraph(nodes=[ScalarNode(i, ScalarOp.LOAD, (), f64) for i in range(4)])
    loop = BatchLoop(
        id=0, loop_dims=(e,),
        loads=(DirectLoad("vals", (0,), (4,), f64, (0, 1, 2, 3)),),
        csc_accums=(CSCSparseAccum("H_data", "smap", (0,), 4, f64, (0, 1, 2, 3)),),
        body=body,
    )
    kir = KernelIR(
        name="csc_accum_kernel", sym_dims=(nnz, e),
        inputs=(
            BufferSpec("vals", HybridShape((e, 4)), f64),
            BufferSpec("smap", HybridShape((e, 4)), i32),
        ),
        outputs=(BufferSpec("H_data", HybridShape((nnz,)), f64),), stages=(loop,),
    )
    kern = compile_kernel_llvm(kir)

    vals = np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]], dtype=f64)
    smap = np.array([[0, 2, 1, 0], [2, 3, 1, 4]], dtype=i32)
    (h_data,) = kern.call([vals, smap], {nnz: 5, e: 2})
    exp = np.zeros(5, dtype=f64)
    for row_v, row_m in zip(vals, smap):
        for v, idx in zip(row_v, row_m):
            exp[idx] += v
    np.testing.assert_allclose(h_data, exp)

    empty_in = [np.empty((0, 4), dtype=f64), np.empty((0, 4), dtype=i32)]
    (h_empty,) = kern.call(empty_in, {nnz: 5, e: 0})
    np.testing.assert_array_equal(h_empty, np.zeros(5, dtype=f64))
    with pytest.raises(VectroBoundsError):
        kern.call([vals[:1], np.array([[0, 5, 1, 0]], dtype=i32)], {nnz: 5, e: 1})

    layout = (
        WorkspaceLayoutBuilder(64)
        .add("x", DimExpr.from_shape(HybridShape((e, 3))), f64)
        .add("flag", e, np.uint8)
        .add("tail", 5, np.float32)
    )
    assert layout.total_bytes({e: 7}) == align64(align64(align64(21 * 8) + 7) + 20)
    mod, i64 = ir.Module("ws_layout_test"), ir.IntType(64)
    fn = ir.Function(mod, ir.FunctionType(i64, [ir.IntType(8).as_pointer(), i64]), name="ws_sz")
    bld = ir.IRBuilder(fn.append_basic_block("entry"))
    ptrs, total_v = layout.emit_slices(bld, fn.args[0], {e: fn.args[1]})
    assert set(ptrs.keys()) == {"x", "flag", "tail"}
    bld.ret(total_v)
    addr, _h = compile_module_function(mod, "ws_sz")
    cfn = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64)(addr)
    assert cfn(np.zeros(1024, dtype=np.uint8).ctypes.data, 7) == layout.total_bytes({e: 7})
