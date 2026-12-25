from __future__ import annotations

from pathlib import Path

import llvmlite.ir as ir
import numpy as np
import pytest
import scipy.linalg

import pdgc as pg
from pdgc.compiler.ir import KernelIR, SmallLinalgStage
from pdgc.compiler.ir import tensor_ir as tir
from pdgc.compiler.passes import optimize_and_lower
from pdgc.compiler.runtime.interpreter import InterpreterKernel
from pdgc.compiler.runtime.llvm import (
    compile_kernel_llvm,
    emit_dense_newton_module,
    emit_lm_dense_module,
)
from pdgc.compiler.runtime.llvm._blas_symbols import (
    declare_gemm,
    declare_getrf,
    declare_getrs,
    declare_potrf,
    declare_potrs,
    declare_trsm,
    required_blas_symbols,
)
from pdgc.compiler.runtime.llvm.engine import LLVMJITEngine
from pdgc.exceptions import PDGCCompileError, PDGCError
from pdgc.frontend.tracer import trace_function
from pdgc.solvers import DenseNewton, LevenbergMarquardt, SolverStatus
from pdgc.testing import assert_allclose_tree, check_grad
from pdgc.typing.pytree import FlatLayout, tree_flatten
from pdgc.typing.shapes import HybridShape, SymDim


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


def _parity(
    kir: KernelIR,
    inputs: list[np.ndarray],
    dim_values: dict[SymDim, int],
    *,
    rtol: float = 1e-11,
    atol: float = 1e-11,
) -> tuple[tuple[np.ndarray, ...], str]:
    kern = compile_kernel_llvm(kir)
    llvm_outs = kern.call(inputs, dim_values)
    interp_outs = InterpreterKernel(kir).call(inputs, dim_values)
    assert_allclose_tree(llvm_outs, interp_outs, rtol=rtol, atol=atol)
    return llvm_outs, kern.llvm_ir or ""


def test_blas_lapack_symbol_registry_and_declarations() -> None:
    expected_syms = (
        "pdgc_blas_dgemm",
        "pdgc_blas_sgemm",
        "pdgc_blas_dtrsm",
        "pdgc_blas_strsm",
        "pdgc_lapack_dpotrf",
        "pdgc_lapack_spotrf",
        "pdgc_lapack_dpotrs",
        "pdgc_lapack_spotrs",
        "pdgc_lapack_dgetrf",
        "pdgc_lapack_sgetrf",
        "pdgc_lapack_dgetrs",
        "pdgc_lapack_sgetrs",
    )
    mod = ir.Module("sym_check")
    for dt in (np.dtype(np.float64), np.dtype(np.float32)):
        for decl_fn in (
            declare_gemm,
            declare_trsm,
            declare_potrf,
            declare_potrs,
            declare_getrf,
            declare_getrs,
        ):
            f1 = decl_fn(mod, dt)
            f2 = decl_fn(mod, dt)
            assert f1 is f2

    resolved = required_blas_symbols(str(mod))
    assert set(resolved.keys()) == set(expected_syms)
    for sym in expected_syms:
        assert isinstance(resolved[sym], int) and resolved[sym] > 0

    assert required_blas_symbols("define i32 @foo() { ret i32 0 }") == {}
    with pytest.raises(PDGCCompileError):
        required_blas_symbols('declare void @"pdgc_blas_unknown"()')
    with pytest.raises(PDGCCompileError):
        declare_gemm(mod, np.dtype(np.int32))


def test_matmul_microkernel_all_transposes_and_edge_shapes() -> None:
    rng = np.random.default_rng(101)
    small_shapes = (
        (4, 4, 4),
        (15, 15, 15),
        (16, 16, 16),
        (23, 23, 23),
        (3, 11, 5),
        (5, 11, 7),
        (7, 11, 3),
        (1, 17, 13),
        (13, 17, 1),
        (1, 17, 1),
    )
    for dt in (np.dtype(np.float64), np.dtype(np.float32)):
        tol = 1e-11 if dt == np.dtype(np.float64) else 1e-4
        for m, k, n in small_shapes:
            for ta, tb in ((False, False), (True, False), (False, True), (True, True)):
                a_sh = (k, m) if ta else (m, k)
                b_sh = (n, k) if tb else (k, n)
                a_v = np.ascontiguousarray(rng.standard_normal(a_sh).astype(dt))
                b_v = np.ascontiguousarray(rng.standard_normal(b_sh).astype(dt))
                nodes: list[tir.TensorNode] = []
                na = _add(
                    nodes,
                    tir.TensorOp.INPUT,
                    (),
                    HybridShape(a_sh),
                    dt,
                    tir.InputPayload("a", 0, 0),
                )
                nb = _add(
                    nodes,
                    tir.TensorOp.INPUT,
                    (),
                    HybridShape(b_sh),
                    dt,
                    tir.InputPayload("b", 1, 1),
                )
                nc = _add(
                    nodes,
                    tir.TensorOp.MATMUL,
                    (na, nb),
                    HybridShape((m, n)),
                    dt,
                    tir.MatmulPayload(trans_a=ta, trans_b=tb),
                )
                kir = optimize_and_lower(
                    tir.TensorGraph(nodes=nodes), (nc,), name=f"mm_{m}_{k}_{n}_{int(ta)}{int(tb)}"
                )
                st = kir.stages[0]
                assert isinstance(st, SmallLinalgStage) and st.use_blas is False
                (out,), ir_txt = _parity(kir, [a_v, b_v], {}, rtol=tol, atol=tol)
                assert "pdgc_blas_" not in ir_txt
                ref = (a_v.T if ta else a_v) @ (b_v.T if tb else b_v)
                np.testing.assert_allclose(out, ref, rtol=tol, atol=tol)

    skinny_cases = (
        (4, 512, 512),
        (4, 10000, 4),
        (10000, 4, 4),
        (512, 512, 1),
        (1, 512, 512),
    )
    for dt in (np.dtype(np.float64), np.dtype(np.float32)):
        tol = 1e-10 if dt == np.dtype(np.float64) else 5e-3
        for m, k, n in skinny_cases:
            a_v = np.ascontiguousarray(rng.standard_normal((m, k)).astype(dt))
            b_v = np.ascontiguousarray(rng.standard_normal((k, n)).astype(dt))
            prog = trace_function(lambda x, y: x @ y, (a_v, b_v), dynamic_axes={0: {}, 1: {}})
            kir = optimize_and_lower(prog.graph, prog.output_ids, name=f"sk_{m}_{k}_{n}_{dt.name}")
            st = kir.stages[0]
            assert isinstance(st, SmallLinalgStage) and st.use_blas is False
            (out,), ir_txt = _parity(kir, [a_v, b_v], {}, rtol=tol, atol=tol)
            assert "pdgc_blas_" not in ir_txt
            np.testing.assert_allclose(out, a_v @ b_v, rtol=tol, atol=tol)

    for a_sh, b_sh in (((17,), (17, 13)), ((13, 17), (17,)), ((17,), (17,))):
        a_v = np.ascontiguousarray(rng.standard_normal(a_sh))
        b_v = np.ascontiguousarray(rng.standard_normal(b_sh))
        prog = trace_function(lambda x, y: x @ y, (a_v, b_v), dynamic_axes={0: {}, 1: {}})
        kir = optimize_and_lower(prog.graph, prog.output_ids, name="mm_1d")
        (out,), _ = _parity(kir, [a_v, b_v], {})
        np.testing.assert_allclose(out, a_v @ b_v, rtol=1e-11, atol=1e-11)


def test_matmul_blas_all_transposes_batched_and_gradcheck() -> None:
    rng = np.random.default_rng(202)
    for dt in (np.dtype(np.float64), np.dtype(np.float32)):
        tol = 1e-10 if dt == np.dtype(np.float64) else 2e-3
        sym_expected = "pdgc_blas_dgemm" if dt == np.dtype(np.float64) else "pdgc_blas_sgemm"
        for m, k, n in ((32, 32, 32), (48, 36, 40), (64, 64, 64), (128, 128, 128)):
            for ta, tb in ((False, False), (True, False), (False, True), (True, True)):
                if m == 128 and (ta or tb):
                    continue
                a_sh = (k, m) if ta else (m, k)
                b_sh = (n, k) if tb else (k, n)
                a_v = np.ascontiguousarray(rng.standard_normal(a_sh).astype(dt))
                b_v = np.ascontiguousarray(rng.standard_normal(b_sh).astype(dt))
                nodes: list[tir.TensorNode] = []
                na = _add(
                    nodes,
                    tir.TensorOp.INPUT,
                    (),
                    HybridShape(a_sh),
                    dt,
                    tir.InputPayload("a", 0, 0),
                )
                nb = _add(
                    nodes,
                    tir.TensorOp.INPUT,
                    (),
                    HybridShape(b_sh),
                    dt,
                    tir.InputPayload("b", 1, 1),
                )
                nc = _add(
                    nodes,
                    tir.TensorOp.MATMUL,
                    (na, nb),
                    HybridShape((m, n)),
                    dt,
                    tir.MatmulPayload(trans_a=ta, trans_b=tb),
                )
                kir = optimize_and_lower(
                    tir.TensorGraph(nodes=nodes), (nc,), name=f"bmm_{m}_{int(ta)}{int(tb)}"
                )
                st = kir.stages[0]
                assert isinstance(st, SmallLinalgStage) and st.use_blas is True
                (out,), ir_txt = _parity(kir, [a_v, b_v], {}, rtol=tol, atol=tol)
                assert sym_expected in ir_txt
                ref = (a_v.T if ta else a_v) @ (b_v.T if tb else b_v)
                np.testing.assert_allclose(out, ref, rtol=tol, atol=tol)

    sym_b = SymDim("B")
    ba = np.ascontiguousarray(rng.standard_normal((8, 64, 64)))
    bb = np.ascontiguousarray(rng.standard_normal((8, 64, 64)))
    bprog = trace_function(
        lambda x, y: x @ y, (ba, bb), dynamic_axes={0: {0: sym_b}, 1: {0: sym_b}}
    )
    bkir = optimize_and_lower(bprog.graph, bprog.output_ids, name="batched_gemm64")
    assert isinstance(bkir.stages[0], SmallLinalgStage) and bkir.stages[0].use_blas is True
    (bout,), bir = _parity(bkir, [ba, bb], {sym_b: 8}, rtol=1e-10, atol=1e-10)
    assert "pdgc_blas_dgemm" in bir
    np.testing.assert_allclose(bout, ba @ bb, rtol=1e-10, atol=1e-10)

    a_sm = rng.standard_normal((5, 7))
    b_sm = rng.standard_normal((7, 6))
    w_sm = rng.standard_normal((5, 6))
    f_sm = lambda pair: float(np.sum((pair[0] @ pair[1]) * w_sm))
    g_sm = pg.grad(lambda pair: np.sum((pair[0] @ pair[1]) * w_sm))
    check_grad(f_sm, g_sm, (a_sm, b_sm))

    a_lg = rng.standard_normal((32, 32))
    b_lg = rng.standard_normal((32, 32))
    ga, gb = pg.grad(lambda x, y: np.sum((x @ y) ** 2), argnums=(0, 1))(a_lg, b_lg)
    c_lg = a_lg @ b_lg
    np.testing.assert_allclose(ga, 2.0 * c_lg @ b_lg.T, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gb, 2.0 * a_lg.T @ c_lg, rtol=1e-10, atol=1e-10)


def test_cholesky_trsm_lu_inline_simd_and_blas_lapack() -> None:
    rng = np.random.default_rng(303)
    for dt in (np.dtype(np.float64), np.dtype(np.float32)):
        tol = 1e-10 if dt == np.dtype(np.float64) else 5e-3
        pfx = "d" if dt == np.dtype(np.float64) else "s"
        for n, expect_lap in ((16, False), (64, True), (128, True)):
            raw = rng.standard_normal((n, n)).astype(dt)
            spd = np.ascontiguousarray((raw.T @ raw) / n + np.eye(n, dtype=dt) * 4.0)
            p_ch = trace_function(lambda x: np.linalg.cholesky(x), (spd,), dynamic_axes={0: {}})
            k_ch = optimize_and_lower(p_ch.graph, p_ch.output_ids, name=f"ch_{n}_{pfx}")
            assert isinstance(k_ch.stages[0], SmallLinalgStage)
            assert k_ch.stages[0].use_blas is expect_lap
            (l_out,), ch_ir = _parity(k_ch, [spd], {}, rtol=tol, atol=tol)
            assert (f"pdgc_lapack_{pfx}potrf" in ch_ir) is expect_lap
            np.testing.assert_array_equal(np.triu(l_out, 1), np.zeros_like(l_out))
            np.testing.assert_allclose(l_out @ l_out.T, spd, rtol=tol, atol=tol)

            if n in (16, 64):
                kern_ch = compile_kernel_llvm(k_ch)
                bad_npd = spd.copy()
                bad_npd[n // 2, n // 2] = -10.0
                with pytest.raises(PDGCError):
                    kern_ch.call([bad_npd], {})
                bad_nan = spd.copy()
                bad_nan[0, 0] = np.nan
                with pytest.raises(PDGCError):
                    kern_ch.call([bad_nan], {})
                bad_nan_off = spd.copy()
                bad_nan_off[n - 1, 0] = np.nan
                bad_nan_off[0, n - 1] = np.nan
                with pytest.raises(PDGCError):
                    kern_ch.call([bad_nan_off], {})

        for n, expect_blas in ((16, False), (64, True)):
            raw = rng.standard_normal((n, n)).astype(dt) + np.eye(n, dtype=dt) * 6.0
            for lower in (True, False):
                tri = np.ascontiguousarray(np.tril(raw) if lower else np.triu(raw))
                for trans in (False, True):
                    for k_cols in (1, 4, 5):
                        b_sh = (n,) if k_cols == 1 else (n, k_cols)
                        rhs = np.ascontiguousarray(rng.standard_normal(b_sh).astype(dt))
                        nodes: list[tir.TensorNode] = []
                        na = _add(
                            nodes,
                            tir.TensorOp.INPUT,
                            (),
                            HybridShape((n, n)),
                            dt,
                            tir.InputPayload("a", 0, 0),
                        )
                        nb = _add(
                            nodes,
                            tir.TensorOp.INPUT,
                            (),
                            HybridShape(b_sh),
                            dt,
                            tir.InputPayload("b", 1, 1),
                        )
                        nt = _add(
                            nodes,
                            tir.TensorOp.TRSM,
                            (na, nb),
                            HybridShape(b_sh),
                            dt,
                            tir.TrsmPayload(lower=lower, trans=trans),
                        )
                        kir = optimize_and_lower(
                            tir.TensorGraph(nodes=nodes),
                            (nt,),
                            name=f"trsm_{n}_{k_cols}_{int(lower)}{int(trans)}_{pfx}",
                        )
                        assert isinstance(kir.stages[0], SmallLinalgStage)
                        assert kir.stages[0].use_blas is expect_blas
                        (out,), tr_ir = _parity(kir, [tri, rhs], {}, rtol=tol, atol=tol)
                        assert (f"pdgc_blas_{pfx}trsm" in tr_ir) is expect_blas
                        ref = scipy.linalg.solve_triangular(
                            tri, rhs, lower=lower, trans=1 if trans else 0
                        )
                        np.testing.assert_allclose(out, ref, rtol=tol, atol=tol)

        for n, expect_lap in ((16, False), (64, True)):
            a_lu = np.ascontiguousarray(
                rng.standard_normal((n, n)).astype(dt) + np.eye(n, dtype=dt) * 6.0
            )
            for k_cols in (1, 4):
                b_sh = (n,) if k_cols == 1 else (n, k_cols)
                b_lu = np.ascontiguousarray(rng.standard_normal(b_sh).astype(dt))
                p_lu = trace_function(
                    lambda x, y: np.linalg.solve(x, y), (a_lu, b_lu), dynamic_axes={0: {}, 1: {}}
                )
                k_lu = optimize_and_lower(
                    p_lu.graph, p_lu.output_ids, name=f"lu_{n}_{k_cols}_{pfx}"
                )
                assert isinstance(k_lu.stages[0], SmallLinalgStage)
                assert k_lu.stages[0].use_blas is expect_lap
                (x_lu,), lu_ir = _parity(k_lu, [a_lu, b_lu], {}, rtol=tol, atol=tol)
                assert (f"pdgc_lapack_{pfx}getrf" in lu_ir) is expect_lap
                assert (f"pdgc_lapack_{pfx}getrs" in lu_ir) is expect_lap
                np.testing.assert_allclose(x_lu, np.linalg.solve(a_lu, b_lu), rtol=tol, atol=tol)

                if k_cols == 1:
                    kern_lu = compile_kernel_llvm(k_lu)
                    a_sing = a_lu.copy()
                    a_sing[1, :] = 0.0
                    with pytest.raises(PDGCError):
                        kern_lu.call([a_sing, b_lu], {})
                    a_nan = a_lu.copy()
                    a_nan[0, 0] = np.nan
                    with pytest.raises(PDGCError):
                        kern_lu.call([a_nan, b_lu], {})

    a256 = np.ascontiguousarray(rng.standard_normal((256, 256)) + np.eye(256) * 16.0)
    b256 = np.ascontiguousarray(rng.standard_normal((256, 4)))
    x256 = pg.jit(lambda x, y: np.linalg.solve(x, y))(a256, b256)
    np.testing.assert_allclose(x256, np.linalg.solve(a256, b256), rtol=1e-10, atol=1e-10)

    sym_b = SymDim("B")
    ba16 = np.ascontiguousarray(rng.standard_normal((300, 16, 16)) + np.eye(16)[None] * 6.0)
    bb16 = np.ascontiguousarray(rng.standard_normal((300, 16, 3)))
    pb16 = trace_function(
        lambda x, y: np.linalg.solve(x, y),
        (ba16, bb16),
        dynamic_axes={0: {0: sym_b}, 1: {0: sym_b}},
    )
    kb16 = optimize_and_lower(pb16.graph, pb16.output_ids, name="batched_lu16")
    kern_b16 = compile_kernel_llvm(kb16)
    with pg.thread_limits(1):
        (r1,) = kern_b16.call([ba16, bb16], {sym_b: 300})
    with pg.thread_limits(4):
        (r4,) = kern_b16.call([ba16, bb16], {sym_b: 300})
    np.testing.assert_array_equal(r1, r4)
    np.testing.assert_allclose(r4, np.linalg.solve(ba16, bb16), rtol=1e-10, atol=1e-10)


def test_disk_object_cache_with_blas_and_lapack_symbols(tmp_path: Path) -> None:
    rng = np.random.default_rng(404)
    a64 = np.ascontiguousarray(rng.standard_normal((64, 64)))
    b64 = np.ascontiguousarray(rng.standard_normal((64, 64)))
    spd64 = np.ascontiguousarray(a64.T @ a64 / 64.0 + np.eye(64) * 5.0)

    p_mm = trace_function(lambda x, y: x @ y, (a64, b64), dynamic_axes={0: {}, 1: {}})
    k_mm = optimize_and_lower(p_mm.graph, p_mm.output_ids, name="cache_dgemm64")
    p_ch = trace_function(lambda x: np.linalg.cholesky(x), (spd64,), dynamic_axes={0: {}})
    k_ch = optimize_and_lower(p_ch.graph, p_ch.output_ids, name="cache_dpotrf64")

    pg.reset_config()
    try:
        pg.update_config("compilation_cache_dir", str(tmp_path))
        pg.update_config("persistent_cache_min_compile_time_secs", 0.0)

        eng1 = LLVMJITEngine()
        mm1 = eng1.compile_kernel(k_mm)
        ch1 = eng1.compile_kernel(k_ch)
        assert not mm1.from_disk_cache and not ch1.from_disk_cache
        assert "pdgc_blas_dgemm" in (mm1.llvm_ir or "")
        assert "pdgc_lapack_dpotrf" in (ch1.llvm_ir or "")
        (mm_out1,) = mm1.call([a64, b64], {})
        (ch_out1,) = ch1.call([spd64], {})

        eng2 = LLVMJITEngine()
        mm2 = eng2.compile_kernel(k_mm)
        ch2 = eng2.compile_kernel(k_ch)
        assert mm2.from_disk_cache is True
        assert ch2.from_disk_cache is True
        (mm_out2,) = mm2.call([a64, b64], {})
        (ch_out2,) = ch2.call([spd64], {})

        np.testing.assert_allclose(mm_out2, mm_out1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(mm_out2, a64 @ b64, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(ch_out2, ch_out1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ch_out2, np.linalg.cholesky(spd64), rtol=1e-10, atol=1e-10)
    finally:
        pg.reset_config()


def test_dense_newton_and_lm_dense_lapack_n64() -> None:
    rng = np.random.default_rng(505)
    n = 64
    raw = rng.standard_normal((n, n))
    q_mat = np.ascontiguousarray((raw.T @ raw) / n + np.eye(n) * 2.0)
    x_star = np.ascontiguousarray(rng.standard_normal(n))
    b_vec = np.ascontiguousarray(q_mat @ x_star)

    def quad_obj(x: np.ndarray) -> object:
        return 0.5 * (x @ (q_mat @ x)) - (b_vec @ x) + 0.05 * np.sum(x**4)

    solver_dn = DenseNewton(quad_obj, max_iter=40, gtol=1e-10, tol=1e-10)
    x0 = np.zeros(n, dtype=np.float64)
    plan_dn = solver_dn.compile(x0)
    assert plan_dn.native_runner is not None
    res_dn = solver_dn.run(x0)
    assert res_dn.converged and res_dn.status == SolverStatus.CONVERGED
    assert res_dn.execution_mode == "native_fused"
    grad_ref = q_mat @ res_dn.params - b_vec + 0.2 * (res_dn.params**3)
    assert float(np.linalg.norm(grad_ref)) < 1e-8

    ones_n = np.ones(n, dtype=np.float64)

    def nonconvex_obj(x: np.ndarray) -> object:
        return 0.25 * np.sum((x**2 - ones_n) ** 2) + 0.1 * np.sum((x - ones_n) ** 2)

    solver_nc = DenseNewton(nonconvex_obj, max_iter=60, gtol=1e-9, tol=1e-9, init_reg=1e-8)
    x0_nc = np.full(n, 0.1, dtype=np.float64)
    res_nc = solver_nc.run(x0_nc)
    assert res_nc.converged and res_nc.execution_mode == "native_fused"
    np.testing.assert_allclose(res_nc.params, np.ones(n), rtol=1e-6, atol=1e-6)

    m = 96
    a_ls = np.ascontiguousarray(rng.standard_normal((m, n)) / np.sqrt(m))
    y_ls = np.ascontiguousarray(a_ls @ x_star + 0.05 * np.sin(a_ls @ x_star))

    def res_fn(x: np.ndarray) -> np.ndarray:
        ax = a_ls @ x
        return ax + 0.05 * np.sin(ax) - y_ls

    solver_lm = LevenbergMarquardt(
        res_fn, linear_solver="dense", max_iter=40, gtol=1e-10, tol=1e-10
    )
    plan_lm = solver_lm.compile(x0)
    assert plan_lm.native_runner is not None
    res_lm = solver_lm.run(x0)
    assert res_lm.converged and res_lm.status == SolverStatus.CONVERGED
    assert res_lm.execution_mode == "native_fused"
    np.testing.assert_allclose(res_lm.params, x_star, rtol=1e-6, atol=1e-6)

    a_rd = a_ls.copy()
    a_rd[:, -1] = a_rd[:, 0]
    y_rd = np.ascontiguousarray(a_rd @ x_star)
    solver_lm_rd = LevenbergMarquardt(
        lambda x: a_rd @ x - y_rd,
        linear_solver="dense",
        max_iter=40,
        gtol=1e-9,
        tol=1e-9,
        tau=1e-10,
    )
    res_lm_rd = solver_lm_rd.run(x0)
    assert res_lm_rd.converged and res_lm_rd.execution_mode == "native_fused"
    assert res_lm_rd.value < 1e-12

    n16 = 16
    a16 = np.ascontiguousarray(rng.standard_normal((24, n16)) / 4.0)
    y16 = np.ascontiguousarray(a16 @ np.ones(n16))
    solver_lm16 = LevenbergMarquardt(
        lambda x: a16 @ x - y16, linear_solver="dense", max_iter=30, gtol=1e-10, tol=1e-10
    )
    plan_lm16 = solver_lm16.compile(np.zeros(n16))
    assert plan_lm16.native_runner is not None
    res_lm16 = solver_lm16.run(np.zeros(n16))
    assert res_lm16.converged
    np.testing.assert_allclose(res_lm16.params, np.ones(n16), rtol=1e-7, atol=1e-7)

    f64 = np.dtype(np.float64)
    _, td = tree_flatten(np.zeros(n, dtype=f64))
    lay64 = FlatLayout.from_specs(td, [HybridShape((n,))], [f64])
    dummy_fgh_p = trace_function(
        lambda x: (0.5 * np.sum(x * x), x, np.eye(n, dtype=f64)), (x0,), dynamic_axes={0: {}}
    )
    dummy_fgh = optimize_and_lower(dummy_fgh_p.graph, dummy_fgh_p.output_ids, name="dummy_fgh64")
    dn_ir = str(emit_dense_newton_module(dummy_fgh, lay64))
    assert "pdgc_lapack_dpotrf" in dn_ir and "pdgc_lapack_dpotrs" in dn_ir

    dummy_gn_p = trace_function(
        lambda x: (x, x, np.eye(n, dtype=f64)), (x0,), dynamic_axes={0: {}}
    )
    dummy_r_p = trace_function(lambda x: x, (x0,), dynamic_axes={0: {}})
    lm_ir = str(
        emit_lm_dense_module(
            optimize_and_lower(dummy_gn_p.graph, dummy_gn_p.output_ids, name="dgn64"),
            optimize_and_lower(dummy_r_p.graph, dummy_r_p.output_ids, name="dr64"),
            lay64,
        )
    )
    assert "pdgc_lapack_dpotrf" in lm_ir and "pdgc_lapack_dpotrs" in lm_ir

    x0_16 = np.zeros(n16, dtype=f64)
    _, td16 = tree_flatten(x0_16)
    lay16 = FlatLayout.from_specs(td16, [HybridShape((n16,))], [f64])
    gn16_p = trace_function(
        lambda x: (x, x, np.eye(n16, dtype=f64)), (x0_16,), dynamic_axes={0: {}}
    )
    r16_p = trace_function(lambda x: x, (x0_16,), dynamic_axes={0: {}})
    lm16_ir = str(
        emit_lm_dense_module(
            optimize_and_lower(gn16_p.graph, gn16_p.output_ids, name="dgn16"),
            optimize_and_lower(r16_p.graph, r16_p.output_ids, name="dr16"),
            lay16,
        )
    )
    assert "pdgc_lapack_dpotrf" not in lm16_ir
