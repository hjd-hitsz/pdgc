from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from scipy.special import logsumexp as scipy_logsumexp

import pdgc as pg
from pdgc.compiler.autodiff import vjp_graph
from pdgc.compiler.ir import BatchLoop, BatchPermuteStage, KernelIR, SmallLinalgStage
from pdgc.compiler.ir import tensor_ir as tir
from pdgc.compiler.passes import optimize_and_lower, optimize_graph
from pdgc.compiler.runtime.interpreter import InterpreterKernel
from pdgc.compiler.runtime.llvm import (
    compile_kernel_llvm,
    emit_dense_newton_module,
    emit_lm_dense_module,
)
from pdgc.compiler.runtime.llvm.engine import LLVMJITEngine
from pdgc.compiler.runtime.llvm.kernel_emit import emit_kernel_module
from pdgc.frontend.tracer import trace_function
from pdgc.solvers import DenseNewton, LevenbergMarquardt, SolverStatus
from pdgc.testing import assert_allclose_tree, check_zero_batch_safety
from pdgc.typing.pytree import FlatLayout, tree_flatten
from pdgc.typing.shapes import HybridShape, SymDim


def _parity(
    kir: KernelIR,
    inputs: list[np.ndarray],
    dim_values: dict[SymDim, int],
    *,
    rtol: float = 1e-10,
    atol: float = 1e-10,
) -> tuple[tuple[np.ndarray, ...], str]:
    kern = compile_kernel_llvm(kir)
    llvm_outs = kern.call(inputs, dim_values)
    interp_outs = InterpreterKernel(kir).call(inputs, dim_values)
    assert_allclose_tree(llvm_outs, interp_outs, rtol=rtol, atol=atol)
    return llvm_outs, kern.llvm_ir or ""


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


def _warmup_llvm() -> None:
    p = trace_function(lambda x: x + 1.0, (np.zeros((4,), dtype=np.float64),), dynamic_axes={0: {}})
    compile_kernel_llvm(optimize_and_lower(p.graph, p.output_ids, name="adaptive_warmup"))


def test_large_static_composite_pipeline_ad_vmap_and_scan() -> None:
    _warmup_llvm()
    rng = np.random.default_rng(1001)

    def loss_fn(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> object:
        return np.sum(pg.logsumexp(a @ b + w, axis=1))

    for m, k, n in ((64, 64, 64), (4, 512, 512), (10000, 4, 4)):
        a = np.ascontiguousarray(rng.standard_normal((m, k)) * 0.1)
        b = np.ascontiguousarray(rng.standard_normal((k, n)) * 0.1)
        w = np.ascontiguousarray(rng.standard_normal((m, n)) * 0.1)

        prog = trace_function(loss_fn, (a, b, w), dynamic_axes={0: {}, 1: {}, 2: {}})
        kir = optimize_and_lower(prog.graph, prog.output_ids, name=f"lse_mm_{m}_{k}_{n}")
        (val_ll,), ir_txt = _parity(kir, [a, b, w], {}, rtol=1e-10, atol=1e-10)
        if m == 64 and k == 64 and n == 64:
            assert "pdgc_blas_dgemm" in ir_txt
        else:
            assert "pdgc_blas_dgemm" not in ir_txt

        z = a @ b + w
        ref_val = float(np.sum(np.asarray(scipy_logsumexp(z, axis=1))))
        np.testing.assert_allclose(val_ll, ref_val, rtol=1e-10, atol=1e-10)

        ga, gb, gw = pg.grad(loss_fn, argnums=(0, 1, 2))(a, b, w)
        sm = np.exp(z - np.asarray(scipy_logsumexp(z, axis=1, keepdims=True)))
        np.testing.assert_allclose(gw, sm, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(ga, sm @ b.T, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(gb, a.T @ sm, rtol=1e-10, atol=1e-10)

        da = np.ascontiguousarray(rng.standard_normal((m, k)) * 0.1)
        db = np.ascontiguousarray(rng.standard_normal((k, n)) * 0.1)
        dw = np.ascontiguousarray(rng.standard_normal((m, n)) * 0.1)
        p_jvp, d_jvp = pg.jvp(loss_fn, (a, b, w), (da, db, dw))
        np.testing.assert_allclose(p_jvp, ref_val, rtol=1e-10, atol=1e-10)
        directional = float(np.sum(ga * da) + np.sum(gb * db) + np.sum(gw * dw))
        np.testing.assert_allclose(d_jvp, directional, rtol=1e-10, atol=1e-10)

    for n in (64, 128):
        a = np.ascontiguousarray(rng.standard_normal((n, n)) * 0.05)
        b = np.ascontiguousarray(rng.standard_normal((n, n)) * 0.05)

        def sq_mm(x: np.ndarray, y: np.ndarray) -> object:
            return np.sum((x @ y) ** 2)

        t0 = time.perf_counter()
        g_fn = pg.grad(sq_mm, argnums=(0, 1), dynamic_axes={0: {}, 1: {}})
        ga, gb = g_fn(a, b)
        compile_s = time.perf_counter() - t0
        assert compile_s < 1.0

        c_ref = a @ b
        np.testing.assert_allclose(ga, 2.0 * (c_ref @ b.T), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(gb, 2.0 * (a.T @ c_ref), rtol=1e-10, atol=1e-10)

        p_sq = trace_function(sq_mm, (a, b), dynamic_axes={0: {}, 1: {}})
        in_ids = tuple(nd.id for nd in p_sq.graph.nodes if nd.op == tir.TensorOp.INPUT)
        vjp_res = vjp_graph(p_sq.graph, p_sq.output_ids, in_ids)
        opt_g, _ = optimize_graph(vjp_res.graph, vjp_res.grad_output_ids)
        assert not any(nd.op == tir.TensorOp.SLICE_INNER for nd in opt_g.nodes)
        kir_vjp = optimize_and_lower(vjp_res.graph, vjp_res.grad_output_ids, name=f"g_sq_mm_{n}")
        assert not any(isinstance(st, BatchPermuteStage) for st in kir_vjp.stages)
        vjp_ir = str(emit_kernel_module(kir_vjp))
        assert "pdgc_blas_dgemm" in vjp_ir

    for inner_a, inner_b in (((64, 64), (64, 64)), ((4, 256), (256, 4))):
        vm_fn = pg.jit(
            pg.vmap(lambda x, y: np.sum((x @ y) ** 2)),
            dynamic_axes={0: {0: "B"}, 1: {0: "B"}},
        )
        for b_len in (0, 1, 8):
            xa = np.ascontiguousarray(rng.standard_normal((b_len, *inner_a)) * 0.1)
            yb = np.ascontiguousarray(rng.standard_normal((b_len, *inner_b)) * 0.1)
            if b_len == 0:
                check_zero_batch_safety(
                    vm_fn, xa, yb, expected_shapes=[(0,)], expected_dtypes=[np.float64]
                )
            else:
                out = vm_fn(xa, yb)
                ref = np.sum((xa @ yb) ** 2, axis=(1, 2))
                np.testing.assert_allclose(out, ref, rtol=1e-10, atol=1e-10)

    t_steps = 5
    w_s = np.ascontiguousarray(rng.standard_normal((64, 64)) * 0.05)
    c0 = np.ascontiguousarray(rng.standard_normal((64,)) * 0.1)
    xs = np.ascontiguousarray(rng.standard_normal((t_steps, 64)) * 0.1)

    def scan_loss(carry0: np.ndarray, seq: np.ndarray, mat: np.ndarray) -> object:
        def step(c: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            nxt = c @ mat + np.tanh(x)
            return nxt, np.sum(nxt * nxt)

        final_c, ys = pg.scan(step, carry0, seq)
        return np.sum(final_c * final_c) + np.sum(ys)

    def scan_ref(carry0: np.ndarray, seq: np.ndarray, mat: np.ndarray) -> float:
        c = carry0
        total = 0.0
        for t in range(seq.shape[0]):
            c = c @ mat + np.tanh(seq[t])
            total += float(np.sum(c * c))
        return float(np.sum(c * c)) + total

    s_prog = trace_function(scan_loss, (c0, xs, w_s), dynamic_axes={0: {}, 1: {}, 2: {}})
    s_kir = optimize_and_lower(s_prog.graph, s_prog.output_ids, name="scan_large_static")
    (s_ll,), _ = _parity(s_kir, [c0, xs, w_s], {}, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(s_ll, scan_ref(c0, xs, w_s), rtol=1e-10, atol=1e-10)

    gc0, gxs, gmat = pg.grad(scan_loss, argnums=(0, 1, 2))(c0, xs, w_s)
    dc0 = np.ascontiguousarray(rng.standard_normal((64,)) * 0.1)
    dxs = np.ascontiguousarray(rng.standard_normal((t_steps, 64)) * 0.1)
    dw = np.ascontiguousarray(rng.standard_normal((64, 64)) * 0.05)
    eps = 1e-6
    fd = (
        scan_ref(c0 + eps * dc0, xs + eps * dxs, w_s + eps * dw)
        - scan_ref(c0 - eps * dc0, xs - eps * dxs, w_s - eps * dw)
    ) / (2.0 * eps)
    ad_dir = float(np.sum(gc0 * dc0) + np.sum(gxs * dxs) + np.sum(gmat * dw))
    np.testing.assert_allclose(ad_dir, fd, rtol=1e-6, atol=1e-6)


def test_dynamic_symdim_mixed_reshape_and_threshold_switching() -> None:
    rng = np.random.default_rng(2002)
    sym_b = SymDim("B")
    w_proj = np.ascontiguousarray(rng.standard_normal((4, 4)) * 0.2)
    bias = np.ascontiguousarray(rng.standard_normal((4,)) * 0.1)

    def mixed_fn(x: np.ndarray, w: np.ndarray, v: np.ndarray) -> np.ndarray:
        y = np.sin(x) * 0.5 + x * x * 0.1
        yr = y.reshape(x.shape[0], 4, 10000)
        red = np.sum(yr, axis=2)
        return red @ w + v

    x_sample = np.ascontiguousarray(rng.standard_normal((2, 10000, 4)) * 0.2)
    prog = trace_function(
        mixed_fn,
        (x_sample, w_proj, bias),
        dynamic_axes={0: {0: sym_b}, 1: {}, 2: {}},
    )
    kir = optimize_and_lower(prog.graph, prog.output_ids, name="mixed_dyn_reshape_mm")
    assert len(kir.stages) <= 4
    for st in kir.stages:
        if isinstance(st, BatchLoop):
            assert len(st.body.nodes) <= 32

    kern = compile_kernel_llvm(kir)
    ikern = InterpreterKernel(kir)
    for b_len in (0, 1, 16):
        xb = np.ascontiguousarray(rng.standard_normal((b_len, 10000, 4)) * 0.2)
        r_ll = kern.call([xb, w_proj, bias], {sym_b: b_len})
        r_in = ikern.call([xb, w_proj, bias], {sym_b: b_len})
        assert_allclose_tree(r_ll, r_in, rtol=1e-9, atol=1e-9)
        y_ref = np.sin(xb) * 0.5 + xb * xb * 0.1
        ref = np.sum(y_ref.reshape(b_len, 4, 10000), axis=2) @ w_proj + bias
        np.testing.assert_allclose(r_ll[0], ref, rtol=1e-9, atol=1e-9)

    pg.reset_config()
    try:
        a24 = np.ascontiguousarray(rng.standard_normal((24, 24)))
        b24 = np.ascontiguousarray(rng.standard_normal((24, 24)))
        p24 = trace_function(lambda x, y: x @ y, (a24, b24), dynamic_axes={0: {}, 1: {}})
        k24 = optimize_and_lower(p24.graph, p24.output_ids, name="thresh_24")
        assert isinstance(k24.stages[0], SmallLinalgStage)
        assert k24.stages[0].use_blas is False
        _, ir24 = _parity(k24, [a24, b24], {})
        assert "pdgc_blas_" not in ir24

        a32 = np.ascontiguousarray(rng.standard_normal((32, 32)))
        b32 = np.ascontiguousarray(rng.standard_normal((32, 32)))
        p32 = trace_function(lambda x, y: x @ y, (a32, b32), dynamic_axes={0: {}, 1: {}})
        k32 = optimize_and_lower(p32.graph, p32.output_ids, name="thresh_32")
        assert isinstance(k32.stages[0], SmallLinalgStage)
        assert k32.stages[0].use_blas is True
        (out32_blas,), ir32_blas = _parity(k32, [a32, b32], {})
        assert "pdgc_blas_dgemm" in ir32_blas

        a_sk = np.ascontiguousarray(rng.standard_normal((4, 10000)))
        b_sk = np.ascontiguousarray(rng.standard_normal((10000, 4)))
        p_sk = trace_function(lambda x, y: x @ y, (a_sk, b_sk), dynamic_axes={0: {}, 1: {}})
        k_sk = optimize_and_lower(p_sk.graph, p_sk.output_ids, name="thresh_skinny")
        assert len(k_sk.stages) == 1
        assert isinstance(k_sk.stages[0], SmallLinalgStage)
        assert k_sk.stages[0].use_blas is False
        assert len(k_sk.workspaces) == 0
        _, ir_sk = _parity(k_sk, [a_sk, b_sk], {})
        assert "pdgc_blas_" not in ir_sk

        raw64 = rng.standard_normal((64, 64))
        spd64 = np.ascontiguousarray((raw64.T @ raw64) / 64.0 + np.eye(64) * 4.0)
        rhs64 = np.ascontiguousarray(rng.standard_normal((64, 2)))
        p_ch_d = trace_function(lambda x: np.linalg.cholesky(x), (spd64,), dynamic_axes={0: {}})
        k_ch_d = optimize_and_lower(p_ch_d.graph, p_ch_d.output_ids, name="ch_default")
        assert isinstance(k_ch_d.stages[0], SmallLinalgStage) and k_ch_d.stages[0].use_blas is True
        (ch_blas,), ir_ch_blas = _parity(k_ch_d, [spd64], {})
        assert "pdgc_lapack_dpotrf" in ir_ch_blas

        p_lu_d = trace_function(
            lambda x, y: np.linalg.solve(x, y), (spd64, rhs64), dynamic_axes={0: {}, 1: {}}
        )
        k_lu_d = optimize_and_lower(p_lu_d.graph, p_lu_d.output_ids, name="lu_default")
        assert isinstance(k_lu_d.stages[0], SmallLinalgStage) and k_lu_d.stages[0].use_blas is True
        (lu_blas,), ir_lu_blas = _parity(k_lu_d, [spd64, rhs64], {})
        assert "pdgc_lapack_dgetrf" in ir_lu_blas

        pg.update_config("blas_min_dim", 10**6)
        pg.update_config("lapack_min_n", 10**6)

        k32_ll = optimize_and_lower(p32.graph, p32.output_ids, name="thresh_32_llvm")
        assert isinstance(k32_ll.stages[0], SmallLinalgStage)
        assert k32_ll.stages[0].use_blas is False
        (out32_llvm,), ir32_llvm = _parity(k32_ll, [a32, b32], {})
        assert "pdgc_blas_" not in ir32_llvm
        np.testing.assert_allclose(out32_llvm, out32_blas, rtol=1e-11, atol=1e-11)

        k_ch_ll = optimize_and_lower(p_ch_d.graph, p_ch_d.output_ids, name="ch_llvm")
        assert isinstance(k_ch_ll.stages[0], SmallLinalgStage)
        assert k_ch_ll.stages[0].use_blas is False
        (ch_llvm,), ir_ch_llvm = _parity(k_ch_ll, [spd64], {})
        assert "pdgc_lapack_" not in ir_ch_llvm
        np.testing.assert_allclose(ch_llvm, ch_blas, rtol=1e-10, atol=1e-10)

        k_lu_ll = optimize_and_lower(p_lu_d.graph, p_lu_d.output_ids, name="lu_llvm")
        assert isinstance(k_lu_ll.stages[0], SmallLinalgStage)
        assert k_lu_ll.stages[0].use_blas is False
        (lu_llvm,), ir_lu_llvm = _parity(k_lu_ll, [spd64, rhs64], {})
        assert "pdgc_lapack_" not in ir_lu_llvm
        np.testing.assert_allclose(lu_llvm, lu_blas, rtol=1e-10, atol=1e-10)
    finally:
        pg.reset_config()


def test_disk_object_cache_composite_simd_blas_lapack(tmp_path: Path) -> None:
    rng = np.random.default_rng(3003)
    n = 64
    a = np.ascontiguousarray(rng.standard_normal((n, n)))
    b = np.ascontiguousarray(rng.standard_normal((n, n)))
    v = np.ascontiguousarray(rng.standard_normal((4, 1024)))
    rhs = np.ascontiguousarray(rng.standard_normal((n, 2)))
    spd = np.ascontiguousarray((a.T @ a) / n + np.eye(n) * 5.0)

    def composite_fn(
        x: np.ndarray,
        y: np.ndarray,
        s: np.ndarray,
        r: np.ndarray,
        m_spd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mm = x @ y
        chol = np.linalg.cholesky(m_spd)
        sol = np.linalg.solve(m_spd, r)
        ew = s * s + 2.0 * s - 0.5
        return mm, chol, sol, ew

    prog = trace_function(
        composite_fn, (a, b, v, rhs, spd), dynamic_axes={0: {}, 1: {}, 2: {}, 3: {}, 4: {}}
    )
    kir = optimize_and_lower(prog.graph, prog.output_ids, name="cache_composite_all")
    assert any(isinstance(st, BatchLoop) and st.loop_dims == (4, 1024) for st in kir.stages)

    pg.reset_config()
    try:
        pg.update_config("compilation_cache_dir", str(tmp_path))
        pg.update_config("persistent_cache_min_compile_time_secs", 0.0)
        pg.update_config("enable_simd", True)

        eng1 = LLVMJITEngine()
        k1 = eng1.compile_kernel(kir)
        assert k1.from_disk_cache is False
        ir_txt = k1.llvm_ir or ""
        assert "pdgc_blas_dgemm" in ir_txt
        assert "pdgc_lapack_dpotrf" in ir_txt
        assert "pdgc_lapack_dgetrf" in ir_txt
        assert "pdgc_lapack_dgetrs" in ir_txt
        outs1 = k1.call([a, b, v, rhs, spd], {})

        eng2 = LLVMJITEngine()
        k2 = eng2.compile_kernel(kir)
        assert k2.from_disk_cache is True
        outs2 = k2.call([a, b, v, rhs, spd], {})

        assert_allclose_tree(outs2, outs1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(outs2[0], a @ b, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(outs2[1], np.linalg.cholesky(spd), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(outs2[2], np.linalg.solve(spd, rhs), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(outs2[3], v * v + 2.0 * v - 0.5, rtol=1e-12, atol=1e-12)
    finally:
        pg.reset_config()


@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_dense_newton_and_lm_dense_n16_vs_n64(np_dt: type[np.floating]) -> None:
    dt = np.dtype(np_dt)
    pfx = "d" if dt == np.dtype(np.float64) else "s"
    gtol = 1e-10 if dt == np.dtype(np.float64) else 1e-4
    tol = 1e-10 if dt == np.dtype(np.float64) else 1e-5
    sol_rtol = 1e-6 if dt == np.dtype(np.float64) else 1e-3
    sol_atol = 1e-6 if dt == np.dtype(np.float64) else 1e-3
    rng = np.random.default_rng(4004)

    for n, expect_lap in ((16, False), (64, True)):
        raw = rng.standard_normal((n, n)).astype(dt)
        q_mat = np.ascontiguousarray((raw.T @ raw) / dt.type(n) + np.eye(n, dtype=dt) * dt.type(2))
        x_star = np.ascontiguousarray(rng.standard_normal(n).astype(dt))
        b_vec = np.ascontiguousarray(q_mat @ x_star)
        c05 = dt.type(0.05)

        def quad_obj(x: np.ndarray, _q: np.ndarray = q_mat, _b: np.ndarray = b_vec) -> object:
            return dt.type(0.5) * (x @ (_q @ x)) - (_b @ x) + c05 * np.sum(x**4)

        x0 = np.zeros(n, dtype=dt)
        dn = DenseNewton(quad_obj, max_iter=40, gtol=gtol, tol=tol)
        dn_res = dn.run(x0)
        assert dn_res.converged and dn_res.status == SolverStatus.CONVERGED
        assert dn_res.execution_mode == "native_fused"
        grad_norm = float(
            np.linalg.norm(
                q_mat @ dn_res.params - b_vec + dt.type(0.2) * (dn_res.params**3)
            )
        )
        assert grad_norm < (1e-8 if dt == np.dtype(np.float64) else 1e-3)

        m = n + n // 2
        a_ls = np.ascontiguousarray((rng.standard_normal((m, n)) / np.sqrt(m)).astype(dt))
        ax_star = a_ls @ x_star
        y_ls = np.ascontiguousarray(ax_star + c05 * np.sin(ax_star))

        def res_fn(x: np.ndarray, _a: np.ndarray = a_ls, _y: np.ndarray = y_ls) -> np.ndarray:
            ax = _a @ x
            return ax + c05 * np.sin(ax) - _y

        lm = LevenbergMarquardt(res_fn, linear_solver="dense", max_iter=40, gtol=gtol, tol=tol)
        lm_res = lm.run(x0)
        assert lm_res.converged and lm_res.status == SolverStatus.CONVERGED
        assert lm_res.execution_mode == "native_fused"
        np.testing.assert_allclose(lm_res.params, x_star, rtol=sol_rtol, atol=sol_atol)
        assert float(np.linalg.norm(res_fn(lm_res.params))) < sol_atol

        _, td = tree_flatten(x0)
        lay = FlatLayout.from_specs(td, [HybridShape((n,))], [dt])
        fgh_p = trace_function(
            lambda x: (dt.type(0.5) * np.sum(x * x), x, np.eye(n, dtype=dt)),
            (x0,),
            dynamic_axes={0: {}},
        )
        fgh_k = optimize_and_lower(fgh_p.graph, fgh_p.output_ids, name=f"dn_ir_{n}_{pfx}")
        dn_ir = str(emit_dense_newton_module(fgh_k, lay))
        assert f"pdgc_lapack_{pfx}potrf" in dn_ir
        assert f"pdgc_lapack_{pfx}potrs" in dn_ir
        assert "icmp sge" in dn_ir and ", 48" in dn_ir

        gn_p = trace_function(
            lambda x: (x, x, np.eye(n, dtype=dt)), (x0,), dynamic_axes={0: {}}
        )
        r_p = trace_function(lambda x: x, (x0,), dynamic_axes={0: {}})
        lm_ir = str(
            emit_lm_dense_module(
                optimize_and_lower(gn_p.graph, gn_p.output_ids, name=f"lm_gn_{n}_{pfx}"),
                optimize_and_lower(r_p.graph, r_p.output_ids, name=f"lm_r_{n}_{pfx}"),
                lay,
            )
        )
        assert (f"pdgc_lapack_{pfx}potrf" in lm_ir) is expect_lap
        assert (f"pdgc_lapack_{pfx}potrs" in lm_ir) is expect_lap

        if n == 64:
            pg.reset_config()
            try:
                pg.update_config("lapack_min_n", 10**6)
                dn_ll_res = DenseNewton(quad_obj, max_iter=40, gtol=gtol, tol=tol).run(x0)
                lm_ll_res = LevenbergMarquardt(
                    res_fn, linear_solver="dense", max_iter=40, gtol=gtol, tol=tol
                ).run(x0)
                assert dn_ll_res.converged and lm_ll_res.converged
                np.testing.assert_allclose(
                    dn_ll_res.params, dn_res.params, rtol=sol_rtol, atol=sol_atol
                )
                np.testing.assert_allclose(
                    lm_ll_res.params, lm_res.params, rtol=sol_rtol, atol=sol_atol
                )
                assert dn_ll_res.num_iters == dn_res.num_iters
                assert lm_ll_res.num_iters == lm_res.num_iters
                lm_ll_ir = str(
                    emit_lm_dense_module(
                        optimize_and_lower(
                            gn_p.graph, gn_p.output_ids, name=f"lm_gn_ll_{n}_{pfx}"
                        ),
                        optimize_and_lower(r_p.graph, r_p.output_ids, name=f"lm_r_ll_{n}_{pfx}"),
                        lay,
                    )
                )
                assert f"pdgc_lapack_{pfx}potrf" not in lm_ll_ir
                dn_ll_ir = str(emit_dense_newton_module(fgh_k, lay))
                assert ", 1000000" in dn_ll_ir
            finally:
                pg.reset_config()


def test_compile_time_regression_guards() -> None:
    _warmup_llvm()
    rng = np.random.default_rng(5005)

    a_sk = np.ascontiguousarray(rng.standard_normal((4, 10000)))
    b_sk = np.ascontiguousarray(rng.standard_normal((10000, 4)))
    t0 = time.perf_counter()
    p_sk = trace_function(lambda x, y: x @ y, (a_sk, b_sk), dynamic_axes={0: {}, 1: {}})
    k_sk = optimize_and_lower(p_sk.graph, p_sk.output_ids, name="guard_skinny_mm")
    kern_sk = compile_kernel_llvm(k_sk)
    (out_sk,) = kern_sk.call([a_sk, b_sk], {})
    assert time.perf_counter() - t0 < 2.0
    assert len(k_sk.stages) == 1
    assert isinstance(k_sk.stages[0], SmallLinalgStage)
    assert k_sk.stages[0].use_blas is False
    assert len(k_sk.workspaces) == 0
    np.testing.assert_allclose(out_sk, a_sk @ b_sk, rtol=1e-10, atol=1e-10)

    x_tall = np.ascontiguousarray(rng.standard_normal((10000, 4)))
    t0 = time.perf_counter()
    p_ew = trace_function(
        lambda x: np.sum(x * x + 2.0 * x - 1.0, axis=0), (x_tall,), dynamic_axes={0: {}}
    )
    k_ew = optimize_and_lower(p_ew.graph, p_ew.output_ids, name="guard_tall_ew_red")
    kern_ew = compile_kernel_llvm(k_ew)
    (out_ew,) = kern_ew.call([x_tall], {})
    assert time.perf_counter() - t0 < 2.0
    np.testing.assert_allclose(
        out_ew, np.sum(x_tall * x_tall + 2.0 * x_tall - 1.0, axis=0), rtol=1e-10, atol=1e-10
    )

    a128 = np.ascontiguousarray(rng.standard_normal((128, 128)) * 0.05)
    b128 = np.ascontiguousarray(rng.standard_normal((128, 128)) * 0.05)
    t0 = time.perf_counter()
    ga128, gb128 = pg.grad(lambda x, y: np.sum(x @ y), argnums=(0, 1))(a128, b128)
    assert time.perf_counter() - t0 < 2.0
    ref_ga = np.broadcast_to(np.sum(b128, axis=1, keepdims=True).T, (128, 128))
    ref_gb = np.broadcast_to(np.sum(a128, axis=0, keepdims=True).T, (128, 128))
    np.testing.assert_allclose(ga128, ref_ga)
    np.testing.assert_allclose(gb128, ref_gb)

    a256 = np.ascontiguousarray(rng.standard_normal((256, 256)) + np.eye(256) * 16.0)
    b256 = np.ascontiguousarray(rng.standard_normal((256, 4)))
    t0 = time.perf_counter()
    p_lu = trace_function(
        lambda x, y: np.linalg.solve(x, y), (a256, b256), dynamic_axes={0: {}, 1: {}}
    )
    k_lu = optimize_and_lower(p_lu.graph, p_lu.output_ids, name="guard_lu256")
    kern_lu = compile_kernel_llvm(k_lu)
    (out_lu,) = kern_lu.call([a256, b256], {})
    assert time.perf_counter() - t0 < 2.0
    np.testing.assert_allclose(out_lu, np.linalg.solve(a256, b256), rtol=1e-10, atol=1e-10)
