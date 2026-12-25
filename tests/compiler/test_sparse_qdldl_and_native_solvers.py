from __future__ import annotations

import ctypes
import time
from typing import Any

import llvmlite.ir as ir
import numpy as np
from scipy import sparse as sp_sparse
from scipy.sparse.linalg import splu

from vectro.compiler.autodiff import (
    gauss_newton_graph,
    hvp_graph,
    jacfwd_graph,
    jacrev_graph,
    value_and_grad_graph,
)
from vectro.compiler.passes import optimize_and_lower
from vectro.compiler.passes.sparse_pattern import (
    analyze_csc_matrix,
    build_sparse_cost_kernel_ir,
    build_sparse_gn_kernel_ir,
    discover_sparse_gn_structure,
)
from vectro.compiler.runtime.abi import WorkspacePool
from vectro.compiler.runtime.llvm import (
    alm_newton_cg_workspace_bytes,
    batched_bfgs_workspace_bytes,
    batched_newton_workspace_bytes,
    bfgs_workspace_bytes,
    compile_kernel_llvm,
    compile_module_function,
    dense_newton_workspace_bytes,
    emit_alm_newton_cg_module,
    emit_batched_bfgs_module,
    emit_batched_newton_module,
    emit_bfgs_module,
    emit_dense_newton_module,
    emit_lm_dense_module,
    emit_lm_sparse_module,
    emit_qdldl_factor_fn,
    emit_qdldl_solve_fn,
    emit_trust_region_newton_cg_module,
    lm_dense_workspace_bytes,
    lm_sparse_workspace_bytes,
    trust_region_newton_cg_workspace_bytes,
)
from vectro.frontend import cond, trace_function
from vectro.solvers._bridge_graphs import reindex_graph_inputs
from vectro.typing.pytree import FlatLayout, PyTreeDef
from vectro.typing.shapes import DimExpr, HybridShape, SymDim


def _pack_extra(arrs: tuple[np.ndarray, ...]) -> tuple[list[np.ndarray], Any]:
    kept = [np.ascontiguousarray(a) for a in arrs]
    ptrs = (ctypes.c_void_p * max(len(kept), 1))()
    for i, a in enumerate(kept):
        ptrs[i] = ctypes.c_void_p(a.ctypes.data)
    return kept, ptrs


def _make_spd_graph_csc(n: int, seed: int) -> sp_sparse.csc_matrix:
    rng = np.random.default_rng(seed)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    diag = np.full(n, 4.0, dtype=np.float64)
    for i in range(n - 1):
        w = float(rng.uniform(0.2, 0.8))
        rows.extend((i, i + 1))
        cols.extend((i + 1, i))
        vals.extend((-w, -w))
        diag[i] += w
        diag[i + 1] += w
    for _ in range(max(n // 4, 2)):
        i, j = int(rng.integers(0, n)), int(rng.integers(0, n))
        if i != j:
            w = float(rng.uniform(0.1, 0.4))
            rows.extend((i, j))
            cols.extend((j, i))
            vals.extend((-w, -w))
            diag[i] += w
            diag[j] += w
    rows.extend(range(n))
    cols.extend(range(n))
    vals.extend(diag.tolist())
    mat = sp_sparse.csc_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    mat.sum_duplicates()
    return mat


def test_qdldl_native_direct_vs_splu_and_indefinite_rejection() -> None:
    f64 = np.dtype(np.float64)
    mod = ir.Module(name="test_qdldl_direct")
    emit_qdldl_factor_fn(mod, f64, "qdldl_fac", internal=False)
    emit_qdldl_solve_fn(mod, f64, "qdldl_sol", internal=False)
    fac_addr, _h1 = compile_module_function(mod, "qdldl_fac", opt_level=3)
    sol_addr, _h2 = compile_module_function(mod, "qdldl_sol", opt_level=3)
    vp = ctypes.c_void_p
    fac_fn = ctypes.CFUNCTYPE(
        ctypes.c_int32, ctypes.c_int64, vp, vp, vp, ctypes.c_double,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
    )(fac_addr)
    sol_fn = ctypes.CFUNCTYPE(None, ctypes.c_int64, vp, vp, vp, vp, vp)(sol_addr)

    for n in (10, 100, 1000, 3000):
        mat = _make_spd_graph_csc(n, seed=100 + n)
        fac, ax = analyze_csc_matrix(mat, use_rcm=True)
        lnz_c = max(fac.lnnz, 1)
        li, lx = np.zeros(lnz_c, dtype=np.int64), np.zeros(lnz_c, dtype=np.float64)
        d, dinv, yw = np.zeros(n), np.zeros(n), np.zeros(n)
        iw, lnx, bw = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64), np.zeros(n, np.int8)
        st = fac_fn(
            n, fac.Ap.ctypes.data, fac.Ai.ctypes.data, ax.ctypes.data, 0.0,
            fac.etree.ctypes.data, fac.Lnz.ctypes.data, fac.Lp.ctypes.data,
            li.ctypes.data, lx.ctypes.data, d.ctypes.data, dinv.ctypes.data,
            yw.ctypes.data, iw.ctypes.data, lnx.ctypes.data, bw.ctypes.data,
        )
        assert st == 0
        rhs = np.random.default_rng(n).standard_normal(n)
        x_p = rhs[fac.perm].copy()
        sol_fn(
            n, fac.Lp.ctypes.data, li.ctypes.data, lx.ctypes.data,
            dinv.ctypes.data, x_p.ctypes.data,
        )
        x = np.empty(n, dtype=np.float64)
        x[fac.perm] = x_p
        ref = splu(mat).solve(rhs)
        assert np.linalg.norm(mat @ x - rhs, np.inf) / np.linalg.norm(rhs, np.inf) < 1e-11
        assert np.linalg.norm(x - ref, np.inf) < 1e-11

    indef = sp_sparse.csc_matrix(
        np.array([[2.0, 3.0, 0.0], [3.0, 1.0, 0.5], [0.0, 0.5, -1.0]], dtype=np.float64)
    )
    fac_i, ax_i = analyze_csc_matrix(indef, use_rcm=False)
    ax_orig = ax_i.copy()
    lnz_i = max(fac_i.lnnz, 1)
    li_i, lx_i = np.zeros(lnz_i, dtype=np.int64), np.zeros(lnz_i, dtype=np.float64)
    d_i, dinv_i, yw_i = np.zeros(3), np.zeros(3), np.zeros(3)
    iw_i, lnx_i, bw_i = np.zeros(3, np.int64), np.zeros(3, np.int64), np.zeros(3, np.int8)
    f_args = (
        3, fac_i.Ap.ctypes.data, fac_i.Ai.ctypes.data, ax_i.ctypes.data,
    )
    tail = (
        fac_i.etree.ctypes.data, fac_i.Lnz.ctypes.data, fac_i.Lp.ctypes.data,
        li_i.ctypes.data, lx_i.ctypes.data, d_i.ctypes.data, dinv_i.ctypes.data,
        yw_i.ctypes.data, iw_i.ctypes.data, lnx_i.ctypes.data, bw_i.ctypes.data,
    )
    assert fac_fn(*f_args, 0.0, *tail) != 0
    assert np.array_equal(ax_i, ax_orig)
    assert fac_fn(*f_args, 10.0, *tail) == 0
    rhs_i = np.array([1.0, -2.0, 3.0], dtype=np.float64)
    x_i = rhs_i.copy()
    sol_fn(
        3, fac_i.Lp.ctypes.data, li_i.ctypes.data, lx_i.ctypes.data,
        dinv_i.ctypes.data, x_i.ctypes.data,
    )
    assert np.allclose((indef.toarray() + 10.0 * np.eye(3)) @ x_i, rhs_i, atol=1e-12)


def test_sparse_gn_discovery_and_native_lm_gn_dynamic_pose_graph() -> None:
    def pose_res(
        poses: Any, edge_i: Any, edge_j: Any, meas: Any, anchor: Any
    ) -> tuple[Any, Any]:
        r_anc = 4.0 * (poses[0] - anchor)
        pi, pj = poses[edge_i], poses[edge_j]
        c, s = np.cos(pi[:, 2]), np.sin(pi[:, 2])
        dx, dy = pj[:, 0] - pi[:, 0], pj[:, 1] - pi[:, 1]
        ex = c * dx + s * dy - meas[:, 0]
        ey = -s * dx + c * dy - meas[:, 1]
        dth = pj[:, 2] - pi[:, 2] - meas[:, 2]
        eth = np.arctan2(np.sin(dth), np.cos(dth))
        err = np.stack([ex, ey, eth], axis=1)
        sq = np.sum(err * err, axis=1)
        scale = cond(
            sq <= 0.25, lambda a: np.ones_like(a), lambda a: np.sqrt(0.5 / np.sqrt(a)), sq
        )
        return r_anc, err * scale[:, None]

    v_sym, e_sym = SymDim("V"), SymDim("E")
    prog = trace_function(
        pose_res,
        (
            np.zeros((8, 3)), np.zeros(10, dtype=np.int32), np.zeros(10, dtype=np.int32),
            np.zeros((10, 3)), np.zeros(3),
        ),
        argnums=0,
        dynamic_axes={0: {0: v_sym}, 1: {0: e_sym}, 2: {0: e_sym}, 3: {0: e_sym}},
    )
    plan = discover_sparse_gn_structure(prog.graph, prog.output_ids, n_decision_leaves=1)
    assert plan is not None
    gn_ir = build_sparse_gn_kernel_ir(plan)
    cost_ir = build_sparse_cost_kernel_ir(plan)
    mod = emit_lm_sparse_module(gn_ir, cost_ir, entry_name="se2_lm_sparse")
    addr, _handle = compile_module_function(mod, "se2_lm_sparse", opt_level=3)
    vp, i64, i32, f64_c = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cfn = ctypes.CFUNCTYPE(
        i32, vp, vp, vp, i64, i64, i64, vp, vp, vp, vp, vp, vp, vp,
        vp, i64, i32, i32, i32, i32, i32, f64_c, f64_c, f64_c, f64_c, f64_c, vp,
    )(addr)
    pool = WorkspacePool(64)

    def make_case(v_cnt: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t = np.linspace(0.0, 2.0 * np.pi, v_cnt, endpoint=False)
        truth = np.stack([4.0 * np.cos(t), 4.0 * np.sin(t), t + 0.5 * np.pi], axis=1)
        truth[:, 2] = np.arctan2(np.sin(truth[:, 2]), np.cos(truth[:, 2]))
        rng = np.random.default_rng(7 + v_cnt)
        init = truth + rng.normal(scale=np.array([0.08, 0.08, 0.04]), size=truth.shape)
        init[0] = truth[0]
        pairs = [(i, (i + 1) % v_cnt) for i in range(v_cnt)]
        pairs.extend((i, (i + 5) % v_cnt) for i in range(0, v_cnt, 3))
        ei = np.array([p[0] for p in pairs], dtype=np.int32)
        ej = np.array([p[1] for p in pairs], dtype=np.int32)
        dx, dy = truth[ej, 0] - truth[ei, 0], truth[ej, 1] - truth[ei, 1]
        c, s = np.cos(truth[ei, 2]), np.sin(truth[ei, 2])
        dth = truth[ej, 2] - truth[ei, 2]
        meas = np.stack(
            [c * dx + s * dy, -s * dx + c * dy, np.arctan2(np.sin(dth), np.cos(dth))], axis=1
        )
        return truth, init, ei, ej, meas

    def run_sparse(
        v_cnt: int, smode: int, lmode: int, max_it: int, gtol: float,
        tau: float = 1e-3, cgtol: float = 1e-4,
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, int, float]:
        truth, init, ei, ej, meas = make_case(v_cnt)
        anchor = truth[0].copy()
        dvals = {v_sym: v_cnt, e_sym: ei.size}
        fac = plan.analyze(dvals, (ei, ej, meas, anchor), use_rcm=True)
        full_dims = {**dvals, plan.h_len_sym: fac.h_buf_size}
        sym_arr = np.array([full_dims[s] for s in gn_ir.sym_dims], dtype=np.int64)
        _kept, ex_ptrs = _pack_extra((ei, ej, meas, anchor, *fac.scatter_maps))
        ws_b = lm_sparse_workspace_bytes(
            gn_ir, cost_ir, fac.n, fac.h_buf_size, fac.lnnz, np.dtype(np.float64), full_dims
        )
        ws = pool.acquire(ws_b)
        x = np.ascontiguousarray(init, dtype=np.float64).copy()
        stats = np.zeros(6, dtype=np.float64)
        t0 = time.perf_counter()
        rc = int(cfn(
            sym_arr.ctypes.data, ctypes.cast(ex_ptrs, vp), x.ctypes.data,
            fac.n, fac.h_buf_size, fac.lnnz, fac.perm.ctypes.data, fac.Ap.ctypes.data,
            fac.Ai.ctypes.data, fac.diag_pos.ctypes.data, fac.etree.ctypes.data,
            fac.Lnz.ctypes.data, fac.Lp.ctypes.data, ws.ctypes.data, ws_b,
            smode, lmode, max_it, 20, 400, gtol, 0.0, 0.0, tau, cgtol, stats.ctypes.data,
        ))
        return rc, x, truth, stats, ws_b, time.perf_counter() - t0

    for v_cnt in (25, 200, 1000):
        rc, x, truth, stats, ws_b, elapsed = run_sparse(v_cnt, 0, 0, 50, 1e-11)
        assert rc == 0 and stats[1] <= 1e-11 and stats[0] < 1e-15
        assert np.max(np.abs(x[:, :2] - truth[:, :2])) < 1e-5
        if v_cnt == 1000:
            assert ws_b < 8 * 1024 * 1024
            assert elapsed < 5.0
            print(
                f"[BENCH] SE2 V=1000 LM(QDLDL): {elapsed * 1e3:.2f} ms, "
                f"iters={int(stats[2])}, grad={stats[1]:.2e}, "
                f"pose_err={np.max(np.abs(x[:, :2] - truth[:, :2])):.2e}, "
                f"ws={ws_b / 1024:.1f} KB"
            )
    for v_cnt in (25, 200):
        rc_gn, x_gn, tr_gn, st_gn, _, _ = run_sparse(v_cnt, 1, 0, 50, 1e-11, tau=1e-10)
        assert rc_gn == 0 and st_gn[1] <= 1e-11
        assert np.max(np.abs(x_gn[:, :2] - tr_gn[:, :2])) < 1e-7
        rc_p, x_p, tr_p, st_p, _, _ = run_sparse(v_cnt, 0, 1, 80, 1e-10, cgtol=1e-6)
        assert rc_p == 0 and st_p[1] <= 1e-10
        assert np.max(np.abs(x_p[:, :2] - tr_p[:, :2])) < 1e-5


def test_sparse_gn_gather_window_direct_and_self_loop_exactness() -> None:
    def spline_res(cp: Any, base: Any, target: Any) -> tuple[Any, Any]:
        win = cp[base[:, None] + np.arange(4, dtype=np.int32)]
        return win[:, 0] - 3.0 * win[:, 1] + 3.0 * win[:, 2] - win[:, 3], cp - target

    v_s, s_s = SymDim("V"), SymDim("S")
    prog = trace_function(
        spline_res, (np.zeros((10, 2)), np.zeros(7, dtype=np.int32), np.zeros((10, 2))),
        argnums=0, dynamic_axes={0: {0: v_s}, 1: {0: s_s}, 2: {0: v_s}},
    )
    plan = discover_sparse_gn_structure(prog.graph, prog.output_ids, 1)
    assert plan is not None
    gn_ir, cost_ir = build_sparse_gn_kernel_ir(plan), build_sparse_cost_kernel_ir(plan)
    mod = emit_lm_sparse_module(gn_ir, cost_ir, entry_name="spline_lm")
    addr, _h = compile_module_function(mod, "spline_lm", opt_level=3)
    vp, i64, i32, f64_c = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cfn = ctypes.CFUNCTYPE(
        i32, vp, vp, vp, i64, i64, i64, vp, vp, vp, vp, vp, vp, vp,
        vp, i64, i32, i32, i32, i32, i32, f64_c, f64_c, f64_c, f64_c, f64_c, vp,
    )(addr)
    v_n = 30
    base = np.arange(v_n - 3, dtype=np.int32)
    target = np.stack([np.linspace(0.0, 5.0, v_n), np.sin(np.linspace(0.0, 2.0, v_n))], axis=1)
    fac = plan.analyze({v_s: v_n, s_s: base.size}, (base, target))
    fdims = {v_s: v_n, s_s: base.size, plan.h_len_sym: fac.h_buf_size}
    sym_arr = np.array([fdims[s] for s in gn_ir.sym_dims], dtype=np.int64)
    _k, ex_ptrs = _pack_extra((base, target, *fac.scatter_maps))
    ws_b = lm_sparse_workspace_bytes(
        gn_ir, cost_ir, fac.n, fac.h_buf_size, fac.lnnz, np.dtype(np.float64), fdims
    )
    ws = WorkspacePool(64).acquire(ws_b)
    x, stats = np.zeros((v_n, 2), dtype=np.float64), np.zeros(6, dtype=np.float64)
    rc = int(cfn(
        sym_arr.ctypes.data, ctypes.cast(ex_ptrs, vp), x.ctypes.data,
        fac.n, fac.h_buf_size, fac.lnnz, fac.perm.ctypes.data, fac.Ap.ctypes.data,
        fac.Ai.ctypes.data, fac.diag_pos.ctypes.data, fac.etree.ctypes.data,
        fac.Lnz.ctypes.data, fac.Lp.ctypes.data, ws.ctypes.data, ws_b,
        0, 0, 20, 10, 100, 1e-11, 0.0, 0.0, 1e-6, 1e-6, stats.ctypes.data,
    ))
    assert rc == 0 and stats[1] <= 1e-11

    v2, e2 = SymDim("V2"), SymDim("E2")
    p2 = trace_function(
        lambda xv, ei, ej, obs: 2.0 * xv[ei] + 3.0 * xv[ej] - obs,
        (np.zeros((4, 2)), np.zeros(5, np.int32), np.zeros(5, np.int32), np.zeros((5, 2))),
        argnums=0, dynamic_axes={0: {0: v2}, 1: {0: e2}, 2: {0: e2}, 3: {0: e2}},
    )
    pl2 = discover_sparse_gn_structure(p2.graph, p2.output_ids, 1)
    assert pl2 is not None
    kern = compile_kernel_llvm(build_sparse_gn_kernel_ir(pl2, name="sl_gn"))
    ei2, ej2 = np.array([0, 1, 1, 2, 3], np.int32), np.array([1, 1, 2, 2, 0], np.int32)
    xv2, obs2 = np.arange(8, dtype=np.float64).reshape(4, 2) * 0.3, np.ones((5, 2))
    f2 = pl2.analyze({v2: 4, e2: 5}, (ei2, ej2, obs2), use_rcm=False)
    cost_k, grad_k, h_k = kern.call(
        [xv2, ei2, ej2, obs2, f2.scatter_maps[0]], {v2: 4, e2: 5, pl2.h_len_sym: f2.h_buf_size}
    )
    j_dense = np.zeros((10, 8), dtype=np.float64)
    r_dense = (2.0 * xv2[ei2] + 3.0 * xv2[ej2] - obs2).reshape(-1)
    for idx_e in range(5):
        for c_i in range(2):
            j_dense[2 * idx_e + c_i, 2 * ei2[idx_e] + c_i] += 2.0
            j_dense[2 * idx_e + c_i, 2 * ej2[idx_e] + c_i] += 3.0
    h_got = np.zeros((8, 8), dtype=np.float64)
    for col in range(8):
        for ptr in range(int(f2.Ap[col]), int(f2.Ap[col + 1])):
            row = int(f2.Ai[ptr])
            h_got[row, col] = h_got[col, row] = h_k[ptr]
    assert np.isclose(cost_k, 0.5 * np.dot(r_dense, r_dense), atol=1e-12)
    assert np.allclose(grad_k.reshape(-1), j_dense.T @ r_dense, atol=1e-12)
    assert np.allclose(h_got, j_dense.T @ j_dense, atol=1e-12)


def test_lm_dense_static_nonlinear_least_squares() -> None:
    f64 = np.dtype(np.float64)
    prog = trace_function(
        lambda x: np.stack([1.0 - x[0], 10.0 * (x[1] - x[0] * x[0])]), (np.zeros(2),), argnums=0
    )
    gn_res = gauss_newton_graph(prog.graph, prog.output_ids[0], (prog.inputs[0].node_id,))
    gn_ir = optimize_and_lower(
        gn_res.graph,
        (gn_res.residual_id, gn_res.grad_ids[0], gn_res.hessian_block_ids[0][0]),
        name="ros_gn",
    )
    r_ir = optimize_and_lower(prog.graph, (prog.output_ids[0],), name="ros_r")
    layout = FlatLayout.from_specs(PyTreeDef("leaf"), [HybridShape((2,))], [f64])
    mod = emit_lm_dense_module(gn_ir, r_ir, layout, entry_name="ros_lm_dense")
    addr, _h = compile_module_function(mod, "ros_lm_dense", opt_level=3)
    vp, i64, i32, f64_c = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cfn = ctypes.CFUNCTYPE(
        i32, vp, vp, vp, vp, i64, i32, i32, i32, f64_c, f64_c, f64_c, f64_c, vp
    )(addr)
    ws_b = lm_dense_workspace_bytes(gn_ir, r_ir, layout, {})
    ws = WorkspacePool(64).acquire(ws_b)
    sym_arr, dummy_ex = np.zeros(1, dtype=np.int64), (ctypes.c_void_p * 1)()
    for smode in (0, 1):
        x, stats = np.array([-1.2, 1.0], dtype=np.float64), np.zeros(5, dtype=np.float64)
        rc = int(cfn(
            sym_arr.ctypes.data, ctypes.cast(dummy_ex, vp), x.ctypes.data, ws.ctypes.data, ws_b,
            smode, 100, 20, 1e-11, 0.0, 0.0, 1e-3, stats.ctypes.data,
        ))
        assert rc == 0 and np.allclose(x, [1.0, 1.0], atol=1e-9)


def test_native_bfgs_and_batched_bfgs_range() -> None:
    f64 = np.dtype(np.float64)
    p_ros = trace_function(
        lambda x: (1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] * x[0]) ** 2, (np.zeros(2),), argnums=0
    )
    vg_r = value_and_grad_graph(p_ros.graph, p_ros.output_ids[0], (p_ros.inputs[0].node_id,))
    fg_r = optimize_and_lower(vg_r.graph, (vg_r.value_id, *vg_r.grad_ids), name="bfgs_ros")
    lay2 = FlatLayout.from_specs(PyTreeDef("leaf"), [HybridShape((2,))], [f64])
    vp, i64, i32, f64_c = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    bfgs_sig = ctypes.CFUNCTYPE(i32, vp, vp, vp, vp, vp, vp, i64, i32, f64_c, f64_c, f64_c, vp)
    m_u = emit_bfgs_module(fg_r, lay2, entry_name="bfgs_u", has_bounds=False, use_strong_wolfe=True)
    a_u, _hu = compile_module_function(m_u, "bfgs_u", opt_level=3)
    ws_u = WorkspacePool(64).acquire(bfgs_workspace_bytes(fg_r, lay2, {}))
    x, st = np.array([-1.2, 1.0], dtype=np.float64), np.zeros(4, dtype=np.float64)
    s0, e0, dm = np.zeros(1, dtype=np.int64), (ctypes.c_void_p * 1)(), np.zeros(2)
    rc = int(bfgs_sig(a_u)(
        s0.ctypes.data, ctypes.cast(e0, vp), x.ctypes.data, dm.ctypes.data, dm.ctypes.data,
        ws_u.ctypes.data, ws_u.size, 200, 1e-10, 0.0, 0.0, st.ctypes.data,
    ))
    assert rc == 0 and np.allclose(x, [1.0, 1.0], atol=1e-8)

    m_b = emit_bfgs_module(fg_r, lay2, entry_name="bfgs_b", has_bounds=True, use_strong_wolfe=False)
    a_b, _hb = compile_module_function(m_b, "bfgs_b", opt_level=3)
    xb, lb, ub = np.array([0.0, 0.0]), np.array([-2.0, -2.0]), np.array([0.5, 2.0])
    rc_b = int(bfgs_sig(a_b)(
        s0.ctypes.data, ctypes.cast(e0, vp), xb.ctypes.data, lb.ctypes.data, ub.ctypes.data,
        ws_u.ctypes.data, ws_u.size, 200, 1e-10, 0.0, 0.0, st.ctypes.data,
    ))
    assert rc_b == 0 and np.allclose(xb, [0.5, 0.25], atol=1e-8)

    b_sym = SymDim("B")
    p_bat = trace_function(
        lambda xb, tg: 0.5 * np.sum((xb - tg) ** 2, axis=1) + 0.25 * (xb[:, 0] - xb[:, 1]) ** 2,
        (np.zeros((4, 4)), np.zeros((4, 4))),
        argnums=0, dynamic_axes={0: {0: b_sym}, 1: {0: b_sym}},
    )
    jr_b = jacrev_graph(p_bat.graph, p_bat.output_ids[0], (p_bat.inputs[0].node_id,))
    fg_b = optimize_and_lower(jr_b.graph, (jr_b.output_id, *jr_b.jac_ids), name="bbfgs_fg")
    m_bb = emit_batched_bfgs_module(
        fg_b, b_sym, 4, entry_name="bbfgs_f", range_entry_name="bbfgs_r"
    )
    a_full, _hf = compile_module_function(m_bb, "bbfgs_f", opt_level=3)
    a_rng, _hr = compile_module_function(m_bb, "bbfgs_r", opt_level=3)
    cfn_f = ctypes.CFUNCTYPE(i32, vp, vp, vp, vp, i64, i32, f64_c, vp)(a_full)
    cfn_r = ctypes.CFUNCTYPE(i32, vp, vp, vp, vp, i64, i32, f64_c, vp, i64, i64)(a_rng)
    pool = WorkspacePool(64)
    for b_cnt in (0, 1, 32):
        rng = np.random.default_rng(12 + b_cnt)
        tgt, x0 = rng.standard_normal((b_cnt, 4)), rng.standard_normal((b_cnt, 4))
        x_full, s_arr = x0.copy(), np.array([b_cnt], dtype=np.int64)
        _k, ep = _pack_extra((tgt,))
        ws_b = batched_bfgs_workspace_bytes(fg_b, b_sym, 4, f64, {b_sym: b_cnt})
        ws = pool.acquire(ws_b)
        st_f = np.zeros(4, dtype=np.float64)
        x_buf = np.zeros((1, 4)) if b_cnt == 0 else x_full
        rc_f = int(cfn_f(
            s_arr.ctypes.data, ctypes.cast(ep, vp), x_buf.ctypes.data, ws.ctypes.data,
            ws_b, 100, 1e-10, st_f.ctypes.data,
        ))
        assert rc_f == 0 and st_f[1] <= 1e-10
        if b_cnt == 32:
            x_rng = x0.copy()
            ws_h = batched_bfgs_workspace_bytes(fg_b, b_sym, 4, f64, {b_sym: 16})
            w1, w2 = np.zeros(ws_h, np.uint8), np.zeros(ws_h, np.uint8)
            st1, st2 = np.zeros(4), np.zeros(4)
            r1 = int(cfn_r(
                s_arr.ctypes.data, ctypes.cast(ep, vp), x_rng.ctypes.data, w1.ctypes.data,
                ws_h, 100, 1e-10, st1.ctypes.data, 0, 16,
            ))
            r2 = int(cfn_r(
                s_arr.ctypes.data, ctypes.cast(ep, vp), x_rng.ctypes.data, w2.ctypes.data,
                ws_h, 100, 1e-10, st2.ctypes.data, 16, 32,
            ))
            assert r1 == 0 and r2 == 0 and np.array_equal(x_rng, x_full)


def test_native_dense_newton_and_tr_newton_cg_saddle() -> None:
    f64 = np.dtype(np.float64)
    lay2 = FlatLayout.from_specs(PyTreeDef("leaf"), [HybridShape((2,))], [f64])
    vp, i64, i32, f64_c = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    p_ros = trace_function(
        lambda x: (1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] * x[0]) ** 2, (np.zeros(2),), argnums=0
    )
    xid = p_ros.inputs[0].node_id
    vg_r = value_and_grad_graph(p_ros.graph, p_ros.output_ids[0], (xid,))
    jh_r = jacfwd_graph(vg_r.graph, vg_r.grad_ids[0], (xid,))
    fgh_r = optimize_and_lower(
        jh_r.graph, (vg_r.value_id, vg_r.grad_ids[0], jh_r.jac_ids[0]), name="dn_ros"
    )
    m_dn = emit_dense_newton_module(fgh_r, lay2, entry_name="dn_solve")
    a_dn, _hdn = compile_module_function(m_dn, "dn_solve", opt_level=3)
    cfn_dn = ctypes.CFUNCTYPE(i32, vp, vp, vp, vp, i64, i32, f64_c, f64_c, f64_c, f64_c, vp)(a_dn)
    ws_dn = WorkspacePool(64).acquire(dense_newton_workspace_bytes(fgh_r, lay2, {}))
    s0, e0 = np.zeros(1, dtype=np.int64), (ctypes.c_void_p * 1)()
    for x0_v in ([-1.2, 1.0], [0.0, 2.0]):
        x, st = np.array(x0_v, dtype=np.float64), np.zeros(4)
        rc = int(cfn_dn(
            s0.ctypes.data, ctypes.cast(e0, vp), x.ctypes.data, ws_dn.ctypes.data,
            ws_dn.size, 80, 1e-10, 0.0, 0.0, 1e-8, st.ctypes.data,
        ))
        assert rc == 0 and np.allclose(x, [1.0, 1.0], atol=1e-9)

    p_sad = trace_function(
        lambda x: -x[0] * x[0] + x[1] * x[1] + 0.1 * (x[0] ** 4 + x[1] ** 4),
        (np.zeros(2),), argnums=0,
    )
    sid = p_sad.inputs[0].node_id
    vg_s = value_and_grad_graph(p_sad.graph, p_sad.output_ids[0], (sid,))
    hv_s = hvp_graph(p_sad.graph, p_sad.output_ids[0], (sid,))
    fg_s = optimize_and_lower(vg_s.graph, (vg_s.value_id, *vg_s.grad_ids), name="tr_fg")
    hv_ir = optimize_and_lower(hv_s.graph, hv_s.hvp_ids, name="tr_hv")
    m_tr = emit_trust_region_newton_cg_module(fg_s, hv_ir, lay2, entry_name="tr_solve")
    a_tr, _htr = compile_module_function(m_tr, "tr_solve", opt_level=3)
    cfn_tr = ctypes.CFUNCTYPE(
        i32, vp, vp, vp, vp, i64, i32, i32, f64_c, f64_c, f64_c, f64_c, f64_c, f64_c, f64_c, vp
    )(a_tr)
    ws_tr = WorkspacePool(64).acquire(trust_region_newton_cg_workspace_bytes(fg_s, hv_ir, lay2, {}))
    xs, sts = np.array([1e-4, 1.0], dtype=np.float64), np.zeros(5)
    rc_s = int(cfn_tr(
        s0.ctypes.data, ctypes.cast(e0, vp), xs.ctypes.data, ws_tr.ctypes.data, ws_tr.size,
        80, 20, 1e-10, 0.0, 0.0, 1.0, 10.0, 1e-12, 0.1, sts.ctypes.data,
    ))
    assert rc_s == 0 and np.isclose(abs(xs[0]), np.sqrt(5.0), atol=1e-8) and abs(xs[1]) < 1e-8


def test_native_batched_newton_range_and_alm_newton_cg() -> None:
    f64 = np.dtype(np.float64)
    vp, i64, i32, f64_c = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    b_sym = SymDim("B")
    p_bn = trace_function(
        lambda xb, tb: 0.5 * np.sum((xb - tb) ** 2, axis=1) + 0.1 * np.sum((xb - tb) ** 4, axis=1),
        (np.zeros((4, 3)), np.zeros((4, 3))),
        argnums=0, dynamic_axes={0: {0: b_sym}, 1: {0: b_sym}},
    )
    xid = p_bn.inputs[0].node_id
    jr_bn = jacrev_graph(p_bn.graph, p_bn.output_ids[0], (xid,))
    jh_bn = jacfwd_graph(jr_bn.graph, jr_bn.jac_ids[0], (xid,))
    fgh_ir = optimize_and_lower(
        jh_bn.graph, (jr_bn.output_id, jr_bn.jac_ids[0], jh_bn.jac_ids[0]), name="bn3"
    )
    gh_ir = optimize_and_lower(jh_bn.graph, (jr_bn.jac_ids[0], jh_bn.jac_ids[0]), name="bn2")
    for o_ir, nm in ((fgh_ir, "bn3"), (gh_ir, "bn2")):
        m_bn = emit_batched_newton_module(
            o_ir, b_sym, 3, entry_name=f"{nm}_f", range_entry_name=f"{nm}_r"
        )
        af, _hf = compile_module_function(m_bn, f"{nm}_f", opt_level=3)
        ar, _hr = compile_module_function(m_bn, f"{nm}_r", opt_level=3)
        ff = ctypes.CFUNCTYPE(i32, vp, vp, vp, vp, i64, i32, f64_c, f64_c, vp)(af)
        fr = ctypes.CFUNCTYPE(i32, vp, vp, vp, vp, i64, i32, f64_c, f64_c, vp, i64, i64)(ar)
        rng = np.random.default_rng(99)
        tb = rng.standard_normal((32, 3))
        x0 = tb + rng.normal(scale=0.5, size=(32, 3))
        xf, xr, sa = x0.copy(), x0.copy(), np.array([32], dtype=np.int64)
        _k, ep = _pack_extra((tb,))
        ws_f = np.zeros(batched_newton_workspace_bytes(o_ir, b_sym, 3, f64, {b_sym: 32}), np.uint8)
        ws_h = batched_newton_workspace_bytes(o_ir, b_sym, 3, f64, {b_sym: 16})
        w1, w2 = np.zeros(ws_h, np.uint8), np.zeros(ws_h, np.uint8)
        sf, s1, s2 = np.zeros(3), np.zeros(3), np.zeros(3)
        rf = int(ff(
            sa.ctypes.data, ctypes.cast(ep, vp), xf.ctypes.data, ws_f.ctypes.data,
            ws_f.size, 40, 1e-10, 1e-6, sf.ctypes.data,
        ))
        r1 = int(fr(
            sa.ctypes.data, ctypes.cast(ep, vp), xr.ctypes.data, w1.ctypes.data,
            ws_h, 40, 1e-10, 1e-6, s1.ctypes.data, 0, 16,
        ))
        r2 = int(fr(
            sa.ctypes.data, ctypes.cast(ep, vp), xr.ctypes.data, w2.ctypes.data,
            ws_h, 40, 1e-10, 1e-6, s2.ctypes.data, 16, 32,
        ))
        assert rf == 0 and r1 == 0 and r2 == 0
        assert np.array_equal(xr, xf) and np.allclose(xf, tb, atol=1e-9)

    def alm_obj(xv: Any, lam: Any, mu: Any, rho: Any) -> Any:
        f = 0.5 * (xv[0] ** 2 + xv[1] ** 2)
        h, c = xv[0] + xv[1] - 1.0, 0.7 - xv[0]
        sh = np.maximum(0.0, mu[0] + rho * c)
        return f + lam[0] * h + 0.5 * rho * h * h + (0.5 / rho) * (sh * sh - mu[0] * mu[0])

    p_alm = trace_function(
        alm_obj, (np.zeros(2), np.zeros(1), np.zeros(1), np.array(1.0)), argnums=0
    )
    aid = p_alm.inputs[0].node_id
    ex_ids = tuple(sp.node_id for sp in p_alm.inputs[1:])
    vg_a = value_and_grad_graph(p_alm.graph, p_alm.output_ids[0], (aid,))
    hv_a = hvp_graph(p_alm.graph, p_alm.output_ids[0], (aid,))
    hv_re = reindex_graph_inputs(hv_a.graph, (aid, *hv_a.tangent_input_ids, *ex_ids))
    afg_ir = optimize_and_lower(vg_a.graph, (vg_a.value_id, *vg_a.grad_ids), name="alm_fg")
    ahv_ir = optimize_and_lower(hv_re, hv_a.hvp_ids, name="alm_hv")
    p_con = trace_function(
        lambda xv: (np.stack([xv[0] + xv[1] - 1.0]), np.stack([0.7 - xv[0]])),
        (np.zeros(2),), argnums=0,
    )
    con_ir = optimize_and_lower(p_con.graph, p_con.output_ids, name="alm_con")
    lay2 = FlatLayout.from_specs(PyTreeDef("leaf"), [HybridShape((2,))], [f64])
    m_alm = emit_alm_newton_cg_module(
        afg_ir, ahv_ir, con_ir, lay2, DimExpr.const(1), DimExpr.const(1), entry_name="alm_ncg"
    )
    a_alm, _halm = compile_module_function(m_alm, "alm_ncg", opt_level=3)
    cfn_a = ctypes.CFUNCTYPE(
        i32, vp, vp, vp, vp, vp, vp, i64, i32, i32, f64_c, f64_c, f64_c, f64_c, f64_c, vp
    )(a_alm)
    ws_a = WorkspacePool(64).acquire(
        alm_newton_cg_workspace_bytes(
            afg_ir, ahv_ir, con_ir, lay2, DimExpr.const(1), DimExpr.const(1), {}
        )
    )
    xa, sa0, dm0, sta = np.array([0.0, 0.0]), np.zeros(1, np.int64), np.zeros(2), np.zeros(6)
    ea0 = (ctypes.c_void_p * 1)()
    rc_a = int(cfn_a(
        sa0.ctypes.data, ctypes.cast(ea0, vp), xa.ctypes.data, dm0.ctypes.data, dm0.ctypes.data,
        ws_a.ctypes.data, ws_a.size, 30, 80, 1e-9, 1e-9, 2.0, 5.0, 1e8, sta.ctypes.data,
    ))
    assert rc_a == 0 and sta[2] <= 1e-8 and np.allclose(xa, [0.7, 0.3], atol=1e-7)
