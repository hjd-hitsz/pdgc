from __future__ import annotations

import numpy as np
import pytest

import pdgc as pg
from pdgc.compiler.autodiff import jvp_graph, vjp_graph
from pdgc.compiler.ir import (
    BatchLoop,
    BufferSpec,
    DirectLoad,
    DirectStore,
    KernelIR,
    ScalarGraph,
    ScalarNode,
    ScalarOp,
    SmallLinalgStage,
)
from pdgc.compiler.ir import tensor_ir as tir
from pdgc.compiler.passes import optimize_and_lower, optimize_graph
from pdgc.compiler.runtime.interpreter import (
    InterpreterKernel,
    eval_kernel_ir,
    eval_tensor_graph,
)
from pdgc.compiler.runtime.llvm import compile_kernel_llvm
from pdgc.compiler.runtime.llvm.kernel_emit import emit_kernel_module, has_range_entry
from pdgc.exceptions import PDGCBoundsError
from pdgc.frontend.tracer import trace_function
from pdgc.testing import assert_allclose_tree
from pdgc.typing.shapes import HybridShape, SymDim


def _parity(
    kir: KernelIR,
    inputs: list[np.ndarray],
    dim_values: dict[SymDim, int],
    *,
    rtol: float = 1e-11,
    atol: float = 1e-11,
) -> tuple[np.ndarray, ...]:
    llvm_outs = compile_kernel_llvm(kir).call(inputs, dim_values)
    interp_outs = InterpreterKernel(kir).call(inputs, dim_values)
    assert_allclose_tree(llvm_outs, interp_outs, rtol=rtol, atol=atol)
    return llvm_outs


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


def test_runtime_config_wave1_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    pg.reset_config()
    try:
        assert pg.config.get("inner_unroll_budget") == 64
        assert pg.config.get("blas_min_dim") == 24
        assert pg.config.get("blas_min_flops") == 32768
        assert pg.config.get("lapack_min_n") == 48
        with pytest.raises(KeyError):
            pg.config.get("enable_blas")

        for key in ("inner_unroll_budget", "blas_min_dim", "blas_min_flops", "lapack_min_n"):
            pg.update_config(key, 12)
            assert pg.config.get(key) == 12
            with pytest.raises(ValueError):
                pg.update_config(key, 0)

        monkeypatch.setenv("PDGC_INNER_UNROLL_BUDGET", "32")
        monkeypatch.setenv("PDGC_BLAS_MIN_DIM", "16")
        monkeypatch.setenv("PDGC_BLAS_MIN_FLOPS", "4096")
        monkeypatch.setenv("PDGC_LAPACK_MIN_N", "20")
        pg.reset_config()
        assert pg.config.get("inner_unroll_budget") == 32
        assert pg.config.get("blas_min_dim") == 16
        assert pg.config.get("blas_min_flops") == 4096
        assert pg.config.get("lapack_min_n") == 20
    finally:
        monkeypatch.delenv("PDGC_INNER_UNROLL_BUDGET", raising=False)
        monkeypatch.delenv("PDGC_BLAS_MIN_DIM", raising=False)
        monkeypatch.delenv("PDGC_BLAS_MIN_FLOPS", raising=False)
        monkeypatch.delenv("PDGC_LAPACK_MIN_N", raising=False)
        pg.reset_config()


def test_zero_copy_reshape_inner_elimination_and_edge_cases() -> None:
    rng = np.random.default_rng(1)
    a = rng.standard_normal((4, 10000))
    b = rng.standard_normal((10000, 4))
    prog = trace_function(lambda x, y: x @ y, (a, b))
    kir = optimize_and_lower(prog.graph, prog.output_ids, name="skinny_mm")
    assert len(kir.stages) == 1
    assert isinstance(kir.stages[0], SmallLinalgStage)
    assert kir.stages[0].use_blas is False
    assert len(kir.workspaces) == 0
    _parity(kir, [a, b], {kir.sym_dims[0]: 4})
    np.testing.assert_allclose(pg.jit(lambda x, y: x @ y)(a, b), a @ b, rtol=1e-11, atol=1e-11)

    sym_b = SymDim("B")
    f64 = np.dtype(np.float64)
    i32 = np.dtype(np.int32)

    nodes_in: list[tir.TensorNode] = []
    x = _add(
        nodes_in, tir.TensorOp.INPUT, (), HybridShape((sym_b, 4)), f64, tir.InputPayload("x", 0, 0)
    )
    xr = _add(
        nodes_in,
        tir.TensorOp.RESHAPE_INNER,
        (x,),
        HybridShape((sym_b, 2, 2)),
        f64,
        tir.ReshapeInnerPayload(),
    )
    kir_in = optimize_and_lower(tir.TensorGraph(nodes=nodes_in), (xr,), name="reshape_in_out")
    assert len(kir_in.workspaces) == 0
    x_val = rng.standard_normal((5, 4))
    out_in = _parity(kir_in, [x_val], {sym_b: 5})
    np.testing.assert_array_equal(out_in[0], x_val.reshape(5, 2, 2))

    nodes_mo: list[tir.TensorNode] = []
    ma = _add(
        nodes_mo,
        tir.TensorOp.INPUT,
        (),
        HybridShape((sym_b, 2, 3)),
        f64,
        tir.InputPayload("a", 0, 0),
    )
    mb = _add(
        nodes_mo, tir.TensorOp.INPUT, (), HybridShape((3, 2)), f64, tir.InputPayload("b", 1, 1)
    )
    mm = _add(
        nodes_mo,
        tir.TensorOp.MATMUL,
        (ma, mb),
        HybridShape((sym_b, 2, 2)),
        f64,
        tir.MatmulPayload(),
    )
    mm_r = _add(
        nodes_mo,
        tir.TensorOp.RESHAPE_INNER,
        (mm,),
        HybridShape((sym_b, 4)),
        f64,
        tir.ReshapeInnerPayload(),
    )
    kir_mo = optimize_and_lower(tir.TensorGraph(nodes=nodes_mo), (mm_r, mm, mm_r), name="mm_multi")
    assert len(kir_mo.workspaces) == 0
    av, bv = rng.standard_normal((3, 2, 3)), rng.standard_normal((3, 2))
    mo_outs = _parity(kir_mo, [av, bv], {sym_b: 3})
    ref_mm = av @ bv
    np.testing.assert_allclose(mo_outs[0], ref_mm.reshape(3, 4))
    np.testing.assert_allclose(mo_outs[1], ref_mm)
    np.testing.assert_allclose(mo_outs[2], ref_mm.reshape(3, 4))

    nodes_ew: list[tir.TensorNode] = []
    ex = _add(
        nodes_ew, tir.TensorOp.INPUT, (), HybridShape((sym_b, 4)), f64, tir.InputPayload("x", 0, 0)
    )
    ey = _add(
        nodes_ew,
        tir.TensorOp.ELEMENTWISE,
        (ex,),
        HybridShape((sym_b, 4)),
        f64,
        tir.ElementwisePayload(ScalarOp.SIN),
    )
    er = _add(
        nodes_ew,
        tir.TensorOp.RESHAPE_INNER,
        (ey,),
        HybridShape((sym_b, 2, 2)),
        f64,
        tir.ReshapeInnerPayload(),
    )
    ez = _add(
        nodes_ew,
        tir.TensorOp.ELEMENTWISE,
        (er,),
        HybridShape((sym_b, 2, 2)),
        f64,
        tir.ElementwisePayload(ScalarOp.EXP),
    )
    ez_r = _add(
        nodes_ew,
        tir.TensorOp.RESHAPE_INNER,
        (ez,),
        HybridShape((sym_b, 4)),
        f64,
        tir.ReshapeInnerPayload(),
    )
    kir_ew = optimize_and_lower(tir.TensorGraph(nodes=nodes_ew), (ez_r,), name="ew_reshape_fuse")
    assert len(kir_ew.stages) == 1
    assert isinstance(kir_ew.stages[0], BatchLoop)
    assert len(kir_ew.workspaces) == 0
    ew_out = _parity(kir_ew, [x_val], {sym_b: 5})
    np.testing.assert_allclose(ew_out[0], np.exp(np.sin(x_val)))

    nodes_g: list[tir.TensorNode] = []
    gtbl = _add(
        nodes_g, tir.TensorOp.INPUT, (), HybridShape((6, 2)), f64, tir.InputPayload("t", 0, 0)
    )
    gidx = _add(
        nodes_g, tir.TensorOp.INPUT, (), HybridShape((sym_b,)), i32, tir.InputPayload("i", 1, 1)
    )
    gtbl_r = _add(
        nodes_g,
        tir.TensorOp.RESHAPE_INNER,
        (gtbl,),
        HybridShape((3, 4)),
        f64,
        tir.ReshapeInnerPayload(),
    )
    gg = _add(
        nodes_g,
        tir.TensorOp.GATHER,
        (gtbl_r, gidx),
        HybridShape((sym_b, 4)),
        f64,
        tir.GatherPayload(),
    )
    kir_g = optimize_and_lower(tir.TensorGraph(nodes=nodes_g), (gg,), name="static_gather_reshape")
    kern_g = compile_kernel_llvm(kir_g)
    t_arr = np.arange(12, dtype=f64).reshape(6, 2)
    idx_ok = np.array([0, 2], dtype=i32)
    g_out = _parity(kir_g, [t_arr, idx_ok], {sym_b: 2})
    np.testing.assert_array_equal(g_out[0], t_arr.reshape(3, 4)[idx_ok])
    with pytest.raises(PDGCBoundsError):
        kern_g.call([t_arr, np.array([3], dtype=i32)], {sym_b: 1})
    with pytest.raises(PDGCBoundsError):
        eval_kernel_ir(kir_g, [t_arr, np.array([3], dtype=i32)])


def test_lu_solve_workspace_and_use_blas_thresholds() -> None:
    sym_b = SymDim("B")
    f64 = np.dtype(np.float64)
    rng = np.random.default_rng(7)

    nodes_sm: list[tir.TensorNode] = []
    sa = _add(
        nodes_sm,
        tir.TensorOp.INPUT,
        (),
        HybridShape((sym_b, 8, 8)),
        f64,
        tir.InputPayload("a", 0, 0),
    )
    sb = _add(
        nodes_sm,
        tir.TensorOp.INPUT,
        (),
        HybridShape((sym_b, 8, 2)),
        f64,
        tir.InputPayload("b", 1, 1),
    )
    so = _add(
        nodes_sm,
        tir.TensorOp.LU_SOLVE,
        (sa, sb),
        HybridShape((sym_b, 8, 2)),
        f64,
        tir.LuSolvePayload(),
    )
    kir_sm = optimize_and_lower(tir.TensorGraph(nodes=nodes_sm), (so,), name="lu_small")
    st_sm = kir_sm.stages[0]
    assert isinstance(st_sm, SmallLinalgStage)
    assert st_sm.use_blas is False
    assert st_sm.work_buf == f"ws_lu_a_{so}"
    assert st_sm.ipiv_buf is None and st_sm.rhs_work_buf is None
    assert len(kir_sm.workspaces) == 1 and kir_sm.workspaces[0].per_thread_scratch is True
    assert has_range_entry(kir_sm) is True
    ir_txt = str(emit_kernel_module(kir_sm))
    assert "alloca double, i64 64" not in ir_txt

    kern_sm = compile_kernel_llvm(kir_sm)
    raw = rng.standard_normal((300, 8, 8))
    a_mat = raw + np.eye(8)[None] * 4.0
    rhs_mat = rng.standard_normal((300, 8, 2))
    with pg.thread_limits(1):
        (r1,) = kern_sm.call([a_mat, rhs_mat], {sym_b: 300})
    with pg.thread_limits(4):
        (r4,) = kern_sm.call([a_mat, rhs_mat], {sym_b: 300})
    np.testing.assert_array_equal(r1, r4)
    np.testing.assert_allclose(r4, np.linalg.solve(a_mat, rhs_mat), rtol=1e-11, atol=1e-11)

    for k_cols, expect_rhs_ws in ((1, False), (3, True)):
        nodes_lg: list[tir.TensorNode] = []
        a_sh = HybridShape((sym_b, 48, 48))
        b_sh = HybridShape((sym_b, 48)) if k_cols == 1 else HybridShape((sym_b, 48, k_cols))
        la = _add(nodes_lg, tir.TensorOp.INPUT, (), a_sh, f64, tir.InputPayload("a", 0, 0))
        lb = _add(nodes_lg, tir.TensorOp.INPUT, (), b_sh, f64, tir.InputPayload("b", 1, 1))
        lo = _add(nodes_lg, tir.TensorOp.LU_SOLVE, (la, lb), b_sh, f64, tir.LuSolvePayload())
        kir_lg = optimize_and_lower(tir.TensorGraph(nodes=nodes_lg), (lo,), name=f"lu_lg_{k_cols}")
        st_lg = kir_lg.stages[0]
        assert isinstance(st_lg, SmallLinalgStage)
        assert st_lg.use_blas is True
        assert has_range_entry(kir_lg) is False
        assert st_lg.work_buf == f"ws_lu_a_{lo}"
        assert st_lg.ipiv_buf == f"ws_lu_ipiv_{lo}"
        assert (st_lg.rhs_work_buf is not None) is expect_rhs_ws
        assert all(ws.per_thread_scratch for ws in kir_lg.workspaces)

    a96 = rng.standard_normal((96, 96)) + np.eye(96) * 8.0
    b96 = rng.standard_normal((96, 2))
    sol96 = pg.jit(lambda x, y: np.linalg.solve(x, y))(a96, b96)
    np.testing.assert_allclose(sol96, np.linalg.solve(a96, b96), rtol=1e-10, atol=1e-10)

    cases = [
        ((16, 16), (16, 16), False, False, False),
        ((24, 24), (24, 24), False, False, False),
        ((32, 32), (32, 32), False, False, True),
        ((64, 8), (64, 64), True, False, False),
        ((32, 64), (32, 48), True, False, True),
    ]
    for sh_a, sh_b, ta, tb, exp_blas in cases:
        mn: list[tir.TensorNode] = []
        m_a = _add(
            mn,
            tir.TensorOp.INPUT,
            (),
            HybridShape((sym_b, *sh_a)),
            f64,
            tir.InputPayload("a", 0, 0),
        )
        m_b = _add(
            mn,
            tir.TensorOp.INPUT,
            (),
            HybridShape((sym_b, *sh_b)),
            f64,
            tir.InputPayload("b", 1, 1),
        )
        m_dim = sh_a[1] if ta else sh_a[0]
        n_dim = sh_b[0] if tb else sh_b[1]
        m_c = _add(
            mn,
            tir.TensorOp.MATMUL,
            (m_a, m_b),
            HybridShape((sym_b, m_dim, n_dim)),
            f64,
            tir.MatmulPayload(trans_a=ta, trans_b=tb),
        )
        mkir = optimize_and_lower(tir.TensorGraph(nodes=mn), (m_c,), name="mm_thresh")
        mst = mkir.stages[0]
        assert isinstance(mst, SmallLinalgStage)
        assert mst.use_blas is exp_blas
        assert has_range_entry(mkir) is (not exp_blas)

    for n_fac, exp_blas in ((32, False), (48, True)):
        cn: list[tir.TensorNode] = []
        ca = _add(
            cn,
            tir.TensorOp.INPUT,
            (),
            HybridShape((sym_b, n_fac, n_fac)),
            f64,
            tir.InputPayload("a", 0, 0),
        )
        cb = _add(
            cn,
            tir.TensorOp.INPUT,
            (),
            HybridShape((sym_b, n_fac, 2)),
            f64,
            tir.InputPayload("b", 1, 1),
        )
        co = _add(
            cn,
            tir.TensorOp.CHOLESKY,
            (ca,),
            HybridShape((sym_b, n_fac, n_fac)),
            f64,
            tir.CholeskyPayload(),
        )
        to = _add(
            cn,
            tir.TensorOp.TRSM,
            (ca, cb),
            HybridShape((sym_b, n_fac, 2)),
            f64,
            tir.TrsmPayload(lower=True, trans=False),
        )
        ckir = optimize_and_lower(tir.TensorGraph(nodes=cn), (co,), name=f"ch_{n_fac}")
        tkir = optimize_and_lower(tir.TensorGraph(nodes=cn), (to,), name=f"tr_{n_fac}")
        assert isinstance(ckir.stages[0], SmallLinalgStage)
        assert isinstance(tkir.stages[0], SmallLinalgStage)
        assert ckir.stages[0].use_blas is exp_blas
        assert tkir.stages[0].use_blas is exp_blas
        assert has_range_entry(ckir) is (not exp_blas)
        assert has_range_entry(tkir) is (not exp_blas)


def test_large_transpose_and_matmul_trans_fusion_and_ad() -> None:
    rng = np.random.default_rng(11)

    p_noop = trace_function(lambda x: x.T, (rng.standard_normal((1, 10000)),), dynamic_axes={0: {}})
    assert not any(
        n.op in (tir.TensorOp.SLICE_INNER, tir.TensorOp.BATCH_PERMUTE) for n in p_noop.graph.nodes
    )

    p_big = trace_function(lambda x: x.T, (rng.standard_normal((16, 16)),), dynamic_axes={0: {}})
    assert any(n.op == tir.TensorOp.BATCH_PERMUTE for n in p_big.graph.nodes)
    assert not any(n.op == tir.TensorOp.SLICE_INNER for n in p_big.graph.nodes)

    p_dbl = trace_function(
        lambda x: (x.T).T, (rng.standard_normal((16, 16)),), dynamic_axes={0: {}}
    )
    opt_dbl, _ = optimize_graph(p_dbl.graph, p_dbl.output_ids)
    assert not any(n.op == tir.TensorOp.BATCH_PERMUTE for n in opt_dbl.nodes)

    for dt in (np.dtype(np.float64), np.dtype(np.float32)):
        tol = 1e-11 if dt == np.dtype(np.float64) else 1e-4
        for ta, tb in ((False, False), (True, False), (False, True), (True, True)):
            a_sh = (10, 12) if ta else (12, 10)
            b_sh = (14, 10) if tb else (10, 14)
            a_v = rng.standard_normal(a_sh).astype(dt)
            b_v = rng.standard_normal(b_sh).astype(dt)

            def _mm_fn(x: np.ndarray, y: np.ndarray, _ta: bool = ta, _tb: bool = tb) -> np.ndarray:
                lhs = x.T if _ta else x
                rhs = y.T if _tb else y
                return lhs @ rhs

            prog = trace_function(_mm_fn, (a_v, b_v), dynamic_axes={0: {}, 1: {}})
            opt_g, opt_o = optimize_graph(prog.graph, prog.output_ids)
            mm_nodes = [n for n in opt_g.nodes if n.op == tir.TensorOp.MATMUL]
            assert len(mm_nodes) == 1
            assert isinstance(mm_nodes[0].payload, tir.MatmulPayload)
            assert (mm_nodes[0].payload.trans_a, mm_nodes[0].payload.trans_b) == (ta, tb)
            assert not any(
                n.op in (tir.TensorOp.BATCH_PERMUTE, tir.TensorOp.SLICE_INNER) for n in opt_g.nodes
            )

            ref = (a_v.T if ta else a_v) @ (b_v.T if tb else b_v)
            (t_out,) = eval_tensor_graph(opt_g, opt_o, [a_v, b_v])
            np.testing.assert_allclose(t_out, ref, rtol=tol, atol=tol)
            kir = optimize_and_lower(prog.graph, prog.output_ids, name=f"mm_{ta}_{tb}_{dt.name}")
            (k_out,) = _parity(kir, [a_v, b_v], {}, rtol=tol, atol=tol)
            np.testing.assert_allclose(k_out, ref, rtol=tol, atol=tol)

            if dt == np.dtype(np.float64):
                w = rng.standard_normal((12, 14))
                da_v = rng.standard_normal(a_sh)
                db_v = rng.standard_normal(b_sh)
                in_ids = tuple(n.id for n in opt_g.nodes if n.op == tir.TensorOp.INPUT)
                vjp_res = vjp_graph(opt_g, opt_o, in_ids)
                vjp_kir = optimize_and_lower(
                    vjp_res.graph, vjp_res.grad_output_ids, name=f"mm_vjp_{ta}_{tb}"
                )
                ga_k, gb_k = _parity(vjp_kir, [a_v, b_v, w], {})
                jvp_res = jvp_graph(opt_g, opt_o, in_ids)
                jvp_kir = optimize_and_lower(
                    jvp_res.graph, jvp_res.tangent_output_ids, name=f"mm_jvp_{ta}_{tb}"
                )
                (dy_k,) = _parity(jvp_kir, [a_v, b_v, da_v, db_v], {})
                lhs_ref = np.sum(w * dy_k)
                rhs_ref = np.sum(ga_k * da_v) + np.sum(gb_k * db_v)
                np.testing.assert_allclose(lhs_ref, rhs_ref, rtol=1e-11, atol=1e-11)

                ref_dy = (da_v.T if ta else da_v) @ (b_v.T if tb else b_v) + (
                    a_v.T if ta else a_v
                ) @ (db_v.T if tb else db_v)
                np.testing.assert_allclose(dy_k, ref_dy, rtol=1e-11, atol=1e-11)

    a_c = rng.standard_normal((4, 3))
    b_c = rng.standard_normal((4, 5))
    fn_cond = pg.jit(
        lambda flag, x, y: pg.cond(flag, lambda a, b: a.T @ b, lambda a, b: a.T @ b * 2.0, x, y)
    )
    np.testing.assert_allclose(fn_cond(np.bool_(True), a_c, b_c), a_c.T @ b_c)
    np.testing.assert_allclose(fn_cond(np.bool_(False), a_c, b_c), 2.0 * (a_c.T @ b_c))

    a_g = rng.standard_normal((16, 16))
    b_g = rng.standard_normal((16, 16))
    ga, gb = pg.grad(lambda x, y: np.sum((x @ y) ** 2), argnums=(0, 1))(a_g, b_g)
    c_g = a_g @ b_g
    np.testing.assert_allclose(ga, 2.0 * c_g @ b_g.T, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(gb, 2.0 * a_g.T @ c_g, rtol=1e-11, atol=1e-11)

    sym_b = SymDim("B")
    for ta, tb in ((False, False), (True, False), (False, True), (True, True)):
        ba_sh = (5, 4, 6) if ta else (5, 6, 4)
        bb_sh = (5, 7, 4) if tb else (5, 4, 7)
        ba_v = rng.standard_normal(ba_sh)
        bb_v = rng.standard_normal(bb_sh)

        def _bmm(x: np.ndarray, y: np.ndarray, _ta: bool = ta, _tb: bool = tb) -> np.ndarray:
            lhs = np.swapaxes(x, -1, -2) if _ta else x
            rhs = np.swapaxes(y, -1, -2) if _tb else y
            return lhs @ rhs

        bprog = trace_function(_bmm, (ba_v, bb_v), dynamic_axes={0: {0: sym_b}, 1: {0: sym_b}})
        bog, _ = optimize_graph(bprog.graph, bprog.output_ids)
        bmm_nodes = [n for n in bog.nodes if n.op == tir.TensorOp.MATMUL]
        assert len(bmm_nodes) == 1
        assert isinstance(bmm_nodes[0].payload, tir.MatmulPayload)
        assert (bmm_nodes[0].payload.trans_a, bmm_nodes[0].payload.trans_b) == (ta, tb)
        assert not any(
            n.op in (tir.TensorOp.BATCH_PERMUTE, tir.TensorOp.SLICE_INNER) for n in bog.nodes
        )
        bkir = optimize_and_lower(bprog.graph, bprog.output_ids, name=f"bmm_{ta}_{tb}")
        (b_out,) = _parity(bkir, [ba_v, bb_v], {sym_b: 5})
        b_ref = (np.swapaxes(ba_v, -1, -2) if ta else ba_v) @ (
            np.swapaxes(bb_v, -1, -2) if tb else bb_v
        )
        np.testing.assert_allclose(b_out, b_ref, rtol=1e-11, atol=1e-11)

    f64 = np.dtype(np.float64)
    mv_nodes: list[tir.TensorNode] = []
    mv_a = _add(
        mv_nodes, tir.TensorOp.INPUT, (), HybridShape((5, 3)), f64, tir.InputPayload("a", 0, 0)
    )
    mv_v = _add(
        mv_nodes, tir.TensorOp.INPUT, (), HybridShape((5,)), f64, tir.InputPayload("v", 1, 1)
    )
    mv_y = _add(
        mv_nodes,
        tir.TensorOp.MATMUL,
        (mv_a, mv_v),
        HybridShape((3,)),
        f64,
        tir.MatmulPayload(trans_a=True, trans_b=False),
    )
    mv_g = tir.TensorGraph(nodes=mv_nodes)
    a_mv, v_mv, w_mv = rng.standard_normal((5, 3)), rng.standard_normal(5), rng.standard_normal(3)
    da_mv, dv_mv = rng.standard_normal((5, 3)), rng.standard_normal(5)
    mv_vjp = vjp_graph(mv_g, (mv_y,), (mv_a, mv_v))
    mv_ga, mv_gv = _parity(
        optimize_and_lower(mv_vjp.graph, mv_vjp.grad_output_ids, name="mv_ta_vjp"),
        [a_mv, v_mv, w_mv],
        {},
    )
    mv_jvp = jvp_graph(mv_g, (mv_y,), (mv_a, mv_v))
    (mv_dy,) = _parity(
        optimize_and_lower(mv_jvp.graph, mv_jvp.tangent_output_ids, name="mv_ta_jvp"),
        [a_mv, v_mv, da_mv, dv_mv],
        {},
    )
    np.testing.assert_allclose(np.sum(w_mv * mv_dy), np.sum(mv_ga * da_mv) + np.sum(mv_gv * dv_mv))

    vm_nodes: list[tir.TensorNode] = []
    vm_u = _add(
        vm_nodes, tir.TensorOp.INPUT, (), HybridShape((5,)), f64, tir.InputPayload("u", 0, 0)
    )
    vm_b = _add(
        vm_nodes, tir.TensorOp.INPUT, (), HybridShape((3, 5)), f64, tir.InputPayload("b", 1, 1)
    )
    vm_y = _add(
        vm_nodes,
        tir.TensorOp.MATMUL,
        (vm_u, vm_b),
        HybridShape((3,)),
        f64,
        tir.MatmulPayload(trans_a=False, trans_b=True),
    )
    vm_g = tir.TensorGraph(nodes=vm_nodes)
    u_vm, b_vm, w_vm = rng.standard_normal(5), rng.standard_normal((3, 5)), rng.standard_normal(3)
    du_vm, db_vm = rng.standard_normal(5), rng.standard_normal((3, 5))
    vm_vjp = vjp_graph(vm_g, (vm_y,), (vm_u, vm_b))
    vm_gu, vm_gb = _parity(
        optimize_and_lower(vm_vjp.graph, vm_vjp.grad_output_ids, name="vm_tb_vjp"),
        [u_vm, b_vm, w_vm],
        {},
    )
    vm_jvp = jvp_graph(vm_g, (vm_y,), (vm_u, vm_b))
    (vm_dy,) = _parity(
        optimize_and_lower(vm_jvp.graph, vm_jvp.tangent_output_ids, name="vm_tb_jvp"),
        [u_vm, b_vm, du_vm, db_vm],
        {},
    )
    np.testing.assert_allclose(np.sum(w_vm * vm_dy), np.sum(vm_gu * du_vm) + np.sum(vm_gb * db_vm))


def test_batch_loop_static_int_loop_dims() -> None:
    f64 = np.dtype(np.float64)
    body = ScalarGraph(
        nodes=[
            ScalarNode(0, ScalarOp.LOAD, (), f64),
            ScalarNode(1, ScalarOp.CONST, (3.0,), f64),
            ScalarNode(2, ScalarOp.MUL, (0, 1), f64),
        ]
    )
    kir = KernelIR(
        name="static_loop_range",
        sym_dims=(),
        inputs=(BufferSpec("x", HybridShape((300,)), f64),),
        outputs=(BufferSpec("y", HybridShape((300,)), f64),),
        stages=(
            BatchLoop(
                id=0,
                loop_dims=(300,),
                loads=(DirectLoad("x", (0,), (), f64, (0,)),),
                stores=(DirectStore("y", (0,), (), f64, (2,), accumulate=False),),
                body=body,
                parallelizable=True,
            ),
        ),
    )
    assert has_range_entry(kir) is True
    kern = compile_kernel_llvm(kir)
    assert kern.range_fn_address is not None
    x = np.linspace(-2.0, 2.0, 300, dtype=f64)
    with pg.thread_limits(1):
        (r1,) = kern.call([x], {})
    with pg.thread_limits(4):
        (r4,) = kern.call([x], {})
    assert_allclose_tree(r1, r4)
    assert_allclose_tree(r4, eval_kernel_ir(kir, [x])["y"])
    np.testing.assert_allclose(r4, x * 3.0)
