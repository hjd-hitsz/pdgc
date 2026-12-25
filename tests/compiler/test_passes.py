from __future__ import annotations

import numpy as np

from vectro.compiler.ir.kernel_ir import (
    BatchLoop,
    GatherWindowLoad,
    ScatterAddWindow,
)
from vectro.compiler.ir.tensor_ir import (
    BatchPermutePayload,
    BroadcastPayload,
    ConcatInnerPayload,
    CondOutPayload,
    ConstPayload,
    ElementwisePayload,
    EnvArgPayload,
    GatherPayload,
    GatherWindowPayload,
    InputPayload,
    OpPayload,
    ReducePayload,
    ReshapeInnerPayload,
    ScalarOp,
    ScatterAddPayload,
    SliceInnerPayload,
    TensorCondRegion,
    TensorGraph,
    TensorNode,
    TensorOp,
)
from vectro.compiler.passes import (
    cluster_graph,
    eliminate_cse_dce,
    fuse_cond_regions,
    optimize_and_lower,
    optimize_graph,
    run_dce,
    simplify_graph,
)
from vectro.compiler.runtime.llvm import compile_kernel_llvm
from vectro.typing.shapes import HybridShape, SymDim


def _add_node(
    nodes: list[TensorNode],
    op: TensorOp,
    args: tuple[int, ...],
    shape: HybridShape,
    dtype: np.dtype,
    payload: OpPayload,
) -> int:
    nid = len(nodes)
    nodes.append(TensorNode(nid, op, args, shape, dtype, payload))
    return nid


def test_algebraic_simplification_and_constant_folding() -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    sh = HybridShape((b, 3))
    nodes: list[TensorNode] = []
    x = _add_node(nodes, TensorOp.INPUT, (), sh, f64, InputPayload("x", 0, 0))
    z = _add_node(nodes, TensorOp.CONST, (), HybridShape(()), f64, ConstPayload(fill=0.0))
    one = _add_node(nodes, TensorOp.CONST, (), HybridShape(()), f64, ConstPayload(fill=1.0))
    two = _add_node(nodes, TensorOp.CONST, (), HybridShape(()), f64, ConstPayload(fill=2.0))
    half = _add_node(nodes, TensorOp.CONST, (), HybridShape(()), f64, ConstPayload(fill=0.5))
    c3 = _add_node(
        nodes,
        TensorOp.ELEMENTWISE,
        (one, two),
        HybridShape(()),
        f64,
        ElementwisePayload(ScalarOp.ADD),
    )
    a1 = _add_node(nodes, TensorOp.ELEMENTWISE, (x, z), sh, f64, ElementwisePayload(ScalarOp.ADD))
    a2 = _add_node(
        nodes, TensorOp.ELEMENTWISE, (a1, one), sh, f64, ElementwisePayload(ScalarOp.MUL)
    )
    sq = _add_node(
        nodes, TensorOp.ELEMENTWISE, (a2, two), sh, f64, ElementwisePayload(ScalarOp.POW)
    )
    rt = _add_node(
        nodes, TensorOp.ELEMENTWISE, (sq, half), sh, f64, ElementwisePayload(ScalarOp.POW)
    )
    out = _add_node(
        nodes, TensorOp.ELEMENTWISE, (rt, c3), sh, f64, ElementwisePayload(ScalarOp.ADD)
    )

    opt_g, opt_o = optimize_graph(TensorGraph(nodes=nodes), (out,))
    ops = [
        n.payload.scalar_op
        for n in opt_g.nodes
        if n.op == TensorOp.ELEMENTWISE and isinstance(n.payload, ElementwisePayload)
    ]
    assert ScalarOp.POW not in ops
    assert ScalarOp.MUL in ops
    assert ScalarOp.SQRT in ops

    kir = optimize_and_lower(TensorGraph(nodes=nodes), (out,), name="alg_simp")
    assert len(kir.workspaces) == 0
    kernel = compile_kernel_llvm(kir)
    arr = np.array([[1.0, -2.0, 3.0], [4.0, 5.0, -6.0]], dtype=np.float64)
    (res,) = kernel.call([arr], {b: 2})
    np.testing.assert_allclose(res, np.sqrt(arr * arr) + 3.0)


def test_stencil_window_recognition_positive_and_strict_negative() -> None:
    n, e = SymDim("N"), SymDim("E")
    f64 = np.dtype(np.float64)
    i32 = np.dtype(np.int32)
    nodes: list[TensorNode] = []
    tbl = _add_node(nodes, TensorOp.INPUT, (), HybridShape((n, 2)), f64, InputPayload("tbl", 0, 0))
    base = _add_node(nodes, TensorOp.INPUT, (), HybridShape((e,)), i32, InputPayload("base", 1, 1))
    b_col = _add_node(
        nodes, TensorOp.RESHAPE_INNER, (base,), HybridShape((e, 1)), i32, ReshapeInnerPayload()
    )
    offs = _add_node(
        nodes,
        TensorOp.CONST,
        (),
        HybridShape((4,)),
        i32,
        ConstPayload(value=np.array([-1, 0, 1, 2], dtype=np.int32)),
    )
    idx = _add_node(
        nodes,
        TensorOp.ELEMENTWISE,
        (b_col, offs),
        HybridShape((e, 4)),
        i32,
        ElementwisePayload(ScalarOp.ADD),
    )
    g = _add_node(nodes, TensorOp.GATHER, (tbl, idx), HybridShape((e, 4, 2)), f64, GatherPayload())
    zeros = _add_node(
        nodes, TensorOp.CONST, (), HybridShape((n, 2)), f64, ConstPayload(fill=0.0)
    )
    sc = _add_node(
        nodes, TensorOp.SCATTER_ADD, (zeros, idx, g), HybridShape((n, 2)), f64, ScatterAddPayload()
    )

    kir = optimize_and_lower(TensorGraph(nodes=nodes), (g, sc), name="stencil_win")
    gw_loads = [
        ld
        for st in kir.stages
        if isinstance(st, BatchLoop)
        for ld in st.loads
        if isinstance(ld, GatherWindowLoad)
    ]
    sw_scatters = [
        s
        for st in kir.stages
        if isinstance(st, BatchLoop)
        for s in st.scatters
        if isinstance(s, ScatterAddWindow)
    ]
    assert len(gw_loads) == 1
    assert gw_loads[0].width == 4 and gw_loads[0].offset == -1
    assert len(sw_scatters) == 1
    assert sw_scatters[0].width == 4 and sw_scatters[0].offset == -1

    kernel = compile_kernel_llvm(kir)
    cp = np.arange(20, dtype=np.float64).reshape(10, 2)
    b_arr = np.array([1, 4, 6], dtype=np.int32)
    out_g, out_sc = kernel.call([cp, b_arr], {n: 10, e: 3})
    idx_np = b_arr[:, None] + np.array([-1, 0, 1, 2], dtype=np.int32)
    exp_g = cp[idx_np]
    exp_sc = np.zeros_like(cp)
    np.add.at(exp_sc, idx_np, exp_g)
    np.testing.assert_allclose(out_g, exp_g)
    np.testing.assert_allclose(out_sc, exp_sc)

    bad_nodes: list[TensorNode] = []
    btbl = _add_node(
        bad_nodes, TensorOp.INPUT, (), HybridShape((n, 2)), f64, InputPayload("tbl", 0, 0)
    )
    b2 = _add_node(
        bad_nodes, TensorOp.INPUT, (), HybridShape((e, 2)), i32, InputPayload("b2", 1, 1)
    )
    b2_r = _add_node(
        bad_nodes, TensorOp.RESHAPE_INNER, (b2,), HybridShape((e, 2, 1)), i32, ReshapeInnerPayload()
    )
    offs2 = _add_node(
        bad_nodes,
        TensorOp.CONST,
        (),
        HybridShape((3,)),
        i32,
        ConstPayload(value=np.array([0, 1, 2], dtype=np.int32)),
    )
    bad_idx = _add_node(
        bad_nodes,
        TensorOp.ELEMENTWISE,
        (b2_r, offs2),
        HybridShape((e, 2, 3)),
        i32,
        ElementwisePayload(ScalarOp.ADD),
    )
    bad_g = _add_node(
        bad_nodes,
        TensorOp.GATHER,
        (btbl, bad_idx),
        HybridShape((e, 2, 3, 2)),
        f64,
        GatherPayload(),
    )
    g_bad, _ = simplify_graph(TensorGraph(nodes=bad_nodes), (bad_g,))
    assert not any(nd.op == TensorOp.GATHER_WINDOW for nd in g_bad.nodes)


def test_slice_gather_hoisting_eliminates_full_n_computation() -> None:
    n, e = SymDim("N"), SymDim("E")
    f64 = np.dtype(np.float64)
    i32 = np.dtype(np.int32)
    nodes: list[TensorNode] = []
    x = _add_node(nodes, TensorOp.INPUT, (), HybridShape((n, 3)), f64, InputPayload("x", 0, 0))
    base = _add_node(nodes, TensorOp.INPUT, (), HybridShape((e,)), i32, InputPayload("base", 1, 1))
    sh3 = HybridShape((n, 3))
    x2 = _add_node(nodes, TensorOp.ELEMENTWISE, (x, x), sh3, f64, ElementwisePayload(ScalarOp.MUL))
    sx = _add_node(nodes, TensorOp.ELEMENTWISE, (x2,), sh3, f64, ElementwisePayload(ScalarOp.SIN))
    cx = _add_node(nodes, TensorOp.ELEMENTWISE, (x,), sh3, f64, ElementwisePayload(ScalarOp.COS))
    ex = _add_node(nodes, TensorOp.ELEMENTWISE, (cx,), sh3, f64, ElementwisePayload(ScalarOp.EXP))
    comb = _add_node(
        nodes, TensorOp.ELEMENTWISE, (sx, ex), sh3, f64, ElementwisePayload(ScalarOp.ADD)
    )
    sliced = _add_node(
        nodes,
        TensorOp.SLICE_INNER,
        (comb,),
        HybridShape((n, 2)),
        f64,
        SliceInnerPayload((0, 2), (2,)),
    )
    out = _add_node(
        nodes,
        TensorOp.GATHER_WINDOW,
        (sliced, base),
        HybridShape((e, 4, 2)),
        f64,
        GatherWindowPayload(width=4, offset=0),
    )

    kir = optimize_and_lower(TensorGraph(nodes=nodes), (out,), name="hoist_dce")
    assert len(kir.workspaces) == 0
    assert len(kir.stages) == 1
    assert isinstance(kir.stages[0], BatchLoop)
    assert kir.stages[0].loop_dims == (e,)

    kernel = compile_kernel_llvm(kir)
    rng = np.random.default_rng(7)
    x_val = rng.standard_normal((5000, 3))
    b_val = np.array([10, 1000, 4990], dtype=np.int32)
    (res,) = kernel.call([x_val, b_val], {n: 5000, e: 3})
    full = (np.sin(x_val * x_val) + np.exp(np.cos(x_val)))[:, [0, 2]]
    exp = full[b_val[:, None] + np.arange(4, dtype=np.int32)]
    np.testing.assert_allclose(res, exp, rtol=1e-12, atol=1e-12)


def test_cse_scope_safety_and_slot_level_dce() -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    bo = np.dtype(np.bool_)
    sh = HybridShape((b,))

    t_nodes: list[TensorNode] = []
    te0 = _add_node(t_nodes, TensorOp.ENV_ARG, (), sh, f64, EnvArgPayload(0))
    te1 = _add_node(t_nodes, TensorOp.ENV_ARG, (), sh, f64, EnvArgPayload(1))
    t_out0 = _add_node(
        t_nodes, TensorOp.ELEMENTWISE, (te0,), sh, f64, ElementwisePayload(ScalarOp.SIN)
    )
    t_out1 = _add_node(
        t_nodes, TensorOp.ELEMENTWISE, (te1,), sh, f64, ElementwisePayload(ScalarOp.EXP)
    )

    f_nodes: list[TensorNode] = []
    fe0 = _add_node(f_nodes, TensorOp.ENV_ARG, (), sh, f64, EnvArgPayload(0))
    fe1 = _add_node(f_nodes, TensorOp.ENV_ARG, (), sh, f64, EnvArgPayload(1))
    f_out0 = _add_node(
        f_nodes, TensorOp.ELEMENTWISE, (fe0,), sh, f64, ElementwisePayload(ScalarOp.COS)
    )
    f_out1 = _add_node(
        f_nodes, TensorOp.ELEMENTWISE, (fe1,), sh, f64, ElementwisePayload(ScalarOp.LOG)
    )

    nodes: list[TensorNode] = []
    p = _add_node(nodes, TensorOp.INPUT, (), sh, bo, InputPayload("p", 0, 0))
    x = _add_node(nodes, TensorOp.INPUT, (), sh, f64, InputPayload("x", 1, 1))
    y = _add_node(nodes, TensorOp.INPUT, (), sh, f64, InputPayload("y", 2, 2))
    dead_y = _add_node(
        nodes, TensorOp.ELEMENTWISE, (y,), sh, f64, ElementwisePayload(ScalarOp.TANH)
    )
    c0 = _add_node(nodes, TensorOp.COND_OUT, (), sh, f64, CondOutPayload(0, 0))
    _ = _add_node(nodes, TensorOp.COND_OUT, (), sh, f64, CondOutPayload(0, 1))
    reg = TensorCondRegion(
        id=0,
        pred_id=p,
        env_ids=(x, dead_y),
        true_graph=TensorGraph(nodes=t_nodes),
        false_graph=TensorGraph(nodes=f_nodes),
        true_outs=(t_out0, t_out1),
        false_outs=(f_out0, f_out1),
    )

    g_dce, o_dce = run_dce(TensorGraph(nodes=nodes, regions=[reg]), (c0,))
    assert len([nd for nd in g_dce.nodes if nd.op == TensorOp.INPUT]) == 3
    assert len(g_dce.regions) == 1
    kept_reg = g_dce.regions[0]
    assert len(kept_reg.true_outs) == 1
    assert len(kept_reg.false_outs) == 1
    assert len(kept_reg.env_ids) == 1
    assert not any(
        nd.op == TensorOp.ELEMENTWISE
        and isinstance(nd.payload, ElementwisePayload)
        and nd.payload.scalar_op == ScalarOp.TANH
        for nd in g_dce.nodes
    )
    assert not any(
        nd.op == TensorOp.ELEMENTWISE
        and isinstance(nd.payload, ElementwisePayload)
        and nd.payload.scalar_op == ScalarOp.EXP
        for nd in kept_reg.true_graph.nodes
    )

    kir = optimize_and_lower(g_dce, o_dce, name="slot_dce_cond")
    kernel = compile_kernel_llvm(kir)
    pv = np.array([True, False, True, False], dtype=np.bool_)
    xv = np.array([0.3, 0.7, 1.1, 1.5], dtype=np.float64)
    yv = np.array([-1.0, -2.0, -3.0, -4.0], dtype=np.float64)
    (res,) = kernel.call([pv, xv, yv], {b: 4})
    np.testing.assert_allclose(res, np.where(pv, np.sin(xv), np.cos(xv)))


def test_cond_fusion_and_convex_clustering() -> None:
    b, t = SymDim("B"), SymDim("T")
    f64 = np.dtype(np.float64)
    bo = np.dtype(np.bool_)
    sh = HybridShape((b,))

    nodes: list[TensorNode] = []
    p = _add_node(nodes, TensorOp.INPUT, (), sh, bo, InputPayload("p", 0, 0))
    x = _add_node(nodes, TensorOp.INPUT, (), sh, f64, InputPayload("x", 1, 1))

    t1: list[TensorNode] = []
    e1 = _add_node(t1, TensorOp.ENV_ARG, (), sh, f64, EnvArgPayload(0))
    t1o = _add_node(t1, TensorOp.ELEMENTWISE, (e1,), sh, f64, ElementwisePayload(ScalarOp.SIN))
    f1: list[TensorNode] = []
    fe1 = _add_node(f1, TensorOp.ENV_ARG, (), sh, f64, EnvArgPayload(0))
    f1o = _add_node(f1, TensorOp.ELEMENTWISE, (fe1,), sh, f64, ElementwisePayload(ScalarOp.COS))
    c1 = _add_node(nodes, TensorOp.COND_OUT, (), sh, f64, CondOutPayload(0, 0))

    t2: list[TensorNode] = []
    e2 = _add_node(t2, TensorOp.ENV_ARG, (), sh, f64, EnvArgPayload(0))
    t2o = _add_node(t2, TensorOp.ELEMENTWISE, (e2,), sh, f64, ElementwisePayload(ScalarOp.EXP))
    f2: list[TensorNode] = []
    fe2 = _add_node(f2, TensorOp.ENV_ARG, (), sh, f64, EnvArgPayload(0))
    f2o = _add_node(f2, TensorOp.ELEMENTWISE, (fe2,), sh, f64, ElementwisePayload(ScalarOp.NEG))
    c2 = _add_node(nodes, TensorOp.COND_OUT, (), sh, f64, CondOutPayload(1, 0))

    out = _add_node(
        nodes, TensorOp.ELEMENTWISE, (c1, c2), sh, f64, ElementwisePayload(ScalarOp.ADD)
    )
    regs = [
        TensorCondRegion(0, p, (x,), TensorGraph(t1), TensorGraph(f1), (t1o,), (f1o,)),
        TensorCondRegion(1, p, (c1,), TensorGraph(t2), TensorGraph(f2), (t2o,), (f2o,)),
    ]
    g_fused, o_fused = fuse_cond_regions(TensorGraph(nodes=nodes, regions=regs), (out,))
    assert len(g_fused.regions) == 1
    kir = optimize_and_lower(g_fused, o_fused, name="cond_fuse")
    kernel = compile_kernel_llvm(kir)
    pv = np.array([True, False, True], dtype=np.bool_)
    xv = np.array([0.5, 1.0, -0.2], dtype=np.float64)
    (res,) = kernel.call([pv, xv], {b: 3})
    r1 = np.where(pv, np.sin(xv), np.cos(xv))
    r2 = np.where(pv, np.exp(r1), -r1)
    np.testing.assert_allclose(res, r1 + r2)

    cn: list[TensorNode] = []
    xb = _add_node(cn, TensorOp.INPUT, (), HybridShape((b,)), f64, InputPayload("xb", 0, 0))
    yt = _add_node(cn, TensorOp.INPUT, (), HybridShape((t,)), f64, InputPayload("yt", 1, 1))
    u = _add_node(
        cn, TensorOp.ELEMENTWISE, (xb,), HybridShape((b,)), f64, ElementwisePayload(ScalarOp.SIN)
    )
    red_b = _add_node(
        cn, TensorOp.BATCH_REDUCE_SUM, (u,), HybridShape(()), f64, ReducePayload((0,), False, 1)
    )
    v = _add_node(
        cn,
        TensorOp.ELEMENTWISE,
        (yt, red_b),
        HybridShape((t,)),
        f64,
        ElementwisePayload(ScalarOp.ADD),
    )
    red_t = _add_node(
        cn, TensorOp.BATCH_REDUCE_SUM, (v,), HybridShape(()), f64, ReducePayload((0,), False, 1)
    )
    w = _add_node(
        cn,
        TensorOp.ELEMENTWISE,
        (u, red_t),
        HybridShape((b,)),
        f64,
        ElementwisePayload(ScalarOp.ADD),
    )
    clusters = cluster_graph(TensorGraph(nodes=cn), (w,))
    assert [cl.loop_dims for cl in clusters] == [(b,), (t,), (b,)]

    ckir = optimize_and_lower(TensorGraph(nodes=cn), (w,), name="convex_test")
    ckern = compile_kernel_llvm(ckir)
    xa = np.array([0.2, 0.4, 0.6], dtype=np.float64)
    ya = np.array([1.0, 2.0], dtype=np.float64)
    (cres,) = ckern.call([xa, ya], {b: 3, t: 2})
    u_np = np.sin(xa)
    exp_w = u_np + np.sum(ya + np.sum(u_np))
    np.testing.assert_allclose(cres, exp_w)

    pn: list[TensorNode] = []
    xp = _add_node(pn, TensorOp.INPUT, (), HybridShape((b, t)), f64, InputPayload("xp", 0, 0))
    id_p = _add_node(
        pn, TensorOp.BATCH_PERMUTE, (xp,), HybridShape((b, t)), f64, BatchPermutePayload((0, 1))
    )
    bcast = _add_node(
        pn, TensorOp.BROADCAST, (id_p,), HybridShape((b, t)), f64, BroadcastPayload()
    )
    concat_x = _add_node(
        pn,
        TensorOp.CONCAT_INNER,
        (bcast, xp),
        HybridShape((b, t, 2)),
        f64,
        ConcatInnerPayload(2, True),
    )
    g_p, o_p = eliminate_cse_dce(*simplify_graph(TensorGraph(nodes=pn), (concat_x,)))
    assert not any(nd.op == TensorOp.BATCH_PERMUTE for nd in g_p.nodes)
    assert len(o_p) == 1
