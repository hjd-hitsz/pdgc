from __future__ import annotations

import ctypes

import numpy as np

from vectro.compiler.ir.kernel_ir import (
    BatchLoop,
    BufferSpec,
    DirectLoad,
    DirectStore,
    KernelIR,
    ReduceOpKind,
    ReduceStore,
    ScalarGraph,
    ScalarLoad,
    ScalarNode,
)
from vectro.compiler.ir.tensor_ir import (
    ConstPayload,
    ElementwisePayload,
    InputPayload,
    OpPayload,
    ReducePayload,
    ScalarOp,
    TensorGraph,
    TensorNode,
    TensorOp,
)
from vectro.compiler.passes import optimize_and_lower
from vectro.compiler.runtime.abi import WorkspacePool
from vectro.compiler.runtime.llvm import (
    alm_lbfgs_workspace_bytes,
    batched_newton_workspace_bytes,
    compile_module_function,
    emit_alm_lbfgs_module,
    emit_batched_newton_module,
    emit_lbfgs_module,
    emit_newton_cg_module,
    lbfgs_workspace_bytes,
    newton_cg_workspace_bytes,
)
from vectro.typing.pytree import FlatLayout, tree_flatten
from vectro.typing.shapes import DimExpr, HybridShape, SymDim


def _build_rosenbrock_2d_fg_and_hvp() -> tuple[KernelIR, KernelIR, FlatLayout]:
    f64 = np.dtype(np.float64)
    sh = HybridShape((2,))
    _, td = tree_flatten(np.zeros(2, dtype=f64))
    layout = FlatLayout.from_specs(td, [sh], [f64])

    sg = ScalarGraph()

    def sn(op: ScalarOp, args: tuple[object, ...]) -> int:
        sid = len(sg.nodes)
        sg.nodes.append(ScalarNode(sid, op, args, f64))
        return sid

    x0 = sn(ScalarOp.LOAD, ())
    x1 = sn(ScalarOp.LOAD, ())
    c1 = sn(ScalarOp.CONST, (1.0,))
    c2 = sn(ScalarOp.CONST, (2.0,))
    c100 = sn(ScalarOp.CONST, (100.0,))
    c200 = sn(ScalarOp.CONST, (200.0,))
    c400 = sn(ScalarOp.CONST, (400.0,))
    x0_sq = sn(ScalarOp.MUL, (x0, x0))
    t1 = sn(ScalarOp.SUB, (x1, x0_sq))
    t2 = sn(ScalarOp.SUB, (c1, x0))
    f_val = sn(
        ScalarOp.ADD,
        (sn(ScalarOp.MUL, (c100, sn(ScalarOp.MUL, (t1, t1)))), sn(ScalarOp.MUL, (t2, t2))),
    )
    g0 = sn(
        ScalarOp.SUB,
        (
            sn(ScalarOp.MUL, (sn(ScalarOp.NEG, (c400,)), sn(ScalarOp.MUL, (x0, t1)))),
            sn(ScalarOp.MUL, (c2, t2)),
        ),
    )
    g1 = sn(ScalarOp.MUL, (c200, t1))

    fg_ir = KernelIR(
        name="rosen2d_fg",
        sym_dims=(),
        inputs=(BufferSpec("x", sh, f64),),
        outputs=(BufferSpec("f", HybridShape(()), f64), BufferSpec("g", sh, f64)),
        stages=(
            BatchLoop(
                id=0,
                loop_dims=(),
                loads=(ScalarLoad("x", (2,), f64, (x0, x1)),),
                stores=(
                    DirectStore("f", (), (), f64, (f_val,)),
                    DirectStore("g", (), (2,), f64, (g0, g1)),
                ),
                body=sg,
            ),
        ),
    )

    hsg = ScalarGraph()

    def hsn(op: ScalarOp, args: tuple[object, ...]) -> int:
        sid = len(hsg.nodes)
        hsg.nodes.append(ScalarNode(sid, op, args, f64))
        return sid

    hx0, hx1 = hsn(ScalarOp.LOAD, ()), hsn(ScalarOp.LOAD, ())
    hv0, hv1 = hsn(ScalarOp.LOAD, ()), hsn(ScalarOp.LOAD, ())
    h2 = hsn(ScalarOp.CONST, (2.0,))
    h200 = hsn(ScalarOp.CONST, (200.0,))
    h400 = hsn(ScalarOp.CONST, (400.0,))
    h1200 = hsn(ScalarOp.CONST, (1200.0,))
    h00 = hsn(
        ScalarOp.ADD,
        (
            hsn(
                ScalarOp.SUB,
                (
                    hsn(ScalarOp.MUL, (h1200, hsn(ScalarOp.MUL, (hx0, hx0)))),
                    hsn(ScalarOp.MUL, (h400, hx1)),
                ),
            ),
            h2,
        ),
    )
    h01 = hsn(ScalarOp.MUL, (hsn(ScalarOp.NEG, (h400,)), hx0))
    out0 = hsn(ScalarOp.ADD, (hsn(ScalarOp.MUL, (h00, hv0)), hsn(ScalarOp.MUL, (h01, hv1))))
    out1 = hsn(ScalarOp.ADD, (hsn(ScalarOp.MUL, (h01, hv0)), hsn(ScalarOp.MUL, (h200, hv1))))
    hvp_ir = KernelIR(
        name="rosen2d_hvp",
        sym_dims=(),
        inputs=(BufferSpec("x", sh, f64), BufferSpec("v", sh, f64)),
        outputs=(BufferSpec("hv", sh, f64),),
        stages=(
            BatchLoop(
                id=0,
                loop_dims=(),
                loads=(
                    ScalarLoad("x", (2,), f64, (hx0, hx1)),
                    ScalarLoad("v", (2,), f64, (hv0, hv1)),
                ),
                stores=(DirectStore("hv", (), (2,), f64, (out0, out1)),),
                body=hsg,
            ),
        ),
    )
    return fg_ir, hvp_ir, layout


def _build_dynamic_quad_fg_and_hvp(
    n_sym: SymDim,
) -> tuple[KernelIR, KernelIR, FlatLayout]:
    f64 = np.dtype(np.float64)
    sh = HybridShape((n_sym,))
    _, td = tree_flatten(np.zeros(1, dtype=f64))
    layout = FlatLayout.from_specs(td, [sh], [f64])

    nodes: list[TensorNode] = []

    def add(op: TensorOp, args: tuple[int, ...], shape: HybridShape, payload: OpPayload) -> int:
        nid = len(nodes)
        nodes.append(TensorNode(nid, op, args, shape, f64, payload))
        return nid

    x = add(TensorOp.INPUT, (), sh, InputPayload("x", 0, 0))
    a = add(TensorOp.INPUT, (), sh, InputPayload("a", 1, 1))
    b_t = add(TensorOp.INPUT, (), sh, InputPayload("b", 2, 2))
    half = add(TensorOp.CONST, (), HybridShape(()), ConstPayload(fill=0.5))
    diff = add(TensorOp.ELEMENTWISE, (x, b_t), sh, ElementwisePayload(ScalarOp.SUB))
    g = add(TensorOp.ELEMENTWISE, (a, diff), sh, ElementwisePayload(ScalarOp.MUL))
    term = add(
        TensorOp.ELEMENTWISE,
        (half, add(TensorOp.ELEMENTWISE, (diff, g), sh, ElementwisePayload(ScalarOp.MUL))),
        sh,
        ElementwisePayload(ScalarOp.MUL),
    )
    f_val = add(TensorOp.BATCH_REDUCE_SUM, (term,), HybridShape(()), ReducePayload((0,), False, 1))
    fg_ir = optimize_and_lower(TensorGraph(nodes=nodes), (f_val, g), name="dyn_quad_fg")

    hnodes: list[TensorNode] = []

    def hadd(op: TensorOp, args: tuple[int, ...], shape: HybridShape, payload: OpPayload) -> int:
        nid = len(hnodes)
        hnodes.append(TensorNode(nid, op, args, shape, f64, payload))
        return nid

    _ = hadd(TensorOp.INPUT, (), sh, InputPayload("x", 0, 0))
    v = hadd(TensorOp.INPUT, (), sh, InputPayload("v", 1, 1))
    ha = hadd(TensorOp.INPUT, (), sh, InputPayload("a", 2, 2))
    _ = hadd(TensorOp.INPUT, (), sh, InputPayload("b", 3, 3))
    hv = hadd(TensorOp.ELEMENTWISE, (ha, v), sh, ElementwisePayload(ScalarOp.MUL))
    hvp_ir = optimize_and_lower(TensorGraph(nodes=hnodes), (hv,), name="dyn_quad_hvp")
    return fg_ir, hvp_ir, layout


def test_single_module_lbfgs_rosenbrock_and_dynamic_dim() -> None:
    fg_ir, _, layout = _build_rosenbrock_2d_fg_and_hvp()
    mod = emit_lbfgs_module(fg_ir, layout, history_size=8, has_bounds=False, use_strong_wolfe=True)
    addr, handle = compile_module_function(mod, "vectro_lbfgs_solve", opt_level=3)
    assert "vectro_lbfgs_solve" in handle.llvm_ir

    cfn = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
    )(addr)

    x = np.array([-1.2, 1.0], dtype=np.float64)
    dummy = np.zeros(1, dtype=np.float64)
    syms = np.zeros(1, dtype=np.int64)
    extra = (ctypes.c_void_p * 1)()
    ws_bytes = lbfgs_workspace_bytes(fg_ir, layout, {}, history_size=8)
    ws = WorkspacePool(64).acquire(ws_bytes)
    stats = np.zeros(4, dtype=np.float64)

    code = int(
        cfn(
            syms.ctypes.data,
            ctypes.cast(extra, ctypes.c_void_p),
            x.ctypes.data,
            dummy.ctypes.data,
            dummy.ctypes.data,
            ws.ctypes.data,
            ws_bytes,
            200,
            1e-8,
            1e-14,
            1e-12,
            stats.ctypes.data,
        )
    )
    assert code == 0
    np.testing.assert_allclose(x, np.array([1.0, 1.0]), atol=1e-6)
    assert stats[0] < 1e-12
    assert stats[1] < 1e-6

    n_sym = SymDim("N")
    dfg_ir, _, dlayout = _build_dynamic_quad_fg_and_hvp(n_sym)
    dmod = emit_lbfgs_module(
        dfg_ir, dlayout, entry_name="dyn_lbfgs", history_size=6, has_bounds=True
    )
    daddr, _dhandle = compile_module_function(dmod, "dyn_lbfgs", opt_level=3)
    dcfn = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
    )(daddr)
    pool = WorkspacePool(64)
    for n_len in (4, 16, 64):
        a = np.linspace(1.0, 5.0, n_len, dtype=np.float64)
        target = np.linspace(-2.0, 3.0, n_len, dtype=np.float64)
        lb = np.full(n_len, -1.0, dtype=np.float64)
        ub = np.full(n_len, 1.5, dtype=np.float64)
        x0 = np.zeros(n_len, dtype=np.float64)
        sym_a = np.array([n_len], dtype=np.int64)
        ex = (ctypes.c_void_p * 2)(a.ctypes.data, target.ctypes.data)
        wb = lbfgs_workspace_bytes(dfg_ir, dlayout, {n_sym: n_len}, history_size=6)
        wbuf = pool.acquire(wb)
        st = np.zeros(4, dtype=np.float64)
        rc = int(
            dcfn(
                sym_a.ctypes.data,
                ctypes.cast(ex, ctypes.c_void_p),
                x0.ctypes.data,
                lb.ctypes.data,
                ub.ctypes.data,
                wbuf.ctypes.data,
                wb,
                100,
                1e-9,
                1e-14,
                1e-12,
                st.ctypes.data,
            )
        )
        assert rc == 0
        np.testing.assert_allclose(x0, np.clip(target, lb, ub), atol=1e-6)


def test_single_module_newton_cg_rosenbrock_and_dynamic() -> None:
    fg_ir, hvp_ir, layout = _build_rosenbrock_2d_fg_and_hvp()
    mod = emit_newton_cg_module(fg_ir, hvp_ir, layout)
    addr, _handle = compile_module_function(mod, "vectro_newton_cg_solve", opt_level=3)
    cfn = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
    )(addr)

    x = np.array([-1.2, 1.0], dtype=np.float64)
    syms = np.zeros(1, dtype=np.int64)
    extra = (ctypes.c_void_p * 1)()
    wb = newton_cg_workspace_bytes(fg_ir, hvp_ir, layout, {})
    ws = WorkspacePool(64).acquire(wb)
    stats = np.zeros(5, dtype=np.float64)
    rc = int(
        cfn(
            syms.ctypes.data,
            ctypes.cast(extra, ctypes.c_void_p),
            x.ctypes.data,
            ws.ctypes.data,
            wb,
            100,
            20,
            1e-9,
            1e-15,
            1e-12,
            stats.ctypes.data,
        )
    )
    assert rc == 0
    np.testing.assert_allclose(x, np.array([1.0, 1.0]), atol=1e-7)
    assert stats[0] < 1e-14
    assert stats[4] > 0

    n_sym = SymDim("N")
    dfg_ir, dhvp_ir, dlayout = _build_dynamic_quad_fg_and_hvp(n_sym)
    dmod = emit_newton_cg_module(dfg_ir, dhvp_ir, dlayout, entry_name="dyn_ncg")
    daddr, _dh = compile_module_function(dmod, "dyn_ncg", opt_level=3)
    dcfn = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
    )(daddr)
    pool = WorkspacePool(64)
    for n_len in (8, 32):
        a = np.linspace(1.0, 10.0, n_len, dtype=np.float64)
        b_t = np.linspace(-3.0, 4.0, n_len, dtype=np.float64)
        x0 = np.zeros(n_len, dtype=np.float64)
        sa = np.array([n_len], dtype=np.int64)
        ex = (ctypes.c_void_p * 2)(a.ctypes.data, b_t.ctypes.data)
        dwb = newton_cg_workspace_bytes(dfg_ir, dhvp_ir, dlayout, {n_sym: n_len})
        dws = pool.acquire(dwb)
        dst = np.zeros(5, dtype=np.float64)
        drc = int(
            dcfn(
                sa.ctypes.data,
                ctypes.cast(ex, ctypes.c_void_p),
                x0.ctypes.data,
                dws.ctypes.data,
                dwb,
                30,
                40,
                1e-9,
                1e-15,
                1e-12,
                dst.ctypes.data,
            )
        )
        assert drc == 0
        np.testing.assert_allclose(x0, b_t, atol=1e-7)


def test_single_module_batched_newton_dynamic_batch() -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    sg = ScalarGraph()

    def sn(op: ScalarOp, args: tuple[object, ...]) -> int:
        sid = len(sg.nodes)
        sg.nodes.append(ScalarNode(sid, op, args, f64))
        return sid

    x0, x1 = sn(ScalarOp.LOAD, ()), sn(ScalarOp.LOAD, ())
    t0, t1 = sn(ScalarOp.LOAD, ()), sn(ScalarOp.LOAD, ())
    c2, c3, c0 = sn(ScalarOp.CONST, (2.0,)), sn(ScalarOp.CONST, (3.0,)), sn(ScalarOp.CONST, (0.0,))
    c1 = sn(ScalarOp.CONST, (1.0,))
    g0 = sn(ScalarOp.SUB, (sn(ScalarOp.MUL, (x0, x0)), t0))
    g1 = sn(ScalarOp.SUB, (sn(ScalarOp.ADD, (x0, sn(ScalarOp.MUL, (c3, x1)))), t1))
    j00 = sn(ScalarOp.MUL, (c2, x0))
    j01 = c0
    j10 = c1
    j11 = c3

    oracle_ir = KernelIR(
        name="batched_root_2d",
        sym_dims=(b,),
        inputs=(
            BufferSpec("x", HybridShape((b, 2)), f64),
            BufferSpec("rhs", HybridShape((b, 2)), f64),
        ),
        outputs=(
            BufferSpec("g", HybridShape((b, 2)), f64),
            BufferSpec("J", HybridShape((b, 2, 2)), f64),
        ),
        stages=(
            BatchLoop(
                id=0,
                loop_dims=(b,),
                loads=(
                    DirectLoad("x", (0,), (2,), f64, (x0, x1)),
                    DirectLoad("rhs", (0,), (2,), f64, (t0, t1)),
                ),
                stores=(
                    DirectStore("g", (0,), (2,), f64, (g0, g1)),
                    DirectStore("J", (0,), (2, 2), f64, (j00, j01, j10, j11)),
                ),
                body=sg,
            ),
        ),
    )
    mod = emit_batched_newton_module(oracle_ir, b, 2)
    addr, _handle = compile_module_function(mod, "vectro_batched_newton_solve", opt_level=3)
    cfn = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
    )(addr)
    pool = WorkspacePool(64)
    for batch in (0, 1, 16, 128):
        rhs = np.empty((batch, 2), dtype=np.float64)
        if batch > 0:
            rhs[:, 0] = np.linspace(1.0, 9.0, batch)
            rhs[:, 1] = np.linspace(-2.0, 5.0, batch)
        x = np.ones((batch, 2), dtype=np.float64) * 2.0
        sa = np.array([batch], dtype=np.int64)
        ex = (ctypes.c_void_p * 1)(rhs.ctypes.data)
        wb = batched_newton_workspace_bytes(oracle_ir, b, 2, f64, {b: batch})
        ws = pool.acquire(wb)
        st = np.zeros(3, dtype=np.float64)
        rc = int(
            cfn(
                sa.ctypes.data,
                ctypes.cast(ex, ctypes.c_void_p),
                x.ctypes.data,
                ws.ctypes.data,
                wb,
                30,
                1e-10,
                0.0,
                st.ctypes.data,
            )
        )
        assert rc == 0
        if batch > 0:
            exp_x0 = np.sqrt(rhs[:, 0])
            exp_x1 = (rhs[:, 1] - exp_x0) / 3.0
            np.testing.assert_allclose(x[:, 0], exp_x0, atol=1e-9)
            np.testing.assert_allclose(x[:, 1], exp_x1, atol=1e-9)
            assert st[1] < 12


def test_single_module_alm_lbfgs_eq_and_ineq() -> None:
    f64 = np.dtype(np.float64)
    sh = HybridShape((2,))
    _, td = tree_flatten(np.zeros(2, dtype=f64))
    layout = FlatLayout.from_specs(td, [sh], [f64])

    sg = ScalarGraph()

    def sn(op: ScalarOp, args: tuple[object, ...]) -> int:
        sid = len(sg.nodes)
        sg.nodes.append(ScalarNode(sid, op, args, f64))
        return sid

    x0, x1 = sn(ScalarOp.LOAD, ()), sn(ScalarOp.LOAD, ())
    lam = sn(ScalarOp.LOAD, ())
    mu = sn(ScalarOp.LOAD, ())
    rho = sn(ScalarOp.LOAD, ())
    c0, c_half, c1, c2 = (
        sn(ScalarOp.CONST, (0.0,)),
        sn(ScalarOp.CONST, (0.5,)),
        sn(ScalarOp.CONST, (1.0,)),
        sn(ScalarOp.CONST, (2.0,)),
    )
    c02 = sn(ScalarOp.CONST, (0.2,))
    d0, d1 = sn(ScalarOp.SUB, (x0, c2)), sn(ScalarOp.SUB, (x1, c1))
    f_base = sn(
        ScalarOp.MUL,
        (c_half, sn(ScalarOp.ADD, (sn(ScalarOp.MUL, (d0, d0)), sn(ScalarOp.MUL, (d1, d1))))),
    )
    h = sn(ScalarOp.SUB, (sn(ScalarOp.ADD, (x0, x1)), c1))
    c_val = sn(ScalarOp.SUB, (x0, c02))
    h_s = sn(ScalarOp.ADD, (h, sn(ScalarOp.DIV, (lam, rho))))
    c_raw = sn(ScalarOp.ADD, (c_val, sn(ScalarOp.DIV, (mu, rho))))
    c_pos = sn(ScalarOp.MAX, (c0, c_raw))
    pen = sn(
        ScalarOp.MUL,
        (
            sn(ScalarOp.MUL, (c_half, rho)),
            sn(ScalarOp.ADD, (sn(ScalarOp.MUL, (h_s, h_s)), sn(ScalarOp.MUL, (c_pos, c_pos)))),
        ),
    )
    f_alm = sn(ScalarOp.ADD, (f_base, pen))
    g0 = sn(
        ScalarOp.ADD,
        (d0, sn(ScalarOp.ADD, (sn(ScalarOp.MUL, (rho, h_s)), sn(ScalarOp.MUL, (rho, c_pos))))),
    )
    g1 = sn(ScalarOp.ADD, (d1, sn(ScalarOp.MUL, (rho, h_s))))

    alm_fg_ir = KernelIR(
        name="alm_fg",
        sym_dims=(),
        inputs=(
            BufferSpec("x", sh, f64),
            BufferSpec("lam", HybridShape((1,)), f64),
            BufferSpec("mu", HybridShape((1,)), f64),
            BufferSpec("rho", HybridShape(()), f64),
        ),
        outputs=(BufferSpec("f", HybridShape(()), f64), BufferSpec("g", sh, f64)),
        stages=(
            BatchLoop(
                id=0,
                loop_dims=(),
                loads=(
                    ScalarLoad("x", (2,), f64, (x0, x1)),
                    ScalarLoad("lam", (1,), f64, (lam,)),
                    ScalarLoad("mu", (1,), f64, (mu,)),
                    ScalarLoad("rho", (), f64, (rho,)),
                ),
                stores=(
                    DirectStore("f", (), (), f64, (f_alm,)),
                    DirectStore("g", (), (2,), f64, (g0, g1)),
                ),
                body=sg,
            ),
        ),
    )

    csg = ScalarGraph()

    def csn(op: ScalarOp, args: tuple[object, ...]) -> int:
        sid = len(csg.nodes)
        csg.nodes.append(ScalarNode(sid, op, args, f64))
        return sid

    cx0, cx1 = csn(ScalarOp.LOAD, ()), csn(ScalarOp.LOAD, ())
    ch = csn(ScalarOp.SUB, (csn(ScalarOp.ADD, (cx0, cx1)), csn(ScalarOp.CONST, (1.0,))))
    cc = csn(ScalarOp.SUB, (cx0, csn(ScalarOp.CONST, (0.2,))))
    con_ir = KernelIR(
        name="alm_con",
        sym_dims=(),
        inputs=(BufferSpec("x", sh, f64),),
        outputs=(BufferSpec("h", HybridShape((1,)), f64), BufferSpec("c", HybridShape((1,)), f64)),
        stages=(
            BatchLoop(
                id=0,
                loop_dims=(),
                loads=(ScalarLoad("x", (2,), f64, (cx0, cx1)),),
                stores=(
                    DirectStore("h", (), (1,), f64, (ch,)),
                    DirectStore("c", (), (1,), f64, (cc,)),
                ),
                body=csg,
            ),
        ),
    )

    mod = emit_alm_lbfgs_module(
        alm_fg_ir, con_ir, layout, DimExpr.const(1), DimExpr.const(1), history_size=6
    )
    addr, _handle = compile_module_function(mod, "vectro_alm_lbfgs_solve", opt_level=3)
    cfn = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
    )(addr)

    x = np.array([0.0, 0.0], dtype=np.float64)
    dummy = np.zeros(1, dtype=np.float64)
    syms = np.zeros(1, dtype=np.int64)
    ex = (ctypes.c_void_p * 1)()
    wb = alm_lbfgs_workspace_bytes(
        alm_fg_ir, con_ir, layout, DimExpr.const(1), DimExpr.const(1), {}, history_size=6
    )
    ws = WorkspacePool(64).acquire(wb)
    stats = np.zeros(6, dtype=np.float64)
    rc = int(
        cfn(
            syms.ctypes.data,
            ctypes.cast(ex, ctypes.c_void_p),
            x.ctypes.data,
            dummy.ctypes.data,
            dummy.ctypes.data,
            ws.ctypes.data,
            wb,
            30,
            100,
            1e-7,
            1e-7,
            10.0,
            5.0,
            1e8,
            stats.ctypes.data,
        )
    )
    assert rc == 0
    np.testing.assert_allclose(x, np.array([0.2, 0.8]), atol=1e-5)
    assert stats[2] < 1e-6
    assert ReduceOpKind.SUM.value == "sum"
    assert ReduceStore is not None


def test_multi_leaf_pytree_lbfgs_and_nonconvex_saddle_newton_cg() -> None:
    n_sym = SymDim("N")
    f64 = np.dtype(np.float64)
    _, td = tree_flatten({"a": np.zeros((2, 2)), "b": np.zeros(3)})
    layout = FlatLayout.from_specs(td, [HybridShape((n_sym, 2)), HybridShape((3,))], [f64, f64])

    nodes: list[TensorNode] = []

    def add(op: TensorOp, args: tuple[int, ...], shape: HybridShape, payload: OpPayload) -> int:
        nid = len(nodes)
        nodes.append(TensorNode(nid, op, args, shape, f64, payload))
        return nid

    sha = HybridShape((n_sym, 2))
    shb = HybridShape((3,))
    xa = add(TensorOp.INPUT, (), sha, InputPayload("xa", 0, 0))
    xb = add(TensorOp.INPUT, (), shb, InputPayload("xb", 1, 1))
    c_half = add(TensorOp.CONST, (), HybridShape(()), ConstPayload(fill=0.5))
    c_two = add(TensorOp.CONST, (), HybridShape(()), ConstPayload(fill=2.0))
    c_m1 = add(TensorOp.CONST, (), HybridShape(()), ConstPayload(fill=-1.0))
    da = add(TensorOp.ELEMENTWISE, (xa, c_two), sha, ElementwisePayload(ScalarOp.SUB))
    db = add(TensorOp.ELEMENTWISE, (xb, c_m1), shb, ElementwisePayload(ScalarOp.SUB))
    sqa = add(TensorOp.ELEMENTWISE, (da, da), sha, ElementwisePayload(ScalarOp.MUL))
    sqb = add(TensorOp.ELEMENTWISE, (db, db), shb, ElementwisePayload(ScalarOp.MUL))
    sa = add(TensorOp.BATCH_REDUCE_SUM, (sqa,), HybridShape((2,)), ReducePayload((0,), False, 1))
    sa0 = add(TensorOp.INNER_REDUCE_SUM, (sa,), HybridShape(()), ReducePayload((0,), False, 0))
    sb0 = add(TensorOp.INNER_REDUCE_SUM, (sqb,), HybridShape(()), ReducePayload((0,), False, 0))
    sum_ab = add(
        TensorOp.ELEMENTWISE, (sa0, sb0), HybridShape(()), ElementwisePayload(ScalarOp.ADD)
    )
    f_val = add(
        TensorOp.ELEMENTWISE, (c_half, sum_ab), HybridShape(()), ElementwisePayload(ScalarOp.MUL)
    )
    fg_ir = optimize_and_lower(TensorGraph(nodes=nodes), (f_val, da, db), name="pytree_fg")
    mod = emit_lbfgs_module(fg_ir, layout, entry_name="pytree_lbfgs", history_size=6)
    addr, _handle = compile_module_function(mod, "pytree_lbfgs", opt_level=3)
    cfn = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
    )(addr)
    pool = WorkspacePool(64)
    for n_len in (2, 10):
        init_tree = {"a": np.zeros((n_len, 2), dtype=f64), "b": np.zeros(3, dtype=f64)}
        flat = layout.pack(init_tree, {n_sym: n_len})
        dummy = np.zeros(1, dtype=f64)
        syms = np.array([n_len], dtype=np.int64)
        ex = (ctypes.c_void_p * 1)()
        wb = lbfgs_workspace_bytes(fg_ir, layout, {n_sym: n_len}, history_size=6)
        ws = pool.acquire(wb)
        st = np.zeros(4, dtype=f64)
        rc = int(
            cfn(
                syms.ctypes.data,
                ctypes.cast(ex, ctypes.c_void_p),
                flat.ctypes.data,
                dummy.ctypes.data,
                dummy.ctypes.data,
                ws.ctypes.data,
                wb,
                50,
                1e-9,
                0.0,
                0.0,
                st.ctypes.data,
            )
        )
        assert rc == 0
        solved = layout.unpack(flat, {n_sym: n_len})
        np.testing.assert_allclose(solved["a"], np.full((n_len, 2), 2.0), atol=1e-7)
        np.testing.assert_allclose(solved["b"], np.full(3, -1.0), atol=1e-7)

    _, td1 = tree_flatten(np.zeros(1, dtype=f64))
    lay1 = FlatLayout.from_specs(td1, [HybridShape((1,))], [f64])
    sg = ScalarGraph()

    def sn(op: ScalarOp, args: tuple[object, ...]) -> int:
        sid = len(sg.nodes)
        sg.nodes.append(ScalarNode(sid, op, args, f64))
        return sid

    x = sn(ScalarOp.LOAD, ())
    c025, c05, c1, c3 = (
        sn(ScalarOp.CONST, (0.25,)),
        sn(ScalarOp.CONST, (0.5,)),
        sn(ScalarOp.CONST, (1.0,)),
        sn(ScalarOp.CONST, (3.0,)),
    )
    x2 = sn(ScalarOp.MUL, (x, x))
    x4 = sn(ScalarOp.MUL, (x2, x2))
    f_nc = sn(ScalarOp.SUB, (sn(ScalarOp.MUL, (c025, x4)), sn(ScalarOp.MUL, (c05, x2))))
    g_nc = sn(ScalarOp.SUB, (sn(ScalarOp.MUL, (x2, x)), x))
    fg_nc = KernelIR(
        "nc_fg",
        (),
        (BufferSpec("x", HybridShape((1,)), f64),),
        (BufferSpec("f", HybridShape(()), f64), BufferSpec("g", HybridShape((1,)), f64)),
        stages=(
            BatchLoop(
                0,
                (),
                loads=(ScalarLoad("x", (1,), f64, (x,)),),
                stores=(
                    DirectStore("f", (), (), f64, (f_nc,)),
                    DirectStore("g", (), (1,), f64, (g_nc,)),
                ),
                body=sg,
            ),
        ),
    )
    hsg = ScalarGraph()

    def hsn(op: ScalarOp, args: tuple[object, ...]) -> int:
        sid = len(hsg.nodes)
        hsg.nodes.append(ScalarNode(sid, op, args, f64))
        return sid

    hx, hv = hsn(ScalarOp.LOAD, ()), hsn(ScalarOp.LOAD, ())
    h3x2 = hsn(ScalarOp.MUL, (hsn(ScalarOp.CONST, (3.0,)), hsn(ScalarOp.MUL, (hx, hx))))
    h_val = hsn(ScalarOp.SUB, (h3x2, hsn(ScalarOp.CONST, (1.0,))))
    hv_o = hsn(ScalarOp.MUL, (h_val, hv))
    hvp_nc = KernelIR(
        "nc_hvp",
        (),
        (BufferSpec("x", HybridShape((1,)), f64), BufferSpec("v", HybridShape((1,)), f64)),
        (BufferSpec("hv", HybridShape((1,)), f64),),
        stages=(
            BatchLoop(
                0,
                (),
                loads=(ScalarLoad("x", (1,), f64, (hx,)), ScalarLoad("v", (1,), f64, (hv,))),
                stores=(DirectStore("hv", (), (1,), f64, (hv_o,)),),
                body=hsg,
            ),
        ),
    )
    nc_mod = emit_newton_cg_module(fg_nc, hvp_nc, lay1, entry_name="nc_saddle")
    nc_addr, _nc_h = compile_module_function(nc_mod, "nc_saddle", opt_level=3)
    nc_fn = ctypes.CFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
    )(nc_addr)
    x_nc = np.array([0.1], dtype=f64)
    wb_nc = newton_cg_workspace_bytes(fg_nc, hvp_nc, lay1, {})
    ws_nc = pool.acquire(wb_nc)
    st_nc = np.zeros(5, dtype=f64)
    rc_nc = int(
        nc_fn(
            np.zeros(1, dtype=np.int64).ctypes.data,
            ctypes.cast((ctypes.c_void_p * 1)(), ctypes.c_void_p),
            x_nc.ctypes.data,
            ws_nc.ctypes.data,
            wb_nc,
            50,
            10,
            1e-9,
            0.0,
            0.0,
            st_nc.ctypes.data,
        )
    )
    assert rc_nc == 0
    assert abs(abs(x_nc[0]) - 1.0) < 1e-7
    assert c1 >= 0 and c3 >= 0
