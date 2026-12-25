from __future__ import annotations

import ctypes

import numpy as np
import pytest

from vectro.compiler.ir.tensor_ir import (
    BatchPermutePayload,
    CholeskyPayload,
    ConcatInnerPayload,
    CondOutPayload,
    ConstPayload,
    CustomOp,
    DimSizePayload,
    ElementwisePayload,
    EnvArgPayload,
    GatherPayload,
    GatherWindowPayload,
    InputPayload,
    LuSolvePayload,
    MatmulPayload,
    OpaqueCallPayload,
    OpPayload,
    ReducePayload,
    ReshapeInnerPayload,
    ScalarOp,
    ScatterAdd2DPayload,
    ScatterAddPayload,
    TensorCondRegion,
    TensorGraph,
    TensorNode,
    TensorOp,
    TrsmPayload,
)
from vectro.compiler.passes import optimize_and_lower
from vectro.compiler.runtime.abi import CompiledKernel
from vectro.compiler.runtime.llvm import compile_kernel_llvm
from vectro.exceptions import VectroBoundsError, VectroCompileError, VectroError
from vectro.typing.shapes import HybridShape, SymDim


def _add(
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


@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_all_float_scalar_ops_and_dim_size(np_dt: type[np.floating]) -> None:
    b = SymDim("B")
    dt = np.dtype(np_dt)
    sh = HybridShape((b,))
    nodes: list[TensorNode] = []
    x = _add(nodes, TensorOp.INPUT, (), sh, dt, InputPayload("x", 0, 0))
    y = _add(nodes, TensorOp.INPUT, (), sh, dt, InputPayload("y", 1, 1))
    dim_n = _add(nodes, TensorOp.DIM_SIZE, (), HybridShape(()), dt, DimSizePayload(b))

    unary_ops = [
        ScalarOp.NEG,
        ScalarOp.ABS,
        ScalarOp.SIGN,
        ScalarOp.FLOOR,
        ScalarOp.CEIL,
        ScalarOp.SQRT,
        ScalarOp.EXP,
        ScalarOp.EXPM1,
        ScalarOp.LOG,
        ScalarOp.LOG1P,
        ScalarOp.SIN,
        ScalarOp.COS,
        ScalarOp.TAN,
        ScalarOp.ARCSIN,
        ScalarOp.ARCCOS,
        ScalarOp.ARCTAN,
        ScalarOp.TANH,
        ScalarOp.SINH,
        ScalarOp.COSH,
        ScalarOp.ASINH,
        ScalarOp.ACOSH,
        ScalarOp.ATANH,
    ]
    outs: list[int] = []
    for sop in unary_ops:
        src = y if sop == ScalarOp.ACOSH else x
        outs.append(_add(nodes, TensorOp.ELEMENTWISE, (src,), sh, dt, ElementwisePayload(sop)))

    binary_ops = [
        ScalarOp.ADD,
        ScalarOp.SUB,
        ScalarOp.MUL,
        ScalarOp.DIV,
        ScalarOp.POW,
        ScalarOp.FMOD,
        ScalarOp.MAX,
        ScalarOp.MIN,
        ScalarOp.HYPOT,
        ScalarOp.ATAN2,
    ]
    for sop in binary_ops:
        outs.append(_add(nodes, TensorOp.ELEMENTWISE, (x, y), sh, dt, ElementwisePayload(sop)))

    gt = _add(
        nodes,
        TensorOp.ELEMENTWISE,
        (x, y),
        sh,
        np.dtype(np.bool_),
        ElementwisePayload(ScalarOp.LT),
    )
    sel = _add(
        nodes, TensorOp.ELEMENTWISE, (gt, x, dim_n), sh, dt, ElementwisePayload(ScalarOp.SELECT)
    )
    outs.append(sel)

    kir = optimize_and_lower(TensorGraph(nodes=nodes), tuple(outs), name=f"ops_{dt.name}")
    kernel = compile_kernel_llvm(kir)
    assert isinstance(kernel, CompiledKernel)

    xv = np.array([0.2, 0.35, 0.5, 0.7], dtype=dt)
    yv = np.array([1.5, 2.2, 1.1, 3.0], dtype=dt)
    results = kernel.call([xv, yv], {b: 4})
    tol = 1e-5 if dt == np.dtype(np.float32) else 1e-12

    ref_unary = [
        -xv,
        np.abs(xv),
        np.sign(xv),
        np.floor(xv),
        np.ceil(xv),
        np.sqrt(xv),
        np.exp(xv),
        np.expm1(xv),
        np.log(xv),
        np.log1p(xv),
        np.sin(xv),
        np.cos(xv),
        np.tan(xv),
        np.arcsin(xv),
        np.arccos(xv),
        np.arctan(xv),
        np.tanh(xv),
        np.sinh(xv),
        np.cosh(xv),
        np.arcsinh(xv),
        np.arccosh(yv),
        np.arctanh(xv),
    ]
    ref_binary = [
        xv + yv,
        xv - yv,
        xv * yv,
        xv / yv,
        np.power(xv, yv),
        np.fmod(xv, yv),
        np.maximum(xv, yv),
        np.minimum(xv, yv),
        np.hypot(xv, yv),
        np.arctan2(xv, yv),
    ]
    for got, exp in zip(results, [*ref_unary, *ref_binary, np.where(xv < yv, xv, dt.type(4.0))]):
        np.testing.assert_allclose(got, exp, rtol=tol, atol=tol)


def test_short_circuit_cond_and_opaque_c_callbacks() -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    bo = np.dtype(np.bool_)
    sh = HybridShape((b,))

    true_hits = [0]
    false_hits = [0]

    @ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)
    def true_cb(val: float) -> float:
        true_hits[0] += 1
        return val * 10.0

    @ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)
    def false_cb(val: float) -> float:
        false_hits[0] += 1
        return val - 5.0

    op_t = CustomOp(
        "t_cb",
        (sh,),
        (f64,),
        (sh,),
        (f64,),
        lambda x: x * 10.0,
        c_fwd_addr=ctypes.cast(true_cb, ctypes.c_void_p).value or 0,
    )
    op_f = CustomOp(
        "f_cb",
        (sh,),
        (f64,),
        (sh,),
        (f64,),
        lambda x: x - 5.0,
        c_fwd_addr=ctypes.cast(false_cb, ctypes.c_void_p).value or 0,
    )

    t_nodes: list[TensorNode] = []
    te = _add(t_nodes, TensorOp.ENV_ARG, (), sh, f64, EnvArgPayload(0))
    to = _add(t_nodes, TensorOp.OPAQUE_CALL, (te,), sh, f64, OpaqueCallPayload(op_t, 1, 0))
    f_nodes: list[TensorNode] = []
    fe = _add(f_nodes, TensorOp.ENV_ARG, (), sh, f64, EnvArgPayload(0))
    fo = _add(f_nodes, TensorOp.OPAQUE_CALL, (fe,), sh, f64, OpaqueCallPayload(op_f, 2, 0))

    nodes: list[TensorNode] = []
    p = _add(nodes, TensorOp.INPUT, (), sh, bo, InputPayload("p", 0, 0))
    x = _add(nodes, TensorOp.INPUT, (), sh, f64, InputPayload("x", 1, 1))
    out = _add(nodes, TensorOp.COND_OUT, (), sh, f64, CondOutPayload(0, 0))
    reg = TensorCondRegion(0, p, (x,), TensorGraph(t_nodes), TensorGraph(f_nodes), (to,), (fo,))

    kir = optimize_and_lower(TensorGraph(nodes=nodes, regions=[reg]), (out,), name="short_cond")
    kernel = compile_kernel_llvm(kir)

    pv = np.array([True, True, False, True, False], dtype=np.bool_)
    xv = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    (res,) = kernel.call([pv, xv], {b: 5})
    np.testing.assert_allclose(res, np.array([10.0, 20.0, -2.0, 40.0, 0.0]))
    assert true_hits[0] == 3
    assert false_hits[0] == 2

    bad_op = CustomOp("no_c", (sh,), (f64,), (sh,), (f64,), lambda v: v, c_fwd_addr=0)
    bn: list[TensorNode] = []
    bx = _add(bn, TensorOp.INPUT, (), sh, f64, InputPayload("x", 0, 0))
    bo_n = _add(bn, TensorOp.OPAQUE_CALL, (bx,), sh, f64, OpaqueCallPayload(bad_op, 1, 0))
    bkir = optimize_and_lower(TensorGraph(nodes=bn), (bo_n,), name="no_c_addr")
    with pytest.raises(VectroCompileError):
        compile_kernel_llvm(bkir)


def test_multi_output_vector_opaque_called_once_per_item() -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    sh = HybridShape((b, 2))
    calls = [0]

    @ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))
    def vec_cb(ins: ctypes.Array[ctypes.c_void_p], outs: ctypes.Array[ctypes.c_void_p]) -> None:
        calls[0] += 1
        in0 = ctypes.cast(ins[0], ctypes.POINTER(ctypes.c_double))
        out0 = ctypes.cast(outs[0], ctypes.POINTER(ctypes.c_double))
        out1 = ctypes.cast(outs[1], ctypes.POINTER(ctypes.c_double))
        out0[0] = in0[0] + in0[1]
        out0[1] = in0[0] - in0[1]
        out1[0] = in0[0] * in0[1]

    op = CustomOp(
        "vec_pair",
        (sh,),
        (f64,),
        (sh, HybridShape((b,))),
        (f64, f64),
        lambda v: (v, v[:, 0]),
        c_fwd_addr=ctypes.cast(vec_cb, ctypes.c_void_p).value or 0,
    )
    nodes: list[TensorNode] = []
    x = _add(nodes, TensorOp.INPUT, (), sh, f64, InputPayload("x", 0, 0))
    o0 = _add(nodes, TensorOp.OPAQUE_CALL, (x,), sh, f64, OpaqueCallPayload(op, 7, 0))
    o1 = _add(
        nodes, TensorOp.OPAQUE_CALL, (x,), HybridShape((b,)), f64, OpaqueCallPayload(op, 7, 1)
    )
    kir = optimize_and_lower(TensorGraph(nodes=nodes), (o0, o1), name="vec_opaque")
    kernel = compile_kernel_llvm(kir)
    xv = np.array([[3.0, 2.0], [5.0, -1.0], [4.0, 4.0]], dtype=np.float64)
    r0, r1 = kernel.call([xv], {b: 3})
    assert calls[0] == 3
    np.testing.assert_allclose(r0, np.array([[5.0, 1.0], [4.0, 6.0], [8.0, 0.0]]))
    np.testing.assert_allclose(r1, np.array([6.0, -5.0, 16.0]))


@pytest.mark.parametrize("n_mat", [4, 6, 12])
def test_small_linalg_stages_matmul_cholesky_trsm_lu_solve(n_mat: int) -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    mat_sh = HybridShape((b, n_mat, n_mat))
    rhs_sh = HybridShape((b, n_mat, 2))
    vec_sh = HybridShape((b, n_mat))

    nodes: list[TensorNode] = []
    a_spd = _add(nodes, TensorOp.INPUT, (), mat_sh, f64, InputPayload("a_spd", 0, 0))
    a_gen = _add(nodes, TensorOp.INPUT, (), mat_sh, f64, InputPayload("a_gen", 1, 1))
    rhs_m = _add(nodes, TensorOp.INPUT, (), rhs_sh, f64, InputPayload("rhs_m", 2, 2))
    rhs_v = _add(nodes, TensorOp.INPUT, (), vec_sh, f64, InputPayload("rhs_v", 3, 3))

    mm = _add(nodes, TensorOp.MATMUL, (a_spd, rhs_m), rhs_sh, f64, MatmulPayload())
    mv = _add(nodes, TensorOp.MATMUL, (a_spd, rhs_v), vec_sh, f64, MatmulPayload())
    chol = _add(nodes, TensorOp.CHOLESKY, (a_spd,), mat_sh, f64, CholeskyPayload())
    y_tr = _add(
        nodes, TensorOp.TRSM, (chol, rhs_m), rhs_sh, f64, TrsmPayload(lower=True, trans=False)
    )
    x_tr = _add(
        nodes, TensorOp.TRSM, (chol, y_tr), rhs_sh, f64, TrsmPayload(lower=True, trans=True)
    )
    lu_m = _add(nodes, TensorOp.LU_SOLVE, (a_gen, rhs_m), rhs_sh, f64, LuSolvePayload())
    lu_v = _add(nodes, TensorOp.LU_SOLVE, (a_gen, rhs_v), vec_sh, f64, LuSolvePayload())

    kir = optimize_and_lower(
        TensorGraph(nodes=nodes), (mm, mv, chol, x_tr, lu_m, lu_v), name=f"la_{n_mat}"
    )
    kernel = compile_kernel_llvm(kir)

    rng = np.random.default_rng(100 + n_mat)
    for batch in (0, 1, 8):
        raw = rng.standard_normal((batch, n_mat, n_mat))
        spd = np.einsum("bij,bkj->bik", raw, raw) + np.eye(n_mat)[None, :, :] * 2.0
        gen = rng.standard_normal((batch, n_mat, n_mat))
        if batch > 0:
            gen[0, 0, 0] = 0.0
            gen[0, 1, 0] = 3.0
        rm = rng.standard_normal((batch, n_mat, 2))
        rv = rng.standard_normal((batch, n_mat))
        o_mm, o_mv, o_ch, o_tr, o_lum, o_luv = kernel.call([spd, gen, rm, rv], {b: batch})
        if batch == 0:
            assert o_mm.shape == (0, n_mat, 2)
            assert o_ch.shape == (0, n_mat, n_mat)
            continue
        np.testing.assert_allclose(o_mm, spd @ rm, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(o_mv, np.einsum("bij,bj->bi", spd, rv), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(o_ch, np.linalg.cholesky(spd), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(o_tr, np.linalg.solve(spd, rm), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(o_lum, np.linalg.solve(gen, rm), rtol=1e-10, atol=1e-10)
        exp_luv = np.linalg.solve(gen, rv[..., None])[..., 0]
        np.testing.assert_allclose(o_luv, exp_luv, rtol=1e-10, atol=1e-10)

    bad_spd = -np.eye(n_mat)[None, :, :]
    with pytest.raises(VectroError):
        kernel.call(
            [bad_spd, np.eye(n_mat)[None, :, :], np.ones((1, n_mat, 2)), np.ones((1, n_mat))],
            {b: 1},
        )


def test_zero_recompilation_b_0_1_16_1024_and_reductions_and_permute() -> None:
    b, t = SymDim("B"), SymDim("T")
    f64 = np.dtype(np.float64)
    nodes: list[TensorNode] = []
    x = _add(nodes, TensorOp.INPUT, (), HybridShape((b, t, 3)), f64, InputPayload("x", 0, 0))
    perm = _add(
        nodes,
        TensorOp.BATCH_PERMUTE,
        (x,),
        HybridShape((t, b, 3)),
        f64,
        BatchPermutePayload((1, 0)),
    )
    lse = _add(
        nodes,
        TensorOp.INNER_LOGSUMEXP,
        (x,),
        HybridShape((b, t)),
        f64,
        ReducePayload((2,), False, 2),
    )
    rsum = _add(
        nodes,
        TensorOp.BATCH_REDUCE_SUM,
        (x,),
        HybridShape((3,)),
        f64,
        ReducePayload((0, 1), False, 2),
    )
    rmax = _add(
        nodes,
        TensorOp.BATCH_REDUCE_MAX,
        (x,),
        HybridShape((3,)),
        f64,
        ReducePayload((0, 1), False, 2),
    )
    rmin = _add(
        nodes,
        TensorOp.BATCH_REDUCE_MIN,
        (x,),
        HybridShape((3,)),
        f64,
        ReducePayload((0, 1), False, 2),
    )
    cat = _add(
        nodes,
        TensorOp.CONCAT_INNER,
        (x, x),
        HybridShape((b, t, 6)),
        f64,
        ConcatInnerPayload(2, False),
    )
    kir = optimize_and_lower(
        TensorGraph(nodes=nodes), (perm, lse, rsum, rmax, rmin, cat), name="poly_batch"
    )
    kernel = compile_kernel_llvm(kir)

    rng = np.random.default_rng(42)
    for batch in (0, 1, 16, 1024):
        xv = rng.standard_normal((batch, 2, 3)) + 500.0
        o_p, o_lse, o_sum, o_max, o_min, o_cat = kernel.call([xv], {b: batch, t: 2})
        assert o_p.shape == (2, batch, 3)
        assert o_cat.shape == (batch, 2, 6)
        if batch == 0:
            np.testing.assert_array_equal(o_sum, np.zeros(3))
            assert np.all(o_max == -np.inf)
            assert np.all(o_min == np.inf)
        else:
            np.testing.assert_allclose(o_p, np.transpose(xv, (1, 0, 2)))
            mx = np.max(xv, axis=2)
            exp_lse = mx + np.log(np.sum(np.exp(xv - mx[:, :, None]), axis=2))
            np.testing.assert_allclose(o_lse, exp_lse, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(o_sum, np.sum(xv, axis=(0, 1)), rtol=1e-10)
            np.testing.assert_allclose(o_max, np.max(xv, axis=(0, 1)))
            np.testing.assert_allclose(o_min, np.min(xv, axis=(0, 1)))
            np.testing.assert_allclose(o_cat, np.concatenate([xv, xv], axis=2))


def test_sparse_block_accum_nonzero_scatter_and_bounds_errors() -> None:
    n, e = SymDim("N"), SymDim("E")
    f64 = np.dtype(np.float64)
    i32 = np.dtype(np.int32)
    nodes: list[TensorNode] = []
    init_g = _add(nodes, TensorOp.INPUT, (), HybridShape((n, 2)), f64, InputPayload("init_g", 0, 0))
    ri = _add(nodes, TensorOp.INPUT, (), HybridShape((e,)), i32, InputPayload("ri", 1, 1))
    ci = _add(nodes, TensorOp.INPUT, (), HybridShape((e,)), i32, InputPayload("ci", 2, 2))
    vg = _add(nodes, TensorOp.INPUT, (), HybridShape((e, 2)), f64, InputPayload("vg", 3, 3))
    vh = _add(nodes, TensorOp.INPUT, (), HybridShape((e, 2, 2)), f64, InputPayload("vh", 4, 4))

    sc1 = _add(
        nodes, TensorOp.SCATTER_ADD, (init_g, ri, vg), HybridShape((n, 2)), f64, ScatterAddPayload()
    )
    h_zero = _add(nodes, TensorOp.CONST, (), HybridShape((n, n, 2, 2)), f64, ConstPayload(fill=0.0))
    h_acc = _add(
        nodes,
        TensorOp.SCATTER_ADD_2D,
        (h_zero, ri, ci, vh),
        HybridShape((n, n, 2, 2)),
        f64,
        ScatterAdd2DPayload(),
    )
    g_tbl = _add(nodes, TensorOp.GATHER, (sc1, ci), HybridShape((e, 2)), f64, GatherPayload())

    kir = optimize_and_lower(TensorGraph(nodes=nodes), (sc1, h_acc, g_tbl), name="sparse_bounds")
    kernel = compile_kernel_llvm(kir)

    ig = np.ones((4, 2), dtype=np.float64) * 10.0
    r_arr = np.array([0, 2, 0, 3], dtype=np.int32)
    c_arr = np.array([1, 2, 1, 0], dtype=np.int32)
    vg_arr = np.arange(8, dtype=np.float64).reshape(4, 2)
    vh_arr = np.arange(16, dtype=np.float64).reshape(4, 2, 2)

    o_sc, o_h, o_g = kernel.call([ig, r_arr, c_arr, vg_arr, vh_arr], {n: 4, e: 4})
    exp_sc = ig.copy()
    np.add.at(exp_sc, r_arr, vg_arr)
    exp_h = np.zeros((4, 4, 2, 2), dtype=np.float64)
    for k in range(4):
        exp_h[r_arr[k], c_arr[k]] += vh_arr[k]
    np.testing.assert_allclose(o_sc, exp_sc)
    np.testing.assert_allclose(o_h, exp_h)
    np.testing.assert_allclose(o_g, exp_sc[c_arr])

    with pytest.raises(VectroBoundsError):
        bad_r = np.array([-1, 0, 0, 0], dtype=np.int32)
        kernel.call([ig, bad_r, c_arr, vg_arr, vh_arr], {n: 4, e: 4})
    with pytest.raises(VectroBoundsError):
        bad_c = np.array([0, 4, 0, 0], dtype=np.int32)
        kernel.call([ig, r_arr, bad_c, vg_arr, vh_arr], {n: 4, e: 4})

    wn: list[TensorNode] = []
    wtbl = _add(wn, TensorOp.INPUT, (), HybridShape((n, 2)), f64, InputPayload("wtbl", 0, 0))
    wbase = _add(wn, TensorOp.INPUT, (), HybridShape((e,)), i32, InputPayload("wbase", 1, 1))
    wg = _add(
        wn,
        TensorOp.GATHER_WINDOW,
        (wtbl, wbase),
        HybridShape((e, 4, 2)),
        f64,
        GatherWindowPayload(width=4, offset=-1),
    )
    wkern = compile_kernel_llvm(optimize_and_lower(TensorGraph(nodes=wn), (wg,), name="w_bnd"))
    with pytest.raises(VectroBoundsError):
        wkern.call([np.zeros((5, 2)), np.array([0], dtype=np.int32)], {n: 5, e: 1})
    with pytest.raises(VectroBoundsError):
        wkern.call([np.zeros((5, 2)), np.array([3], dtype=np.int32)], {n: 5, e: 1})
    tbl_ok = np.arange(10, dtype=np.float64).reshape(5, 2)
    (ok_w,) = wkern.call([tbl_ok, np.array([1, 2], dtype=np.int32)], {n: 5, e: 2})
    assert ok_w.shape == (2, 4, 2)


def test_pairwise_hybrid_broadcasting() -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    nodes: list[TensorNode] = []
    p = _add(nodes, TensorOp.INPUT, (), HybridShape((b, 3)), f64, InputPayload("p", 0, 0))
    p_row = _add(
        nodes, TensorOp.RESHAPE_INNER, (p,), HybridShape((b, 1, 3)), f64, ReshapeInnerPayload()
    )
    diff = _add(
        nodes,
        TensorOp.ELEMENTWISE,
        (p_row, p),
        HybridShape((b, b, 3)),
        f64,
        ElementwisePayload(ScalarOp.SUB),
    )
    sq = _add(
        nodes,
        TensorOp.ELEMENTWISE,
        (diff, diff),
        HybridShape((b, b, 3)),
        f64,
        ElementwisePayload(ScalarOp.MUL),
    )
    dist2 = _add(
        nodes,
        TensorOp.INNER_REDUCE_SUM,
        (sq,),
        HybridShape((b, b)),
        f64,
        ReducePayload((2,), False, 2),
    )
    kir = optimize_and_lower(TensorGraph(nodes=nodes), (dist2,), name="pairwise_d2")
    assert len(kir.workspaces) == 0
    kernel = compile_kernel_llvm(kir)
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 2.0], [3.0, 0.0, 4.0]], dtype=np.float64)
    (d2,) = kernel.call([pts], {b: 3})
    exp = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
    np.testing.assert_allclose(d2, exp)


def test_int_bool_casts_inner_reductions_all_trsm_and_nested_cond() -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    f32 = np.dtype(np.float32)
    i64 = np.dtype(np.int64)
    i32 = np.dtype(np.int32)
    bo = np.dtype(np.bool_)

    sh3 = HybridShape((b, 3))
    nodes: list[TensorNode] = []
    xi = _add(nodes, TensorOp.INPUT, (), sh3, i32, InputPayload("xi", 0, 0))
    yi = _add(nodes, TensorOp.INPUT, (), sh3, i32, InputPayload("yi", 1, 1))
    x64 = _add(nodes, TensorOp.ELEMENTWISE, (xi,), sh3, i64, ElementwisePayload(ScalarOp.CAST))
    xf32 = _add(nodes, TensorOp.ELEMENTWISE, (x64,), sh3, f32, ElementwisePayload(ScalarOp.CAST))
    xf64 = _add(nodes, TensorOp.ELEMENTWISE, (xf32,), sh3, f64, ElementwisePayload(ScalarOp.CAST))
    gt = _add(nodes, TensorOp.ELEMENTWISE, (xi, yi), sh3, bo, ElementwisePayload(ScalarOp.GT))
    eq = _add(nodes, TensorOp.ELEMENTWISE, (xi, yi), sh3, bo, ElementwisePayload(ScalarOp.EQ))
    ge = _add(nodes, TensorOp.ELEMENTWISE, (gt, eq), sh3, bo, ElementwisePayload(ScalarOp.OR))
    not_ge = _add(nodes, TensorOp.ELEMENTWISE, (ge,), sh3, bo, ElementwisePayload(ScalarOp.NOT))
    b_as_f = _add(
        nodes, TensorOp.ELEMENTWISE, (not_ge,), sh3, f64, ElementwisePayload(ScalarOp.CAST)
    )
    ir_max = _add(
        nodes,
        TensorOp.INNER_REDUCE_MAX,
        (xf64,),
        HybridShape((b,)),
        f64,
        ReducePayload((1,), False, 1),
    )
    ir_min = _add(
        nodes,
        TensorOp.INNER_REDUCE_MIN,
        (xf64,),
        HybridShape((b,)),
        f64,
        ReducePayload((1,), False, 1),
    )
    kir = optimize_and_lower(
        TensorGraph(nodes=nodes), (b_as_f, ir_max, ir_min, not_ge), name="casts_and_bools"
    )
    kernel = compile_kernel_llvm(kir)
    xa = np.array([[-3, 2, 5], [4, 4, -1]], dtype=np.int32)
    ya = np.array([[0, 2, 1], [5, 3, -1]], dtype=np.int32)
    bf, mx, mn, ng = kernel.call([xa, ya], {b: 2})
    exp_ng = ~(xa >= ya)
    np.testing.assert_array_equal(ng, exp_ng)
    np.testing.assert_allclose(bf, exp_ng.astype(np.float64))
    np.testing.assert_allclose(mx, np.max(xa.astype(np.float64), axis=1))
    np.testing.assert_allclose(mn, np.min(xa.astype(np.float64), axis=1))

    tn: list[TensorNode] = []
    u_mat = _add(tn, TensorOp.INPUT, (), HybridShape((b, 4, 4)), f64, InputPayload("u", 0, 0))
    rhs = _add(tn, TensorOp.INPUT, (), HybridShape((b, 4, 2)), f64, InputPayload("rhs", 1, 1))
    s_u = _add(
        tn, TensorOp.TRSM, (u_mat, rhs), HybridShape((b, 4, 2)), f64, TrsmPayload(False, False)
    )
    s_ut = _add(
        tn, TensorOp.TRSM, (u_mat, rhs), HybridShape((b, 4, 2)), f64, TrsmPayload(False, True)
    )
    tkern = compile_kernel_llvm(
        optimize_and_lower(TensorGraph(nodes=tn), (s_u, s_ut), name="trsm_upper")
    )
    u_val = np.triu(np.arange(1, 17, dtype=np.float64).reshape(4, 4) + np.eye(4) * 5.0)[None]
    r_val = np.arange(8, dtype=np.float64).reshape(1, 4, 2)
    ou, out_t = tkern.call([u_val, r_val], {b: 1})
    np.testing.assert_allclose(ou, np.linalg.solve(u_val, r_val), rtol=1e-12)
    exp_ut = np.linalg.solve(np.transpose(u_val, (0, 2, 1)), r_val)
    np.testing.assert_allclose(out_t, exp_ut, rtol=1e-12)

    sh = HybridShape((b,))
    it_nodes: list[TensorNode] = []
    ite = _add(it_nodes, TensorOp.ENV_ARG, (), sh, f64, EnvArgPayload(0))
    it_o = _add(
        it_nodes,
        TensorOp.ELEMENTWISE,
        (ite, _add(it_nodes, TensorOp.CONST, (), HybridShape(()), f64, ConstPayload(fill=100.0))),
        sh,
        f64,
        ElementwisePayload(ScalarOp.ADD),
    )
    if_nodes: list[TensorNode] = []
    ife = _add(if_nodes, TensorOp.ENV_ARG, (), sh, f64, EnvArgPayload(0))
    if_o = _add(
        if_nodes,
        TensorOp.ELEMENTWISE,
        (ife, _add(if_nodes, TensorOp.CONST, (), HybridShape(()), f64, ConstPayload(fill=10.0))),
        sh,
        f64,
        ElementwisePayload(ScalarOp.ADD),
    )

    ot_nodes: list[TensorNode] = []
    op2 = _add(ot_nodes, TensorOp.ENV_ARG, (), sh, bo, EnvArgPayload(0))
    ox = _add(ot_nodes, TensorOp.ENV_ARG, (), sh, f64, EnvArgPayload(1))
    ot_o = _add(ot_nodes, TensorOp.COND_OUT, (), sh, f64, CondOutPayload(0, 0))
    inner_reg = TensorCondRegion(
        0, op2, (ox,), TensorGraph(it_nodes), TensorGraph(if_nodes), (it_o,), (if_o,)
    )

    of_nodes: list[TensorNode] = []
    ofx = _add(of_nodes, TensorOp.ENV_ARG, (), sh, f64, EnvArgPayload(1))
    of_o = _add(of_nodes, TensorOp.ELEMENTWISE, (ofx,), sh, f64, ElementwisePayload(ScalarOp.NEG))

    rn: list[TensorNode] = []
    p1 = _add(rn, TensorOp.INPUT, (), sh, bo, InputPayload("p1", 0, 0))
    p2 = _add(rn, TensorOp.INPUT, (), sh, bo, InputPayload("p2", 1, 1))
    rx = _add(rn, TensorOp.INPUT, (), sh, f64, InputPayload("x", 2, 2))
    rout = _add(rn, TensorOp.COND_OUT, (), sh, f64, CondOutPayload(0, 0))
    outer_reg = TensorCondRegion(
        0,
        p1,
        (p2, rx),
        TensorGraph(ot_nodes, [inner_reg]),
        TensorGraph(of_nodes),
        (ot_o,),
        (of_o,),
    )
    nkern = compile_kernel_llvm(
        optimize_and_lower(TensorGraph(rn, [outer_reg]), (rout,), name="nested_cond")
    )
    p1v = np.array([True, True, False], dtype=np.bool_)
    p2v = np.array([True, False, True], dtype=np.bool_)
    xv = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    (nres,) = nkern.call([p1v, p2v, xv], {b: 3})
    np.testing.assert_allclose(nres, np.array([101.0, 12.0, -3.0]))
