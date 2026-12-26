from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import pdgc as pg
from pdgc.compiler.ir.kernel_ir import (
    BatchLoop,
    BufferSpec,
    CSCSparseAccum,
    DirectLoad,
    DirectStore,
    KernelIR,
    ScalarGraph,
    ScalarNode,
)
from pdgc.compiler.ir.tensor_ir import (
    AffineScatterAddPayload,
    AffineSlicePayload,
    BatchPermutePayload,
    CholeskyPayload,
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
    ScalarOp,
    ScatterAdd2DPayload,
    ScatterAddPayload,
    ScatterAddWindowPayload,
    TensorCondRegion,
    TensorGraph,
    TensorNode,
    TensorOp,
    TrsmPayload,
)
from pdgc.compiler.passes import optimize_and_lower
from pdgc.compiler.runtime.abi import CompiledKernel
from pdgc.compiler.runtime.cuda import (
    CUDAKernel,
    DeviceArray,
    compile_kernel_cuda,
    cuda_available,
    is_device_array,
)
from pdgc.compiler.runtime.llvm import compile_kernel_llvm
from pdgc.exceptions import (
    PDGCBoundsError,
    PDGCCompileError,
    PDGCError,
    PDGCShapeError,
    PDGCTypeError,
)
from pdgc.frontend.tracer.trace import trace_function
from pdgc.typing.shapes import HybridShape, SymDim


class _ExternalCUDAWrapper:
    def __init__(self, backing: DeviceArray, *, read_only: bool = False) -> None:
        self._backing = backing
        self._read_only = read_only

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        return {
            "shape": self._backing.shape,
            "typestr": self._backing.dtype.str,
            "data": (self._backing.ptr, self._read_only),
            "version": 3,
            "strides": None,
        }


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


def _tol(dtype: np.dtype) -> float:
    return 1e-11 if dtype == np.dtype(np.float64) else 1e-4


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_elementwise_transcendentals_cond_and_protocol(np_dt: type[np.floating]) -> None:
    b = SymDim("B")
    dt = np.dtype(np_dt)
    bo = np.dtype(np.bool_)
    sh = HybridShape((b,))

    t_nodes: list[TensorNode] = []
    te_x = _add(t_nodes, TensorOp.ENV_ARG, (), sh, dt, EnvArgPayload(0))
    te_y = _add(t_nodes, TensorOp.ENV_ARG, (), sh, dt, EnvArgPayload(1))
    t_sin = _add(t_nodes, TensorOp.ELEMENTWISE, (te_x,), sh, dt, ElementwisePayload(ScalarOp.SIN))
    t_cos = _add(t_nodes, TensorOp.ELEMENTWISE, (te_y,), sh, dt, ElementwisePayload(ScalarOp.COS))
    t_out = _add(
        t_nodes, TensorOp.ELEMENTWISE, (t_sin, t_cos), sh, dt, ElementwisePayload(ScalarOp.ADD)
    )

    f_nodes: list[TensorNode] = []
    fe_x = _add(f_nodes, TensorOp.ENV_ARG, (), sh, dt, EnvArgPayload(0))
    fe_y = _add(f_nodes, TensorOp.ENV_ARG, (), sh, dt, EnvArgPayload(1))
    f_exp = _add(f_nodes, TensorOp.ELEMENTWISE, (fe_x,), sh, dt, ElementwisePayload(ScalarOp.EXP))
    f_log = _add(f_nodes, TensorOp.ELEMENTWISE, (fe_y,), sh, dt, ElementwisePayload(ScalarOp.LOG))
    f_out = _add(
        f_nodes, TensorOp.ELEMENTWISE, (f_exp, f_log), sh, dt, ElementwisePayload(ScalarOp.SUB)
    )

    nodes: list[TensorNode] = []
    x = _add(nodes, TensorOp.INPUT, (), sh, dt, InputPayload("x", 0, 0))
    y = _add(nodes, TensorOp.INPUT, (), sh, dt, InputPayload("y", 1, 1))
    p = _add(nodes, TensorOp.INPUT, (), sh, bo, InputPayload("p", 2, 2))
    dim_n = _add(nodes, TensorOp.DIM_SIZE, (), HybridShape(()), dt, DimSizePayload(b))
    c_out = _add(nodes, TensorOp.COND_OUT, (), sh, dt, CondOutPayload(0, 0))
    reg = TensorCondRegion(
        0, p, (x, y), TensorGraph(t_nodes), TensorGraph(f_nodes), (t_out,), (f_out,)
    )

    a2 = _add(nodes, TensorOp.ELEMENTWISE, (x, y), sh, dt, ElementwisePayload(ScalarOp.ATAN2))
    hy = _add(nodes, TensorOp.ELEMENTWISE, (x, y), sh, dt, ElementwisePayload(ScalarOp.HYPOT))
    pw = _add(nodes, TensorOp.ELEMENTWISE, (y, x), sh, dt, ElementwisePayload(ScalarOp.POW))
    fm = _add(nodes, TensorOp.ELEMENTWISE, (y, x), sh, dt, ElementwisePayload(ScalarOp.FMOD))
    th = _add(nodes, TensorOp.ELEMENTWISE, (x,), sh, dt, ElementwisePayload(ScalarOp.TANH))
    sc = _add(nodes, TensorOp.ELEMENTWISE, (c_out, dim_n), sh, dt, ElementwisePayload(ScalarOp.ADD))

    kir = optimize_and_lower(
        TensorGraph(nodes=nodes, regions=[reg]), (sc, a2, hy, pw, fm, th), name=f"elem_{dt.name}"
    )
    cpu_k = compile_kernel_llvm(kir)
    gpu_k = compile_kernel_cuda(kir)

    assert isinstance(gpu_k, CUDAKernel)
    assert isinstance(gpu_k, CompiledKernel)
    assert gpu_k.name == kir.name
    assert gpu_k.kernel_ir is kir
    assert gpu_k.fn_address == 0
    assert gpu_k.llvm_ir == gpu_k.ptx
    assert ".visible .entry" in gpu_k.ptx

    rng = np.random.default_rng(11)
    for batch in (0, 1, 19, 300):
        xv = rng.uniform(0.2, 1.5, size=(batch,)).astype(dt)
        yv = rng.uniform(0.5, 3.0, size=(batch,)).astype(dt)
        pv = (rng.random(size=(batch,)) > 0.5).astype(np.bool_)
        ref = cpu_k.call([xv, yv, pv], {b: batch})
        got = gpu_k.call([xv, yv, pv], {b: batch})
        for g, r in zip(got, ref):
            assert g.dtype == dt and g.shape == r.shape
            if batch > 0:
                np.testing.assert_allclose(g, r, rtol=_tol(dt), atol=_tol(dt))


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_gather_scatter_window_and_bounds_errors(np_dt: type[np.floating]) -> None:
    n, e = SymDim("N"), SymDim("E")
    dt = np.dtype(np_dt)
    i32, i64 = np.dtype(np.int32), np.dtype(np.int64)

    nodes: list[TensorNode] = []
    init_g = _add(nodes, TensorOp.INPUT, (), HybridShape((n, 2)), dt, InputPayload("init_g", 0, 0))
    idx = _add(nodes, TensorOp.INPUT, (), HybridShape((e,)), i32, InputPayload("idx", 1, 1))
    base = _add(nodes, TensorOp.INPUT, (), HybridShape((e,)), i64, InputPayload("base", 2, 2))
    vals = _add(nodes, TensorOp.INPUT, (), HybridShape((e, 2)), dt, InputPayload("vals", 3, 3))
    wvals = _add(
        nodes, TensorOp.INPUT, (), HybridShape((e, 3, 2)), dt, InputPayload("wvals", 4, 4)
    )

    sc_nz = _add(
        nodes,
        TensorOp.SCATTER_ADD,
        (init_g, idx, vals),
        HybridShape((n, 2)),
        dt,
        ScatterAddPayload(),
    )
    z_tbl = _add(nodes, TensorOp.CONST, (), HybridShape((n, 2)), dt, ConstPayload(fill=0.0))
    sc_win = _add(
        nodes,
        TensorOp.SCATTER_ADD_WINDOW,
        (z_tbl, base, wvals),
        HybridShape((n, 2)),
        dt,
        ScatterAddWindowPayload(width=3, offset=-1),
    )
    g_tbl = _add(nodes, TensorOp.GATHER, (sc_nz, idx), HybridShape((e, 2)), dt, GatherPayload())
    g_win = _add(
        nodes,
        TensorOp.GATHER_WINDOW,
        (sc_win, base),
        HybridShape((e, 3, 2)),
        dt,
        GatherWindowPayload(width=3, offset=-1),
    )

    kir = optimize_and_lower(
        TensorGraph(nodes=nodes), (sc_nz, sc_win, g_tbl, g_win), name=f"gsc_{dt.name}"
    )
    cpu_k = compile_kernel_llvm(kir)
    gpu_k = compile_kernel_cuda(kir)

    rng = np.random.default_rng(23)
    for n_sz, e_sz in ((8, 0), (8, 32), (16, 128)):
        ig = rng.standard_normal((n_sz, 2)).astype(dt)
        ia = rng.integers(0, n_sz, size=(e_sz,), dtype=np.int32)
        ba = rng.integers(1, n_sz - 1, size=(e_sz,), dtype=np.int64)
        va = rng.standard_normal((e_sz, 2)).astype(dt)
        wva = rng.standard_normal((e_sz, 3, 2)).astype(dt)
        ref = cpu_k.call([ig, ia, ba, va, wva], {n: n_sz, e: e_sz})
        got = gpu_k.call([ig, ia, ba, va, wva], {n: n_sz, e: e_sz})
        for g, r in zip(got, ref):
            np.testing.assert_allclose(g, r, rtol=_tol(dt), atol=_tol(dt))

    ig = np.ones((6, 2), dtype=dt)
    ok_i = np.array([0, 2, 5], dtype=np.int32)
    ok_b = np.array([1, 2, 4], dtype=np.int64)
    va = np.ones((3, 2), dtype=dt)
    wva = np.ones((3, 3, 2), dtype=dt)

    with pytest.raises(PDGCBoundsError):
        gpu_k.call([ig, np.array([-1, 0, 1], dtype=np.int32), ok_b, va, wva], {n: 6, e: 3})
    with pytest.raises(PDGCBoundsError):
        gpu_k.call([ig, np.array([0, 6, 1], dtype=np.int32), ok_b, va, wva], {n: 6, e: 3})
    with pytest.raises(PDGCBoundsError):
        gpu_k.call([ig, ok_i, np.array([0, 2, 3], dtype=np.int64), va, wva], {n: 6, e: 3})
    with pytest.raises(PDGCBoundsError):
        gpu_k.call([ig, ok_i, np.array([1, 2, 5], dtype=np.int64), va, wva], {n: 6, e: 3})
    with pytest.raises(PDGCBoundsError):
        gpu_k.call(
            [
                np.empty((0, 2), dtype=dt),
                np.array([0], dtype=np.int32),
                np.array([0], dtype=np.int64),
                np.ones((1, 2), dtype=dt),
                np.ones((1, 3, 2), dtype=dt),
            ],
            {n: 0, e: 1},
        )

    got_after = gpu_k.call([ig, ok_i, ok_b, va, wva], {n: 6, e: 3})
    ref_after = cpu_k.call([ig, ok_i, ok_b, va, wva], {n: 6, e: 3})
    for g, r in zip(got_after, ref_after):
        np.testing.assert_allclose(g, r, rtol=_tol(dt), atol=_tol(dt))


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_reduce_store_nan_direct_accum_and_logsumexp(np_dt: type[np.floating]) -> None:
    b, t = SymDim("B"), SymDim("T")
    dt = np.dtype(np_dt)
    nodes: list[TensorNode] = []
    x = _add(nodes, TensorOp.INPUT, (), HybridShape((b, t, 3)), dt, InputPayload("x", 0, 0))
    red_p = ReducePayload((0, 1), False, 2)
    rsum = _add(nodes, TensorOp.BATCH_REDUCE_SUM, (x,), HybridShape((3,)), dt, red_p)
    rmax = _add(nodes, TensorOp.BATCH_REDUCE_MAX, (x,), HybridShape((3,)), dt, red_p)
    rmin = _add(nodes, TensorOp.BATCH_REDUCE_MIN, (x,), HybridShape((3,)), dt, red_p)
    lse = _add(
        nodes,
        TensorOp.INNER_LOGSUMEXP,
        (x,),
        HybridShape((b, t)),
        dt,
        ReducePayload((2,), False, 2),
    )
    kir = optimize_and_lower(
        TensorGraph(nodes=nodes), (rsum, rmax, rmin, lse), name=f"red_{dt.name}"
    )
    cpu_k = compile_kernel_llvm(kir)
    gpu_k = compile_kernel_cuda(kir)

    rng = np.random.default_rng(7)
    for batch in (0, 1, 17, 256, 2048):
        xv = (rng.standard_normal((batch, 3, 3)) * 5.0 + 10.0).astype(dt)
        ref = cpu_k.call([xv], {b: batch, t: 3})
        got = gpu_k.call([xv], {b: batch, t: 3})
        if batch == 0:
            np.testing.assert_array_equal(got[0], np.zeros(3, dtype=dt))
            assert np.all(got[1] == dt.type(-np.inf))
            assert np.all(got[2] == dt.type(np.inf))
            assert got[3].shape == (0, 3)
        else:
            rtol = 1e-10 if dt == np.dtype(np.float64) else 1e-3
            np.testing.assert_allclose(got[0], ref[0], rtol=rtol, atol=rtol)
            np.testing.assert_allclose(got[1], ref[1], rtol=_tol(dt), atol=_tol(dt))
            np.testing.assert_allclose(got[2], ref[2], rtol=_tol(dt), atol=_tol(dt))
            np.testing.assert_allclose(got[3], ref[3], rtol=_tol(dt), atol=_tol(dt))

    nan_x = np.ones((8, 2, 3), dtype=dt)
    nan_x[3, 1, 1] = dt.type(np.nan)
    _, got_max, got_min, _ = gpu_k.call([nan_x], {b: 8, t: 2})
    assert np.isnan(got_max[1]) and np.isnan(got_min[1])
    assert got_max[0] == dt.type(1.0) and got_min[2] == dt.type(1.0)

    acc_kir = KernelIR(
        name=f"dacc_{dt.name}",
        sym_dims=(b,),
        inputs=(BufferSpec("x", HybridShape((b, 2)), dt),),
        outputs=(BufferSpec("out_0", HybridShape((2,)), dt),),
        stages=(
            BatchLoop(
                id=0,
                loop_dims=(b,),
                loads=(DirectLoad("x", (0,), (2,), dt, (0, 1)),),
                stores=(DirectStore("out_0", (), (2,), dt, (0, 1), accumulate=True),),
                body=ScalarGraph(
                    nodes=[
                        ScalarNode(0, ScalarOp.LOAD, (), dt),
                        ScalarNode(1, ScalarOp.LOAD, (), dt),
                    ]
                ),
            ),
        ),
    )
    acc_gpu = compile_kernel_cuda(acc_kir)
    xv_a = rng.standard_normal((128, 2)).astype(dt)
    np.testing.assert_allclose(
        acc_gpu.call([xv_a], {b: 128})[0],
        np.sum(xv_a, axis=0),
        rtol=1e-10 if dt == np.dtype(np.float64) else 1e-4,
    )
    np.testing.assert_array_equal(
        acc_gpu.call([np.empty((0, 2), dtype=dt)], {b: 0})[0], np.zeros(2, dtype=dt)
    )


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("np_dt", [np.int64, np.int32, np.bool_])
def test_int_and_bool_reduce_store(np_dt: type[Any]) -> None:
    b = SymDim("B")
    dt = np.dtype(np_dt)
    nodes: list[TensorNode] = []
    x = _add(nodes, TensorOp.INPUT, (), HybridShape((b, 2)), dt, InputPayload("x", 0, 0))
    rmax = _add(
        nodes, TensorOp.BATCH_REDUCE_MAX, (x,), HybridShape((2,)), dt, ReducePayload((0,), False, 1)
    )
    rmin = _add(
        nodes, TensorOp.BATCH_REDUCE_MIN, (x,), HybridShape((2,)), dt, ReducePayload((0,), False, 1)
    )
    outs = [rmax, rmin]
    if np_dt is not np.bool_:
        rsum = _add(
            nodes,
            TensorOp.BATCH_REDUCE_SUM,
            (x,),
            HybridShape((2,)),
            dt,
            ReducePayload((0,), False, 1),
        )
        outs.append(rsum)
    kir = optimize_and_lower(TensorGraph(nodes=nodes), tuple(outs), name=f"ired_{dt.name}")
    cpu_k = compile_kernel_llvm(kir)
    gpu_k = compile_kernel_cuda(kir)

    rng = np.random.default_rng(5)
    for batch in (0, 1, 64):
        if np_dt is np.bool_:
            xv = (rng.random((batch, 2)) > 0.5).astype(np.bool_)
        else:
            xv = rng.integers(-50, 50, size=(batch, 2), dtype=dt)
        ref = cpu_k.call([xv], {b: batch})
        got = gpu_k.call([xv], {b: batch})
        for g, r in zip(got, ref):
            np.testing.assert_array_equal(g, r)


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_strided_affine_slice_and_scatter_add(np_dt: type[np.floating]) -> None:
    b = SymDim("B")
    dt = np.dtype(np_dt)
    nodes: list[TensorNode] = []
    x = _add(nodes, TensorOp.INPUT, (), HybridShape((b, 10)), dt, InputPayload("x", 0, 0))
    sl = _add(
        nodes,
        TensorOp.AFFINE_SLICE,
        (x,),
        HybridShape((b, 4)),
        dt,
        AffineSlicePayload(offset=1, strides=(2,), out_inner=(4,)),
    )
    sc = _add(
        nodes,
        TensorOp.AFFINE_SCATTER_ADD,
        (sl,),
        HybridShape((b, 10)),
        dt,
        AffineScatterAddPayload(offset=1, strides=(2,), target_inner=(10,)),
    )
    kir = optimize_and_lower(TensorGraph(nodes=nodes), (sl, sc), name=f"affine_{dt.name}")
    cpu_k = compile_kernel_llvm(kir)
    gpu_k = compile_kernel_cuda(kir)

    rng = np.random.default_rng(17)
    for batch in (0, 1, 35):
        xv = rng.standard_normal((batch, 10)).astype(dt)
        ref = cpu_k.call([xv], {b: batch})
        got = gpu_k.call([xv], {b: batch})
        for g, r in zip(got, ref):
            np.testing.assert_allclose(g, r, rtol=_tol(dt), atol=_tol(dt))


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_small_linalg_stages_batched_unbatched_blas_override_and_errors(
    np_dt: type[np.floating],
) -> None:
    b = SymDim("B")
    dt = np.dtype(np_dt)
    n_mat = 6
    mat_sh = HybridShape((b, n_mat, n_mat))
    rhs_sh = HybridShape((b, n_mat, 2))
    vec_sh = HybridShape((b, n_mat))

    nodes: list[TensorNode] = []
    a_spd = _add(nodes, TensorOp.INPUT, (), mat_sh, dt, InputPayload("a_spd", 0, 0))
    a_gen = _add(nodes, TensorOp.INPUT, (), mat_sh, dt, InputPayload("a_gen", 1, 1))
    rhs_m = _add(nodes, TensorOp.INPUT, (), rhs_sh, dt, InputPayload("rhs_m", 2, 2))
    rhs_v = _add(nodes, TensorOp.INPUT, (), vec_sh, dt, InputPayload("rhs_v", 3, 3))

    mm = _add(nodes, TensorOp.MATMUL, (a_spd, rhs_m), rhs_sh, dt, MatmulPayload())
    mm_t = _add(
        nodes,
        TensorOp.MATMUL,
        (a_spd, a_gen),
        mat_sh,
        dt,
        MatmulPayload(trans_a=True, trans_b=True),
    )
    mv = _add(nodes, TensorOp.MATMUL, (a_spd, rhs_v), vec_sh, dt, MatmulPayload())
    chol = _add(nodes, TensorOp.CHOLESKY, (a_spd,), mat_sh, dt, CholeskyPayload())
    y_tr = _add(
        nodes, TensorOp.TRSM, (chol, rhs_m), rhs_sh, dt, TrsmPayload(lower=True, trans=False)
    )
    x_tr = _add(
        nodes, TensorOp.TRSM, (chol, y_tr), rhs_sh, dt, TrsmPayload(lower=True, trans=True)
    )
    lu_m = _add(nodes, TensorOp.LU_SOLVE, (a_gen, rhs_m), rhs_sh, dt, LuSolvePayload())
    lu_v = _add(nodes, TensorOp.LU_SOLVE, (a_gen, rhs_v), vec_sh, dt, LuSolvePayload())

    kir = optimize_and_lower(
        TensorGraph(nodes=nodes), (mm, mm_t, mv, chol, x_tr, lu_m, lu_v), name=f"la_{dt.name}"
    )
    cpu_k = compile_kernel_llvm(kir)
    gpu_k = compile_kernel_cuda(kir)

    rng = np.random.default_rng(101)
    for batch in (0, 1, 17, 128):
        raw = rng.standard_normal((batch, n_mat, n_mat))
        spd = (np.einsum("bij,bkj->bik", raw, raw) + np.eye(n_mat)[None] * 3.0).astype(dt)
        gen = (rng.standard_normal((batch, n_mat, n_mat)) + np.eye(n_mat)[None] * 2.5).astype(dt)
        if batch > 0:
            gen[0, 0, 0] = dt.type(0.0)
            gen[0, 1, 0] = dt.type(3.0)
        rm = rng.standard_normal((batch, n_mat, 2)).astype(dt)
        rv = rng.standard_normal((batch, n_mat)).astype(dt)
        ref = cpu_k.call([spd, gen, rm, rv], {b: batch})
        got = gpu_k.call([spd, gen, rm, rv], {b: batch})
        tol = 1e-10 if dt == np.dtype(np.float64) else 5e-4
        for g, r in zip(got, ref):
            assert g.shape == r.shape and g.dtype == dt
            if batch > 0:
                np.testing.assert_allclose(g, r, rtol=tol, atol=tol)

    eye1 = np.eye(n_mat, dtype=dt)[None]
    ones_m = np.ones((1, n_mat, 2), dtype=dt)
    ones_v = np.ones((1, n_mat), dtype=dt)
    with pytest.raises(PDGCError):
        gpu_k.call([-eye1, eye1, ones_m, ones_v], {b: 1})
    with pytest.raises(PDGCError):
        gpu_k.call([eye1, np.zeros((1, n_mat, n_mat), dtype=dt), ones_m, ones_v], {b: 1})

    un: list[TensorNode] = []
    ua = _add(un, TensorOp.INPUT, (), HybridShape((32, 32)), dt, InputPayload("ua", 0, 0))
    ub = _add(un, TensorOp.INPUT, (), HybridShape((32, 32)), dt, InputPayload("ub", 1, 1))
    umm = _add(un, TensorOp.MATMUL, (ua, ub), HybridShape((32, 32)), dt, MatmulPayload())
    ukir = optimize_and_lower(TensorGraph(nodes=un), (umm,), name=f"mm32_{dt.name}")
    ucpu, ugpu = compile_kernel_llvm(ukir), compile_kernel_cuda(ukir)
    a0 = rng.standard_normal((32, 32)).astype(dt)
    b0 = rng.standard_normal((32, 32)).astype(dt)
    tol = 1e-10 if dt == np.dtype(np.float64) else 5e-4
    np.testing.assert_allclose(
        ugpu.call([a0, b0], {})[0], ucpu.call([a0, b0], {})[0], rtol=tol, atol=tol
    )

    tn: list[TensorNode] = []
    u_m = _add(tn, TensorOp.INPUT, (), HybridShape((b, 4, 4)), dt, InputPayload("u", 0, 0))
    rh = _add(tn, TensorOp.INPUT, (), HybridShape((b, 4, 2)), dt, InputPayload("rh", 1, 1))
    su = _add(tn, TensorOp.TRSM, (u_m, rh), HybridShape((b, 4, 2)), dt, TrsmPayload(False, False))
    sut = _add(tn, TensorOp.TRSM, (u_m, rh), HybridShape((b, 4, 2)), dt, TrsmPayload(False, True))
    tkir = optimize_and_lower(TensorGraph(nodes=tn), (su, sut), name=f"trsm_u_{dt.name}")
    tcpu, tgpu = compile_kernel_llvm(tkir), compile_kernel_cuda(tkir)
    u_val = np.triu(rng.standard_normal((5, 4, 4)) + np.eye(4)[None] * 4.0).astype(dt)
    r_val = rng.standard_normal((5, 4, 2)).astype(dt)
    for g, r in zip(tgpu.call([u_val, r_val], {b: 5}), tcpu.call([u_val, r_val], {b: 5})):
        np.testing.assert_allclose(g, r, rtol=tol, atol=tol)


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_batch_permute_stage(np_dt: type[np.floating]) -> None:
    a, b, c = SymDim("A"), SymDim("B"), SymDim("C")
    dt = np.dtype(np_dt)
    nodes: list[TensorNode] = []
    x = _add(nodes, TensorOp.INPUT, (), HybridShape((a, b, c, 2)), dt, InputPayload("x", 0, 0))
    p = _add(
        nodes,
        TensorOp.BATCH_PERMUTE,
        (x,),
        HybridShape((c, a, b, 2)),
        dt,
        BatchPermutePayload((2, 0, 1)),
    )
    kir = optimize_and_lower(TensorGraph(nodes=nodes), (p,), name=f"perm_{dt.name}")
    cpu_k = compile_kernel_llvm(kir)
    gpu_k = compile_kernel_cuda(kir)

    rng = np.random.default_rng(13)
    for dims in ((0, 3, 4), (1, 1, 1), (5, 7, 11)):
        xv = rng.standard_normal((*dims, 2)).astype(dt)
        dv = {a: dims[0], b: dims[1], c: dims[2]}
        np.testing.assert_array_equal(gpu_k.call([xv], dv)[0], cpu_k.call([xv], dv)[0])


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_scan_single_trajectory_reverse_and_nested(np_dt: type[np.floating]) -> None:
    dt = np.dtype(np_dt)

    def fwd_rev_scan(x0: Any, u: Any) -> Any:
        c1, y1 = pg.scan(lambda c, ui: (0.85 * c + 0.25 * np.sin(ui), c * c + ui), x0, u)
        c2, y2 = pg.scan(lambda c, yi: (0.5 * c + yi, c - yi), c1, y1, reverse=True)
        return c1, y1, c2, y2

    x0_s = np.zeros((3,), dtype=dt)
    u_s = np.zeros((4, 3), dtype=dt)
    prog = trace_function(fwd_rev_scan, (x0_s, u_s), dynamic_axes={0: {}, 1: {0: "T"}})
    kir = optimize_and_lower(prog.graph, prog.output_ids, name=f"scan1_{dt.name}")
    cpu_k = compile_kernel_llvm(kir)
    gpu_k = compile_kernel_cuda(kir)
    t_dim = kir.sym_dims[0]

    rng = np.random.default_rng(29)
    for t_len in (0, 1, 15):
        x0 = rng.standard_normal((3,)).astype(dt)
        u = rng.standard_normal((t_len, 3)).astype(dt)
        ref = cpu_k.call([x0, u], {t_dim: t_len})
        got = gpu_k.call([x0, u], {t_dim: t_len})
        for g, r in zip(got, ref):
            np.testing.assert_allclose(g, r, rtol=_tol(dt), atol=_tol(dt))

    def nested_scan(x0: Any, u_grid: Any) -> Any:
        def outer(c: Any, u_seq: Any) -> Any:
            c_end, ys = pg.scan(lambda ci, ui: (0.9 * ci + ui, np.sum(ci * ui)), c, u_seq)
            return c_end, np.sum(ys)

        return pg.scan(outer, x0, u_grid)

    ug_s = np.zeros((3, 4, 2), dtype=dt)
    nprog = trace_function(
        nested_scan, (np.zeros((2,), dtype=dt), ug_s), dynamic_axes={0: {}, 1: {0: "T1", 1: "T2"}}
    )
    nkir = optimize_and_lower(nprog.graph, nprog.output_ids, name=f"nscan_{dt.name}")
    ncpu, ngpu = compile_kernel_llvm(nkir), compile_kernel_cuda(nkir)
    t1, t2 = nkir.sym_dims
    x0_n = rng.standard_normal((2,)).astype(dt)
    ug = rng.standard_normal((4, 5, 2)).astype(dt)
    for g, r in zip(ngpu.call([x0_n, ug], {t1: 4, t2: 5}), ncpu.call([x0_n, ug], {t1: 4, t2: 5})):
        np.testing.assert_allclose(g, r, rtol=_tol(dt), atol=_tol(dt))


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_vmap_scan_batched_rk4_fused_and_bptt(np_dt: type[np.floating]) -> None:
    dt = np.dtype(np_dt)
    h = np_dt(0.05)

    def dyn(x: Any, u: Any) -> Any:
        vx, vy = x[2], x[3]
        spd = np.sqrt(vx * vx + vy * vy + np_dt(1e-4))
        ax = u[0] - np_dt(0.15) * vx * spd
        ay = u[1] - np_dt(0.15) * vy * spd
        return np.stack([vx, vy, ax, ay])

    def rk4_single(x0: Any, u_seq: Any) -> Any:
        def step(x: Any, u: Any) -> Any:
            k1 = dyn(x, u)
            k2 = dyn(x + np_dt(0.5) * h * k1, u)
            k3 = dyn(x + np_dt(0.5) * h * k2, u)
            k4 = dyn(x + h * k3, u)
            xn = x + (h / np_dt(6.0)) * (k1 + np_dt(2.0) * k2 + np_dt(2.0) * k3 + k4)
            return xn, xn

        return pg.scan(step, x0, u_seq)

    def batched_rk4(x0_b: Any, u_b: Any) -> Any:
        return pg.vmap(rk4_single)(x0_b, u_b)

    x0_s = np.zeros((4, 4), dtype=dt)
    u_s = np.zeros((4, 6, 2), dtype=dt)
    prog = trace_function(
        batched_rk4, (x0_s, u_s), dynamic_axes={0: {0: "B"}, 1: {0: "B", 1: "T"}}
    )
    kir = optimize_and_lower(prog.graph, prog.output_ids, name=f"rk4_{dt.name}")
    cpu_k = compile_kernel_llvm(kir)
    gpu_k = compile_kernel_cuda(kir)
    assert "_fscan" in gpu_k.ptx
    assert "_sc" not in gpu_k.ptx

    b_dim, t_dim = kir.sym_dims
    rng = np.random.default_rng(41)
    for b_sz, t_sz in ((0, 10), (5, 0), (1, 12), (17, 20), (256, 15)):
        x0 = rng.standard_normal((b_sz, 4)).astype(dt)
        u = rng.standard_normal((b_sz, t_sz, 2)).astype(dt)
        ref = cpu_k.call([x0, u], {b_dim: b_sz, t_dim: t_sz})
        got = gpu_k.call([x0, u], {b_dim: b_sz, t_dim: t_sz})
        for g, r in zip(got, ref):
            assert g.shape == r.shape and g.dtype == dt
            if b_sz > 0 and g.size > 0:
                np.testing.assert_allclose(g, r, rtol=_tol(dt), atol=_tol(dt))

    def rk4_bptt_batched_only(x0_b: Any, u_b: Any) -> Any:
        xf, traj = pg.vmap(rk4_single)(x0_b, u_b)
        return np.sum(xf * xf) + np_dt(0.1) * np.sum(traj * traj)

    vg_batched = pg.value_and_grad(
        rk4_bptt_batched_only,
        argnums=(0, 1),
        dynamic_axes={0: {0: "B"}, 1: {0: "B", 1: "T"}},
        backend="llvm",
    )
    x0_g = rng.standard_normal((12, 4)).astype(dt)
    u_g = rng.standard_normal((12, 10, 2)).astype(dt)
    vg_batched(x0_g, u_g)
    bptt_kir = next(iter(vg_batched.cache._entries.values())).kernels[0].kernel_ir
    bptt_cpu = compile_kernel_llvm(bptt_kir)
    bptt_gpu = compile_kernel_cuda(bptt_kir)
    assert "_fscan" in bptt_gpu.ptx
    bb_dim, bt_dim = bptt_kir.sym_dims
    for g, r in zip(
        bptt_gpu.call([x0_g, u_g], {bb_dim: 12, bt_dim: 10}),
        bptt_cpu.call([x0_g, u_g], {bb_dim: 12, bt_dim: 10}),
    ):
        tol = 1e-10 if dt == np.dtype(np.float64) else 5e-4
        np.testing.assert_allclose(g, r, rtol=tol, atol=tol)

    def shared_gain_loss(x0_b: Any, u_b: Any, gain: Any) -> Any:
        fc, ys = pg.vmap(
            lambda xi, ui: pg.scan(lambda c, u: (np_dt(0.85) * c + gain * u, c + u), xi, ui)
        )(x0_b, u_b)
        return np.sum(fc * fc) + np_dt(0.25) * np.sum(ys * ys)

    vg_shared = pg.value_and_grad(
        shared_gain_loss,
        argnums=(0, 1, 2),
        dynamic_axes={0: {0: "B"}, 1: {0: "B", 1: "T"}, 2: {}},
        backend="llvm",
    )
    x0_sh = rng.standard_normal((10, 2)).astype(dt)
    u_sh = rng.standard_normal((10, 7, 2)).astype(dt)
    gain_sh = np.array(0.3, dtype=dt)
    vg_shared(x0_sh, u_sh, gain_sh)
    sh_kir = next(iter(vg_shared.cache._entries.values())).kernels[0].kernel_ir
    sh_cpu = compile_kernel_llvm(sh_kir)
    sh_gpu = compile_kernel_cuda(sh_kir)
    sb_dim, st_dim = sh_kir.sym_dims
    for g, r in zip(
        sh_gpu.call([x0_sh, u_sh, gain_sh], {sb_dim: 10, st_dim: 7}),
        sh_cpu.call([x0_sh, u_sh, gain_sh], {sb_dim: 10, st_dim: 7}),
    ):
        tol = 1e-10 if dt == np.dtype(np.float64) else 5e-4
        np.testing.assert_allclose(g, r, rtol=tol, atol=tol)

    def vmap_scan_linalg(a_b: Any, x0_b: Any, u_b: Any) -> Any:
        def single(a_m: Any, x0_i: Any, u_i: Any) -> Any:
            return pg.scan(lambda c, u: (np.linalg.solve(a_m, c + u), a_m @ c), x0_i, u_i)

        return pg.vmap(single)(a_b, x0_b, u_b)

    la_prog = trace_function(
        vmap_scan_linalg,
        (np.eye(3, dtype=dt)[None], np.zeros((1, 3), dtype=dt), np.zeros((1, 4, 3), dtype=dt)),
        dynamic_axes={0: {0: "B"}, 1: {0: "B"}, 2: {0: "B", 1: "T"}},
    )
    la_kir = optimize_and_lower(la_prog.graph, la_prog.output_ids, name=f"lascan_{dt.name}")
    la_cpu, la_gpu = compile_kernel_llvm(la_kir), compile_kernel_cuda(la_kir)
    assert "_fscan" in la_gpu.ptx
    lb_dim, lt_dim = la_kir.sym_dims
    a_val = (rng.standard_normal((8, 3, 3)) * 0.2 + np.eye(3)[None] * 2.0).astype(dt)
    x0_l = rng.standard_normal((8, 3)).astype(dt)
    u_l = rng.standard_normal((8, 5, 3)).astype(dt)
    for g, r in zip(
        la_gpu.call([a_val, x0_l, u_l], {lb_dim: 8, lt_dim: 5}),
        la_cpu.call([a_val, x0_l, u_l], {lb_dim: 8, lt_dim: 5}),
    ):
        np.testing.assert_allclose(g, r, rtol=_tol(dt), atol=_tol(dt))

    bad_a = a_val.copy()
    bad_a[3] = 0.0
    with pytest.raises(PDGCError):
        la_gpu.call([bad_a, x0_l, u_l], {lb_dim: 8, lt_dim: 5})


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_dynamic_batch_polymorphism_single_kernel(np_dt: type[np.floating]) -> None:
    b = SymDim("B")
    dt = np.dtype(np_dt)
    nodes: list[TensorNode] = []
    a = _add(nodes, TensorOp.INPUT, (), HybridShape((b, 3, 3)), dt, InputPayload("a", 0, 0))
    v = _add(nodes, TensorOp.INPUT, (), HybridShape((b, 3)), dt, InputPayload("v", 1, 1))
    mv = _add(nodes, TensorOp.MATMUL, (a, v), HybridShape((b, 3)), dt, MatmulPayload())
    sn = _add(
        nodes,
        TensorOp.ELEMENTWISE,
        (mv,),
        HybridShape((b, 3)),
        dt,
        ElementwisePayload(ScalarOp.SIN),
    )
    rs = _add(
        nodes,
        TensorOp.BATCH_REDUCE_SUM,
        (sn,),
        HybridShape((3,)),
        dt,
        ReducePayload((0,), False, 1),
    )
    kir = optimize_and_lower(TensorGraph(nodes=nodes), (sn, rs), name=f"poly_{dt.name}")
    cpu_k = compile_kernel_llvm(kir)
    gpu_k = compile_kernel_cuda(kir)

    rng = np.random.default_rng(77)
    for batch in (0, 1, 17, 256, 2048):
        av = rng.standard_normal((batch, 3, 3)).astype(dt)
        vv = rng.standard_normal((batch, 3)).astype(dt)
        ref = cpu_k.call([av, vv], {b: batch})
        got = gpu_k.call([av, vv], {b: batch})
        rtol = 1e-10 if dt == np.dtype(np.float64) else 1e-3
        for g, r in zip(got, ref):
            assert g.shape == r.shape and g.dtype == dt
            np.testing.assert_allclose(g, r, rtol=rtol, atol=rtol)


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
def test_device_array_zero_copy_and_cuda_array_interface() -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    sh = HybridShape((b, 3))
    nodes: list[TensorNode] = []
    x = _add(nodes, TensorOp.INPUT, (), sh, f64, InputPayload("x", 0, 0))
    y = _add(nodes, TensorOp.INPUT, (), sh, f64, InputPayload("y", 1, 1))
    s = _add(nodes, TensorOp.ELEMENTWISE, (x, y), sh, f64, ElementwisePayload(ScalarOp.ADD))
    z = _add(nodes, TensorOp.ELEMENTWISE, (s,), sh, f64, ElementwisePayload(ScalarOp.EXP))
    kir = optimize_and_lower(TensorGraph(nodes=nodes), (z,), name="dev_io")
    gpu_k = compile_kernel_cuda(kir)

    rng = np.random.default_rng(99)
    xh = rng.standard_normal((64, 3))
    yh = rng.standard_normal((64, 3))
    expected = np.exp(xh + yh)

    dx = DeviceArray.from_numpy(xh)
    dy = DeviceArray.from_numpy(yh)
    (dz,) = gpu_k.call([dx, dy], {b: 64})
    assert is_device_array(dz)
    np.testing.assert_allclose(dz.to_numpy(), expected, rtol=1e-12, atol=1e-12)

    pre_out = DeviceArray.empty((64, 3), dtype=np.float64)
    pre_ptr = pre_out.ptr
    ext_in = [_ExternalCUDAWrapper(dx), _ExternalCUDAWrapper(dy)]
    (dz2,) = gpu_k.call(ext_in, {b: 64}, outputs=[pre_out])
    assert dz2 is pre_out and dz2.ptr == pre_ptr
    np.testing.assert_allclose(dz2.to_numpy(), expected, rtol=1e-12, atol=1e-12)

    ro_out = _ExternalCUDAWrapper(DeviceArray.empty((64, 3), dtype=np.float64), read_only=True)
    with pytest.raises(PDGCTypeError):
        gpu_k.call([dx, dy], {b: 64}, outputs=[ro_out])

    with pytest.raises(PDGCTypeError):
        gpu_k.call([dx, yh], {b: 64})
    with pytest.raises(PDGCTypeError):
        gpu_k.call([xh, yh], {b: 64}, outputs=[pre_out])

    nc_in = rng.standard_normal((64, 6))[:, ::2]
    assert not nc_in.flags.c_contiguous
    (h_nc,) = gpu_k.call([nc_in, yh], {b: 64})
    np.testing.assert_allclose(h_nc, np.exp(nc_in + yh), rtol=1e-12, atol=1e-12)

    nc_out = np.empty((64, 6), dtype=np.float64)[:, ::2]
    with pytest.raises(PDGCShapeError):
        gpu_k.call([xh, yh], {b: 64}, outputs=[nc_out])

    zn: list[TensorNode] = []
    zc = _add(zn, TensorOp.CONST, (), HybridShape((3,)), f64, ConstPayload(fill=7.5))
    zkir = optimize_and_lower(TensorGraph(nodes=zn), (zc,), name="zero_in")
    zg = compile_kernel_cuda(zkir)
    np.testing.assert_allclose(zg.call([], {})[0], np.full(3, 7.5))
    zout = DeviceArray.empty((3,), dtype=np.float64)
    (zd,) = zg.call([], {}, outputs=[zout])
    assert zd is zout
    np.testing.assert_allclose(zd.to_numpy(), np.full(3, 7.5))


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
def test_fail_fast_unsupported_cuda_ops() -> None:
    b, n, e = SymDim("B"), SymDim("N"), SymDim("E")
    f64 = np.dtype(np.float64)
    i32 = np.dtype(np.int32)
    sh = HybridShape((b,))

    op = CustomOp("dummy", (sh,), (f64,), (sh,), (f64,), lambda v: v, c_fwd_addr=1234)
    onodes: list[TensorNode] = []
    ox = _add(onodes, TensorOp.INPUT, (), sh, f64, InputPayload("x", 0, 0))
    oo = _add(onodes, TensorOp.OPAQUE_CALL, (ox,), sh, f64, OpaqueCallPayload(op, 1, 0))
    okir = optimize_and_lower(TensorGraph(nodes=onodes), (oo,), name="bad_opaque")
    with pytest.raises(PDGCCompileError):
        compile_kernel_cuda(okir)

    tn: list[TensorNode] = []
    te = _add(tn, TensorOp.ENV_ARG, (), sh, f64, EnvArgPayload(0))
    to = _add(tn, TensorOp.OPAQUE_CALL, (te,), sh, f64, OpaqueCallPayload(op, 1, 0))
    fn: list[TensorNode] = []
    fe = _add(fn, TensorOp.ENV_ARG, (), sh, f64, EnvArgPayload(0))
    cn: list[TensorNode] = []
    cp = _add(cn, TensorOp.INPUT, (), sh, np.dtype(np.bool_), InputPayload("p", 0, 0))
    cx = _add(cn, TensorOp.INPUT, (), sh, f64, InputPayload("x", 1, 1))
    co = _add(cn, TensorOp.COND_OUT, (), sh, f64, CondOutPayload(0, 0))
    reg = TensorCondRegion(0, cp, (cx,), TensorGraph(tn), TensorGraph(fn), (to,), (fe,))
    ckir = optimize_and_lower(TensorGraph(nodes=cn, regions=[reg]), (co,), name="bad_cond_opaque")
    with pytest.raises(PDGCCompileError):
        compile_kernel_cuda(ckir)

    sn: list[TensorNode] = []
    ri = _add(sn, TensorOp.INPUT, (), HybridShape((e,)), i32, InputPayload("ri", 0, 0))
    ci = _add(sn, TensorOp.INPUT, (), HybridShape((e,)), i32, InputPayload("ci", 1, 1))
    vh = _add(sn, TensorOp.INPUT, (), HybridShape((e, 2, 2)), f64, InputPayload("vh", 2, 2))
    hz = _add(sn, TensorOp.CONST, (), HybridShape((n, n, 2, 2)), f64, ConstPayload(fill=0.0))
    ha = _add(
        sn,
        TensorOp.SCATTER_ADD_2D,
        (hz, ri, ci, vh),
        HybridShape((n, n, 2, 2)),
        f64,
        ScatterAdd2DPayload(),
    )
    skir = optimize_and_lower(TensorGraph(nodes=sn), (ha,), name="bad_sparse_block")
    with pytest.raises(PDGCCompileError):
        compile_kernel_cuda(skir)

    csc_kir = KernelIR(
        name="bad_csc",
        sym_dims=(e,),
        inputs=(BufferSpec("smap", HybridShape((e, 2)), i32),),
        outputs=(BufferSpec("out_0", HybridShape((4,)), f64),),
        stages=(
            BatchLoop(
                id=0,
                loop_dims=(e,),
                body=ScalarGraph(nodes=[ScalarNode(0, ScalarOp.CONST, (1.0,), f64)]),
                csc_accums=(CSCSparseAccum("out_0", "smap", (0,), 2, f64, (0, 0)),),
            ),
        ),
    )
    with pytest.raises(PDGCCompileError):
        compile_kernel_cuda(csc_kir)
