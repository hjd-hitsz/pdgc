from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg

from vectro.compiler.ir import (
    BatchLoop,
    BatchPermuteStage,
    BufferSpec,
    CustomOp,
    DirectLoad,
    DirectStore,
    GatherLoad,
    GatherWindowLoad,
    KernelIR,
    ReduceOpKind,
    ReduceStore,
    ScalarCondRegion,
    ScalarGraph,
    ScalarLoad,
    ScalarNode,
    ScalarOp,
    ScatterAdd,
    ScatterAddWindow,
    SmallLinalgKind,
    SmallLinalgStage,
    SparseBlockAccum,
    WorkspaceBuf,
)
from vectro.compiler.runtime.abi import CompiledKernel
from vectro.compiler.runtime.interpreter import InterpreterKernel, eval_kernel_ir
from vectro.exceptions import VectroBoundsError, VectroShapeError, VectroTypeError
from vectro.testing import assert_allclose_tree, check_zero_batch_safety
from vectro.typing import HybridShape, SymDim


def test_scalar_const_cast_float32_and_dim_size_no_item_crash() -> None:
    b = SymDim("B")
    f32 = np.dtype(np.float32)
    i32 = np.dtype(np.int32)

    body = ScalarGraph(
        nodes=[
            ScalarNode(0, ScalarOp.LOAD, (), f32),
            ScalarNode(1, ScalarOp.CONST, (2.5,), f32),
            ScalarNode(2, ScalarOp.CAST, (1,), i32),
            ScalarNode(3, ScalarOp.DIM_SIZE, (b,), i32),
            ScalarNode(4, ScalarOp.ADD, (2, 3), i32),
            ScalarNode(5, ScalarOp.CAST, (4,), f32),
            ScalarNode(6, ScalarOp.MUL, (0, 1), f32),
            ScalarNode(7, ScalarOp.ADD, (6, 5), f32),
        ]
    )
    loop = BatchLoop(
        id=0,
        loop_dims=(b,),
        loads=(DirectLoad("x", (0,), (), f32, (0,)),),
        stores=(
            DirectStore("y", (0,), (), f32, (7,), accumulate=False),
            DirectStore("k", (0,), (), i32, (4,), accumulate=False),
        ),
        body=body,
    )
    kir = KernelIR(
        name="scalar_const_cast",
        sym_dims=(b,),
        inputs=(BufferSpec("x", HybridShape((b,)), f32),),
        outputs=(
            BufferSpec("y", HybridShape((b,)), f32),
            BufferSpec("k", HybridShape((b,)), i32),
        ),
        stages=(loop,),
    )
    x = np.array([1.0, -2.0, 4.0], dtype=f32)
    res = eval_kernel_ir(kir, {"x": x})
    assert res["y"].dtype == f32
    assert res["k"].dtype == i32
    np.testing.assert_allclose(res["y"], x * np.float32(2.5) + np.float32(5.0))
    np.testing.assert_array_equal(res["k"], np.array([5, 5, 5], dtype=i32))


def test_scalar_cond_and_multi_output_vector_opaque_call() -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    bl = np.dtype(np.bool_)
    calls = {"opaque": 0, "true": 0, "false": 0}

    def polar_fwd(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        calls["opaque"] += 1
        r = np.hypot(xy[0], xy[1])
        return np.array([xy[0] + 1.0, xy[1] - 1.0], dtype=f64), np.array(r, dtype=f64)

    def t_branch(v: np.ndarray) -> np.ndarray:
        calls["true"] += 1
        return np.array(v * 3.0, dtype=f64)

    def f_branch(v: np.ndarray) -> np.ndarray:
        calls["false"] += 1
        return np.array(-v, dtype=f64)

    polar_op = CustomOp(
        "polar",
        (HybridShape((b, 2)),),
        (f64,),
        (HybridShape((b, 2)), HybridShape((b,))),
        (f64, f64),
        polar_fwd,
    )
    t_op = CustomOp("tb", (HybridShape(()),), (f64,), (HybridShape(()),), (f64,), t_branch)
    f_op = CustomOp("fb", (HybridShape(()),), (f64,), (HybridShape(()),), (f64,), f_branch)

    cond_reg = ScalarCondRegion(
        id=0,
        pred_id=2,
        env_ids=(5,),
        true_graph=ScalarGraph(
            nodes=[
                ScalarNode(0, ScalarOp.ENV_ARG, (0,), f64),
                ScalarNode(1, ScalarOp.OPAQUE_CALL, ("tb", 100, 0, 0, ((0,),)), f64),
            ]
        ),
        false_graph=ScalarGraph(
            nodes=[
                ScalarNode(0, ScalarOp.ENV_ARG, (0,), f64),
                ScalarNode(1, ScalarOp.OPAQUE_CALL, ("fb", 101, 0, 0, ((0,),)), f64),
            ]
        ),
        true_outs=(1,),
        false_outs=(1,),
    )
    body = ScalarGraph(
        nodes=[
            ScalarNode(0, ScalarOp.LOAD, (), f64),
            ScalarNode(1, ScalarOp.LOAD, (), f64),
            ScalarNode(2, ScalarOp.LOAD, (), bl),
            ScalarNode(3, ScalarOp.OPAQUE_CALL, ("polar", 7, 0, 0, ((0, 1),)), f64),
            ScalarNode(4, ScalarOp.OPAQUE_CALL, ("polar", 7, 0, 1, ((0, 1),)), f64),
            ScalarNode(5, ScalarOp.OPAQUE_CALL, ("polar", 7, 1, 0, ((0, 1),)), f64),
            ScalarNode(6, ScalarOp.COND_OUT, (0, 0), f64),
        ],
        regions=[cond_reg],
    )
    loop = BatchLoop(
        id=0,
        loop_dims=(b,),
        loads=(
            DirectLoad("xy", (0,), (2,), f64, (0, 1)),
            DirectLoad("flag", (0,), (), bl, (2,)),
        ),
        stores=(
            DirectStore("shifted", (0,), (2,), f64, (3, 4), accumulate=False),
            DirectStore("scaled_r", (0,), (), f64, (6,), accumulate=False),
        ),
        body=body,
    )
    kir = KernelIR(
        name="scalar_opaque_cond",
        sym_dims=(b,),
        inputs=(
            BufferSpec("xy", HybridShape((b, 2)), f64),
            BufferSpec("flag", HybridShape((b,)), bl),
        ),
        outputs=(
            BufferSpec("shifted", HybridShape((b, 2)), f64),
            BufferSpec("scaled_r", HybridShape((b,)), f64),
        ),
        stages=(loop,),
        custom_ops={"polar": polar_op, "tb": t_op, "fb": f_op},
    )
    xy = np.array([[3.0, 4.0], [5.0, 12.0], [0.0, 2.0]], dtype=f64)
    flag = np.array([True, False, True], dtype=bl)
    res = eval_kernel_ir(kir, {"xy": xy, "flag": flag})
    assert calls == {"opaque": 3, "true": 2, "false": 1}
    assert_allclose_tree(res["shifted"], xy + np.array([1.0, -1.0]))
    assert_allclose_tree(res["scaled_r"], np.array([15.0, -13.0, 6.0], dtype=f64))


def test_direct_store_accumulate_reduce_store_and_dim_map_none() -> None:
    p, t = SymDim("P"), SymDim("T")
    f64 = np.dtype(np.float64)

    body0 = ScalarGraph(
        nodes=[
            ScalarNode(0, ScalarOp.LOAD, (), f64),
            ScalarNode(1, ScalarOp.LOAD, (), f64),
            ScalarNode(2, ScalarOp.ADD, (0, 1), f64),
        ]
    )
    stage0 = BatchLoop(
        id=0,
        loop_dims=(p, t),
        loads=(
            DirectLoad("a", (0, None), (), f64, (0,)),
            DirectLoad("b", (None, 1), (), f64, (1,)),
        ),
        stores=(DirectStore("out", (0, 1), (), f64, (2,), accumulate=False),),
        reductions=(
            ReduceStore("r_sum", (None, 1), (), f64, (2,), kind=ReduceOpKind.SUM),
            ReduceStore("r_max", (None, 1), (), f64, (2,), kind=ReduceOpKind.MAX),
            ReduceStore("r_min", (None, 1), (), f64, (2,), kind=ReduceOpKind.MIN),
        ),
        body=body0,
    )
    body1 = ScalarGraph(
        nodes=[
            ScalarNode(0, ScalarOp.LOAD, (), f64),
            ScalarNode(1, ScalarOp.CONST, (10.0,), f64),
            ScalarNode(2, ScalarOp.ADD, (0, 1), f64),
        ]
    )
    stage1 = BatchLoop(
        id=1,
        loop_dims=(p, t),
        loads=(ScalarLoad("bias", (), f64, (0,)),),
        stores=(DirectStore("out", (0, 1), (), f64, (2,), accumulate=True),),
        body=body1,
    )
    kir = KernelIR(
        name="accum_and_reduce",
        sym_dims=(p, t),
        inputs=(
            BufferSpec("a", HybridShape((p, 1)), f64),
            BufferSpec("b", HybridShape((1, t)), f64),
            BufferSpec("bias", HybridShape(()), f64),
        ),
        outputs=(
            BufferSpec("out", HybridShape((p, t)), f64),
            BufferSpec("r_sum", HybridShape((1, t)), f64),
            BufferSpec("r_max", HybridShape((1, t)), f64),
            BufferSpec("r_min", HybridShape((1, t)), f64),
        ),
        stages=(stage0, stage1),
    )

    a = np.array([[-5.0], [-2.0]], dtype=f64)
    b_arr = np.array([[-1.0, -3.0, -4.0]], dtype=f64)
    bias = np.array(0.5, dtype=f64)
    res = eval_kernel_ir(kir, {"a": a, "b": b_arr, "bias": bias})
    ab = a + b_arr
    assert_allclose_tree(res["out"], ab + 10.5)
    assert_allclose_tree(res["r_sum"], np.sum(ab, axis=0, keepdims=True))
    assert_allclose_tree(res["r_max"], np.max(ab, axis=0, keepdims=True))
    assert_allclose_tree(res["r_min"], np.min(ab, axis=0, keepdims=True))

    z_res = check_zero_batch_safety(
        eval_kernel_ir,
        kir,
        {"a": np.empty((0, 1), dtype=f64), "b": b_arr, "bias": bias},
    )
    assert z_res["out"].shape == (0, 3)
    assert_allclose_tree(z_res["r_sum"], np.zeros((1, 3), dtype=f64))
    assert np.all(np.isneginf(z_res["r_max"]))
    assert np.all(np.isposinf(z_res["r_min"]))

    bad_none = KernelIR(
        name="bad_dim_map_none",
        sym_dims=(p,),
        inputs=(BufferSpec("a", HybridShape((p, 2)), f64),),
        outputs=(BufferSpec("y", HybridShape((p,)), f64),),
        stages=(
            BatchLoop(
                id=0,
                loop_dims=(p,),
                loads=(DirectLoad("a", (0, None), (), f64, (0,)),),
                stores=(DirectStore("y", (0,), (), f64, (0,), accumulate=False),),
                body=ScalarGraph(nodes=[ScalarNode(0, ScalarOp.LOAD, (), f64)]),
            ),
        ),
    )
    with pytest.raises(VectroShapeError):
        eval_kernel_ir(bad_none, {"a": np.empty((0, 2), dtype=f64)})


def test_kernel_gather_scatter_sparse_block_and_bounds() -> None:
    n, e = SymDim("N"), SymDim("E")
    f64 = np.dtype(np.float64)
    i32 = np.dtype(np.int32)

    body = ScalarGraph(
        nodes=[
            ScalarNode(0, ScalarOp.LOAD, (), f64),
            ScalarNode(1, ScalarOp.LOAD, (), f64),
            ScalarNode(2, ScalarOp.LOAD, (), f64),
            ScalarNode(3, ScalarOp.LOAD, (), f64),
            ScalarNode(4, ScalarOp.LOAD, (), f64),
            ScalarNode(5, ScalarOp.LOAD, (), f64),
            ScalarNode(6, ScalarOp.ADD, (0, 2), f64),
            ScalarNode(7, ScalarOp.ADD, (1, 3), f64),
            ScalarNode(8, ScalarOp.MUL, (0, 4), f64),
            ScalarNode(9, ScalarOp.MUL, (1, 5), f64),
        ]
    )
    loop = BatchLoop(
        id=0,
        loop_dims=(e,),
        loads=(
            GatherLoad("tbl", "ri", (0,), (), (2,), f64, (0, 1)),
            GatherWindowLoad("tbl", "base", (0,), 2, (2,), f64, (2, 3, 4, 5), offset=1),
        ),
        scatters=(
            ScatterAdd("g1", "ri", (0,), (), (2,), f64, (6, 7)),
            ScatterAddWindow("gw", "base", (0,), 2, (2,), f64, (6, 7, 8, 9), offset=1),
        ),
        sparse_accums=(SparseBlockAccum("H", "ri", "ci", (0,), (2, 2), f64, (6, 7, 8, 9)),),
        body=body,
    )
    kir = KernelIR(
        name="gather_scatter_sparse",
        sym_dims=(n, e),
        inputs=(
            BufferSpec("tbl", HybridShape((n, 2)), f64),
            BufferSpec("ri", HybridShape((e,)), i32),
            BufferSpec("ci", HybridShape((e,)), i32),
            BufferSpec("base", HybridShape((e,)), i32),
        ),
        outputs=(
            BufferSpec("g1", HybridShape((n, 2)), f64),
            BufferSpec("gw", HybridShape((n, 2)), f64),
            BufferSpec("H", HybridShape((n, n, 2, 2)), f64),
        ),
        stages=(loop,),
    )
    tbl = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=f64)
    ri = np.array([1, 1], dtype=i32)
    ci = np.array([2, 2], dtype=i32)
    base = np.array([0, 1], dtype=i32)
    res = eval_kernel_ir(kir, {"tbl": tbl, "ri": ri, "ci": ci, "base": base})

    expected_g1 = np.zeros_like(tbl)
    expected_gw = np.zeros_like(tbl)
    expected_h = np.zeros((4, 4, 2, 2), dtype=f64)
    for k in range(2):
        r, c, b0 = int(ri[k]), int(ci[k]), int(base[k])
        v0 = tbl[r] + tbl[b0 + 1]
        v1 = tbl[r] * tbl[b0 + 2]
        expected_g1[r] += v0
        expected_gw[b0 + 1] += v0
        expected_gw[b0 + 2] += v1
        expected_h[r, c] += np.array([[v0[0], v0[1]], [v1[0], v1[1]]])

    assert_allclose_tree(res["g1"], expected_g1)
    assert_allclose_tree(res["gw"], expected_gw)
    assert_allclose_tree(res["H"], expected_h)

    with pytest.raises(VectroBoundsError):
        eval_kernel_ir(
            kir, {"tbl": tbl, "ri": np.array([-1, 0], dtype=i32), "ci": ci, "base": base}
        )
    with pytest.raises(VectroBoundsError):
        eval_kernel_ir(kir, {"tbl": tbl, "ri": ri, "ci": np.array([0, 4], dtype=i32), "base": base})
    with pytest.raises(VectroBoundsError):
        eval_kernel_ir(kir, {"tbl": tbl, "ri": ri, "ci": ci, "base": np.array([0, 2], dtype=i32)})


def test_small_linalg_batch_permute_and_interpreter_kernel_protocol() -> None:
    p, t = SymDim("P"), SymDim("T")
    f64 = np.dtype(np.float64)

    kir = KernelIR(
        name="linalg_and_permute",
        sym_dims=(p, t),
        inputs=(
            BufferSpec("A", HybridShape((p, t, 3, 3)), f64),
            BufferSpec("rhs", HybridShape((p, t, 3, 2)), f64),
            BufferSpec("vec", HybridShape((p, t, 3)), f64),
        ),
        outputs=(
            BufferSpec("trsm_t", HybridShape((t, p, 3, 2)), f64),
            BufferSpec("lu_vec", HybridShape((p, t, 3)), f64),
            BufferSpec("prod_out", HybridShape((p, t, 3, 2)), f64),
        ),
        workspaces=(
            WorkspaceBuf("L", HybridShape((p, t, 3, 3)), f64, zero_init=False),
            WorkspaceBuf("trsm_pt", HybridShape((p, t, 3, 2)), f64, zero_init=False),
        ),
        stages=(
            SmallLinalgStage(
                id=0,
                loop_dims=(p, t),
                kind=SmallLinalgKind.CHOLESKY,
                input_bufs=("A",),
                input_dim_maps=((0, 1),),
                input_inner_shapes=((3, 3),),
                output_buf="L",
                output_dim_map=(0, 1),
                output_inner_shape=(3, 3),
                dtype=f64,
            ),
            SmallLinalgStage(
                id=1,
                loop_dims=(p, t),
                kind=SmallLinalgKind.TRSM,
                input_bufs=("L", "rhs"),
                input_dim_maps=((0, 1), (0, 1)),
                input_inner_shapes=((3, 3), (3, 2)),
                output_buf="trsm_pt",
                output_dim_map=(0, 1),
                output_inner_shape=(3, 2),
                dtype=f64,
                lower=True,
                trans=True,
            ),
            BatchPermuteStage(
                id=2,
                src_buf="trsm_pt",
                dst_buf="trsm_t",
                src_batch_dims=(p, t),
                perm=(1, 0),
                inner_shape=(3, 2),
                dtype=f64,
            ),
            SmallLinalgStage(
                id=3,
                loop_dims=(p, t),
                kind=SmallLinalgKind.LU_SOLVE,
                input_bufs=("A", "vec"),
                input_dim_maps=((0, 1), (0, 1)),
                input_inner_shapes=((3, 3), (3,)),
                output_buf="lu_vec",
                output_dim_map=(0, 1),
                output_inner_shape=(3,),
                dtype=f64,
            ),
            SmallLinalgStage(
                id=4,
                loop_dims=(p, t),
                kind=SmallLinalgKind.MATMUL,
                input_bufs=("L", "rhs"),
                input_dim_maps=((0, 1), (0, 1)),
                input_inner_shapes=((3, 3), (3, 2)),
                output_buf="prod_out",
                output_dim_map=(0, 1),
                output_inner_shape=(3, 2),
                dtype=f64,
            ),
        ),
    )

    ik = InterpreterKernel(kir)
    assert isinstance(ik, CompiledKernel)
    assert ik.name == "linalg_and_permute"
    assert ik.kernel_ir is kir
    assert ik.fn_address == 0
    assert ik.llvm_ir is None

    rng = np.random.default_rng(42)
    raw = rng.standard_normal((2, 3, 3, 3))
    a_spd = np.matmul(raw, np.swapaxes(raw, -1, -2)) + 3.0 * np.eye(3)
    rhs = rng.standard_normal((2, 3, 3, 2))
    vec = rng.standard_normal((2, 3, 3))

    out_alloc = ik.call([a_spd, rhs, vec], {p: 2, t: 3})
    pre0 = np.full((3, 2, 3, 2), 99.0, dtype=f64)
    pre1 = np.full((2, 3, 3), 99.0, dtype=f64)
    pre2 = np.full((2, 3, 3, 2), 99.0, dtype=f64)
    out_pre = ik.call([a_spd, rhs, vec], {p: 2, t: 3}, outputs=[pre0, pre1, pre2])
    assert out_pre[0] is pre0 and out_pre[1] is pre1 and out_pre[2] is pre2
    assert_allclose_tree(out_alloc, out_pre)

    L_ref = np.linalg.cholesky(a_spd)
    trsm_ref = np.empty_like(rhs)
    lu_ref = np.empty_like(vec)
    for i in range(2):
        for j in range(3):
            trsm_ref[i, j] = scipy.linalg.solve_triangular(
                L_ref[i, j], rhs[i, j], lower=True, trans=1
            )
            lu_ref[i, j] = np.linalg.solve(a_spd[i, j], vec[i, j])
    assert_allclose_tree(out_alloc[0], np.transpose(trsm_ref, (1, 0, 2, 3)))
    assert_allclose_tree(out_alloc[1], lu_ref)
    assert_allclose_tree(out_alloc[2], np.matmul(L_ref, rhs))

    check_zero_batch_safety(
        ik.call,
        [
            np.empty((0, 3, 3, 3), dtype=f64),
            np.empty((0, 3, 3, 2), dtype=f64),
            np.empty((0, 3, 3), dtype=f64),
        ],
        {p: 0, t: 3},
        expected_shapes=[(3, 0, 3, 2), (0, 3, 3), (0, 3, 3, 2)],
        expected_dtypes=[f64, f64, f64],
    )

    with pytest.raises(VectroTypeError):
        ik.call([a_spd.astype(np.float32), rhs, vec], {p: 2, t: 3})
    with pytest.raises(VectroShapeError):
        ik.call([a_spd, rhs, vec], {p: 2, t: 4})


def test_kernel_none_slots_static_linalg_and_opaque_errors() -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    f32 = np.dtype(np.float32)

    kir_none = KernelIR(
        name="none_slots",
        sym_dims=(b,),
        inputs=(BufferSpec("x", HybridShape((b,)), f64),),
        outputs=(
            BufferSpec("y", HybridShape((b, 2)), f64),
            BufferSpec("m", HybridShape((2,)), f64),
        ),
        stages=(
            BatchLoop(
                id=0,
                loop_dims=(b,),
                loads=(DirectLoad("x", (0,), (), f64, (0,)),),
                stores=(DirectStore("y", (0,), (2,), f64, (0, None), accumulate=False),),
                reductions=(ReduceStore("m", (), (2,), f64, (0, None), kind=ReduceOpKind.MAX),),
                body=ScalarGraph(nodes=[ScalarNode(0, ScalarOp.LOAD, (), f64)]),
            ),
        ),
    )
    res_n = eval_kernel_ir(kir_none, {"x": np.array([-3.0, -5.0], dtype=f64)})
    assert_allclose_tree(res_n["y"], np.array([[-3.0, 0.0], [-5.0, 0.0]], dtype=f64))
    assert_allclose_tree(res_n["m"], np.array([-3.0, 0.0], dtype=f64))

    kir_dot = KernelIR(
        name="static_dot_and_broadcast_trsm",
        sym_dims=(b,),
        inputs=(
            BufferSpec("u", HybridShape((3,)), f64),
            BufferSpec("v", HybridShape((3,)), f64),
            BufferSpec("U", HybridShape((1, 2, 2)), f64),
            BufferSpec("rhs", HybridShape((b, 2)), f64),
        ),
        outputs=(
            BufferSpec("dot", HybridShape(()), f64),
            BufferSpec("sol", HybridShape((b, 2)), f64),
        ),
        stages=(
            SmallLinalgStage(
                id=0,
                loop_dims=(),
                kind=SmallLinalgKind.MATMUL,
                input_bufs=("u", "v"),
                input_dim_maps=((), ()),
                input_inner_shapes=((3,), (3,)),
                output_buf="dot",
                output_dim_map=(),
                output_inner_shape=(),
                dtype=f64,
            ),
            SmallLinalgStage(
                id=1,
                loop_dims=(b,),
                kind=SmallLinalgKind.TRSM,
                input_bufs=("U", "rhs"),
                input_dim_maps=((None,), (0,)),
                input_inner_shapes=((2, 2), (2,)),
                output_buf="sol",
                output_dim_map=(0,),
                output_inner_shape=(2,),
                dtype=f64,
                lower=False,
                trans=False,
            ),
        ),
    )
    u_vec = np.array([1.0, 2.0, 3.0], dtype=f64)
    v_vec = np.array([4.0, -1.0, 2.0], dtype=f64)
    u_mat = np.array([[[2.0, 1.0], [0.0, 4.0]]], dtype=f64)
    rhs_b = np.array([[5.0, 8.0], [1.0, -4.0]], dtype=f64)
    res_d = eval_kernel_ir(kir_dot, [u_vec, v_vec, u_mat, rhs_b])
    assert res_d["dot"].shape == () and np.isclose(res_d["dot"], 8.0)
    for i in range(2):
        np.testing.assert_allclose(
            res_d["sol"][i], scipy.linalg.solve_triangular(u_mat[0], rhs_b[i], lower=False)
        )

    bad_op = CustomOp(
        "bad",
        (HybridShape(()),),
        (f64,),
        (HybridShape(()),),
        (f64,),
        lambda z: np.array(z, dtype=f32),
    )
    kir_bad_op = KernelIR(
        name="bad_scalar_opaque",
        sym_dims=(),
        inputs=(BufferSpec("x", HybridShape(()), f64),),
        outputs=(BufferSpec("y", HybridShape(()), f64),),
        stages=(
            BatchLoop(
                id=0,
                loop_dims=(),
                loads=(ScalarLoad("x", (), f64, (0,)),),
                stores=(DirectStore("y", (), (), f64, (1,), accumulate=False),),
                body=ScalarGraph(
                    nodes=[
                        ScalarNode(0, ScalarOp.LOAD, (), f64),
                        ScalarNode(1, ScalarOp.OPAQUE_CALL, ("bad", 0, 0, 0, ((0,),)), f64),
                    ]
                ),
            ),
        ),
        custom_ops={"bad": bad_op},
    )
    with pytest.raises(VectroTypeError):
        eval_kernel_ir(kir_bad_op, {"x": np.array(1.0, dtype=f64)})
