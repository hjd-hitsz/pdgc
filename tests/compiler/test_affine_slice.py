from __future__ import annotations

import time
from typing import Any

import numpy as np
import pytest

import pdgc as pg
from pdgc.compiler.autodiff import jvp_graph, vjp_graph
from pdgc.compiler.ir import BatchLoop, KernelIR, StridedLoad, StridedStore
from pdgc.compiler.ir import tensor_ir as tir
from pdgc.compiler.passes import lift_graph_vmap, optimize_and_lower
from pdgc.compiler.runtime.interpreter import InterpreterKernel, eval_tensor_graph
from pdgc.compiler.runtime.llvm import compile_kernel_llvm
from pdgc.compiler.runtime.llvm._simd_emit import detect_simd_width
from pdgc.compiler.runtime.llvm.kernel_emit import emit_kernel_module, has_range_entry
from pdgc.frontend.tracer import trace_function
from pdgc.testing import (
    assert_allclose_tree,
    check_grad,
    check_hvp,
    check_jvp,
    check_vjp,
    check_zero_batch_safety,
)
from pdgc.typing.shapes import SymDim


def _assert_llvm_interpreter_parity(
    prog: tir.TracedProgram,
    kir: KernelIR,
    inputs: list[np.ndarray],
    dim_values: dict[SymDim, int],
    *,
    rtol: float = 1e-11,
    atol: float = 1e-11,
) -> tuple[tuple[np.ndarray, ...], str]:
    llvm_kernel = compile_kernel_llvm(kir)
    llvm_outs = llvm_kernel.call(inputs, dim_values)
    interp_outs = InterpreterKernel(kir).call(inputs, dim_values)
    tensor_outs = eval_tensor_graph(prog.graph, prog.output_ids, inputs)
    assert_allclose_tree(llvm_outs, interp_outs, rtol=rtol, atol=atol)
    assert_allclose_tree(llvm_outs, tensor_outs, rtol=rtol, atol=atol)
    ir_txt = llvm_kernel.llvm_ir if llvm_kernel.llvm_ir is not None else str(
        emit_kernel_module(kir)
    )
    return llvm_outs, ir_txt


def test_finite_diff_1d_2d_and_dynamic_zero_copy_simd_and_compile_speed() -> None:
    rng = np.random.default_rng(201)
    simd_w = detect_simd_width(np.dtype(np.float64))

    x1 = rng.standard_normal(10000)
    t0 = time.perf_counter()
    prog1 = trace_function(lambda a: a[1:] - a[:-1], (x1,), dynamic_axes={0: {}})
    kir1 = optimize_and_lower(prog1.graph, prog1.output_ids, name="diff_1d")
    kernel1 = compile_kernel_llvm(kir1)
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    assert elapsed_ms < 200.0
    assert any(n.op == tir.TensorOp.AFFINE_SLICE for n in prog1.graph.nodes)
    assert not any(n.op == tir.TensorOp.SLICE_INNER for n in prog1.graph.nodes)
    assert kir1.workspaces == ()
    assert len(kir1.stages) == 1 and isinstance(kir1.stages[0], BatchLoop)
    assert has_range_entry(kir1)
    assert sum(isinstance(ld, StridedLoad) for ld in kir1.stages[0].loads) == 2
    raw_ir1 = str(emit_kernel_module(kir1))
    if simd_w >= 4:
        assert f"<{simd_w} x double>" in raw_ir1
    (out1,) = kernel1.call([x1], {})
    (interp1,) = InterpreterKernel(kir1).call([x1], {})
    assert_allclose_tree(out1, interp1, rtol=1e-12, atol=1e-12)
    assert_allclose_tree(out1, x1[1:] - x1[:-1], rtol=1e-12, atol=1e-12)

    x2 = rng.standard_normal((4, 10000))
    t1 = time.perf_counter()
    prog2 = trace_function(lambda a: a[:, 1:] - a[:, :-1], (x2,), dynamic_axes={0: {}})
    kir2 = optimize_and_lower(prog2.graph, prog2.output_ids, name="diff_2d")
    kernel2 = compile_kernel_llvm(kir2)
    assert (time.perf_counter() - t1) * 1e3 < 200.0
    (out2,) = kernel2.call([x2], {})
    (interp2,) = InterpreterKernel(kir2).call([x2], {})
    assert_allclose_tree(out2, interp2, rtol=1e-12, atol=1e-12)
    assert kir2.workspaces == ()
    assert len(kir2.stages) == 1 and isinstance(kir2.stages[0], BatchLoop)
    assert kir2.stages[0].loop_dims == (4, 9999)
    raw_ir2 = str(emit_kernel_module(kir2))
    if simd_w >= 4:
        assert f"<{simd_w} x double>" in raw_ir2
    assert_allclose_tree(out2, x2[:, 1:] - x2[:, :-1], rtol=1e-12, atol=1e-12)

    sym_b = SymDim("B")
    x_dyn = rng.standard_normal((8, 10000))
    prog_d = trace_function(
        lambda a: a[:, 1:] - a[:, :-1], (x_dyn,), dynamic_axes={0: {0: sym_b}}
    )
    kir_d = optimize_and_lower(prog_d.graph, prog_d.output_ids, name="diff_dyn")
    assert kir_d.workspaces == ()
    assert len(kir_d.stages) == 1 and isinstance(kir_d.stages[0], BatchLoop)
    assert kir_d.stages[0].loop_dims == (sym_b, 9999)
    assert has_range_entry(kir_d)
    raw_ird = str(emit_kernel_module(kir_d))
    if simd_w >= 4:
        assert f"<{simd_w} x double>" in raw_ird
    for b_len in (0, 1, 8):
        xb = rng.standard_normal((b_len, 10000))
        (out_b,), _ = _assert_llvm_interpreter_parity(prog_d, kir_d, [xb], {sym_b: b_len})
        assert_allclose_tree(out_b, xb[:, 1:] - xb[:, :-1], rtol=1e-12, atol=1e-12)

    prog_sum = trace_function(
        lambda a: np.sum((a[1:] - a[:-1]) ** 2), (x1,), dynamic_axes={0: {}}
    )
    kir_sum = optimize_and_lower(prog_sum.graph, prog_sum.output_ids, name="diff_sq_sum")
    assert kir_sum.workspaces == ()
    assert len(kir_sum.stages) == 1 and isinstance(kir_sum.stages[0], BatchLoop)
    raw_ir_sum = str(emit_kernel_module(kir_sum))
    if simd_w >= 4:
        assert f"<{simd_w} x double>" in raw_ir_sum
    (out_sum,), _ = _assert_llvm_interpreter_parity(
        prog_sum, kir_sum, [x1], {}, rtol=1e-10, atol=1e-10
    )
    assert_allclose_tree(out_sum, np.sum((x1[1:] - x1[:-1]) ** 2), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_non_unit_strides_rank_reducing_multidim_and_empty_slices(
    np_dt: type[np.floating],
) -> None:
    rng = np.random.default_rng(202)
    tol = 1e-11 if np_dt is np.float64 else 1e-5
    x_2d = rng.standard_normal((10000, 4)).astype(np_dt)
    x_1d = rng.standard_normal(10000).astype(np_dt)
    x_3d = rng.standard_normal((20, 10, 8)).astype(np_dt)

    cases: list[tuple[str, Any, np.ndarray, bool]] = [
        ("col0", lambda a: a[:, 0], x_2d, True),
        ("cols14", lambda a: a[:, 1:4] * np_dt(2.5) + np_dt(1.0), x_2d, True),
        ("step2", lambda a: a[::2], x_1d, True),
        ("rev1d", lambda a: a[::-1], x_1d, True),
        ("strided2d", lambda a: a[10:9000:3, 1::2], x_2d, True),
        ("neg2d", lambda a: a[100:20:-3, ::-1], x_2d, True),
        ("slice3d", lambda a: a[1::2, :, 2:7:2], x_3d, True),
        ("newaxis", lambda a: a[:, None, 1:4], x_2d, True),
        ("small_tail", lambda a: a[0, 1:4] + a[9999, 1:4], x_2d, True),
        ("empty_1d", lambda a: a[5:5], x_1d, True),
        ("empty_2d", lambda a: a[:, 2:2], x_2d, True),
        ("empty_oob_start", lambda a: a[10000:], x_1d, True),
        ("computed_src", lambda a: (a * np_dt(2.0) + np_dt(1.0))[1:] - a[:-1], x_1d, False),
        ("reshaped_src", lambda a: a.reshape(100, 100)[::2, 1::3], x_1d, True),
    ]
    for name, fn, arr, expect_zero_ws in cases:
        prog = trace_function(fn, (arr,), dynamic_axes={0: {}})
        kir = optimize_and_lower(prog.graph, prog.output_ids, name=f"sl_{name}")
        if expect_zero_ws:
            assert kir.workspaces == (), f"{name} unexpectedly allocated workspaces"
        (out,), _ = _assert_llvm_interpreter_parity(prog, kir, [arr], {}, rtol=tol, atol=tol)
        assert_allclose_tree(out, fn(arr), rtol=tol, atol=tol)

    sym_b = SymDim("B")
    x_dyn = rng.standard_normal((6, 10000)).astype(np_dt)
    prog_col = trace_function(lambda a: a[:, 5], (x_dyn,), dynamic_axes={0: {0: sym_b}})
    kir_col = optimize_and_lower(prog_col.graph, prog_col.output_ids, name="dyn_col5")
    assert kir_col.workspaces == ()
    for b_len in (0, 1, 6):
        xb = rng.standard_normal((b_len, 10000)).astype(np_dt)
        (out_c,), _ = _assert_llvm_interpreter_parity(
            prog_col, kir_col, [xb], {sym_b: b_len}, rtol=tol, atol=tol
        )
        assert_allclose_tree(out_c, xb[:, 5], rtol=tol, atol=tol)


def test_affine_slice_grad_second_order_and_dynamic_ad() -> None:
    rng = np.random.default_rng(203)

    x_small = rng.standard_normal(80)
    w_small = rng.standard_normal(80)
    v_small = rng.standard_normal(80)

    def diff_loss(a: Any) -> Any:
        d = a[1:] - a[:-1]
        return np.sum(d * d)

    g_diff = pg.grad(diff_loss, dynamic_axes={0: {}})
    hvp_diff = pg.hvp(diff_loss, dynamic_axes={0: {}})
    g_val = g_diff(x_small)
    expected_g = np.zeros_like(x_small)
    d_ref = x_small[1:] - x_small[:-1]
    expected_g[1:] += 2.0 * d_ref
    expected_g[:-1] -= 2.0 * d_ref
    assert_allclose_tree(g_val, expected_g, rtol=1e-11, atol=1e-11)
    check_grad(diff_loss, g_diff, x_small)
    check_jvp(
        diff_loss,
        lambda a, v: pg.jvp(diff_loss, (a,), (v,), dynamic_axes={0: {}})[1],
        x_small,
        v_small,
    )
    check_vjp(
        diff_loss,
        lambda a, ct: pg.vjp(diff_loss, a, dynamic_axes={0: {}})[1](ct)[0],
        x_small,
        np.array(1.0),
    )
    check_hvp(diff_loss, hvp_diff, x_small, v_small)

    x_big = rng.standard_normal(10000)
    t0 = time.perf_counter()
    g_big_fn = pg.grad(diff_loss, dynamic_axes={0: {}})
    g_big = g_big_fn(x_big)
    assert (time.perf_counter() - t0) * 1e3 < 500.0
    g_big_interp = pg.grad(diff_loss, dynamic_axes={0: {}}, backend="interpreter")(x_big)
    assert_allclose_tree(g_big, g_big_interp, rtol=1e-11, atol=1e-11)
    d_big = x_big[1:] - x_big[:-1]
    exp_big = np.zeros_like(x_big)
    exp_big[1:] += 2.0 * d_big
    exp_big[:-1] -= 2.0 * d_big
    assert_allclose_tree(g_big, exp_big, rtol=1e-11, atol=1e-11)

    vjp_prog = trace_function(diff_loss, (x_small,), dynamic_axes={0: {}})
    vres = vjp_graph(vjp_prog.graph, vjp_prog.output_ids, (vjp_prog.inputs[0].node_id,))
    assert any(n.op == tir.TensorOp.AFFINE_SCATTER_ADD for n in vres.graph.nodes)
    vkir = optimize_and_lower(vres.graph, vres.grad_output_ids, name="diff_vjp")
    assert any(
        isinstance(st, BatchLoop) and any(isinstance(ss, StridedStore) for ss in st.strided_stores)
        for st in vkir.stages
    )
    jres = jvp_graph(vres.graph, vres.grad_output_ids, (vjp_prog.inputs[0].node_id,))
    assert any(n.op == tir.TensorOp.AFFINE_SCATTER_ADD for n in jres.graph.nodes)

    v2res = vjp_graph(vres.graph, vres.grad_output_ids, (vjp_prog.inputs[0].node_id,))
    assert sum(n.op == tir.TensorOp.AFFINE_SLICE for n in v2res.graph.nodes) > sum(
        n.op == tir.TensorOp.AFFINE_SLICE for n in vres.graph.nodes
    )
    v2kir = optimize_and_lower(v2res.graph, v2res.grad_output_ids, name="diff_vjp2")
    (v2_out,) = compile_kernel_llvm(v2kir).call([x_small, np.array(1.0), v_small], {})
    (v2_interp,) = InterpreterKernel(v2kir).call([x_small, np.array(1.0), v_small], {})
    dv = v_small[1:] - v_small[:-1]
    exp_g2 = np.zeros_like(x_small)
    exp_g2[1:] += 2.0 * dv
    exp_g2[:-1] -= 2.0 * dv
    assert_allclose_tree(v2_out, v2_interp, rtol=1e-11, atol=1e-11)
    assert_allclose_tree(v2_out, exp_g2, rtol=1e-11, atol=1e-11)

    def rev_loss(a: Any) -> Any:
        return np.sum(a[::-1] * w_small)

    g_rev = pg.grad(rev_loss, dynamic_axes={0: {}})
    assert_allclose_tree(g_rev(x_small), w_small[::-1], rtol=1e-12, atol=1e-12)
    check_grad(rev_loss, g_rev, x_small)
    check_hvp(rev_loss, pg.hvp(rev_loss, dynamic_axes={0: {}}), x_small, v_small)

    x_2d = rng.standard_normal((80, 4))
    v_2d = rng.standard_normal((80, 4))

    def col_loss(a: Any) -> Any:
        return np.sum(a[:, 0] ** 2 + 3.0 * a[:, 2])

    check_grad(col_loss, pg.grad(col_loss, dynamic_axes={0: {}}), x_2d)
    check_hvp(col_loss, pg.hvp(col_loss, dynamic_axes={0: {}}), x_2d, v_2d)

    def strided_2d_loss(a: Any) -> Any:
        return np.sum(a[5:75:3, 1::2] ** 2)

    check_grad(strided_2d_loss, pg.grad(strided_2d_loss, dynamic_axes={0: {}}), x_2d)
    check_hvp(strided_2d_loss, pg.hvp(strided_2d_loss, dynamic_axes={0: {}}), x_2d, v_2d)

    def empty_loss(a: Any) -> Any:
        return np.sum(a[5:5])

    assert_allclose_tree(
        pg.grad(empty_loss, dynamic_axes={0: {}})(x_small),
        np.zeros_like(x_small),
        rtol=0.0,
        atol=0.0,
    )

    sym_b = SymDim("B")

    def dyn_loss(a: Any) -> Any:
        d = a[:, 1:] - a[:, :-1]
        return np.sum(d * d)

    g_dyn = pg.grad(dyn_loss, dynamic_axes={0: {0: sym_b}})
    for b_len in (0, 1, 5):
        xb = rng.standard_normal((b_len, 80))
        if b_len == 0:
            out0 = check_zero_batch_safety(
                g_dyn, xb, expected_shapes=[(0, 80)], expected_dtypes=[np.float64]
            )
            assert out0.shape == (0, 80)
        else:
            check_grad(dyn_loss, g_dyn, xb)


def test_vmap_affine_slice_and_grad() -> None:
    rng = np.random.default_rng(204)
    x_bat = rng.standard_normal((8, 10000))
    vm_diff = pg.vmap(lambda v: v[1:] - v[:-1])
    assert_allclose_tree(vm_diff(x_bat), x_bat[:, 1:] - x_bat[:, :-1], rtol=1e-12, atol=1e-12)
    x_zero = rng.standard_normal((0, 10000))
    out_z = check_zero_batch_safety(
        vm_diff, x_zero, expected_shapes=[(0, 9999)], expected_dtypes=[np.float64]
    )
    assert out_z.shape == (0, 9999)

    x_g = rng.standard_normal((6, 80))

    def vmap_diff_loss(m: Any) -> Any:
        diffs = pg.vmap(lambda v: v[1:] - v[:-1])(m)
        return np.sum(diffs * diffs)

    g_vm = pg.grad(vmap_diff_loss, dynamic_axes={0: {0: SymDim("B")}})
    vg_out = g_vm(x_g)
    exp_vg = np.zeros_like(x_g)
    dg = x_g[:, 1:] - x_g[:, :-1]
    exp_vg[:, 1:] += 2.0 * dg
    exp_vg[:, :-1] -= 2.0 * dg
    assert_allclose_tree(vg_out, exp_vg, rtol=1e-11, atol=1e-11)
    check_grad(vmap_diff_loss, g_vm, x_g)

    static_vm_slice = pg.jit(
        lambda m: pg.vmap(lambda v: v[::2] + v[1::2])(m),
        dynamic_axes={0: {}},
    )
    assert_allclose_tree(
        static_vm_slice(x_g), x_g[:, ::2] + x_g[:, 1::2], rtol=1e-12, atol=1e-12
    )

    static_vm_grad = pg.grad(vmap_diff_loss, dynamic_axes={0: {}})
    assert_allclose_tree(static_vm_grad(x_g), exp_vg, rtol=1e-11, atol=1e-11)

    single_prog = trace_function(
        lambda v: np.sum((v[1:] - v[:-1]) ** 2), (x_g[0],), dynamic_axes={0: {}}
    )
    single_vjp = vjp_graph(
        single_prog.graph, single_prog.output_ids, (single_prog.inputs[0].node_id,)
    )
    env_graph = tir.TensorGraph(
        nodes=[
            tir.TensorNode(
                n.id,
                tir.TensorOp.ENV_ARG,
                (),
                n.shape,
                n.dtype,
                tir.EnvArgPayload(0 if n.id == single_prog.inputs[0].node_id else 1),
            )
            if n.op == tir.TensorOp.INPUT
            else n
            for n in single_vjp.graph.nodes
        ]
    )
    for b_dim in (SymDim("VB"), 6):
        lg, louts, _ = lift_graph_vmap(env_graph, single_vjp.grad_output_ids, b_dim, {0})
        in_nodes = [
            tir.TensorNode(
                n.id,
                tir.TensorOp.INPUT,
                (),
                n.shape,
                n.dtype,
                tir.InputPayload(f"in_{n.payload.slot}", n.payload.slot, n.payload.slot),
            )
            if n.op == tir.TensorOp.ENV_ARG and isinstance(n.payload, tir.EnvArgPayload)
            else n
            for n in lg.nodes
        ]
        lkir = optimize_and_lower(tir.TensorGraph(nodes=in_nodes), louts, name="lifted_scatter")
        dvals = {b_dim: 6} if isinstance(b_dim, SymDim) else {}
        (l_llvm,) = compile_kernel_llvm(lkir).call([x_g, np.array(1.0)], dvals)
        (l_int,) = InterpreterKernel(lkir).call([x_g, np.array(1.0)], dvals)
        assert_allclose_tree(l_llvm, l_int, rtol=1e-11, atol=1e-11)
        assert_allclose_tree(l_llvm, exp_vg, rtol=1e-11, atol=1e-11)


def test_small_tensors_keep_slice_inner() -> None:
    rng = np.random.default_rng(205)
    x_s1 = rng.standard_normal(16)
    p1 = trace_function(lambda a: a[1:] - a[:-1], (x_s1,), dynamic_axes={0: {}})
    assert any(n.op == tir.TensorOp.SLICE_INNER for n in p1.graph.nodes)
    assert not any(n.op == tir.TensorOp.AFFINE_SLICE for n in p1.graph.nodes)

    x_s2 = rng.standard_normal((8, 4))
    p2 = trace_function(lambda a: a[:, 0], (x_s2,), dynamic_axes={0: {}})
    assert any(n.op == tir.TensorOp.SLICE_INNER for n in p2.graph.nodes)
    assert not any(n.op == tir.TensorOp.AFFINE_SLICE for n in p2.graph.nodes)
