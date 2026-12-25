from __future__ import annotations

import time
from typing import Any

import numpy as np
import pytest
from scipy.special import logsumexp as scipy_logsumexp

import pdgc as pg
from pdgc.compiler.ir import BatchLoop, KernelIR
from pdgc.compiler.ir import tensor_ir as tir
from pdgc.compiler.passes import optimize_and_lower
from pdgc.compiler.runtime.interpreter import InterpreterKernel, eval_kernel_ir
from pdgc.compiler.runtime.llvm import compile_kernel_llvm
from pdgc.compiler.runtime.llvm._simd_emit import detect_simd_width
from pdgc.compiler.runtime.llvm.kernel_emit import emit_kernel_module, has_range_entry
from pdgc.frontend.tracer import trace_function
from pdgc.testing import assert_allclose_tree, check_grad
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


def test_axis_split_plan_shapes_and_small_tensor_fast_path() -> None:
    rng = np.random.default_rng(101)
    sym_b = SymDim("B")
    cases: list[
        tuple[tuple[int, ...], dict[int | str, Any], tuple[Any, ...], tuple[int, ...]]
    ] = [
        ((10000, 4), {0: {}}, (10000,), (4,)),
        ((50, 8, 8, 8), {0: {}}, (50, 8, 8), (8,)),
        ((4, 10000), {0: {}}, (4, 10000), ()),
        ((500,), {0: {}}, (500,), ()),
        ((128, 128), {0: {}}, (128, 128), ()),
        ((5, 10000, 4), {0: {0: sym_b}}, (sym_b, 10000), (4,)),
        ((5, 4, 10000), {0: {0: sym_b}}, (sym_b, 4, 10000), ()),
        ((6, 6), {0: {}}, (), (6, 6)),
        ((8, 8), {0: {}}, (), (8, 8)),
        ((5, 6, 6), {0: {0: sym_b}}, (sym_b,), (6, 6)),
    ]
    for arr_shape, dyn_axes, exp_loop, exp_unroll in cases:
        x = rng.standard_normal(arr_shape)
        prog = trace_function(lambda a: a * 2.0 + 1.0, (x,), dynamic_axes=dyn_axes)
        kir = optimize_and_lower(prog.graph, prog.output_ids, name="plan_check")
        assert len(kir.stages) == 1
        stage = kir.stages[0]
        assert isinstance(stage, BatchLoop)
        assert stage.loop_dims == exp_loop
        assert stage.stores[0].inner_shape == exp_unroll
        dim_vals = {sym_b: arr_shape[0]} if sym_b in kir.sym_dims else {}
        (out,) = _parity(kir, [x], dim_vals)
        np.testing.assert_allclose(out, x * 2.0 + 1.0, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_multidim_innermost_simd_ir_and_broadcast_parity(np_dt: type[np.floating]) -> None:
    dt = np.dtype(np_dt)
    tol = 1e-11 if dt == np.dtype(np.float64) else 1e-4
    rng = np.random.default_rng(202)
    sym_b = SymDim("B")
    pg.reset_config()
    try:
        pg.config.update("enable_simd", True)
        w = detect_simd_width(dt)
        vec_tok = f"<{w} x {'double' if dt == np.dtype(np.float64) else 'float'}>"

        a4 = rng.standard_normal((4, 10003)).astype(dt)
        b_col = rng.standard_normal((4, 1)).astype(dt)
        b_row = rng.standard_normal((1, 10003)).astype(dt)
        b_1d = rng.standard_normal((10003,)).astype(dt)
        prog_4 = trace_function(
            lambda x, c, r, v: x * c + r - v,
            (a4, b_col, b_row, b_1d),
            dynamic_axes={0: {}, 1: {}, 2: {}, 3: {}},
        )
        kir_4 = optimize_and_lower(prog_4.graph, prog_4.output_ids, name="simd_4x10003")
        assert len(kir_4.stages) == 1
        assert isinstance(kir_4.stages[0], BatchLoop)
        assert kir_4.stages[0].loop_dims == (4, 10003)
        if w > 1:
            assert vec_tok in str(emit_kernel_module(kir_4))
        (out_4,) = _parity(kir_4, [a4, b_col, b_row, b_1d], {}, rtol=tol, atol=tol)
        np.testing.assert_allclose(out_4, a4 * b_col + b_row - b_1d, rtol=tol, atol=tol)

        m128 = rng.standard_normal((128, 128)).astype(dt)
        s_val = np.array(1.75, dtype=dt)
        prog_128 = trace_function(
            lambda x, s: x * x + s, (m128, s_val), dynamic_axes={0: {}, 1: {}}
        )
        kir_128 = optimize_and_lower(prog_128.graph, prog_128.output_ids, name="simd_128x128")
        assert len(kir_128.stages) == 1
        assert isinstance(kir_128.stages[0], BatchLoop)
        assert kir_128.stages[0].loop_dims == (128, 128)
        if w > 1:
            assert vec_tok in str(emit_kernel_module(kir_128))
        (out_128,) = _parity(kir_128, [m128, s_val], {}, rtol=tol, atol=tol)
        np.testing.assert_allclose(out_128, m128 * m128 + s_val, rtol=tol, atol=tol)

        prog_r4 = trace_function(
            lambda x, c: np.sum(x * c, axis=1), (a4, b_col), dynamic_axes={0: {}, 1: {}}
        )
        kir_r4 = optimize_and_lower(prog_r4.graph, prog_r4.output_ids, name="simd_red_4x10003")
        assert len(kir_r4.stages) == 1
        assert isinstance(kir_r4.stages[0], BatchLoop)
        assert kir_r4.stages[0].loop_dims == (4, 10003)
        assert len(kir_r4.stages[0].reductions) == 1
        if w > 1:
            ir_r4 = str(emit_kernel_module(kir_r4))
            assert vec_tok in ir_r4
            assert "llvm.vector.reduce.fadd" in ir_r4
        (out_r4,) = _parity(kir_r4, [a4, b_col], {}, rtol=tol, atol=tol)
        np.testing.assert_allclose(out_r4, np.sum(a4 * b_col, axis=1), rtol=tol, atol=tol)

        a_tall = rng.standard_normal((10000, 4)).astype(dt)
        b_v4 = rng.standard_normal((4,)).astype(dt)
        b_c1 = rng.standard_normal((10000, 1)).astype(dt)
        prog_tall = trace_function(
            lambda x, v, c: x + v + c, (a_tall, b_v4, b_c1), dynamic_axes={0: {}, 1: {}, 2: {}}
        )
        kir_tall = optimize_and_lower(prog_tall.graph, prog_tall.output_ids, name="bcast_10000x4")
        assert len(kir_tall.stages) == 1
        (out_tall,) = _parity(kir_tall, [a_tall, b_v4, b_c1], {}, rtol=tol, atol=tol)
        np.testing.assert_allclose(out_tall, a_tall + b_v4 + b_c1, rtol=tol, atol=tol)

        b_dyn_t = rng.standard_normal((3, 10000, 4)).astype(dt)
        b_dyn_c = rng.standard_normal((3, 1, 4)).astype(dt)
        prog_dt = trace_function(
            lambda x, y, v: x + y + v,
            (b_dyn_t, b_dyn_c, a_tall),
            dynamic_axes={0: {0: sym_b}, 1: {0: sym_b}, 2: {}},
        )
        kir_dt = optimize_and_lower(prog_dt.graph, prog_dt.output_ids, name="dyn_10000x4")
        assert len(kir_dt.stages) == 1
        kern_dt = compile_kernel_llvm(kir_dt)
        ikern_dt = InterpreterKernel(kir_dt)
        for b_len in (0, 1, 16):
            xb = rng.standard_normal((b_len, 10000, 4)).astype(dt)
            yb = rng.standard_normal((b_len, 1, 4)).astype(dt)
            r_ll = kern_dt.call([xb, yb, a_tall], {sym_b: b_len})
            r_in = ikern_dt.call([xb, yb, a_tall], {sym_b: b_len})
            assert_allclose_tree(r_ll, r_in, rtol=tol, atol=tol)
            np.testing.assert_allclose(r_ll[0], xb + yb + a_tall, rtol=tol, atol=tol)

        b_dyn_w = rng.standard_normal((3, 4, 10003)).astype(dt)
        b_dyn_s = rng.standard_normal((3, 1, 1)).astype(dt)
        prog_dw = trace_function(
            lambda x, s, r: x * s + r,
            (b_dyn_w, b_dyn_s, b_row),
            dynamic_axes={0: {0: sym_b}, 1: {0: sym_b}, 2: {}},
        )
        kir_dw = optimize_and_lower(prog_dw.graph, prog_dw.output_ids, name="dyn_4x10003")
        assert len(kir_dw.stages) == 1
        if w > 1:
            assert vec_tok in str(emit_kernel_module(kir_dw))
        kern_dw = compile_kernel_llvm(kir_dw)
        ikern_dw = InterpreterKernel(kir_dw)
        for b_len in (0, 1, 5):
            xb = rng.standard_normal((b_len, 4, 10003)).astype(dt)
            sb = rng.standard_normal((b_len, 1, 1)).astype(dt)
            r_ll = kern_dw.call([xb, sb, b_row], {sym_b: b_len})
            r_in = ikern_dw.call([xb, sb, b_row], {sym_b: b_len})
            assert_allclose_tree(r_ll, r_in, rtol=tol, atol=tol)
            np.testing.assert_allclose(r_ll[0], xb * sb + b_row, rtol=tol, atol=tol)

        const_col = np.array([[1.0], [-2.0], [3.0], [-4.0]], dtype=dt)
        prog_cc = trace_function(lambda x: x + const_col, (a4,), dynamic_axes={0: {}})
        kir_cc = optimize_and_lower(prog_cc.graph, prog_cc.output_ids, name="nonuniform_const_col")
        (out_cc,) = _parity(kir_cc, [a4], {}, rtol=tol, atol=tol)
        np.testing.assert_allclose(out_cc, a4 + const_col, rtol=tol, atol=tol)
    finally:
        pg.reset_config()


def test_large_static_reductions_parity_fusion_and_grad() -> None:
    rng = np.random.default_rng(303)
    sym_b = SymDim("B")
    x_500 = rng.standard_normal((500,))
    x_tall = rng.standard_normal((10000, 4))
    x_wide = rng.standard_normal((4, 10000))
    x_sq = rng.standard_normal((128, 128))
    x_dyn = rng.standard_normal((3, 10000, 4))

    prog_fuse = trace_function(
        lambda x: np.sum(x, axis=1) + 1.0, (x_tall,), dynamic_axes={0: {}}
    )
    kir_fuse = optimize_and_lower(prog_fuse.graph, prog_fuse.output_ids, name="fuse_unroll_red")
    assert len(kir_fuse.stages) == 1
    assert len(kir_fuse.workspaces) == 0
    assert isinstance(kir_fuse.stages[0], BatchLoop)
    assert kir_fuse.stages[0].loop_dims == (10000,)
    assert len(kir_fuse.stages[0].reductions) == 0
    (out_fuse,) = _parity(kir_fuse, [x_tall], {})
    np.testing.assert_allclose(out_fuse, np.sum(x_tall, axis=1) + 1.0, rtol=1e-11, atol=1e-11)

    red_configs: list[tuple[np.ndarray, dict[int | str, Any], Any]] = [
        (x_500, {0: {}}, 0),
        (rng.standard_normal((200, 4)), {0: {}}, 0),
        (rng.standard_normal((200, 4)), {0: {}}, 1),
        (rng.standard_normal((200, 4)), {0: {}}, (0, 1)),
        (rng.standard_normal((4, 200)), {0: {}}, 0),
        (rng.standard_normal((4, 200)), {0: {}}, 1),
        (rng.standard_normal((4, 200)), {0: {}}, (0, 1)),
        (rng.standard_normal((16, 16)), {0: {}}, 0),
        (rng.standard_normal((16, 16)), {0: {}}, 1),
        (rng.standard_normal((16, 16)), {0: {}}, (0, 1)),
        (rng.standard_normal((3, 200, 4)), {0: {0: sym_b}}, 0),
        (rng.standard_normal((3, 200, 4)), {0: {0: sym_b}}, 1),
        (rng.standard_normal((3, 200, 4)), {0: {0: sym_b}}, 2),
        (rng.standard_normal((3, 200, 4)), {0: {0: sym_b}}, (1, 2)),
    ]
    for arr, dyn_axes, ax in red_configs:
        for kd in (False, True):
            for kind, fn, ref_fn in (
                ("sum", lambda a, _ax=ax, _kd=kd: np.sum(a, axis=_ax, keepdims=_kd), np.sum),
                ("max", lambda a, _ax=ax, _kd=kd: np.max(a, axis=_ax, keepdims=_kd), np.max),
                ("min", lambda a, _ax=ax, _kd=kd: np.min(a, axis=_ax, keepdims=_kd), np.min),
                (
                    "lse",
                    lambda a, _ax=ax, _kd=kd: pg.logsumexp(a, axis=_ax, keepdims=_kd),
                    scipy_logsumexp,
                ),
            ):
                if kind == "lse" and ax == 0 and sym_b in dyn_axes[0].values():
                    continue
                prog = trace_function(fn, (arr,), dynamic_axes=dyn_axes)
                kir = optimize_and_lower(prog.graph, prog.output_ids, name=f"red_{kind}")
                dim_vals = {sym_b: arr.shape[0]} if sym_b in kir.sym_dims else {}
                (out,) = _parity(kir, [arr], dim_vals, rtol=1e-10, atol=1e-10)
                ref = np.asarray(ref_fn(arr, axis=ax, keepdims=kd))
                np.testing.assert_allclose(out, ref, rtol=1e-10, atol=1e-10)

    big_configs: list[tuple[np.ndarray, dict[int | str, Any], Any]] = [
        (x_tall, {0: {}}, 0),
        (x_wide, {0: {}}, 1),
        (x_sq, {0: {}}, (0, 1)),
        (x_dyn, {0: {0: sym_b}}, 1),
    ]
    for arr, dyn_axes, ax in big_configs:
        for kind, fn, ref_fn in (
            ("sum", lambda a, _ax=ax: np.sum(a, axis=_ax), np.sum),
            ("max", lambda a, _ax=ax: np.max(a, axis=_ax), np.max),
            ("min", lambda a, _ax=ax: np.min(a, axis=_ax), np.min),
            ("lse", lambda a, _ax=ax: pg.logsumexp(a, axis=_ax), scipy_logsumexp),
        ):
            prog = trace_function(fn, (arr,), dynamic_axes=dyn_axes)
            kir = optimize_and_lower(prog.graph, prog.output_ids, name=f"big_{kind}")
            dim_vals = {sym_b: arr.shape[0]} if sym_b in kir.sym_dims else {}
            (out,) = _parity(kir, [arr], dim_vals, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(
                out, np.asarray(ref_fn(arr, axis=ax)), rtol=1e-10, atol=1e-10
            )

    x_dyn_sm = rng.standard_normal((3, 200, 4))
    for b_len in (0, 1, 5):
        xb = rng.standard_normal((b_len, 200, 4))
        for fn, ref_fn, zero_shape in (
            (lambda a: np.sum(a, axis=1), lambda a: np.sum(a, axis=1), (0, 4)),
            (lambda a: np.sum(a, axis=0), lambda a: np.sum(a, axis=0), (200, 4)),
            (
                lambda a: pg.logsumexp(a, axis=(1, 2)),
                lambda a: np.asarray(scipy_logsumexp(a, axis=(1, 2))),
                (0,),
            ),
        ):
            prog = trace_function(fn, (x_dyn_sm,), dynamic_axes={0: {0: sym_b}})
            kir = optimize_and_lower(prog.graph, prog.output_ids, name="dyn_red_zero")
            (out,) = _parity(kir, [xb], {sym_b: b_len}, rtol=1e-10, atol=1e-10)
            if b_len > 0:
                np.testing.assert_allclose(out, np.asarray(ref_fn(xb)), rtol=1e-10, atol=1e-10)
            else:
                assert out.shape == zero_shape

    x_neginf = np.full((4, 200), -np.inf, dtype=np.float64)
    prog_ni = trace_function(
        lambda a: pg.logsumexp(a, axis=1), (x_neginf,), dynamic_axes={0: {}}
    )
    kir_ni = optimize_and_lower(prog_ni.graph, prog_ni.output_ids, name="lse_neginf")
    (out_ni,) = _parity(kir_ni, [x_neginf], {})
    assert np.all(np.isneginf(out_ni))

    x_mix = np.full((4, 200), -np.inf, dtype=np.float64)
    x_mix[0, 17] = 2.5
    x_mix[1, 33] = np.inf
    x_mix[2, :] = np.linspace(-5.0, 5.0, 200)
    (out_mix,) = _parity(kir_ni, [x_mix], {})
    np.testing.assert_allclose(out_mix[0], 2.5, rtol=1e-12, atol=1e-12)
    assert np.isposinf(out_mix[1])
    np.testing.assert_allclose(
        out_mix[2], np.asarray(scipy_logsumexp(x_mix[2])), rtol=1e-12, atol=1e-12
    )
    assert np.isneginf(out_mix[3])

    x_empty0 = np.empty((0, 200), dtype=np.float64)
    prog_e0 = trace_function(
        lambda a: pg.logsumexp(a, axis=0), (x_empty0,), dynamic_axes={0: {}}
    )
    kir_e0 = optimize_and_lower(prog_e0.graph, prog_e0.output_ids, name="lse_empty0")
    (out_e0,) = _parity(kir_e0, [x_empty0], {})
    assert out_e0.shape == (200,) and np.all(np.isneginf(out_e0))

    prog_s0 = trace_function(lambda a: np.sum(a, axis=0), (x_empty0,), dynamic_axes={0: {}})
    kir_s0 = optimize_and_lower(prog_s0.graph, prog_s0.output_ids, name="sum_empty0")
    assert isinstance(kir_s0.stages[0], BatchLoop)
    assert len(kir_s0.stages[0].body.nodes) <= 4
    (out_s0,) = _parity(kir_s0, [x_empty0], {})
    np.testing.assert_array_equal(out_s0, np.zeros((200,), dtype=np.float64))

    pg.reset_config()
    try:
        pg.update_config("inner_unroll_budget", 16)
        g_tall = rng.standard_normal((24, 3))
        g_wide = rng.standard_normal((3, 24))
        g_1d = rng.standard_normal((24,))
        for x_in, axes_list in (
            (g_1d, (0,)),
            (g_tall, (0, 1, (0, 1))),
            (g_wide, (0, 1, (0, 1))),
        ):
            for ax in axes_list:
                for kd in (False, True):
                    for fn in (
                        lambda a, _ax=ax, _kd=kd: np.sum(
                            np.sum(a * a + 0.5 * a, axis=_ax, keepdims=_kd) ** 2
                        ),
                        lambda a, _ax=ax, _kd=kd: np.sum(
                            np.max(a + 0.1 * a * a, axis=_ax, keepdims=_kd)
                        ),
                        lambda a, _ax=ax, _kd=kd: np.sum(
                            np.min(a - 0.1 * a * a, axis=_ax, keepdims=_kd)
                        ),
                        lambda a, _ax=ax, _kd=kd: np.sum(
                            pg.logsumexp(a, axis=_ax, keepdims=_kd) ** 2
                        ),
                    ):
                        check_grad(fn, pg.grad(fn), x_in, rtol=1e-4, atol=1e-5)
    finally:
        pg.reset_config()

    g_lse = pg.grad(lambda a: np.sum(pg.logsumexp(a, axis=1)))(x_wide)
    ref_sm = np.exp(x_wide - np.asarray(scipy_logsumexp(x_wide, axis=1, keepdims=True)))
    np.testing.assert_allclose(g_lse, ref_sm, rtol=1e-10, atol=1e-10)

    g_max = pg.grad(lambda a: np.sum(np.max(a, axis=0)))(x_tall)
    ref_max = (x_tall == np.max(x_tall, axis=0, keepdims=True)).astype(np.float64)
    ref_max = ref_max / np.sum(ref_max, axis=0, keepdims=True)
    np.testing.assert_allclose(g_max, ref_max, rtol=1e-11, atol=1e-11)


def test_large_static_reshape_concat_and_barrier_safety() -> None:
    rng = np.random.default_rng(404)
    sym_b = SymDim("B")
    x = rng.standard_normal((10000, 4))

    for fn, ref in (
        (lambda a: a.reshape(4, 10000) + 1.0, x.reshape(4, 10000) + 1.0),
        (lambda a: a.reshape(40000) * 2.0 - 0.5, x.reshape(40000) * 2.0 - 0.5),
        (lambda a: np.sum(a.reshape(4, 10000), axis=1), np.sum(x.reshape(4, 10000), axis=1)),
        (lambda a: np.sum(a.reshape(40000)), np.sum(x.reshape(40000))),
        (
            lambda a: pg.logsumexp(a.reshape(4, 10000), axis=1),
            np.asarray(scipy_logsumexp(x.reshape(4, 10000), axis=1)),
        ),
        (lambda a: (a + 1.0).reshape(4, 10000) * 2.0, (x + 1.0).reshape(4, 10000) * 2.0),
        (lambda a: (a + 1.0).reshape(4, 10000), (x + 1.0).reshape(4, 10000)),
        (
            lambda a: np.sum((a + 1.0).reshape(10000, 2, 2), axis=2),
            np.sum((x + 1.0).reshape(10000, 2, 2), axis=2),
        ),
    ):
        prog = trace_function(fn, (x,), dynamic_axes={0: {}})
        kir = optimize_and_lower(prog.graph, prog.output_ids, name="reshape_large")
        (out,) = _parity(kir, [x], {}, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(out, ref, rtol=1e-10, atol=1e-10)

    prog_dual = trace_function(
        lambda a: ((a + 1.0).reshape(4, 10000), a + 1.0), (x,), dynamic_axes={0: {}}
    )
    kir_dual = optimize_and_lower(prog_dual.graph, prog_dual.output_ids, name="reshape_dual_out")
    o0, o1 = _parity(kir_dual, [x], {})
    np.testing.assert_allclose(o0, (x + 1.0).reshape(4, 10000))
    np.testing.assert_allclose(o1, x + 1.0)

    a_b = rng.standard_normal((4, 100))
    w_b = rng.standard_normal((4, 100, 4))
    prog_tricky = trace_function(
        lambda a, w: w + (a * 2.0).reshape(100, 4),
        (a_b, w_b),
        dynamic_axes={0: {}, 1: {}},
    )
    kir_tricky = optimize_and_lower(
        prog_tricky.graph, prog_tricky.output_ids, name="reshape_same_domain_barrier"
    )
    (out_tricky,) = _parity(kir_tricky, [a_b, w_b], {})
    np.testing.assert_allclose(
        out_tricky, w_b + (a_b * 2.0).reshape(100, 4), rtol=1e-11, atol=1e-11
    )

    xd = rng.standard_normal((3, 10000, 4))
    prog_dr = trace_function(
        lambda a: np.sum((a + 1.0).reshape(a.shape[0], 4, 10000), axis=2),
        (xd,),
        dynamic_axes={0: {0: sym_b}},
    )
    kir_dr = optimize_and_lower(prog_dr.graph, prog_dr.output_ids, name="dyn_reshape_red")
    kern_dr = compile_kernel_llvm(kir_dr)
    ikern_dr = InterpreterKernel(kir_dr)
    for b_len in (0, 1, 4):
        xb = rng.standard_normal((b_len, 10000, 4))
        r_ll = kern_dr.call([xb], {sym_b: b_len})
        r_in = ikern_dr.call([xb], {sym_b: b_len})
        assert_allclose_tree(r_ll, r_in, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(
            r_ll[0], np.sum((xb + 1.0).reshape(b_len, 4, 10000), axis=2), rtol=1e-10, atol=1e-10
        )

    f64 = np.dtype(np.float64)
    i32 = np.dtype(np.int32)
    gn: list[tir.TensorNode] = []
    gtbl = _add(
        gn, tir.TensorOp.INPUT, (), HybridShape((2000, 2)), f64, tir.InputPayload("t", 0, 0)
    )
    gidx = _add(
        gn, tir.TensorOp.INPUT, (), HybridShape((sym_b,)), i32, tir.InputPayload("i", 1, 1)
    )
    gr = _add(
        gn,
        tir.TensorOp.RESHAPE_INNER,
        (gtbl,),
        HybridShape((1000, 4)),
        f64,
        tir.ReshapeInnerPayload(),
    )
    gg = _add(
        gn, tir.TensorOp.GATHER, (gr, gidx), HybridShape((sym_b, 4)), f64, tir.GatherPayload()
    )
    kir_pg = optimize_and_lower(tir.TensorGraph(nodes=gn), (gg,), name="pinned_large_reshape")
    assert isinstance(kir_pg.stages[0], BatchLoop)
    assert kir_pg.stages[0].loop_dims == (1000,)
    assert len(kir_pg.stages[0].body.nodes) <= 8
    t_arr = rng.standard_normal((2000, 2))
    idx_arr = np.array([0, 17, 999], dtype=i32)
    (out_pg,) = _parity(kir_pg, [t_arr, idx_arr], {sym_b: 3})
    np.testing.assert_array_equal(out_pg, t_arr.reshape(1000, 4)[idx_arr])

    v1 = rng.standard_normal((1000,))
    v2 = rng.standard_normal((1000,))
    prog_st = trace_function(
        lambda a, b: np.stack([a + 1.0, b * 2.0], axis=1), (v1, v2), dynamic_axes={0: {}, 1: {}}
    )
    kir_st = optimize_and_lower(prog_st.graph, prog_st.output_ids, name="stack_split")
    assert len(kir_st.stages) == 1
    assert isinstance(kir_st.stages[0], BatchLoop)
    assert kir_st.stages[0].loop_dims == (1000,)
    (out_st,) = _parity(kir_st, [v1, v2], {})
    np.testing.assert_allclose(out_st, np.stack([v1 + 1.0, v2 * 2.0], axis=1))

    c1 = rng.standard_normal((1000, 2))
    c2 = rng.standard_normal((1000, 3))
    prog_cc = trace_function(
        lambda a, b: np.concatenate([a, b], axis=1), (c1, c2), dynamic_axes={0: {}, 1: {}}
    )
    kir_cc = optimize_and_lower(prog_cc.graph, prog_cc.output_ids, name="concat_axis1_split")
    assert len(kir_cc.stages) == 1
    assert isinstance(kir_cc.stages[0], BatchLoop)
    assert kir_cc.stages[0].loop_dims == (1000,)
    (out_cc,) = _parity(kir_cc, [c1, c2], {})
    np.testing.assert_allclose(out_cc, np.concatenate([c1, c2], axis=1))


def test_large_static_copy_compile_speed_and_multithreaded_range_entry() -> None:
    rng = np.random.default_rng(505)
    x_sq = rng.standard_normal((128, 128))
    x_tall = rng.standard_normal((10000, 4))

    warmup_p = trace_function(lambda a: a, (np.zeros((4,)),), dynamic_axes={0: {}})
    compile_kernel_llvm(optimize_and_lower(warmup_p.graph, warmup_p.output_ids, name="warmup"))

    for arr, fn, exp_loop in (
        (x_sq, lambda a: a, (128, 128)),
        (x_sq, lambda a: (a, a), (128, 128)),
        (x_tall, lambda a: a, (10000,)),
        (x_tall, lambda a: a.reshape(4, 10000), (4, 10000)),
    ):
        t0 = time.perf_counter()
        prog = trace_function(fn, (arr,), dynamic_axes={0: {}})
        kir = optimize_and_lower(prog.graph, prog.output_ids, name="fast_copy")
        kern = compile_kernel_llvm(kir)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 200.0
        assert isinstance(kir.stages[0], BatchLoop)
        assert kir.stages[0].loop_dims == exp_loop
        assert len(kir.stages[0].body.nodes) <= 8
        res_ll = kern.call([arr], {})
        res_in = InterpreterKernel(kir).call([arr], {})
        assert_allclose_tree(res_ll, res_in)

    pg.reset_config()
    try:
        prog_mt = trace_function(lambda a: a * a + 3.0 * a - 1.0, (x_tall,), dynamic_axes={0: {}})
        kir_mt = optimize_and_lower(prog_mt.graph, prog_mt.output_ids, name="static_mt_10000x4")
        assert has_range_entry(kir_mt) is True
        kern_mt = compile_kernel_llvm(kir_mt)
        assert kern_mt.range_fn_address is not None
        with pg.thread_limits(1):
            (r1,) = kern_mt.call([x_tall], {})
        with pg.thread_limits(4):
            (r4,) = kern_mt.call([x_tall], {})
        np.testing.assert_array_equal(r1, r4)
        np.testing.assert_allclose(
            r4, x_tall * x_tall + 3.0 * x_tall - 1.0, rtol=1e-12, atol=1e-12
        )

        x_2d = rng.standard_normal((512, 1000))
        prog_2d = trace_function(lambda a: a * 2.5 + 0.5, (x_2d,), dynamic_axes={0: {}})
        kir_2d = optimize_and_lower(prog_2d.graph, prog_2d.output_ids, name="static_mt_512x1000")
        assert has_range_entry(kir_2d) is True
        kern_2d = compile_kernel_llvm(kir_2d)
        assert kern_2d.range_fn_address is not None
        with pg.thread_limits(1):
            (m1,) = kern_2d.call([x_2d], {})
        with pg.thread_limits(4):
            (m4,) = kern_2d.call([x_2d], {})
        np.testing.assert_array_equal(m1, m4)
        np.testing.assert_allclose(m4, x_2d * 2.5 + 0.5, rtol=1e-12, atol=1e-12)
        assert_allclose_tree(m4, eval_kernel_ir(kir_2d, [x_2d])["out_0"])
    finally:
        pg.reset_config()
