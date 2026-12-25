from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import llvmlite.ir as ir
import numpy as np

import vectro as vt
from vectro.compiler.autodiff._graph_ops import GraphEmitter
from vectro.compiler.autodiff._scalar_jvp import emit_scalar_jvp
from vectro.compiler.autodiff._scalar_vjp import emit_scalar_vjp
from vectro.compiler.ir.kernel_ir import ScalarGraph, ScalarNode
from vectro.compiler.ir.op_registry import scalar_op_specs
from vectro.compiler.ir.tensor_ir import ElementwisePayload, ScalarOp, TensorGraph, TensorOp
from vectro.compiler.runtime._scalar_eval import apply_elementwise_op
from vectro.compiler.runtime.llvm.scalar_emit import emit_scalar_graph
from vectro.frontend import DimInference, GraphBuilder
from vectro.frontend.api import TransformCache
from vectro.frontend.ops.elementwise import dispatch_ufunc
from vectro.testing import assert_allclose_tree, check_jvp, check_vjp
from vectro.typing.shapes import HybridShape, SymDim


def test_scalar_op_four_layer_completeness() -> None:
    specs = scalar_op_specs()
    assert set(specs.keys()) == set(ScalarOp)

    f64 = np.dtype(np.float64)
    b_dt = np.dtype(np.bool_)
    dims = DimInference()
    b = SymDim("B")
    dims.register(b, 4, locked=True, explicit=True)
    gb = GraphBuilder(dims=dims)
    xf = gb.input("xf", HybridShape((b,)), f64, 0)
    yf = gb.input("yf", HybridShape((b,)), f64, 1)
    mb = gb.input("mb", HybridShape((b,)), b_dt, 2)
    nb = gb.input("nb", HybridShape((b,)), b_dt, 3)

    x_val = np.array([1.2, 1.5, 1.8], dtype=f64)
    y_val = np.array([0.4, 0.7, 1.1], dtype=f64)
    m_val = np.array([True, False, True], dtype=b_dt)
    n_val = np.array([False, True, True], dtype=b_dt)

    for op, spec in specs.items():
        if spec.np_name is None and op not in (ScalarOp.CAST, ScalarOp.SELECT):
            continue

        if spec.np_name is not None:
            ufunc = getattr(np, spec.np_name)
            if op in (ScalarOp.ARCSIN, ScalarOp.ARCCOS, ScalarOp.ATANH):
                eval_args = [np.array([0.2, 0.4, 0.6], dtype=f64)]
            elif spec.num_kind == "bool":
                eval_args = [m_val] if spec.arity == 1 else [m_val, n_val]
            elif spec.num_kind == "cmp":
                eval_args = [x_val, y_val]
            else:
                eval_args = [x_val] if spec.arity == 1 else [x_val, y_val]

            if spec.num_kind == "bool":
                traced_args = (mb,) if spec.arity == 1 else (mb, nb)
                out_dt = b_dt
            elif spec.num_kind == "cmp":
                traced_args = (xf, yf)
                out_dt = b_dt
            else:
                traced_args = (xf,) if spec.arity == 1 else (xf, yf)
                out_dt = f64

            traced_out = dispatch_ufunc(gb, ufunc, traced_args, {})
            tnode = gb.node(traced_out.node_id)
            assert tnode.op is TensorOp.ELEMENTWISE
            assert tnode.payload == ElementwisePayload(scalar_op=op)

            actual = apply_elementwise_op(op, eval_args, out_dt)
            expected = np.asarray(ufunc(*eval_args))
            assert actual.dtype == out_dt
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

            ad_em_v = GraphEmitter(TensorGraph())
            in_dts = [b_dt if spec.num_kind == "bool" else f64] * spec.arity
            in_ids = [
                ad_em_v.add_input(f"a{i}", HybridShape((b,)), dt) for i, dt in enumerate(in_dts)
            ]
            dy_id = ad_em_v.add_input("dy", HybridShape((b,)), out_dt)
            out_id = ad_em_v.elem(op, tuple(in_ids), dtype=out_dt)
            vjp_node = ad_em_v.node(out_id)
            grads = emit_scalar_vjp(ad_em_v, vjp_node, op, dy_id, set(in_ids))
            assert len(grads) == spec.arity
            if spec.num_kind in ("numeric", "float") and op not in (
                ScalarOp.SIGN,
                ScalarOp.FLOOR,
                ScalarOp.CEIL,
            ):
                assert all(g is not None for g in grads)

            ad_em_j = GraphEmitter(TensorGraph())
            in_ids_j = [
                ad_em_j.add_input(f"a{i}", HybridShape((b,)), dt) for i, dt in enumerate(in_dts)
            ]
            tan_ids_j = [
                ad_em_j.add_input(f"t{i}", HybridShape((b,)), dt) for i, dt in enumerate(in_dts)
            ]
            out_id_j = ad_em_j.elem(op, tuple(in_ids_j), dtype=out_dt)
            jvp_node = ad_em_j.node(out_id_j)
            jvp_out = emit_scalar_jvp(ad_em_j, jvp_node, op, tuple(tan_ids_j))
            if spec.num_kind in ("numeric", "float") and op not in (
                ScalarOp.SIGN,
                ScalarOp.FLOOR,
                ScalarOp.CEIL,
            ):
                assert jvp_out is not None
        elif op is ScalarOp.CAST:
            out_dt = np.dtype(np.float32)
            assert apply_elementwise_op(op, [x_val], out_dt).dtype == out_dt
            in_dts = [f64]
        else:
            out_dt = f64
            res = apply_elementwise_op(op, [m_val, x_val, y_val], out_dt)
            np.testing.assert_allclose(res, np.where(m_val, x_val, y_val))
            in_dts = [b_dt, f64, f64]

        mod = ir.Module(name=f"check_{op.value}")
        llvm_tys = [ir.IntType(1) if dt == b_dt else ir.DoubleType() for dt in in_dts]
        ret_ty = ir.IntType(1) if out_dt == b_dt else ir.DoubleType()
        fn = ir.Function(mod, ir.FunctionType(ret_ty, llvm_tys), name="f")
        bb = fn.append_basic_block("entry")
        eb = ir.IRBuilder(bb)
        nodes = [ScalarNode(i, ScalarOp.LOAD, (), dt) for i, dt in enumerate(in_dts)]
        out_nid = len(in_dts)
        nodes.append(ScalarNode(out_nid, op, tuple(range(len(in_dts))), out_dt))
        sgraph = ScalarGraph(nodes=nodes)
        load_vals = {i: fn.args[i] for i in range(len(in_dts))}
        emitted = emit_scalar_graph(eb, eb, mod, sgraph, load_vals, [], {}, {})
        eb.ret(emitted[out_nid])
        assert out_nid in emitted


def test_vjp_jvp_zero_recompilation_and_pullback_reuse() -> None:
    TransformCache.clear()
    rng = np.random.default_rng(101)

    def vec_fn(x: np.ndarray, scale: float = 1.5) -> np.ndarray:
        return np.stack(
            [
                scale * np.sin(x[:, 0]) + x[:, 1] * x[:, 2],
                np.exp(0.2 * x[:, 1]) - scale * x[:, 0] * x[:, 2],
            ],
            axis=-1,
        )

    c0 = TransformCache.compile_count()
    h0 = TransformCache.stats().hits
    for idx, batch in enumerate((1, 4, 16, 64, 0)):
        xv = rng.standard_normal((batch, 3))
        ct1 = rng.standard_normal((batch, 2))
        ct2 = rng.standard_normal((batch, 2))
        y, pull = vt.vjp(vec_fn, xv, static_argnames=("scale",), backend="llvm")
        g1 = pull(ct1)
        g2 = pull(ct2)
        assert y.shape == (batch, 2)
        assert g1[0].shape == (batch, 3) and g2[0].shape == (batch, 3)
        if batch == 4:
            check_vjp(
                vec_fn,
                lambda z, c: vt.vjp(vec_fn, z, static_argnames=("scale",), backend="llvm")[1](c)[0],
                xv,
                ct1,
            )
        assert TransformCache.compile_count() - c0 == 1
        assert TransformCache.stats().hits - h0 >= idx

    c1 = TransformCache.compile_count()
    h1 = TransformCache.stats().hits
    for idx, batch in enumerate((1, 4, 16, 64, 0)):
        xv = rng.standard_normal((batch, 3))
        tv = rng.standard_normal((batch, 3))
        y, dy = vt.jvp(vec_fn, (xv,), (tv,), static_argnames=("scale",), backend="llvm")
        assert y.shape == (batch, 2) and dy.shape == (batch, 2)
        if batch == 4:
            check_jvp(
                vec_fn,
                lambda z, dz: vt.jvp(
                    vec_fn, (z,), (dz,), static_argnames=("scale",), backend="llvm"
                )[1],
                xv,
                tv,
            )
        assert TransformCache.compile_count() - c1 == 1
        assert TransformCache.stats().hits - h1 >= idx

    x_s = rng.standard_normal((5, 3))
    y_def, _ = vt.vjp(vec_fn, x_s, 1.5, static_argnums=(1,), backend="llvm")
    y_alt, _ = vt.vjp(vec_fn, x_s, 2.5, static_argnums=(1,), backend="llvm")
    assert not np.allclose(y_def, y_alt)
    assert TransformCache.compile_count() - c1 == 3

    y_f32, pull_f32 = vt.vjp(vec_fn, x_s.astype(np.float32), backend="llvm")
    assert y_f32.dtype == np.dtype(np.float32)
    assert pull_f32(np.ones_like(y_f32))[0].dtype == np.dtype(np.float32)
    assert TransformCache.compile_count() - c1 == 4


def test_bounded_lru_eviction() -> None:
    vt.reset_config()
    TransformCache.clear()
    rng = np.random.default_rng(202)
    try:
        vt.config.update("cache_max_entries", 2)

        def fn(x: np.ndarray) -> np.ndarray:
            return np.sum(x * x + np.sin(x), axis=-1)

        jit_fn = vt.jit(fn, backend="llvm")
        x2 = rng.standard_normal((4, 2))
        x3 = rng.standard_normal((4, 3))
        x4 = rng.standard_normal((4, 4))

        assert_allclose_tree(jit_fn(x2), fn(x2), rtol=1e-12, atol=1e-12)
        assert_allclose_tree(jit_fn(x3), fn(x3), rtol=1e-12, atol=1e-12)
        assert len(jit_fn.cache) == 2 and jit_fn.compile_count == 2

        assert_allclose_tree(jit_fn(x2), fn(x2), rtol=1e-12, atol=1e-12)
        assert jit_fn.cache.stats.hits == 1

        assert_allclose_tree(jit_fn(x4), fn(x4), rtol=1e-12, atol=1e-12)
        assert len(jit_fn.cache) == 2
        assert jit_fn.cache.stats.evictions == 1
        assert jit_fn.compile_count == 3

        assert_allclose_tree(jit_fn(x2), fn(x2), rtol=1e-12, atol=1e-12)
        assert jit_fn.compile_count == 3

        assert_allclose_tree(jit_fn(x3), fn(x3), rtol=1e-12, atol=1e-12)
        assert len(jit_fn.cache) == 2
        assert jit_fn.cache.stats.evictions == 2
        assert jit_fn.compile_count == 4

        y2, p2 = vt.vjp(fn, x2, backend="llvm")
        y3, _ = vt.vjp(fn, x3, backend="llvm")
        y4, _ = vt.vjp(fn, x4, backend="llvm")
        assert_allclose_tree(y2, fn(x2), rtol=1e-12, atol=1e-12)
        assert_allclose_tree(y3, fn(x3), rtol=1e-12, atol=1e-12)
        assert_allclose_tree(y4, fn(x4), rtol=1e-12, atol=1e-12)
        assert len(TransformCache.cache()) == 2
        assert TransformCache.stats().evictions >= 1
        assert p2(np.ones_like(y2))[0].shape == x2.shape
    finally:
        vt.reset_config()
        TransformCache.clear()


def test_eight_thread_concurrency_stress() -> None:
    TransformCache.clear()
    rng = np.random.default_rng(303)
    batches = (3, 7, 11, 16, 25, 31, 40, 64)
    inputs = [rng.standard_normal((b, 4)) for b in batches]
    tangents = [rng.standard_normal((b, 4)) for b in batches]
    cotangents = [rng.standard_normal((b, 4)) for b in batches]

    def scalar_energy(x: np.ndarray) -> Any:
        return np.sum(0.5 * x * x + np.cos(x))

    def vector_map(x: np.ndarray) -> np.ndarray:
        return x * x + np.sin(x)

    jit_fn = vt.jit(vector_map, backend="llvm")
    vg_fn = vt.value_and_grad(scalar_energy, backend="llvm")
    barrier = threading.Barrier(8)
    vjp_start = TransformCache.compile_count()

    def worker(idx: int) -> None:
        x = inputs[idx]
        v = tangents[idx]
        ct = cotangents[idx]
        exp_vec = x * x + np.sin(x)
        exp_val = np.sum(0.5 * x * x + np.cos(x))
        exp_grad = x - np.sin(x)
        exp_jvp = (2.0 * x + np.cos(x)) * v
        exp_vjp = (2.0 * x + np.cos(x)) * ct

        barrier.wait()
        for _ in range(4):
            assert_allclose_tree(jit_fn(x), exp_vec, rtol=1e-12, atol=1e-12)
            val, grad = vg_fn(x)
            assert_allclose_tree(val, exp_val, rtol=1e-12, atol=1e-12)
            assert_allclose_tree(grad, exp_grad, rtol=1e-12, atol=1e-12)
            yv, pull = vt.vjp(vector_map, x, backend="llvm")
            assert_allclose_tree(yv, exp_vec, rtol=1e-12, atol=1e-12)
            assert_allclose_tree(pull(ct)[0], exp_vjp, rtol=1e-12, atol=1e-12)
            yj, dj = vt.jvp(vector_map, (x,), (v,), backend="llvm")
            assert_allclose_tree(yj, exp_vec, rtol=1e-12, atol=1e-12)
            assert_allclose_tree(dj, exp_jvp, rtol=1e-12, atol=1e-12)

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(worker, i) for i in range(8)]
        for fut in futs:
            fut.result()

    assert jit_fn.compile_count == 1
    assert vg_fn.compile_count == 1
    assert TransformCache.compile_count() - vjp_start == 2
