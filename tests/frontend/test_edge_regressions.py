from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vectro.compiler.ir.tensor_ir import (
    CondOutPayload,
    DimSizePayload,
    ReducePayload,
    TensorOp,
)
from vectro.exceptions import VectroShapeError, VectroTypeError, VectroUnsupportedOpError
from vectro.frontend import (
    DimInference,
    GraphBuilder,
    cond,
    logsumexp,
    scatter_add,
    trace_function,
)
from vectro.typing.pytree import PyTreeDef
from vectro.typing.shapes import HybridShape, SymDim


def test_strong_np_generic_and_full_like_strict_typing() -> None:
    dims = DimInference()
    b = SymDim("B")
    dims.register(b, 4, locked=True, explicit=True)
    gb = GraphBuilder(dims=dims)
    xf32 = gb.input("xf32", HybridShape((b, 2)), np.float32, 0)
    xi32 = gb.input("xi32", HybridShape((b, 2)), np.int32, 1)
    live64 = gb.input("l64", HybridShape(()), np.float64, 2)
    mask = gb.input("m", HybridShape((b, 2)), np.bool_, 3)

    assert (xf32 + np.float32(1.0)).dtype == np.dtype(np.float32)
    with pytest.raises(VectroTypeError):
        _ = xi32 + np.int64(1)
    with pytest.raises(VectroTypeError):
        np.where(mask, np.float64(1.0), xf32)
    with pytest.raises(VectroTypeError):
        np.full_like(xf32, np.float64(1.0))

    cast_fill: Any = np.full_like(xf32, live64, dtype=np.float32)
    assert cast_fill.dtype == np.dtype(np.float32)
    assert gb.node(cast_fill.node_id).op == TensorOp.BROADCAST


def test_two_stage_reductions_and_locked_scalar_indexing() -> None:
    dims = DimInference()
    b, t = SymDim("B"), SymDim("T")
    dims.register(b, 4, locked=True, explicit=True)
    dims.register(t, 6, locked=True, explicit=True)
    gb = GraphBuilder(dims=dims)
    x = gb.input("x", HybridShape((b, t, 3)), np.float64, 0)

    s_all = x.sum()
    assert s_all.shape == ()
    n_batch = gb.node(s_all.node_id)
    assert n_batch.op == TensorOp.BATCH_REDUCE_SUM
    assert n_batch.payload == ReducePayload(axes=(0, 1), keepdims=False, batch_ndim=2)
    n_inner = gb.node(n_batch.args[0])
    assert n_inner.op == TensorOp.INNER_REDUCE_SUM
    assert n_inner.payload == ReducePayload(axes=(2,), keepdims=False, batch_ndim=2)

    s_keep = x.sum(keepdims=True)
    assert s_keep.shape == (1, 1, 1)

    m_all = x.mean()
    assert m_all.shape == ()
    dim_syms = {
        nd.payload.sym
        for nd in gb.graph.nodes
        if nd.op == TensorOp.DIM_SIZE and isinstance(nd.payload, DimSizePayload)
    }
    assert dim_syms == {b, t}

    first = x[0]
    assert first.shape == (t, 3)
    assert gb.node(first.node_id).op == TensorOp.GATHER
    last = x[-1]
    assert last.shape == (t, 3)
    assert gb.node(last.node_id).op == TensorOp.GATHER

    gb_cond = GraphBuilder(dims=dims.clone(), allow_level1_ops=False)
    xc = gb_cond.input("xc", HybridShape((b, 3)), np.float64, 0)
    with pytest.raises(VectroUnsupportedOpError):
        _ = xc[0]
    assert logsumexp(xc, axis=-1).shape == (b,)


def test_cond_nested_pytree_2d_dynamic_and_empty_eager() -> None:
    mask_empty = np.zeros((0, 3), dtype=np.bool_)
    val_empty = np.zeros((0, 3, 2), dtype=np.float64)
    out_empty = cond(mask_empty, lambda a: a + 1.0, lambda a: a - 1.0, val_empty)
    assert out_empty.shape == (0, 3, 2)

    all_true = np.ones((2, 3), dtype=np.bool_)
    out_at = cond(
        all_true,
        lambda a: a + 5.0,
        lambda a: (_ for _ in ()).throw(AssertionError("should short-circuit")),
        np.zeros((2, 3, 2)),
    )
    assert out_at.shape == (2, 3, 2) and np.allclose(out_at, 5.0)

    def f_multi(pred: np.ndarray, x: np.ndarray) -> dict[str, Any]:
        return cond(
            pred,
            lambda a: {"v": a * 2.0, "s": (a.sum(axis=-1),)},
            lambda a: {"v": a + 1.0, "s": (a.mean(axis=-1),)},
            x,
        )

    prog = trace_function(
        f_multi,
        (np.ones((3, 4), dtype=np.bool_), np.ones((3, 4, 2))),
        dynamic_axes={0: {0: "B", 1: "T"}, 1: {0: "B", 1: "T"}},
    )
    assert len(prog.output_ids) == 2
    n0 = prog.graph.nodes[prog.output_ids[0]]
    n1 = prog.graph.nodes[prog.output_ids[1]]
    assert n0.payload == CondOutPayload(region_id=0, slot=0)
    assert n1.payload == CondOutPayload(region_id=0, slot=1)
    assert n0.shape == HybridShape((SymDim("B"), SymDim("T")))
    assert n1.shape == HybridShape((SymDim("B"), SymDim("T"), 2))


def test_tracer_nested_dynamic_axes_kwargs_zero_batch_and_reshape_edge() -> None:
    def f_nested(state: dict[str, np.ndarray], *, bias: np.ndarray, scale: float = 2.0) -> Any:
        return (state["x"] + bias) * scale + np.sum(state["u"], axis=-1, keepdims=True)

    prog = trace_function(
        f_nested,
        ({"x": np.ones((5, 3)), "u": np.ones((5, 2))},),
        dynamic_axes={"state": {"x": {0: "N"}, "u": {0: "N"}}},
        static_argnames=("scale",),
        example_kwargs={"bias": np.ones((1, 3))},
    )
    assert prog.sym_dims == (SymDim("N"),)
    assert prog.static_values == {"scale": 2.0}
    assert prog.inputs[0].shape == HybridShape((SymDim("N"), 2))
    assert prog.inputs[1].shape == HybridShape((SymDim("N"), 3))
    assert prog.inputs[2].shape == HybridShape((1, 3))

    def f_1tuple_in(wrapped: tuple[np.ndarray]) -> tuple[np.ndarray]:
        return (wrapped[0] * 3.0,)

    p1 = trace_function(f_1tuple_in, ((np.ones((4, 2)),),))
    assert p1.in_treedef == PyTreeDef(
        "tuple", children=(PyTreeDef("tuple", children=(PyTreeDef("leaf"),)),)
    )
    assert p1.out_treedef == PyTreeDef("tuple", children=(PyTreeDef("leaf"),))

    def f_none_out(x: np.ndarray, opt: None) -> None:
        _ = x + 1.0
        return opt

    p_none = trace_function(f_none_out, (np.ones((3, 2)), None))
    assert p_none.output_ids == ()
    assert p_none.out_treedef == PyTreeDef("none")

    def f_full_pass2(cp: np.ndarray, idx: np.ndarray, a_mat: np.ndarray, rhs: np.ndarray) -> Any:
        g = cp[idx[:, None] + np.arange(2, dtype=np.int32)]
        acc = scatter_add(np.zeros_like(cp), idx, g[:, 0, :])
        sol = np.linalg.solve(a_mat, rhs)
        return acc.mean(axis=0) + sol.sum(axis=0)[:3, 0]

    p_zero = trace_function(
        f_full_pass2,
        (
            np.zeros((0, 3)),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0, 4, 4)),
            np.zeros((0, 4, 2)),
        ),
        dynamic_axes={0: {0: "N"}, 1: {0: "E"}, 2: {0: "E"}, 3: {0: "E"}},
    )
    p_nonempty = trace_function(
        f_full_pass2,
        (
            np.zeros((6, 3)),
            np.zeros((4,), dtype=np.int32),
            np.broadcast_to(np.eye(4), (4, 4, 4)).copy(),
            np.ones((4, 4, 2)),
        ),
        dynamic_axes={0: {0: "N"}, 1: {0: "E"}, 2: {0: "E"}, 3: {0: "E"}},
    )
    assert p_zero.signature_key == p_nonempty.signature_key

    dims = DimInference()
    b = SymDim("B")
    dims.register(b, 5, locked=True, explicit=True)
    gb = GraphBuilder(dims=dims)
    v1 = gb.input("v1", HybridShape((b, 1)), np.float64, 0)
    assert v1.reshape((-1,)).shape == (b,)
    v2 = gb.input("v2", HybridShape((b, 2)), np.float64, 1)
    with pytest.raises(VectroShapeError):
        _ = v2.reshape((-1,))
    assert v1.swapaxes(0, 1).shape == (1, b)
    v1d = gb.input("v1d", HybridShape((b,)), np.float64, 2)
    assert (v1d @ v1d).shape == ()
    assert (v1d @ v2).shape == (2,)
