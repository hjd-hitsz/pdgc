from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vectro.compiler.ir.tensor_ir import (
    BatchPermutePayload,
    ConcatInnerPayload,
    DimSizePayload,
    GatherWindowPayload,
    ReducePayload,
    ScatterAddWindowPayload,
    SliceInnerPayload,
    TensorOp,
)
from vectro.exceptions import VectroShapeError, VectroUnsupportedOpError
from vectro.frontend import (
    DimInference,
    GraphBuilder,
    cond,
    logsumexp,
    scatter_add,
    scatter_add_2d,
    trace_function,
)
from vectro.typing.shapes import HybridShape, SymDim


def test_mixed_indexing_arr_idx_k_no_ellipsis_bug() -> None:
    dims = DimInference()
    n, e = SymDim("N"), SymDim("E")
    dims.register(n, 8, locked=True, explicit=True)
    dims.register(e, 5, locked=True, explicit=True)
    gb = GraphBuilder(dims=dims)
    arr = gb.input("arr", HybridShape((n, 4, 3)), np.float64, 0)
    idx2 = gb.input("idx2", HybridShape((e, 2)), np.int32, 1)
    idx0 = gb.input("idx0", HybridShape(()), np.int32, 2)

    out = arr[idx2, 1]
    assert out.shape == (e, 2, 3)
    node = gb.node(out.node_id)
    assert node.op == TensorOp.SLICE_INNER
    assert isinstance(node.payload, SliceInnerPayload)
    ref = np.arange(2 * 4 * 3).reshape(2, 4, 3)[:, 1, :].reshape(-1)
    assert node.payload.index_map == tuple(int(v) for v in ref)

    out_none = arr[idx2, None, 2]
    assert out_none.shape == (e, 2, 1, 3)

    out_lead_none = arr[None, idx2, 2]
    assert out_lead_none.shape == (1, e, 2, 3)

    out_scalar_idx = arr[idx0, 1]
    assert out_scalar_idx.shape == (3,)


def test_leading_static_one_squeeze_reshape_slice() -> None:
    dims = DimInference()
    t = SymDim("T")
    dims.register(t, 6, locked=True, explicit=True)
    gb = GraphBuilder(dims=dims)
    x = gb.input("x", HybridShape((1, t, 2)), np.float64, 0)

    assert x.squeeze().shape == (t, 2)
    assert x.squeeze(0).shape == (t, 2)
    assert x.reshape((t, 2)).shape == (t, 2)
    assert x.reshape((-1, 2)).shape == (t, 2)
    assert x[0].shape == (t, 2)
    assert x[0, :, 1].shape == (t,)
    assert x[0:1, :, 1].shape == (1, t)
    assert x[:, :, 1].shape == (1, t)

    with pytest.raises(IndexError):
        _ = x[1]
    with pytest.raises(VectroShapeError):
        _ = x[0:0]


def test_batch_permute_transpose_and_swapaxes() -> None:
    dims = DimInference()
    b, t = SymDim("B"), SymDim("T")
    dims.register(b, 4, locked=True, explicit=True)
    dims.register(t, 7, locked=True, explicit=True)
    gb = GraphBuilder(dims=dims)
    x = gb.input("x", HybridShape((b, t, 3, 4)), np.float64, 0)

    sw = x.swapaxes(0, 1)
    assert sw.shape == (t, b, 3, 4)
    node = gb.node(sw.node_id)
    assert node.op == TensorOp.BATCH_PERMUTE
    assert node.payload == BatchPermutePayload(perm=(1, 0))

    both = x.transpose(1, 0, 3, 2)
    assert both.shape == (t, b, 4, 3)
    assert gb.node(both.node_id).op == TensorOp.SLICE_INNER
    assert gb.node(gb.node(both.node_id).args[0]).op == TensorOp.BATCH_PERMUTE

    mt = x.mT
    assert mt.shape == (b, t, 4, 3)
    assert gb.node(mt.node_id).op == TensorOp.SLICE_INNER

    np_mt = getattr(np, "matrix_transpose", None)
    if np_mt is not None:
        assert np_mt(x).shape == (b, t, 4, 3)

    y = gb.input("y", HybridShape((b, 3)), np.float64, 1)
    with pytest.raises(VectroShapeError):
        _ = y.T


def test_view_stack_and_concat_unify_symdims() -> None:
    def f_stack(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.stack([a, b], axis=-1)

    def f_concat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.concatenate([a, b], axis=-1)

    x1 = np.zeros((5, 3))
    x2 = np.zeros((5, 3))
    p_stack = trace_function(f_stack, (x1, x2))
    assert len(p_stack.sym_dims) == 1
    assert p_stack.inputs[0].shape == p_stack.inputs[1].shape
    out_node = p_stack.graph.nodes[p_stack.output_ids[0]]
    assert out_node.op == TensorOp.CONCAT_INNER
    assert out_node.payload == ConcatInnerPayload(axis=2, stack=True)

    x3 = np.zeros((5, 4))
    p_cat = trace_function(f_concat, (x1, x3))
    assert len(p_cat.sym_dims) == 1
    cat_node = p_cat.graph.nodes[p_cat.output_ids[0]]
    assert cat_node.op == TensorOp.CONCAT_INNER
    assert cat_node.payload == ConcatInnerPayload(axis=1, stack=False)


def test_window_matching_all_patterns_and_broadcast_trap() -> None:
    dims = DimInference()
    n, e, t = SymDim("N"), SymDim("E"), SymDim("T")
    dims.register(n, 20, locked=True, explicit=True)
    dims.register(e, 6, locked=True, explicit=True)
    dims.register(t, 4, locked=True, explicit=True)
    gb = GraphBuilder(dims=dims)
    cp = gb.input("cp", HybridShape((n, 3)), np.float64, 0)
    base = gb.input("base", HybridShape((e,)), np.int32, 1)
    base_2d = gb.input("base2d", HybridShape((e, t)), np.int32, 2)
    base_col = gb.input("basecol", HybridShape((e, 1)), np.int32, 3)

    w_right = cp[base[:, None] + np.arange(4, dtype=np.int32)]
    assert gb.node(w_right.node_id).op == TensorOp.GATHER_WINDOW
    assert gb.node(w_right.node_id).payload == GatherWindowPayload(width=4, offset=0)
    assert gb.node(w_right.node_id).args == (cp.node_id, base.node_id)

    w_left = cp[np.arange(1, 5, dtype=np.int32) + base[:, None]]
    assert gb.node(w_left.node_id).op == TensorOp.GATHER_WINDOW
    assert gb.node(w_left.node_id).payload == GatherWindowPayload(width=4, offset=1)

    w_sub = cp[base[:, None] - np.array([2, 1, 0], dtype=np.int32)]
    assert gb.node(w_sub.node_id).op == TensorOp.GATHER_WINDOW
    assert gb.node(w_sub.node_id).payload == GatherWindowPayload(width=3, offset=-2)

    w_off = cp[(base + 2)[:, None] + np.arange(3, dtype=np.int32) - 1]
    assert gb.node(w_off.node_id).op == TensorOp.GATHER_WINDOW
    assert gb.node(w_off.node_id).payload == GatherWindowPayload(width=3, offset=1)
    assert gb.node(w_off.node_id).args == (cp.node_id, base.node_id)

    w_md = cp[base_2d[..., None] + np.arange(4, dtype=np.int32)]
    assert gb.node(w_md.node_id).op == TensorOp.GATHER_WINDOW
    assert w_md.shape == (e, t, 4, 3)
    assert gb.node(w_md.node_id).args == (cp.node_id, base_2d.node_id)

    w_col = cp[base_col + np.arange(4, dtype=np.int32)]
    assert gb.node(w_col.node_id).op == TensorOp.GATHER_WINDOW
    assert w_col.shape == (e, 4, 3)
    assert gb.node(gb.node(w_col.node_id).args[1]).shape == HybridShape((e,))

    non_win_rev = cp[base[:, None] - np.array([0, 1, 2], dtype=np.int32)]
    assert gb.node(non_win_rev.node_id).op == TensorOp.GATHER

    base_1d4 = gb.input("b4", HybridShape((4,)), np.int32, 4)
    trap_1d = cp[base_1d4 + np.arange(4, dtype=np.int32)]
    assert gb.node(trap_1d.node_id).op == TensorOp.GATHER
    assert trap_1d.shape == (4, 3)

    b11 = gb.input("b11", HybridShape((1, 1)), np.int32, 5)
    c54 = np.broadcast_to(np.arange(4, dtype=np.int32), (5, 4)).copy()
    trap_bc = cp[b11 + c54]
    assert gb.node(trap_bc.node_id).op == TensorOp.GATHER
    assert trap_bc.shape == (5, 4, 3)


def test_scatter_locks_target_dim_add_at_ssa_and_scatter_2d() -> None:
    dims = DimInference()
    p_n = dims.new_provisional(10)
    p_e = dims.new_provisional(4)
    gb = GraphBuilder(dims=dims)
    target = gb.input("tgt", HybridShape((p_n, 2)), np.float64, 0)
    idx = gb.input("idx", HybridShape((p_e,)), np.int32, 1)
    vals = gb.input("vals", HybridShape((p_e, 2)), np.float64, 2)

    assert dims.is_provisional(p_n)
    out = scatter_add(target, idx, vals)
    assert dims.is_locked(p_n)
    assert not dims.is_provisional(p_n)
    assert gb.node(out.node_id).op == TensorOp.SCATTER_ADD
    assert gb.node(out.node_id).args == (target.node_id, idx.node_id, vals.node_id)

    vals_w = gb.input("vw", HybridShape((p_e, 3, 2)), np.float64, 3)
    out_w = scatter_add(target, idx[:, None] + np.arange(3, dtype=np.int32), vals_w)
    assert gb.node(out_w.node_id).op == TensorOp.SCATTER_ADD_WINDOW
    assert gb.node(out_w.node_id).payload == ScatterAddWindowPayload(width=3, offset=0)

    acc: Any = np.zeros_like(target)
    old_id = acc.node_id
    before: Any = acc + 1.0
    ret = np.add.at(acc, idx, vals)
    assert ret is None
    assert acc.node_id != old_id
    assert gb.node(acc.node_id).op == TensorOp.SCATTER_ADD
    assert gb.node(acc.node_id).args == (old_id, idx.node_id, vals.node_id)
    assert gb.node(before.node_id).args[0] == old_id

    h_mat = gb.input("H", HybridShape((p_n, p_n, 2, 2)), np.float64, 4)
    ci = gb.input("ci", HybridShape((p_e,)), np.int32, 5)
    blk = gb.input("blk", HybridShape((p_e, 2, 2)), np.float64, 6)
    h_out = scatter_add_2d(h_mat, idx, ci, blk)
    assert gb.node(h_out.node_id).op == TensorOp.SCATTER_ADD_2D
    assert gb.node(h_out.node_id).args == (h_mat.node_id, idx.node_id, ci.node_id, blk.node_id)

    eager_t = np.zeros((4, 2))
    eager_res = scatter_add(eager_t, np.array([0, 2, 0]), np.ones((3, 2)))
    assert np.allclose(eager_t, 0.0)
    assert np.allclose(eager_res[0], 2.0) and np.allclose(eager_res[2], 1.0)

    eager_h = np.zeros((3, 3, 2, 2))
    eager_h2 = scatter_add_2d(eager_h, np.array([0, 0]), np.array([1, 1]), np.ones((2, 2, 2)))
    assert np.allclose(eager_h, 0.0)
    assert np.allclose(eager_h2[0, 1], 2.0)


def test_reductions_dim_size_mean_cond_and_logsumexp() -> None:
    def f_mean(x: np.ndarray) -> np.ndarray:
        return x.mean(axis=0)

    prog = trace_function(f_mean, (np.ones((6, 3)),))
    assert len(prog.sym_dims) == 1
    dim_nodes = [nd for nd in prog.graph.nodes if nd.op == TensorOp.DIM_SIZE]
    assert len(dim_nodes) == 1
    assert dim_nodes[0].args == ()
    assert dim_nodes[0].shape == HybridShape(())
    assert dim_nodes[0].dtype == np.dtype(np.float64)
    assert dim_nodes[0].payload == DimSizePayload(sym=prog.sym_dims[0])

    def f_cond_inner(flag: np.ndarray, x: np.ndarray) -> np.ndarray:
        return cond(
            flag,
            lambda a: np.sum(a, axis=-1),
            lambda a: np.max(a, axis=-1),
            x,
        )

    p_ok = trace_function(
        f_cond_inner, (np.array(True), np.ones((5, 3))), dynamic_axes={1: {0: "B"}}
    )
    reg = p_ok.graph.regions[0]
    assert any(
        nd.op == TensorOp.INNER_REDUCE_SUM
        and nd.payload == ReducePayload(axes=(1,), keepdims=False, batch_ndim=1)
        for nd in reg.true_graph.nodes
    )
    assert any(
        nd.op == TensorOp.INNER_REDUCE_MAX
        and nd.payload == ReducePayload(axes=(1,), keepdims=False, batch_ndim=1)
        for nd in reg.false_graph.nodes
    )

    def f_cond_batch(flag: np.ndarray, x: np.ndarray) -> np.ndarray:
        return cond(flag, lambda a: np.sum(a, axis=0), lambda a: np.zeros(3), x)

    with pytest.raises(VectroUnsupportedOpError):
        trace_function(
            f_cond_batch, (np.array(True), np.ones((5, 3))), dynamic_axes={1: {0: "B"}}
        )

    def f_lse(x: np.ndarray) -> np.ndarray:
        return logsumexp(x, axis=-1)

    p_lse = trace_function(f_lse, (np.ones((5, 4)),))
    lse_node = p_lse.graph.nodes[p_lse.output_ids[0]]
    assert lse_node.op == TensorOp.INNER_LOGSUMEXP
    assert lse_node.payload == ReducePayload(axes=(1,), keepdims=False, batch_ndim=1)
    expected_lse = np.log(np.sum(np.exp([1.0, 2.0, 3.0])))
    assert np.allclose(logsumexp(np.array([1.0, 2.0, 3.0])), expected_lse)
