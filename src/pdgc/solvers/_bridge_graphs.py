from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..compiler.autodiff import (
    gauss_newton_graph,
    hvp_graph,
    jacfwd_graph,
    jacrev_graph,
    value_and_grad_graph,
)
from ..compiler.autodiff._graph_ops import GraphEmitter
from ..compiler.autodiff._shape_ops import clone_tensor_graph
from ..compiler.ir.kernel_ir import KernelIR
from ..compiler.ir.tensor_ir import (
    InputPayload,
    ScalarOp,
    TensorGraph,
    TensorNode,
    TensorOp,
)
from ..compiler.passes import optimize_and_lower
from ..compiler.runtime.abi import CompiledKernel
from ..compiler.runtime.cuda.kernel import compile_kernel_cuda
from ..compiler.runtime.interpreter import InterpreterKernel
from ..compiler.runtime.llvm import compile_kernel_llvm
from ..exceptions import PDGCCompileError
from ..typing.pytree import tree_flatten, tree_unflatten
from ..typing.shapes import DimExpr, HybridShape, SymDim


def has_python_custom_op(kir: KernelIR) -> bool:
    return any(op.c_fwd_addr == 0 for op in kir.custom_ops.values())


def compile_solver_kernel(kir: KernelIR, backend: str) -> CompiledKernel:
    if backend == "interpreter":
        return InterpreterKernel(kir)
    if backend == "llvm":
        if has_python_custom_op(kir):
            return InterpreterKernel(kir)
        return compile_kernel_llvm(kir)
    if backend == "cuda":
        if has_python_custom_op(kir):
            raise PDGCCompileError("Python custom_op is not supported on CUDA backend")
        return compile_kernel_cuda(kir)
    raise ValueError(f"Unsupported solver backend: {backend!r}")


def reindex_graph_inputs(graph: TensorGraph, ordered_input_ids: Sequence[int]) -> TensorGraph:
    pos_map = {nid: idx for idx, nid in enumerate(ordered_input_ids)}
    new_nodes: list[TensorNode] = []
    seen = 0
    for node in graph.nodes:
        if node.op == TensorOp.INPUT:
            assert isinstance(node.payload, InputPayload)
            if node.id not in pos_map:
                raise PDGCCompileError(f"Missing INPUT node {node.id} during input reindexing")
            seen += 1
            new_payload = InputPayload(
                name=node.payload.name,
                index=pos_map[node.id],
                argpos=node.payload.argpos,
                is_diff=node.payload.is_diff,
            )
            new_nodes.append(
                TensorNode(node.id, node.op, node.args, node.shape, node.dtype, new_payload)
            )
        else:
            new_nodes.append(node)
    if seen != len(ordered_input_ids):
        raise PDGCCompileError("Input count mismatch during input reindexing")
    return TensorGraph(
        nodes=new_nodes,
        regions=list(graph.regions),
        custom_ad_regions=list(graph.custom_ad_regions),
        scan_regions=list(graph.scan_regions),
    )


def reduce_all_to_scalar(em: GraphEmitter, node_id: int) -> int:
    cur = node_id
    node = em.node(cur)
    if node.shape.inner_shape:
        inner_axes = tuple(range(node.shape.batch_ndim, node.shape.ndim))
        cur = em.reduce(TensorOp.INNER_REDUCE_SUM, cur, inner_axes, keepdims=False)
        node = em.node(cur)
    if node.shape.batch_ndim > 0:
        batch_axes = tuple(range(node.shape.batch_ndim))
        cur = em.reduce(TensorOp.BATCH_REDUCE_SUM, cur, batch_axes, keepdims=False)
    return cur


def pack_constraint_channel(
    em: GraphEmitter,
    out_ids: tuple[int, ...],
    dtype: np.dtype,
) -> tuple[int, HybridShape, DimExpr] | None:
    if not out_ids:
        empty_shape = HybridShape((0,))
        nid = em.const_fill(0.0, empty_shape, dtype)
        return nid, empty_shape, DimExpr.const(0)
    if len(out_ids) == 1:
        nid = out_ids[0]
        sh = em.node(nid).shape
        if sh.ndim == 0:
            sh1 = HybridShape((1,))
            nid = em.reshape_inner(nid, sh1)
            return nid, sh1, DimExpr.const(1)
        return nid, sh, sh.total_size_expr()
    if all(em.node(oid).shape.is_static for oid in out_ids):
        flat_parts: list[int] = []
        total = 0
        for oid in out_ids:
            sz = em.node(oid).shape.inner_size
            flat_parts.append(em.reshape_inner(oid, HybridShape((sz,))))
            total += sz
        cat_shape = HybridShape((total,))
        cat_id = em.concat_inner(tuple(flat_parts), axis=0, stack=False, out_shape=cat_shape)
        return cat_id, cat_shape, DimExpr.const(total)
    return None


def build_fgh_kernel_ir(
    graph: TensorGraph,
    f_id: int,
    x_node_ids: tuple[int, ...],
    name: str,
) -> KernelIR | None:
    if not x_node_ids:
        return None
    if not all(graph.nodes[wid].shape.batch_dims == () for wid in x_node_ids):
        return None
    vg = value_and_grad_graph(graph, f_id, x_node_ids)
    total_n = sum(vg.graph.nodes[wid].shape.inner_size for wid in x_node_ids)
    if total_n == 0:
        return None
    if len(x_node_ids) == 1:
        jf = jacfwd_graph(vg.graph, vg.grad_ids[0], x_node_ids)
        em = GraphEmitter(jf.graph)
        h_flat = em.reshape_inner(jf.jac_ids[0], HybridShape((total_n, total_n)))
        return optimize_and_lower(jf.graph, (vg.value_id, vg.grad_ids[0], h_flat), name=name)
    g_graph = clone_tensor_graph(vg.graph)
    em_g = GraphEmitter(g_graph)
    flat_g = tuple(
        em_g.reshape_inner(gid, HybridShape((em_g.node(gid).shape.inner_size,)))
        for gid in vg.grad_ids
    )
    g_cat = em_g.concat_inner(flat_g, axis=0, stack=False, out_shape=HybridShape((total_n,)))
    jf = jacfwd_graph(g_graph, g_cat, x_node_ids)
    em_h = GraphEmitter(jf.graph)
    h_cols = tuple(
        em_h.reshape_inner(jid, HybridShape((total_n, em_h.node(wid).shape.inner_size)))
        for jid, wid in zip(jf.jac_ids, x_node_ids)
    )
    h_flat = em_h.concat_inner(
        h_cols, axis=1, stack=False, out_shape=HybridShape((total_n, total_n))
    )
    return optimize_and_lower(jf.graph, (vg.value_id, *vg.grad_ids, h_flat), name=name)


def build_jacobian_kernel_ir(
    graph: TensorGraph,
    out_ids: tuple[int, ...],
    x_node_ids: tuple[int, ...],
    name: str,
) -> KernelIR | None:
    if not out_ids:
        return None
    x_all_static = all(graph.nodes[wid].shape.batch_dims == () for wid in x_node_ids)
    out_all_static = all(graph.nodes[oid].shape.batch_dims == () for oid in out_ids)
    if not x_all_static and not out_all_static:
        return None
    if len(out_ids) == 1:
        jres = (
            jacfwd_graph(graph, out_ids[0], x_node_ids)
            if x_all_static
            else jacrev_graph(graph, out_ids[0], x_node_ids)
        )
        return optimize_and_lower(jres.graph, (jres.output_id, *jres.jac_ids), name=name)

    cur_graph = clone_tensor_graph(graph)
    jac_out_ids: list[int] = []
    for oid in out_ids:
        jres = (
            jacfwd_graph(cur_graph, oid, x_node_ids)
            if x_all_static
            else jacrev_graph(cur_graph, oid, x_node_ids)
        )
        cur_graph = jres.graph
        jac_out_ids.extend(jres.jac_ids)
    return optimize_and_lower(cur_graph, (*out_ids, *jac_out_ids), name=name)


def build_gn_kernel_ir(
    graph: TensorGraph,
    r_ids: tuple[int, ...],
    x_node_ids: tuple[int, ...],
    name: str,
) -> KernelIR | None:
    if len(r_ids) != 1:
        return None
    if not all(graph.nodes[wid].shape.batch_dims == () for wid in x_node_ids):
        return None
    gn = gauss_newton_graph(graph, r_ids[0], x_node_ids)
    h_flat = tuple(hid for row in gn.hessian_block_ids for hid in row)
    return optimize_and_lower(gn.graph, (gn.residual_id, *gn.grad_ids, *h_flat), name=name)


def build_alm_kernels_ir(
    graph: TensorGraph,
    f_id: int,
    eq_ids: tuple[int, ...],
    ineq_ids: tuple[int, ...],
    x_node_ids: tuple[int, ...],
    extra_node_ids: tuple[int, ...],
    dtype: np.dtype,
    *,
    need_hvp: bool = False,
) -> tuple[KernelIR, KernelIR | None, KernelIR, DimExpr, DimExpr] | None:
    con_graph = clone_tensor_graph(graph)
    con_em = GraphEmitter(con_graph)
    h_packed = pack_constraint_channel(con_em, eq_ids, dtype)
    c_packed = pack_constraint_channel(con_em, ineq_ids, dtype)
    if h_packed is None or c_packed is None:
        return None
    h_id, h_shape, eq_expr = h_packed
    c_id, c_shape, ineq_expr = c_packed
    con_ir = optimize_and_lower(con_graph, (h_id, c_id), name="alm_con")

    alm_graph = clone_tensor_graph(con_graph)
    em = GraphEmitter(alm_graph)
    lam_id = em.add_input("__alm_lam", h_shape, dtype)
    mu_id = em.add_input("__alm_mu", c_shape, dtype)
    rho_id = em.add_input("__alm_rho", HybridShape(()), dtype)
    half = em.const_fill(0.5, HybridShape(()), dtype)

    alm_f = f_id
    if eq_ids:
        lh = reduce_all_to_scalar(em, em.elem(ScalarOp.MUL, (lam_id, h_id)))
        hh = reduce_all_to_scalar(em, em.elem(ScalarOp.MUL, (h_id, h_id)))
        eq_pen = em.elem(ScalarOp.MUL, (em.elem(ScalarOp.MUL, (half, rho_id)), hh))
        alm_f = em.elem(ScalarOp.ADD, (alm_f, em.elem(ScalarOp.ADD, (lh, eq_pen))))
    if ineq_ids:
        rho_bc = em.broadcast(rho_id, c_shape)
        zero_c = em.const_fill(0.0, c_shape, dtype)
        shifted = em.elem(
            ScalarOp.MAX,
            (zero_c, em.elem(ScalarOp.ADD, (mu_id, em.elem(ScalarOp.MUL, (rho_bc, c_id))))),
        )
        ss = reduce_all_to_scalar(em, em.elem(ScalarOp.MUL, (shifted, shifted)))
        mm = reduce_all_to_scalar(em, em.elem(ScalarOp.MUL, (mu_id, mu_id)))
        inv_2rho = em.elem(ScalarOp.DIV, (half, rho_id))
        ineq_pen = em.elem(ScalarOp.MUL, (inv_2rho, em.elem(ScalarOp.SUB, (ss, mm))))
        alm_f = em.elem(ScalarOp.ADD, (alm_f, ineq_pen))

    vg = value_and_grad_graph(alm_graph, alm_f, x_node_ids)
    ordered_in = (*x_node_ids, lam_id, mu_id, rho_id, *extra_node_ids)
    reindexed = reindex_graph_inputs(vg.graph, ordered_in)
    alm_fg_ir = optimize_and_lower(reindexed, (vg.value_id, *vg.grad_ids), name="alm_fg")

    alm_hvp_ir: KernelIR | None = None
    if need_hvp:
        hres = hvp_graph(alm_graph, alm_f, x_node_ids)
        ordered_hvp = (*x_node_ids, *hres.tangent_input_ids, lam_id, mu_id, rho_id, *extra_node_ids)
        hvp_re = reindex_graph_inputs(hres.graph, ordered_hvp)
        alm_hvp_ir = optimize_and_lower(hvp_re, hres.hvp_ids, name="alm_hvp")

    return alm_fg_ir, alm_hvp_ir, con_ir, eq_expr, ineq_expr


def build_trace_dynamic_axes(
    request_dynamic_axes: Any,
    flat_layout_blocks: Sequence[Any],
    flat_layout_treedef: Any,
    param_specs: Sequence[Any],
    sample_args: tuple[Any, ...],
    static_positions: set[int],
    batch_axis_zero: bool,
) -> dict[int | str, Any] | None:
    if request_dynamic_axes is None and not batch_axis_zero:
        return None

    out: dict[int | str, Any] = {}
    p_specs: list[dict[int, SymDim] | None] = []
    has_p_sym = False
    for blk in flat_layout_blocks:
        ax_map = {ax: d for ax, d in enumerate(blk.shape.dims) if isinstance(d, SymDim)}
        if ax_map:
            has_p_sym = True
            p_specs.append(ax_map)
        else:
            p_specs.append(None)
    if has_p_sym:
        out[0] = tree_unflatten(flat_layout_treedef, p_specs)

    cursor = 0
    for idx, arg in enumerate(sample_args):
        pos = idx + 1
        if pos in static_positions:
            continue
        arg_leaves, arg_td = tree_flatten(arg)
        leaf_maps: list[dict[int, SymDim] | None] = []
        has_arg_sym = False
        for _ in arg_leaves:
            spec = param_specs[cursor]
            cursor += 1
            ax_map = {ax: d for ax, d in enumerate(spec.shape.dims) if isinstance(d, SymDim)}
            if ax_map:
                has_arg_sym = True
                leaf_maps.append(ax_map)
            else:
                leaf_maps.append(None)
        if has_arg_sym:
            out[pos] = tree_unflatten(arg_td, leaf_maps)
    return out if out else None


__all__ = [
    "has_python_custom_op",
    "compile_solver_kernel",
    "reindex_graph_inputs",
    "reduce_all_to_scalar",
    "pack_constraint_channel",
    "build_fgh_kernel_ir",
    "build_jacobian_kernel_ir",
    "build_gn_kernel_ir",
    "build_alm_kernels_ir",
    "build_trace_dynamic_axes",
]
