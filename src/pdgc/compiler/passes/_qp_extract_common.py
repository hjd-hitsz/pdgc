from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ...exceptions import PDGCCompileError
from ...typing.dtypes import is_int_dtype
from ...typing.shapes import HybridShape, SymDim
from ..autodiff._graph_ops import GraphEmitter
from ..autodiff._shape_ops import clone_tensor_graph
from ..ir import tensor_ir as tir
from ._sparse_symbolic import match_index_expr


def substitute_inputs_zero(graph: tir.TensorGraph, zero_ids: Sequence[int]) -> tir.TensorGraph:
    cloned = clone_tensor_graph(graph)
    for nid in set(zero_ids):
        old = cloned.nodes[nid]
        cloned.nodes[nid] = tir.TensorNode(
            nid, tir.TensorOp.CONST, (), old.shape, old.dtype, tir.ConstPayload(fill=0.0)
        )
    return cloned


def ancestor_ids(graph: tir.TensorGraph, root_ids: Sequence[int]) -> set[int]:
    regs = {r.id: r for r in graph.regions}
    scans = {r.id: r for r in graph.scan_regions}
    cads = {r.id: r for r in graph.custom_ad_regions}
    seen: set[int] = set(root_ids)
    stack = list(root_ids)
    while stack:
        nid = stack.pop()
        node = graph.nodes[nid]
        deps: list[int] = list(node.args)
        if node.op == tir.TensorOp.COND_OUT:
            assert isinstance(node.payload, tir.CondOutPayload)
            reg = regs[node.payload.region_id]
            deps.extend((reg.pred_id, *reg.env_ids))
        elif node.op == tir.TensorOp.SCAN_OUT:
            assert isinstance(node.payload, tir.ScanOutPayload)
            sreg = scans[node.payload.region_id]
            deps.extend((*sreg.init_ids, *sreg.xs_ids, *sreg.env_ids))
        elif node.op == tir.TensorOp.CUSTOM_AD_OUT:
            assert isinstance(node.payload, tir.CustomADOutPayload)
            deps.extend(cads[node.payload.region_id].input_ids)
        for dep in deps:
            if dep not in seen:
                seen.add(dep)
                stack.append(dep)
    return seen


def depends_on_any(graph: tir.TensorGraph, root_id: int, target_ids: Sequence[int]) -> bool:
    return bool(ancestor_ids(graph, (root_id,)) & set(target_ids))


def symmetrize_square_inner(em: GraphEmitter, mat_id: int, n: int) -> int:
    if n <= 1:
        return mat_id
    node = em.node(mat_id)
    b_ndim = len(node.shape.batch_dims)
    if n <= 16:
        idx_map = tuple(c * n + r for r in range(n) for c in range(n))
        trans_id = em.add_node(
            tir.TensorOp.SLICE_INNER,
            (mat_id,),
            node.shape,
            node.dtype,
            tir.SliceInnerPayload(index_map=idx_map, out_inner=(n, n)),
        )
    else:
        perm = (*range(b_ndim), b_ndim + 1, b_ndim)
        trans_id = em.add_node(
            tir.TensorOp.BATCH_PERMUTE,
            (mat_id,),
            node.shape,
            node.dtype,
            tir.BatchPermutePayload(perm=perm),
        )
    sum_id = em.elem(tir.ScalarOp.ADD, (mat_id, trans_id))
    half = em.const_fill(0.5, node.shape, node.dtype)
    return em.elem(tir.ScalarOp.MUL, (half, sum_id))


def extract_const_int(nodes: list[tir.TensorNode], nid: int) -> int | None:
    cur = nid
    while nodes[cur].op == tir.TensorOp.BROADCAST:
        cur = nodes[cur].args[0]
    node = nodes[cur]
    if node.op != tir.TensorOp.CONST or not is_int_dtype(node.dtype):
        return None
    assert isinstance(node.payload, tir.ConstPayload)
    raw = node.payload.fill if node.payload.fill is not None else node.payload.value
    if raw is None:
        return None
    arr = np.asarray(raw)
    if arr.size != 1:
        return None
    return int(arr.reshape(-1)[0])


def match_qp_index_expr(
    nodes: list[tir.TensorNode],
    idx_id: int,
    vertex_dim: SymDim,
    term_batch: SymDim | None,
) -> tuple[str, int | None, str | None, tuple[int, ...], int, int] | None:
    base_m = match_index_expr(nodes, idx_id, vertex_dim, term_batch)
    if base_m is not None:
        return base_m
    cur = idx_id
    total_off = 0
    while True:
        node = nodes[cur]
        if node.op in (tir.TensorOp.BROADCAST, tir.TensorOp.RESHAPE_INNER):
            cur = node.args[0]
            continue
        if (
            node.op == tir.TensorOp.ELEMENTWISE
            and isinstance(node.payload, tir.ElementwisePayload)
            and node.payload.scalar_op in (tir.ScalarOp.ADD, tir.ScalarOp.SUB)
            and len(node.args) == 2
        ):
            sop = node.payload.scalar_op
            a0, a1 = node.args
            c1 = extract_const_int(nodes, a1)
            if c1 is not None:
                total_off += c1 if sop == tir.ScalarOp.ADD else -c1
                cur = a0
                continue
            if sop == tir.ScalarOp.ADD:
                c0 = extract_const_int(nodes, a0)
                if c0 is not None:
                    total_off += c0
                    cur = a1
                    continue
        break
    if total_off != 0:
        inner_m = match_index_expr(nodes, cur, vertex_dim, term_batch)
        if inner_m is not None and inner_m[0] == "input" and inner_m[5] == 1:
            return ("window_shift", inner_m[1], inner_m[2], (), total_off, 1)
    return None


def decompose_additive_objective(
    graph: tir.TensorGraph,
    f_id: int,
    x_ids: Sequence[int],
) -> tuple[tir.TensorGraph, list[tuple[int, SymDim | None]], list[int]] | None:
    cloned = clone_tensor_graph(graph)
    em = GraphEmitter(cloned)
    dt = em.node(f_id).dtype
    regs = {r.id: r for r in cloned.regions}
    dep_x: set[int] = set(x_ids)
    for nd in cloned.nodes:
        if nd.op == tir.TensorOp.COND_OUT:
            assert isinstance(nd.payload, tir.CondOutPayload)
            r = regs[nd.payload.region_id]
            if r.pred_id in dep_x or any(e in dep_x for e in r.env_ids):
                dep_x.add(nd.id)
        elif any(a in dep_x for a in nd.args):
            dep_x.add(nd.id)

    terms: list[tuple[int, SymDim | None]] = []
    const_terms: list[int] = []

    def apply_scale(nid: int, scale_id: int | None) -> int:
        if scale_id is None:
            return nid
        sh = em.node(nid).shape
        sc = em.broadcast(scale_id, sh) if em.node(scale_id).shape != sh else scale_id
        return em.elem(tir.ScalarOp.MUL, (sc, nid))

    def mul_scale(s1: int | None, s2: int) -> int:
        return s2 if s1 is None else em.elem(tir.ScalarOp.MUL, (s1, s2))

    def neg_scale(s: int | None) -> int:
        if s is None:
            return em.const_fill(-1.0, HybridShape(()), dt)
        return em.elem(tir.ScalarOp.NEG, (s,))

    def walk(nid: int, scale_id: int | None) -> bool:
        if nid not in dep_x:
            const_terms.append(apply_scale(nid, scale_id))
            return True
        nd = em.node(nid)
        if nd.op == tir.TensorOp.ELEMENTWISE and isinstance(nd.payload, tir.ElementwisePayload):
            sop = nd.payload.scalar_op
            if sop == tir.ScalarOp.ADD:
                return walk(nd.args[0], scale_id) and walk(nd.args[1], scale_id)
            if sop == tir.ScalarOp.SUB:
                return walk(nd.args[0], scale_id) and walk(nd.args[1], neg_scale(scale_id))
            if sop == tir.ScalarOp.NEG:
                return walk(nd.args[0], neg_scale(scale_id))
            if sop == tir.ScalarOp.MUL:
                a0, a1 = nd.args
                if a0 not in dep_x and em.node(a0).shape == HybridShape(()):
                    return walk(a1, mul_scale(scale_id, a0))
                if a1 not in dep_x and em.node(a1).shape == HybridShape(()):
                    return walk(a0, mul_scale(scale_id, a1))
            if sop == tir.ScalarOp.DIV:
                a0, a1 = nd.args
                if a1 not in dep_x and em.node(a1).shape == HybridShape(()):
                    one = em.const_fill(1.0, HybridShape(()), dt)
                    inv = em.elem(tir.ScalarOp.DIV, (one, a1))
                    return walk(a0, mul_scale(scale_id, inv))
        if nd.op == tir.TensorOp.BATCH_REDUCE_SUM:
            child = em.node(nd.args[0])
            if child.shape.batch_ndim == 1 and isinstance(child.shape.batch_dims[0], SymDim):
                body = nd.args[0]
                if child.shape.inner_shape:
                    ax = tuple(range(1, child.shape.ndim))
                    body = em.reduce(tir.TensorOp.INNER_REDUCE_SUM, body, ax, False)
                terms.append((apply_scale(body, scale_id), child.shape.batch_dims[0]))
                return True
            return False
        if nd.op == tir.TensorOp.INNER_REDUCE_SUM:
            child = em.node(nd.args[0])
            if child.op == tir.TensorOp.BATCH_REDUCE_SUM:
                grand = em.node(child.args[0])
                if grand.shape.batch_ndim == 1 and isinstance(grand.shape.batch_dims[0], SymDim):
                    body = child.args[0]
                    if grand.shape.inner_shape:
                        ax = tuple(range(1, grand.shape.ndim))
                        body = em.reduce(tir.TensorOp.INNER_REDUCE_SUM, body, ax, False)
                    terms.append((apply_scale(body, scale_id), grand.shape.batch_dims[0]))
                    return True
        if nd.shape == HybridShape(()):
            terms.append((apply_scale(nid, scale_id), None))
            return True
        return False

    if not walk(f_id, None):
        return None
    return cloned, terms, const_terms


def assert_no_x_dep(graph: tir.TensorGraph, out_id: int, x_ids: Sequence[int], msg: str) -> None:
    if depends_on_any(graph, out_id, x_ids):
        raise PDGCCompileError(msg)


__all__ = [
    "substitute_inputs_zero",
    "ancestor_ids",
    "depends_on_any",
    "symmetrize_square_inner",
    "extract_const_int",
    "match_qp_index_expr",
    "decompose_additive_objective",
    "assert_no_x_dep",
]
