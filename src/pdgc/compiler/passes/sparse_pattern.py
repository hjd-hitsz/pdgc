from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from ...exceptions import PDGCCompileError
from ...typing.dtypes import is_float_dtype
from ...typing.shapes import HybridShape, SymDim
from ..autodiff import jacfwd_graph, jacrev_graph
from ..autodiff._graph_ops import GraphEmitter
from ..autodiff._shape_ops import clone_tensor_graph
from ..ir import kernel_ir as kir
from ..ir import tensor_ir as tir
from . import _sparse_symbolic as _ss
from ._sparse_retract import (
    RetractSpec,
    substitute_inputs_with_zero,
    topo_sort_tensor_graph,
    trace_and_splice_retract,
)
from ._sparse_symbolic import (
    SparseGNPlan,
    SparseResidualTerm,
    SparseTermIndices,
    SparseVarAccess,
    SymbolicSparseFactor,
    analyze_csc_matrix,
    analyze_sparse_pattern,
    qdldl_symbolic,
)
from .pipeline import optimize_and_lower


def discover_sparse_gn_structure(
    r_graph: tir.TensorGraph,
    output_ids: Sequence[int],
    n_decision_leaves: int = 1,
    *,
    leaf_tangent_dims: Sequence[int] | None = None,
) -> SparseGNPlan | None:
    if n_decision_leaves < 1 or not output_ids:
        return None
    nodes, regs = r_graph.nodes, {r.id: r for r in r_graph.regions}
    in_nodes = sorted(
        (n for n in nodes if n.op == tir.TensorOp.INPUT), key=lambda n: getattr(n.payload, "index")
    )
    if len(in_nodes) < n_decision_leaves:
        return None
    x_nodes = in_nodes[:n_decision_leaves]
    dtype = x_nodes[0].dtype
    if not is_float_dtype(dtype):
        return None
    leaf_node_ids: list[int] = []
    leaf_vdims: list[SymDim] = []
    leaf_shapes: list[HybridShape] = []
    leaf_b_sizes: list[int] = []
    for lf_i, xn in enumerate(x_nodes):
        x_sh = xn.shape
        if (
            len(x_sh.batch_dims) != 1
            or not isinstance(x_sh.batch_dims[0], SymDim)
            or x_sh.inner_size <= 0
            or xn.dtype != dtype
        ):
            return None
        leaf_node_ids.append(xn.id)
        leaf_vdims.append(x_sh.batch_dims[0])
        leaf_shapes.append(x_sh)
        if leaf_tangent_dims is not None:
            td = int(leaf_tangent_dims[lf_i])
            if td <= 0:
                return None
            leaf_b_sizes.append(td)
        else:
            leaf_b_sizes.append(x_sh.inner_size)

    leaf_id_to_idx = {nid: i for i, nid in enumerate(leaf_node_ids)}
    g_blk = math.gcd(*leaf_b_sizes)
    orig_inputs = tuple(
        kir.BufferSpec(getattr(n.payload, "name"), n.shape, n.dtype) for n in in_nodes
    )
    depends_x: set[int] = set(leaf_node_ids)
    for n in nodes:
        if n.op == tir.TensorOp.COND_OUT:
            assert isinstance(n.payload, tir.CondOutPayload)
            r = regs[n.payload.region_id]
            if r.pred_id in depends_x or any(e in depends_x for e in r.env_ids):
                depends_x.add(n.id)
        elif any(a in depends_x for a in n.args):
            depends_x.add(n.id)
    bad_ops = {
        tir.TensorOp.BATCH_REDUCE_SUM, tir.TensorOp.BATCH_REDUCE_MAX, tir.TensorOp.BATCH_REDUCE_MIN,
        tir.TensorOp.SCATTER_ADD, tir.TensorOp.SCATTER_ADD_WINDOW, tir.TensorOp.SCATTER_ADD_2D,
        tir.TensorOp.AFFINE_SLICE, tir.TensorOp.AFFINE_SCATTER_ADD,
        tir.TensorOp.BATCH_PERMUTE, tir.TensorOp.MATMUL, tir.TensorOp.CHOLESKY,
        tir.TensorOp.TRSM, tir.TensorOp.LU_SOLVE,
    }
    terms, any_x_dep = [], False
    for t_idx, oid in enumerate(output_ids):
        onode = nodes[oid]
        if onode.dtype != dtype or onode.shape.inner_size <= 0 or onode.shape.batch_ndim > 1:
            return None
        t_batch = onode.shape.batch_dims[0] if onode.shape.batch_ndim == 1 else None
        if t_batch is not None and not isinstance(t_batch, SymDim):
            return None
        visited, acc_map, stack = set(), {}, [oid]
        while stack:
            nid = stack.pop()
            if nid in visited:
                continue
            visited.add(nid)
            node = nodes[nid]
            if node.op in bad_ops:
                return None
            if nid in leaf_id_to_idx:
                lf_i = leaf_id_to_idx[nid]
                if t_batch != leaf_vdims[lf_i]:
                    return None
                acc_map[nid] = SparseVarAccess(
                    "direct", nid, 1, "direct", None, None, (), 0, 1, 0, lf_i
                )
            elif nid in depends_x and node.op in (tir.TensorOp.GATHER, tir.TensorOp.GATHER_WINDOW):
                tbl_id, idx_id = node.args
                if tbl_id not in leaf_id_to_idx or idx_id in depends_x:
                    return None
                lf_i = leaf_id_to_idx[tbl_id]
                m = _ss.match_index_expr(nodes, idx_id, leaf_vdims[lf_i], t_batch)
                if m is None:
                    return None
                if node.op == tir.TensorOp.GATHER:
                    acc_map[nid] = SparseVarAccess(
                        "gather", nid, m[5], m[0], m[1], m[2], m[3], m[4], 1, 0, lf_i
                    )
                else:
                    assert isinstance(node.payload, tir.GatherWindowPayload)
                    if m[0] != "input" or m[5] != 1:
                        return None
                    acc_map[nid] = SparseVarAccess(
                        "gather_window", nid, node.payload.width, "input", m[1], m[2],
                        (), 0, node.payload.width, node.payload.offset, lf_i,
                    )
            elif node.op == tir.TensorOp.COND_OUT:
                assert isinstance(node.payload, tir.CondOutPayload)
                r = regs[node.payload.region_id]
                stack.extend((r.pred_id, *r.env_ids))
            else:
                stack.extend(node.args)
        accesses = tuple(acc_map[k] for k in sorted(acc_map))
        local_dim = sum(a.num_blocks * leaf_b_sizes[a.leaf_index] for a in accesses)
        any_x_dep = any_x_dep or local_dim > 0
        orig: list[tuple[int, str, int, int, int]] = []
        off_cur = 0
        for ai, a in enumerate(accesses):
            d_l = leaf_b_sizes[a.leaf_index]
            for _ in range(a.num_blocks):
                orig.append((ai, a.kind, a.leaf_index, off_cur, d_l))
                off_cur += d_l
        sl_pairs = tuple(
            (orig[b1][3] + c, orig[b2][3] + c)
            for b1 in range(len(orig)) for b2 in range(b1 + 1, len(orig))
            if orig[b1][2] == orig[b2][2]
            and not (orig[b1][:2] == orig[b2][:2] and orig[b1][1] == "gather_window")
            for c in range(orig[b1][4])
        )
        terms.append(SparseResidualTerm(
            t_idx, oid, t_batch, onode.shape.inner_size, accesses, local_dim, sl_pairs,
            local_dim * (local_dim + 1) // 2 + len(sl_pairs), f"__smap_{t_idx}",
        ))
    if not any_x_dep:
        return None
    return SparseGNPlan(
        r_graph,
        tuple(output_ids),
        leaf_node_ids[0],
        leaf_vdims[0],
        g_blk,
        leaf_shapes[0],
        dtype,
        orig_inputs,
        tuple(terms),
        SymDim("__H_LEN"),
        any(len(t.self_loop_pairs) > 0 for t in terms),
        tuple(leaf_node_ids),
        tuple(leaf_vdims),
        tuple(leaf_shapes),
        tuple(leaf_b_sizes),
    )


def _extract_and_merge_term(
    plan: SparseGNPlan,
    term: SparseResidualTerm,
    retract_spec: RetractSpec | None = None,
) -> tuple[kir.KernelIR, kir.ScalarGraph, list[Any], dict[str, tuple[int | None, ...]]]:
    lg = clone_tensor_graph(plan.graph)
    next_in = max(
        (getattr(n.payload, "index") for n in lg.nodes if n.op == tir.TensorOp.INPUT), default=-1
    ) + 1
    u_ids: list[int] = []
    d_ids: list[int] = []
    out_id = term.output_id
    for pos, acc in enumerate(term.accesses):
        old = lg.nodes[acc.orig_node_id]
        is_in = old.op == tir.TensorOp.INPUT
        idx = getattr(old.payload, "index") if is_in else next_in
        next_in += 0 if is_in else 1
        lg.nodes[acc.orig_node_id] = tir.TensorNode(
            acc.orig_node_id, tir.TensorOp.INPUT, (), old.shape, old.dtype,
            tir.InputPayload(f"__local_u_{pos}", idx, idx, retract_spec is None),
        )
        u_ids.append(acc.orig_node_id)
        if retract_spec is not None:
            lf_i = acc.leaf_index
            s_in = plan.leaf_state_shapes[lf_i].inner_shape
            d_tan = plan.leaf_block_sizes[lf_i]
            pre = old.shape.inner_shape[: len(old.shape.inner_shape) - len(s_in)]
            d_sh = HybridShape((*old.shape.batch_dims, *pre, d_tan))
            d_nid = len(lg.nodes)
            lg.nodes.append(
                tir.TensorNode(
                    d_nid, tir.TensorOp.INPUT, (), d_sh, old.dtype,
                    tir.InputPayload(f"__local_d_{pos}", next_in, next_in, True),
                )
            )
            next_in += 1
            d_ids.append(d_nid)
            spliced_out = trace_and_splice_retract(
                lg,
                acc.orig_node_id,
                acc.orig_node_id,
                d_nid,
                old.shape,
                old.dtype,
                retract_spec,
                lf_i,
                acc.num_blocks,
            )
            if out_id == acc.orig_node_id:
                out_id = spliced_out
    if retract_spec is not None:
        lg, out_id, old_to_new = topo_sort_tensor_graph(lg, out_id)
        d_ids = [old_to_new[did] for did in d_ids]
        u_ids = [old_to_new[uid] for uid in u_ids]
    if term.local_dim > 0:
        diff_ids = tuple(d_ids) if retract_spec is not None else tuple(u_ids)
        jres = (jacrev_graph if term.res_dim <= term.local_dim else jacfwd_graph)(
            lg, out_id, diff_ids
        )
        if retract_spec is not None:
            substitute_inputs_with_zero(jres.graph, tuple(d_ids))
        outs_j = (jres.output_id, *jres.jac_ids)
        tkir = optimize_and_lower(jres.graph, outs_j, name=f"__term_{term.term_index}")
    else:
        tkir = optimize_and_lower(lg, (out_id,), name=f"__term_{term.term_index}")
    exp_dims = (term.batch_dim,) if term.batch_dim is not None else ()
    if tkir.workspaces:
        raise PDGCCompileError(f"Unsupported workspace in sparse term {tkir.name!r}")
    sg, loads, lcache, omap = kir.ScalarGraph(), [], {}, {}
    fields = (
        "buf_name", "table_name", "idx_buf_name", "base_buf_name",
        "dim_map", "idx_dim_map", "base_dim_map", "offset", "width",
    )
    for st in tkir.stages:
        if (
            not isinstance(st, kir.BatchLoop) or st.loop_dims not in ((), exp_dims)
            or st.scatters or st.reductions or st.sparse_accums or st.csc_accums
            or st.strided_stores
        ):
            raise PDGCCompileError(f"Unsupported stage in sparse term {tkir.name!r}")
        roff, nmap = len(sg.regions), {}
        for ld in st.loads:
            key = (type(ld), tuple(getattr(ld, f, None) for f in fields))
            cached = lcache.get(key)
            if cached is None:
                start = len(sg.nodes)
                sg.nodes.extend(
                    kir.ScalarNode(start + k, tir.ScalarOp.LOAD, (), ld.dtype)
                    for k in range(len(ld.node_ids))
                )
                cached = tuple(range(start, len(sg.nodes)))
                lcache[key] = cached
                loads.append(replace(ld, node_ids=cached))
            nmap.update(zip(ld.node_ids, cached))
        for node in st.body.nodes:
            if node.op == tir.ScalarOp.LOAD:
                continue
            if node.op in (tir.ScalarOp.CONST, tir.ScalarOp.DIM_SIZE):
                nargs = node.args
            elif node.op == tir.ScalarOp.COND_OUT:
                nargs = (int(node.args[0]) + roff, int(node.args[1]))
            elif node.op == tir.ScalarOp.OPAQUE_CALL:
                nm, cid, osl, eix, igrp = node.args
                nargs = (nm, cid, osl, eix, tuple(tuple(nmap[g] for g in grp) for grp in igrp))
            else:
                nargs = tuple(nmap[int(a)] for a in node.args)
            nmap[node.id] = len(sg.nodes)
            sg.nodes.append(kir.ScalarNode(len(sg.nodes), node.op, nargs, node.dtype))
        sg.regions.extend(
            kir.ScalarCondRegion(
                r.id + roff, nmap[r.pred_id], tuple(nmap[e] for e in r.env_ids),
                r.true_graph, r.false_graph, r.true_outs, r.false_outs,
            )
            for r in st.body.regions
        )
        for ds in st.stores:
            omap[ds.buf_name] = tuple(nmap[i] if i is not None else None for i in ds.node_ids)
    return tkir, sg, loads, omap


def _append_dot_scalar(
    sg: kir.ScalarGraph, xs: Sequence[int], ys: Sequence[int], zids: set[int], dt: np.dtype
) -> int:
    acc: int | None = None
    for a, b in zip(xs, ys):
        if a in zids or b in zids:
            continue
        p = len(sg.nodes)
        sg.nodes.append(kir.ScalarNode(p, tir.ScalarOp.MUL, (a, b), dt))
        if acc is None:
            acc = p
        else:
            prev, acc = acc, len(sg.nodes)
            sg.nodes.append(kir.ScalarNode(acc, tir.ScalarOp.ADD, (prev, p), dt))
    if acc is None:
        acc = len(sg.nodes)
        sg.nodes.append(kir.ScalarNode(acc, tir.ScalarOp.CONST, (0.0,), dt))
        zids.add(acc)
    return acc


def build_sparse_cost_kernel_ir(plan: SparseGNPlan, name: str = "sparse_cost") -> kir.KernelIR:
    cloned = clone_tensor_graph(plan.graph)
    em, total = GraphEmitter(cloned), None
    for oid in plan.output_ids:
        cur = em.elem(tir.ScalarOp.MUL, (oid, oid))
        nd = em.node(cur)
        if nd.shape.inner_shape:
            ax = tuple(range(nd.shape.batch_ndim, nd.shape.ndim))
            cur = em.reduce(tir.TensorOp.INNER_REDUCE_SUM, cur, ax, False)
            nd = em.node(cur)
        if nd.shape.batch_ndim > 0:
            cur = em.reduce(
                tir.TensorOp.BATCH_REDUCE_SUM, cur, tuple(range(nd.shape.batch_ndim)), False
            )
        total = cur if total is None else em.elem(tir.ScalarOp.ADD, (total, cur))
    assert total is not None
    half = em.const_fill(0.5, HybridShape(()), plan.dtype)
    return optimize_and_lower(cloned, (em.elem(tir.ScalarOp.MUL, (half, total)),), name=name)


def build_sparse_gn_kernel_ir(
    plan: SparseGNPlan,
    name: str = "sparse_gn",
    *,
    retract_spec: RetractSpec | None = None,
) -> kir.KernelIR:
    dt, i32 = plan.dtype, np.dtype(np.int32)
    n_leaves = len(plan.leaf_node_ids)
    grad_names = ("grad",) if n_leaves == 1 else tuple(f"grad_{i}" for i in range(n_leaves))
    tan_shapes = tuple(
        HybridShape((v_s, d_l)) if retract_spec is not None else s_sh
        for v_s, s_sh, d_l in zip(
            plan.leaf_vertex_dims, plan.leaf_state_shapes, plan.leaf_block_sizes
        )
    )
    inputs, wss, stages, cops = list(plan.orig_inputs), [], [], {}
    syms = list(dict.fromkeys(s for sp in plan.orig_inputs for s in sp.shape.sym_dims))
    for term in plan.terms:
        if term.local_dim > 0:
            sh = HybridShape(
                (term.batch_dim, term.block_nnz) if term.batch_dim else (term.block_nnz,)
            )
            inputs.append(kir.BufferSpec(term.scatter_map_name, sh, i32))
        tkir, sg, raw_loads, omap = _extract_and_merge_term(plan, term, retract_spec)
        syms.extend(s for s in tkir.sym_dims if s not in syms)
        cops.update(tkir.custom_ops)
        zids = {n.id for n in sg.nodes if n.op == tir.ScalarOp.CONST and n.args[0] == 0.0}
        ibufs: list[str | None] = []
        for a_i, acc in enumerate(term.accesses):
            if acc.kind == "gather" and acc.idx_kind in ("const", "from_end"):
                ws_nm = f"__idx_{term.term_index}_{a_i}"
                wss.append(kir.WorkspaceBuf(ws_nm, HybridShape(()), i32, False))
                v_sym_l = plan.leaf_vertex_dims[acc.leaf_index]
                inodes = (
                    [kir.ScalarNode(0, tir.ScalarOp.CONST, (acc.const_index,), i32)]
                    if (acc.idx_kind == "const" and acc.const_index >= 0) else [
                        kir.ScalarNode(0, tir.ScalarOp.DIM_SIZE, (v_sym_l,), i32),
                        kir.ScalarNode(1, tir.ScalarOp.CONST, (acc.const_index,), i32),
                        kir.ScalarNode(2, tir.ScalarOp.ADD, (0, 1), i32),
                    ]
                )
                st_i = kir.DirectStore(ws_nm, (), (), i32, (len(inodes) - 1,))
                stages.append(
                    kir.BatchLoop(len(stages), (), stores=(st_i,), body=kir.ScalarGraph(inodes))
                )
                ibufs.append(ws_nm)
            else:
                ibufs.append(acc.idx_buf_name)
        u_map = {f"__local_u_{a_i}": a_i for a_i in range(len(term.accesses))}
        new_loads: list[Any] = []
        for ld in raw_loads:
            bn = ld.buf_name if isinstance(ld, (kir.DirectLoad, kir.ScalarLoad)) else None
            if bn is None or bn not in u_map:
                new_loads.append(ld)
                continue
            acc, ib = term.accesses[u_map[bn]], ibufs[u_map[bn]]
            lf_i = acc.leaf_index
            x_nm = plan.orig_inputs[lf_i].name
            x_in = plan.leaf_state_shapes[lf_i].inner_shape
            idm = (0,) if (term.batch_dim is not None and acc.idx_kind == "input") else ()
            if acc.kind == "direct":
                new_loads.append(kir.DirectLoad(x_nm, (0,), x_in, dt, ld.node_ids))
            elif acc.kind == "gather":
                assert ib is not None
                gld = kir.GatherLoad(x_nm, ib, idm, acc.idx_inner_shape, x_in, dt, ld.node_ids)
                new_loads.append(gld)
            else:
                assert ib is not None
                gw = kir.GatherWindowLoad(
                    x_nm, ib, idm, acc.width, x_in, dt, ld.node_ids, acc.offset
                )
                new_loads.append(gw)
        r_sids = [int(nid) for nid in omap["out_0"] if nid is not None]
        r_dot = _append_dot_scalar(sg, r_sids, r_sids, zids, dt)
        ch, cnid = len(sg.nodes), len(sg.nodes) + 1
        sg.nodes.extend((
            kir.ScalarNode(ch, tir.ScalarOp.CONST, (0.5,), dt),
            kir.ScalarNode(cnid, tir.ScalarOp.MUL, (ch, r_dot), dt),
        ))
        nst = [kir.DirectStore("cost", (), (), dt, (cnid,), True)] if term.batch_dim is None else []
        nred = [] if term.batch_dim is None else [
            kir.ReduceStore("cost", (), (), dt, (cnid,), kir.ReduceOpKind.SUM)
        ]
        nsc, ncsc = [], []
        if term.local_dim > 0:
            d_r, j_cols = term.res_dim, []
            for a_i, acc in enumerate(term.accesses):
                lf_i = acc.leaf_index
                d_l = plan.leaf_block_sizes[lf_i]
                g_nm = grad_names[lf_i]
                g_in = tan_shapes[lf_i].inner_shape
                jf = [int(nid) for nid in omap[f"out_{1 + a_i}"] if nid is not None]
                n_loc = acc.num_blocks * d_l
                g_loc = []
                for u in range(n_loc):
                    col = [jf[row * n_loc + u] for row in range(d_r)]
                    j_cols.append(col)
                    g_loc.append(_append_dot_scalar(sg, col, r_sids, zids, dt))
                ib = ibufs[a_i]
                idm = (0,) if (term.batch_dim is not None and acc.idx_kind == "input") else ()
                if acc.kind == "direct":
                    nst.append(kir.DirectStore(g_nm, (0,), g_in, dt, tuple(g_loc), True))
                elif acc.kind == "gather":
                    assert ib is not None
                    nsc.append(
                        kir.ScatterAdd(g_nm, ib, idm, acc.idx_inner_shape, g_in, dt, tuple(g_loc))
                    )
                else:
                    assert ib is not None
                    nsc.append(kir.ScatterAddWindow(
                        g_nm, ib, idm, acc.width, g_in, dt, tuple(g_loc), acc.offset
                    ))
            h_pair = {
                (u, v): _append_dot_scalar(sg, j_cols[u], j_cols[v], zids, dt)
                for u in range(term.local_dim) for v in range(u, term.local_dim)
            }
            h_sids = tuple(h_pair.values()) + tuple(h_pair[p] for p in term.self_loop_pairs)
            ncsc.append(kir.CSCSparseAccum(
                "H_data", term.scatter_map_name, (0,) if term.batch_dim is not None else (),
                term.block_nnz, dt, h_sids,
            ))
        ldims = (term.batch_dim,) if term.batch_dim is not None else ()
        stages.append(kir.BatchLoop(
            len(stages), ldims, tuple(new_loads), tuple(nst), tuple(nred), tuple(nsc),
            body=sg, csc_accums=tuple(ncsc), parallelizable=False,
        ))
    if plan.h_len_sym not in syms:
        syms.append(plan.h_len_sym)
    outs = (
        kir.BufferSpec("cost", HybridShape(()), dt),
        *(kir.BufferSpec(g_nm, t_sh, dt) for g_nm, t_sh in zip(grad_names, tan_shapes)),
        kir.BufferSpec("H_data", HybridShape((plan.h_len_sym,)), dt),
    )
    return kir.KernelIR(name, tuple(syms), tuple(inputs), outs, tuple(wss), tuple(stages), cops)


__all__ = [
    "RetractSpec", "SparseTermIndices", "SymbolicSparseFactor", "SparseVarAccess",
    "SparseResidualTerm", "SparseGNPlan", "qdldl_symbolic", "analyze_sparse_pattern",
    "analyze_csc_matrix", "discover_sparse_gn_structure", "build_sparse_cost_kernel_ir",
    "build_sparse_gn_kernel_ir",
]
