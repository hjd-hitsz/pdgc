from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt
from typing import Any

import numpy as np

from ....typing.shapes import HybridShape, SymDim
from ...autodiff._graph_ops import GraphEmitter
from ...autodiff._shape_ops import clone_tensor_graph
from ...ir import kernel_ir as kir
from ...ir import tensor_ir as tir
from ...passes._sparse_symbolic import SparseGNPlan, SparseResidualTerm
from ...passes.pipeline import optimize_and_lower
from ...passes.sparse_pattern import _extract_and_merge_term, discover_sparse_gn_structure


@dataclass(frozen=True)
class SparseSQPConstraintPlan:
    raw_plan: SparseGNPlan | None
    terms: tuple[SparseResidualTerm, ...]
    n_eq_terms: int
    a_len_sym: SymDim
    smap_names: tuple[str, ...]
    sym_dims: tuple[SymDim, ...]

    def active_terms(self) -> tuple[SparseResidualTerm, ...]:
        return tuple(t for t in self.terms if t.local_dim > 0)


def _const_scalar_float(nodes: Sequence[tir.TensorNode], nid: int) -> float | None:
    nd = nodes[nid]
    if nd.op == tir.TensorOp.BROADCAST and len(nd.args) == 1:
        nd = nodes[nd.args[0]]
    if nd.op != tir.TensorOp.CONST or not isinstance(nd.payload, tir.ConstPayload):
        return None
    if nd.payload.fill is not None:
        return float(nd.payload.fill)
    if nd.payload.value is not None:
        arr = np.asarray(nd.payload.value)
        if arr.size == 1:
            return float(arr.reshape(-1)[0])
    return None


def _match_sos_term(
    nodes: Sequence[tir.TensorNode], nid: int, scale: float
) -> list[tuple[int, float]] | None:
    nd = nodes[nid]
    if nd.op == tir.TensorOp.ELEMENTWISE and isinstance(nd.payload, tir.ElementwisePayload):
        sop = nd.payload.scalar_op
        if sop == tir.ScalarOp.ADD and len(nd.args) == 2:
            left = _match_sos_term(nodes, nd.args[0], scale)
            right = _match_sos_term(nodes, nd.args[1], scale)
            return (left + right) if (left is not None and right is not None) else None
        if sop == tir.ScalarOp.MUL and len(nd.args) == 2:
            c0 = _const_scalar_float(nodes, nd.args[0])
            if c0 is not None and c0 > 0.0:
                return _match_sos_term(nodes, nd.args[1], scale * c0)
            c1 = _const_scalar_float(nodes, nd.args[1])
            if c1 is not None and c1 > 0.0:
                return _match_sos_term(nodes, nd.args[0], scale * c1)
        return None
    if nd.op in (tir.TensorOp.BATCH_REDUCE_SUM, tir.TensorOp.INNER_REDUCE_SUM):
        cur_id, cur_sc = nd.args[0], scale
        while True:
            cur = nodes[cur_id]
            if cur.op in (tir.TensorOp.BATCH_REDUCE_SUM, tir.TensorOp.INNER_REDUCE_SUM):
                cur_id = cur.args[0]
            elif (
                cur.op == tir.TensorOp.ELEMENTWISE
                and isinstance(cur.payload, tir.ElementwisePayload)
                and cur.payload.scalar_op == tir.ScalarOp.MUL
                and len(cur.args) == 2
                and cur.args[0] != cur.args[1]
            ):
                c0 = _const_scalar_float(nodes, cur.args[0])
                c1 = _const_scalar_float(nodes, cur.args[1])
                if c0 is not None and c0 > 0.0:
                    cur_sc, cur_id = cur_sc * c0, cur.args[1]
                elif c1 is not None and c1 > 0.0:
                    cur_sc, cur_id = cur_sc * c1, cur.args[0]
                else:
                    break
            else:
                break
        leaf = nodes[cur_id]
        if leaf.op == tir.TensorOp.ELEMENTWISE and isinstance(leaf.payload, tir.ElementwisePayload):
            if (
                leaf.payload.scalar_op == tir.ScalarOp.MUL
                and len(leaf.args) == 2
                and leaf.args[0] == leaf.args[1]
            ):
                return [(leaf.args[0], cur_sc)]
            if leaf.payload.scalar_op == tir.ScalarOp.POW and len(leaf.args) == 2:
                exp_v = _const_scalar_float(nodes, leaf.args[1])
                if exp_v is not None and abs(exp_v - 2.0) < 1e-12:
                    return [(leaf.args[0], cur_sc)]
    return None


def extract_sparse_sos_residuals(
    graph: tir.TensorGraph, f_id: int
) -> tuple[tir.TensorGraph, tuple[int, ...]] | None:
    matched = _match_sos_term(graph.nodes, f_id, 1.0)
    if not matched:
        return None
    cloned = clone_tensor_graph(graph)
    em = GraphEmitter(cloned)
    r_ids: list[int] = []
    for base_id, coeff in matched:
        if abs(coeff - 0.5) < 1e-12:
            r_ids.append(base_id)
        else:
            bnode = em.node(base_id)
            fac = em.const_fill(sqrt(2.0 * coeff), bnode.shape, bnode.dtype)
            r_ids.append(em.elem(tir.ScalarOp.MUL, (fac, base_id)))
    return cloned, tuple(r_ids)


def discover_sparse_sqp_constraints(
    graph: tir.TensorGraph,
    eq_ids: tuple[int, ...],
    ineq_ids: tuple[int, ...],
    gn_plan: SparseGNPlan,
) -> SparseSQPConstraintPlan | None:
    all_ids = (*eq_ids, *ineq_ids)
    a_len_sym = SymDim("__A_LEN")
    if not all_ids:
        return SparseSQPConstraintPlan(None, (), 0, a_len_sym, (), ())
    raw = discover_sparse_gn_structure(graph, all_ids, 1)
    if raw is None or (
        raw.x_node_id != gn_plan.x_node_id
        or raw.vertex_dim != gn_plan.vertex_dim
        or raw.block_size != gn_plan.block_size
        or raw.dtype != gn_plan.dtype
    ):
        return None
    smap_names = tuple(f"__asmap_{t.term_index}" for t in raw.terms if t.local_dim > 0)
    syms = tuple(
        dict.fromkeys((*(t.batch_dim for t in raw.terms if t.batch_dim is not None), a_len_sym))
    )
    return SparseSQPConstraintPlan(raw, raw.terms, len(eq_ids), a_len_sym, smap_names, syms)


def build_sparse_sqp_val_kernel_ir(
    gn_plan: SparseGNPlan, con_plan: SparseSQPConstraintPlan, name: str = "sqp_sp_val"
) -> kir.KernelIR:
    cloned = clone_tensor_graph(gn_plan.graph)
    em, total = GraphEmitter(cloned), None
    for oid in gn_plan.output_ids:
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
    half = em.const_fill(0.5, HybridShape(()), gn_plan.dtype)
    cost_id = em.elem(tir.ScalarOp.MUL, (half, total))
    return optimize_and_lower(cloned, (cost_id, *(t.output_id for t in con_plan.terms)), name=name)


def build_sparse_sqp_con_jac_kernel_ir(
    gn_plan: SparseGNPlan, con_plan: SparseSQPConstraintPlan, name: str = "sqp_sp_cjac"
) -> kir.KernelIR | None:
    if not con_plan.terms or con_plan.raw_plan is None:
        return None
    dt, i32 = gn_plan.dtype, np.dtype(np.int32)
    x_nm, x_in, d_x = gn_plan.orig_inputs[0].name, gn_plan.x_shape.inner_shape, gn_plan.block_size
    inputs, wss, stages, cops = list(gn_plan.orig_inputs), [], [], {}
    syms = list(dict.fromkeys(s for sp in gn_plan.orig_inputs for s in sp.shape.sym_dims))
    out_specs: list[kir.BufferSpec] = [
        kir.BufferSpec("A_data", HybridShape((con_plan.a_len_sym,)), dt)
    ]

    for term in con_plan.terms:
        a_nnz_blk = term.res_dim * term.local_dim
        a_smap_nm = f"__asmap_{term.term_index}"
        if term.local_dim > 0:
            sh = HybridShape((term.batch_dim, a_nnz_blk) if term.batch_dim else (a_nnz_blk,))
            inputs.append(kir.BufferSpec(a_smap_nm, sh, i32))
        con_buf = f"con_{term.term_index}"
        con_sh = HybridShape((term.batch_dim, term.res_dim) if term.batch_dim else (term.res_dim,))
        out_specs.append(kir.BufferSpec(con_buf, con_sh, dt))
        tkir, sg, raw_loads, omap = _extract_and_merge_term(con_plan.raw_plan, term)
        syms.extend(s for s in tkir.sym_dims if s not in syms)
        cops.update(tkir.custom_ops)
        zids = {n.id for n in sg.nodes if n.op == tir.ScalarOp.CONST and n.args[0] == 0.0}
        ibufs: list[str | None] = []
        for a_i, acc in enumerate(term.accesses):
            if acc.kind == "gather" and acc.idx_kind in ("const", "from_end"):
                ws_nm = f"__cidx_{term.term_index}_{a_i}"
                wss.append(kir.WorkspaceBuf(ws_nm, HybridShape(()), i32, False))
                inodes = (
                    [kir.ScalarNode(0, tir.ScalarOp.CONST, (acc.const_index,), i32)]
                    if (acc.idx_kind == "const" and acc.const_index >= 0)
                    else [
                        kir.ScalarNode(0, tir.ScalarOp.DIM_SIZE, (gn_plan.vertex_dim,), i32),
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
            idm = (0,) if (term.batch_dim is not None and acc.idx_kind == "input") else ()
            if acc.kind == "direct":
                new_loads.append(kir.DirectLoad(x_nm, (0,), x_in, dt, ld.node_ids))
            elif acc.kind == "gather":
                assert ib is not None
                new_loads.append(
                    kir.GatherLoad(x_nm, ib, idm, acc.idx_inner_shape, x_in, dt, ld.node_ids)
                )
            else:
                assert ib is not None
                new_loads.append(
                    kir.GatherWindowLoad(
                        x_nm, ib, idm, acc.width, x_in, dt, ld.node_ids, acc.offset
                    )
                )

        val_sids: list[int] = []
        for nid in omap["out_0"]:
            if nid is None:
                z_id = len(sg.nodes)
                sg.nodes.append(kir.ScalarNode(z_id, tir.ScalarOp.CONST, (0.0,), dt))
                val_sids.append(z_id)
            else:
                val_sids.append(int(nid))
        d_map = (0,) if term.batch_dim is not None else ()
        stores = (kir.DirectStore(con_buf, d_map, (term.res_dim,), dt, tuple(val_sids), False),)
        ncsc: list[kir.CSCSparseAccum] = []
        if term.local_dim > 0:
            j_sids: list[int | None] = []
            for row in range(term.res_dim):
                for a_i, acc in enumerate(term.accesses):
                    jf, n_loc = omap[f"out_{1 + a_i}"], acc.num_blocks * d_x
                    for u in range(n_loc):
                        jn = jf[row * n_loc + u]
                        j_sids.append(None if (jn is None or int(jn) in zids) else int(jn))
            ncsc.append(
                kir.CSCSparseAccum("A_data", a_smap_nm, d_map, a_nnz_blk, dt, tuple(j_sids))
            )
        ldims = (term.batch_dim,) if term.batch_dim is not None else ()
        stages.append(
            kir.BatchLoop(
                len(stages), ldims, tuple(new_loads), stores, (), (),
                body=sg, csc_accums=tuple(ncsc), parallelizable=False,
            )
        )
    if con_plan.a_len_sym not in syms:
        syms.append(con_plan.a_len_sym)
    return kir.KernelIR(
        name, tuple(syms), tuple(inputs), tuple(out_specs), tuple(wss), tuple(stages), cops
    )


__all__ = [
    "SparseSQPConstraintPlan",
    "extract_sparse_sos_residuals",
    "discover_sparse_sqp_constraints",
    "build_sparse_sqp_val_kernel_ir",
    "build_sparse_sqp_con_jac_kernel_ir",
]
