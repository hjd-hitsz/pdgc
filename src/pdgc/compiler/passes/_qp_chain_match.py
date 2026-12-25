from __future__ import annotations

import numpy as np

from ...typing.shapes import HybridShape, SymDim
from ..autodiff._shape_ops import clone_tensor_graph
from ..ir import tensor_ir as tir
from ._qp_extract_common import match_qp_index_expr


def eval_const_array(graph: tir.TensorGraph, nid: int) -> np.ndarray | None:
    memo: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def go(cur_id: int) -> tuple[np.ndarray, np.ndarray]:
        if cur_id in memo:
            return memo[cur_id]
        nd = graph.nodes[cur_id]
        ish = nd.shape.inner_shape
        vals = np.zeros(ish, dtype=nd.dtype)
        known = np.zeros(ish, dtype=bool)
        if nd.op == tir.TensorOp.CONST:
            assert isinstance(nd.payload, tir.ConstPayload)
            if nd.payload.fill is not None:
                vals = np.full(ish, nd.payload.fill, dtype=nd.dtype)
                known = np.ones(ish, dtype=bool)
            elif nd.payload.value is not None and nd.shape.is_static:
                vals = np.asarray(nd.payload.value, dtype=nd.dtype).reshape(ish)
                known = np.ones(ish, dtype=bool)
        elif nd.op == tir.TensorOp.BROADCAST:
            sv, sk = go(nd.args[0])
            vals = np.broadcast_to(sv, ish).copy()
            known = np.broadcast_to(sk, ish).copy()
        elif nd.op == tir.TensorOp.RESHAPE_INNER:
            sv, sk = go(nd.args[0])
            vals = sv.reshape(ish)
            known = sk.reshape(ish)
        elif nd.op == tir.TensorOp.SLICE_INNER:
            assert isinstance(nd.payload, tir.SliceInnerPayload)
            sv, sk = go(nd.args[0])
            im = list(nd.payload.index_map)
            vals = sv.reshape(-1)[im].reshape(nd.payload.out_inner)
            known = sk.reshape(-1)[im].reshape(nd.payload.out_inner)
        elif nd.op == tir.TensorOp.CONCAT_INNER:
            assert isinstance(nd.payload, tir.ConcatInnerPayload)
            parts = [go(a) for a in nd.args]
            ax = nd.payload.axis - nd.shape.batch_ndim
            if nd.payload.stack:
                vals = np.stack([p[0] for p in parts], axis=ax)
                known = np.stack([p[1] for p in parts], axis=ax)
            else:
                vals = np.concatenate([p[0] for p in parts], axis=ax)
                known = np.concatenate([p[1] for p in parts], axis=ax)
        elif nd.op == tir.TensorOp.ELEMENTWISE:
            assert isinstance(nd.payload, tir.ElementwisePayload)
            parts = [go(a) for a in nd.args]
            sop = nd.payload.scalar_op
            if sop == tir.ScalarOp.NEG:
                vals, known = -parts[0][0], parts[0][1]
            elif sop == tir.ScalarOp.CAST:
                vals, known = parts[0][0].astype(nd.dtype), parts[0][1]
            elif sop == tir.ScalarOp.ADD:
                vals = parts[0][0] + parts[1][0]
                known = parts[0][1] & parts[1][1]
            elif sop == tir.ScalarOp.SUB:
                vals = parts[0][0] - parts[1][0]
                known = parts[0][1] & parts[1][1]
            elif sop == tir.ScalarOp.MUL:
                v0, k0 = parts[0]
                v1, k1 = parts[1]
                z0 = k0 & (v0 == 0)
                z1 = k1 & (v1 == 0)
                vals = np.where(z0 | z1, np.zeros_like(v0), v0 * v1)
                known = (k0 & k1) | z0 | z1
        memo[cur_id] = (vals, known)
        return vals, known

    v, k = go(nid)
    return v if bool(np.all(k)) else None


def check_identity_sign(graph: tir.TensorGraph, mat_id: int, d_z: int) -> int | None:
    arr = eval_const_array(graph, mat_id)
    if arr is None or arr.size != d_z * d_z:
        return None
    m = arr.reshape(d_z, d_z)
    eye = np.eye(d_z, dtype=arr.dtype)
    if np.allclose(m, eye, atol=1e-7, rtol=0.0):
        return 1
    if np.allclose(m, -eye, atol=1e-7, rtol=0.0):
        return -1
    return None


def compute_dep_set(graph: tir.TensorGraph, seed_ids: tuple[int, ...]) -> set[int]:
    regs = {r.id: r for r in graph.regions}
    dep = set(seed_ids)
    for nd in graph.nodes:
        if nd.op == tir.TensorOp.COND_OUT:
            assert isinstance(nd.payload, tir.CondOutPayload)
            r = regs[nd.payload.region_id]
            if r.pred_id in dep or any(e in dep for e in r.env_ids):
                dep.add(nd.id)
        elif any(a in dep for a in nd.args):
            dep.add(nd.id)
    return dep


def discover_chain_accesses(
    graph: tir.TensorGraph,
    root_id: int,
    z_id: int,
    w_id: int,
    tp1_dim: SymDim,
    t_dim: SymDim,
    t_batch: SymDim | None,
    dep: set[int],
) -> list[tuple[str, int, int | None, int | None]] | None:
    nodes = graph.nodes
    regs = {r.id: r for r in graph.regions}
    bad_ops = {
        tir.TensorOp.BATCH_REDUCE_SUM,
        tir.TensorOp.BATCH_REDUCE_MAX,
        tir.TensorOp.BATCH_REDUCE_MIN,
        tir.TensorOp.SCATTER_ADD,
        tir.TensorOp.SCATTER_ADD_WINDOW,
        tir.TensorOp.SCATTER_ADD_2D,
        tir.TensorOp.AFFINE_SLICE,
        tir.TensorOp.AFFINE_SCATTER_ADD,
        tir.TensorOp.BATCH_PERMUTE,
        tir.TensorOp.SCAN_OUT,
    }
    visited: set[int] = set()
    found: dict[int, tuple[str, int, int | None, int | None]] = {}
    stack = [root_id]
    while stack:
        nid = stack.pop()
        if nid in visited:
            continue
        visited.add(nid)
        nd = nodes[nid]
        if nd.op in bad_ops:
            return None
        if nid == z_id:
            if t_batch != tp1_dim:
                return None
            found[nid] = ("z_direct", nid, None, None)
        elif nid == w_id:
            if t_batch != t_dim:
                return None
            found[nid] = ("w_direct", nid, None, None)
        elif nid in dep and nd.op in (tir.TensorOp.GATHER, tir.TensorOp.GATHER_WINDOW):
            tbl_id, idx_id = nd.args
            if tbl_id != z_id or idx_id in dep:
                return None
            m = match_qp_index_expr(nodes, idx_id, tp1_dim, t_batch)
            if m is None:
                return None
            if nd.op == tir.TensorOp.GATHER:
                if m[0] == "const" and m[4] == 0 and t_batch is None:
                    found[nid] = ("z_init", nid, None, None)
                elif m[0] == "from_end" and m[4] == -1 and t_batch is None:
                    found[nid] = ("z_term", nid, None, None)
                elif m[0] == "input" and m[5] == 1 and t_batch == t_dim:
                    found[nid] = ("z_curr", nid, m[1], idx_id)
                elif m[0] == "window_shift" and m[4] == 1 and t_batch == t_dim:
                    found[nid] = ("z_next", nid, m[1], None)
                else:
                    return None
            else:
                assert isinstance(nd.payload, tir.GatherWindowPayload)
                if (
                    t_batch == t_dim
                    and m[0] == "input"
                    and m[5] == 1
                    and nd.payload.width == 2
                    and nd.payload.offset == 0
                ):
                    found[nid] = ("z_win2", nid, m[1], idx_id)
                elif (
                    t_batch == t_dim
                    and m[0] == "input"
                    and m[5] == 1
                    and nd.payload.width == 1
                    and nd.payload.offset in (0, 1)
                ):
                    kind = "z_curr" if nd.payload.offset == 0 else "z_next"
                    found[nid] = (kind, nid, m[1], idx_id)
                else:
                    return None
        elif nd.op == tir.TensorOp.COND_OUT:
            assert isinstance(nd.payload, tir.CondOutPayload)
            r = regs[nd.payload.region_id]
            stack.extend((r.pred_id, *r.env_ids))
        else:
            stack.extend(nd.args)
    return [found[k] for k in sorted(found)]


def localize_chain_term(
    graph: tir.TensorGraph,
    z_id: int,
    w_id: int,
    accs: list[tuple[str, int, int | None, int | None]],
) -> tuple[tir.TensorGraph, list[tuple[str, int]], dict[int, int]]:
    next_in = max(
        (getattr(n.payload, "index") for n in graph.nodes if n.op == tir.TensorOp.INPUT),
        default=-1,
    ) + 1
    acc_by_id = {orig_nid: (pos, kind) for pos, (kind, orig_nid, _ip, _ii) in enumerate(accs)}
    lg = tir.TensorGraph()
    id_map: dict[int, int] = {}
    reg_map: dict[int, int] = {}
    u_info: list[tuple[str, int]] = []
    for old in graph.nodes:
        if old.id in acc_by_id:
            pos, kind = acc_by_id[old.id]
            if kind == "z_win2":
                sub_sh = HybridShape((*old.shape.batch_dims, *old.shape.inner_shape[1:]))
                u0_id = len(lg.nodes)
                lg.nodes.append(
                    tir.TensorNode(
                        u0_id, tir.TensorOp.INPUT, (), sub_sh, old.dtype,
                        tir.InputPayload(f"__cu_{pos}_0", next_in, next_in, True),
                    )
                )
                next_in += 1
                u1_id = len(lg.nodes)
                lg.nodes.append(
                    tir.TensorNode(
                        u1_id, tir.TensorOp.INPUT, (), sub_sh, old.dtype,
                        tir.InputPayload(f"__cu_{pos}_1", next_in, next_in, True),
                    )
                )
                next_in += 1
                cat_id = len(lg.nodes)
                lg.nodes.append(
                    tir.TensorNode(
                        cat_id, tir.TensorOp.CONCAT_INNER, (u0_id, u1_id), old.shape, old.dtype,
                        tir.ConcatInnerPayload(axis=old.shape.batch_ndim, stack=True),
                    )
                )
                id_map[old.id] = cat_id
                u_info.append(("z_curr", u0_id))
                u_info.append(("z_next", u1_id))
            else:
                uid = len(lg.nodes)
                lg.nodes.append(
                    tir.TensorNode(
                        uid, tir.TensorOp.INPUT, (), old.shape, old.dtype,
                        tir.InputPayload(f"__cu_{pos}", next_in, next_in, True),
                    )
                )
                next_in += 1
                id_map[old.id] = uid
                u_info.append((kind, uid))
            continue
        if old.id in (z_id, w_id):
            cid = len(lg.nodes)
            lg.nodes.append(
                tir.TensorNode(
                    cid, tir.TensorOp.CONST, (), old.shape, old.dtype, tir.ConstPayload(fill=0.0)
                )
            )
            id_map[old.id] = cid
            continue
        if old.op == tir.TensorOp.COND_OUT:
            assert isinstance(old.payload, tir.CondOutPayload)
            rid = old.payload.region_id
            if rid not in reg_map:
                old_r = graph.regions[rid]
                nrid = len(lg.regions)
                lg.regions.append(
                    tir.TensorCondRegion(
                        nrid,
                        id_map[old_r.pred_id],
                        tuple(id_map[e] for e in old_r.env_ids),
                        clone_tensor_graph(old_r.true_graph),
                        clone_tensor_graph(old_r.false_graph),
                        old_r.true_outs,
                        old_r.false_outs,
                    )
                )
                reg_map[rid] = nrid
            nid = len(lg.nodes)
            lg.nodes.append(
                tir.TensorNode(
                    nid, old.op, (), old.shape, old.dtype,
                    tir.CondOutPayload(reg_map[rid], old.payload.slot),
                )
            )
            id_map[old.id] = nid
            continue
        nid = len(lg.nodes)
        lg.nodes.append(
            tir.TensorNode(
                nid, old.op, tuple(id_map[a] for a in old.args), old.shape, old.dtype, old.payload
            )
        )
        id_map[old.id] = nid
    return lg, u_info, id_map


def splice_graph(
    dst: tir.TensorGraph,
    src: tir.TensorGraph,
    src_outs: tuple[int, ...],
    theta_in_map: dict[int, int],
) -> tuple[int, ...]:
    id_map: dict[int, int] = {}
    reg_map: dict[int, int] = {}
    for nd in src.nodes:
        if nd.op == tir.TensorOp.INPUT:
            assert isinstance(nd.payload, tir.InputPayload)
            id_map[nd.id] = theta_in_map[nd.payload.index]
            continue
        if nd.op == tir.TensorOp.COND_OUT:
            assert isinstance(nd.payload, tir.CondOutPayload)
            rid = nd.payload.region_id
            if rid not in reg_map:
                old_r = src.regions[rid]
                nrid = len(dst.regions)
                dst.regions.append(
                    tir.TensorCondRegion(
                        nrid,
                        id_map[old_r.pred_id],
                        tuple(id_map[e] for e in old_r.env_ids),
                        clone_tensor_graph(old_r.true_graph),
                        clone_tensor_graph(old_r.false_graph),
                        old_r.true_outs,
                        old_r.false_outs,
                    )
                )
                reg_map[rid] = nrid
            nid = len(dst.nodes)
            dst.nodes.append(
                tir.TensorNode(
                    nid,
                    nd.op,
                    (),
                    nd.shape,
                    nd.dtype,
                    tir.CondOutPayload(reg_map[rid], nd.payload.slot),
                )
            )
            id_map[nd.id] = nid
            continue
        nid = len(dst.nodes)
        dst.nodes.append(
            tir.TensorNode(
                nid, nd.op, tuple(id_map[a] for a in nd.args), nd.shape, nd.dtype, nd.payload
            )
        )
        id_map[nd.id] = nid
    return tuple(id_map[o] for o in src_outs)


__all__ = [
    "eval_const_array",
    "check_identity_sign",
    "compute_dep_set",
    "discover_chain_accesses",
    "localize_chain_term",
    "splice_graph",
]
