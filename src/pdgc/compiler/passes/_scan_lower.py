from __future__ import annotations

from collections.abc import Callable

from ...typing.shapes import HybridShape, SymDim
from ..autodiff._custom_ad import splice_subgraph
from ..autodiff._graph_ops import GraphEmitter
from ..ir.kernel_ir import KernelIR, KernelStage, ScanStage, WorkspaceBuf
from ..ir.tensor_ir import (
    CustomOp,
    InputPayload,
    ScanOutPayload,
    TensorGraph,
    TensorNode,
    TensorOp,
    TensorScanRegion,
)
from ._batch_lower import emit_copy_stage
from .cluster import Cluster
from .cse_dce import eliminate_cse_dce


def lower_scan_cluster(
    cl: Cluster,
    nodes: list[TensorNode],
    scans_by_id: dict[int, TensorScanRegion],
    buf_of_node: dict[int, str],
    out_positions: dict[int, list[tuple[int, int]]],
    workspaces: list[WorkspaceBuf],
    stages: list[KernelStage],
    syms: list[SymDim],
    seen_syms: set[SymDim],
    custom_ops: dict[str, CustomOp],
    kernel_name: str,
    lower_fn: Callable[[TensorGraph, tuple[int, ...], str], KernelIR],
) -> None:
    first_node = nodes[cl.node_ids[0]]
    assert isinstance(first_node.payload, ScanOutPayload)
    rid = first_node.payload.region_id
    sreg = scans_by_id[rid]
    stage_id = len(stages)

    if isinstance(sreg.length_dim, SymDim) and sreg.length_dim not in seen_syms:
        seen_syms.add(sreg.length_dim)
        syms.append(sreg.length_dim)

    carry_nids: dict[int, int] = {}
    y_nids: dict[int, int] = {}
    for nid in cl.node_ids:
        p = nodes[nid].payload
        assert isinstance(p, ScanOutPayload)
        if p.is_carry:
            carry_nids[p.slot] = nid
        else:
            y_nids[p.slot] = nid

    init_bufs = tuple(buf_of_node[i] for i in sreg.init_ids)
    xs_bufs = tuple(buf_of_node[x] for x in sreg.xs_ids)
    env_bufs = tuple(buf_of_node[e] for e in sreg.env_ids)

    carry_out_bufs: list[str] = []
    carry_tmp_bufs: list[str] = []
    for k, init_id in enumerate(sreg.init_ids):
        in_node = nodes[init_id]
        if k in carry_nids:
            carry_out_bufs.append(buf_of_node[carry_nids[k]])
        else:
            cout = f"__scan_{stage_id}_cout_{k}"
            workspaces.append(WorkspaceBuf(cout, in_node.shape, in_node.dtype, False))
            carry_out_bufs.append(cout)
        ctmp = f"__scan_{stage_id}_ctmp_{k}"
        workspaces.append(WorkspaceBuf(ctmp, in_node.shape, in_node.dtype, False))
        carry_tmp_bufs.append(ctmp)

    live_y_slots = sorted(y_nids.keys())
    y_out_bufs = tuple(buf_of_node[y_nids[j]] for j in live_y_slots)

    body_graph = TensorGraph()
    body_em = GraphEmitter(body_graph)
    body_in_ids: list[int] = []
    slot = 0
    for init_id in sreg.init_ids:
        in_node = nodes[init_id]
        body_in_ids.append(
            body_em.add_node(
                TensorOp.INPUT,
                (),
                in_node.shape,
                in_node.dtype,
                InputPayload(f"__sin_{slot}", slot, slot, False),
            )
        )
        slot += 1
    for xs_id in sreg.xs_ids:
        x_node = nodes[xs_id]
        step_sh = HybridShape(x_node.shape.dims[1:])
        body_in_ids.append(
            body_em.add_node(
                TensorOp.INPUT,
                (),
                step_sh,
                x_node.dtype,
                InputPayload(f"__sin_{slot}", slot, slot, False),
            )
        )
        slot += 1
    for env_id in sreg.env_ids:
        e_node = nodes[env_id]
        body_in_ids.append(
            body_em.add_node(
                TensorOp.INPUT,
                (),
                e_node.shape,
                e_node.dtype,
                InputPayload(f"__sin_{slot}", slot, slot, False),
            )
        )
        slot += 1

    id_map = splice_subgraph(body_em, sreg.body_graph, tuple(body_in_ids))
    mapped_outs = tuple(id_map[oid] for oid in sreg.body_carry_outs) + tuple(
        id_map[sreg.body_y_outs[j]] for j in live_y_slots
    )
    opt_body, opt_outs = eliminate_cse_dce(body_graph, mapped_outs)
    body_kir = lower_fn(opt_body, opt_outs, f"{kernel_name}_scan_{stage_id}")

    for s in body_kir.sym_dims:
        if s not in seen_syms:
            seen_syms.add(s)
            syms.append(s)
    custom_ops.update(body_kir.custom_ops)

    body_ws_bufs: list[str] = []
    for i, bws in enumerate(body_kir.workspaces):
        bname = f"__scan_{stage_id}_bws_{i}"
        workspaces.append(WorkspaceBuf(bname, bws.shape, bws.dtype, False))
        body_ws_bufs.append(bname)

    stages.append(
        ScanStage(
            id=stage_id,
            length_dim=sreg.length_dim,
            reverse=sreg.reverse,
            init_bufs=init_bufs,
            xs_bufs=xs_bufs,
            env_bufs=env_bufs,
            carry_out_bufs=tuple(carry_out_bufs),
            carry_tmp_bufs=tuple(carry_tmp_bufs),
            y_out_bufs=y_out_bufs,
            body_ws_start_buf=body_ws_bufs[0] if body_ws_bufs else None,
            body_ws_bufs=tuple(body_ws_bufs),
            body_kernel=body_kir,
        )
    )

    for nid in cl.node_ids:
        if nid in out_positions and len(out_positions[nid]) > 1:
            node = nodes[nid]
            src_buf = buf_of_node[nid]
            for pos, oid in out_positions[nid][1:]:
                stages.append(
                    emit_copy_stage(
                        len(stages), src_buf, None, f"out_{pos}", nodes[oid].shape, node.dtype
                    )
                )


__all__ = ["lower_scan_cluster"]
