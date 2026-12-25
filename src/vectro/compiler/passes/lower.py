from __future__ import annotations

from collections.abc import Sequence

from ...exceptions import VectroCompileError
from ...typing.shapes import SymDim
from ..ir.kernel_ir import (
    BatchPermuteStage,
    BufferSpec,
    KernelIR,
    KernelStage,
    SmallLinalgKind,
    SmallLinalgStage,
    WorkspaceBuf,
)
from ..ir.tensor_ir import (
    BatchPermutePayload,
    CondOutPayload,
    CustomOp,
    DimSizePayload,
    InputPayload,
    OpaqueCallPayload,
    TensorGraph,
    TensorOp,
    TrsmPayload,
)
from ._batch_lower import emit_copy_stage, lower_batch_cluster
from ._scalar_lower import compute_dim_map
from ._scan_lower import lower_scan_cluster
from .cluster import cluster_graph, is_zero_const


def _collect_syms_and_ops(
    graph: TensorGraph,
    syms: list[SymDim],
    seen_syms: set[SymDim],
    custom_ops: dict[str, CustomOp],
) -> None:
    for node in graph.nodes:
        for s in node.shape.sym_dims:
            if s not in seen_syms:
                seen_syms.add(s)
                syms.append(s)
        if node.op == TensorOp.DIM_SIZE:
            assert isinstance(node.payload, DimSizePayload)
            if node.payload.sym not in seen_syms:
                seen_syms.add(node.payload.sym)
                syms.append(node.payload.sym)
        elif node.op == TensorOp.OPAQUE_CALL:
            assert isinstance(node.payload, OpaqueCallPayload)
            op = node.payload.custom_op
            if op.name in custom_ops and custom_ops[op.name] is not op:
                raise VectroCompileError(f"Duplicate CustomOp name: {op.name!r}")
            custom_ops[op.name] = op
    for reg in graph.regions:
        _collect_syms_and_ops(reg.true_graph, syms, seen_syms, custom_ops)
        _collect_syms_and_ops(reg.false_graph, syms, seen_syms, custom_ops)
    for sreg in graph.scan_regions:
        if isinstance(sreg.length_dim, SymDim) and sreg.length_dim not in seen_syms:
            seen_syms.add(sreg.length_dim)
            syms.append(sreg.length_dim)
        _collect_syms_and_ops(sreg.body_graph, syms, seen_syms, custom_ops)


def lower_to_kernel_ir(
    graph: TensorGraph,
    output_ids: Sequence[int],
    name: str = "kernel",
) -> KernelIR:
    nodes = graph.nodes
    regions_by_id = {r.id: r for r in graph.regions}
    scans_by_id = {r.id: r for r in graph.scan_regions}
    clusters = cluster_graph(graph, output_ids)

    input_nodes = sorted(
        (n for n in nodes if n.op == TensorOp.INPUT),
        key=lambda n: getattr(n.payload, "index"),
    )
    input_specs: list[BufferSpec] = []
    buf_of_node: dict[int, str] = {}
    syms: list[SymDim] = []
    seen_syms: set[SymDim] = set()
    custom_ops: dict[str, CustomOp] = {}

    for n in input_nodes:
        assert isinstance(n.payload, InputPayload)
        input_specs.append(BufferSpec(n.payload.name, n.shape, n.dtype))
        buf_of_node[n.id] = n.payload.name
        for s in n.shape.sym_dims:
            if s not in seen_syms:
                seen_syms.add(s)
                syms.append(s)

    output_specs: list[BufferSpec] = []
    out_positions: dict[int, list[int]] = {}
    for pos, oid in enumerate(output_ids):
        onode = nodes[oid]
        output_specs.append(BufferSpec(f"out_{pos}", onode.shape, onode.dtype))
        out_positions.setdefault(oid, []).append(pos)
        for s in onode.shape.sym_dims:
            if s not in seen_syms:
                seen_syms.add(s)
                syms.append(s)

    _collect_syms_and_ops(graph, syms, seen_syms, custom_ops)

    cluster_of_node: dict[int, int] = {}
    for ci, cl in enumerate(clusters):
        if cl.kind != "copy_input":
            for nid in cl.node_ids:
                cluster_of_node[nid] = ci

    for n in nodes:
        if (
            n.op == TensorOp.RESHAPE_INNER
            and n.id not in cluster_of_node
            and nodes[n.args[0]].id in buf_of_node
            and nodes[n.args[0]].shape.batch_dims == n.shape.batch_dims
        ):
            buf_of_node[n.id] = buf_of_node[n.args[0]]

    materialized: set[int] = set(out_positions.keys())
    scatter_ops = (TensorOp.SCATTER_ADD, TensorOp.SCATTER_ADD_WINDOW, TensorOp.SCATTER_ADD_2D)
    batch_red_ops = (
        TensorOp.BATCH_REDUCE_SUM,
        TensorOp.BATCH_REDUCE_MAX,
        TensorOp.BATCH_REDUCE_MIN,
    )
    for ci, cl in enumerate(clusters):
        if cl.kind in ("linalg", "permute"):
            nid = cl.node_ids[0]
            materialized.add(nid)
            for aid in nodes[nid].args:
                if nodes[aid].op != TensorOp.INPUT:
                    materialized.add(aid)
        elif cl.kind == "scan":
            for nid in cl.node_ids:
                materialized.add(nid)
            first_p = nodes[cl.node_ids[0]].payload
            sreg = scans_by_id[getattr(first_p, "region_id")]
            for dep in (*sreg.init_ids, *sreg.xs_ids, *sreg.env_ids):
                if nodes[dep].op != TensorOp.INPUT:
                    materialized.add(dep)
        elif cl.kind == "batch_loop":
            for nid in cl.node_ids:
                node = nodes[nid]
                if node.op in scatter_ops or node.op in batch_red_ops:
                    materialized.add(nid)
                deps = list(node.args)
                if node.op == TensorOp.COND_OUT:
                    assert isinstance(node.payload, CondOutPayload)
                    reg = regions_by_id[node.payload.region_id]
                    deps.append(reg.pred_id)
                    deps.extend(reg.env_ids)
                for aid in deps:
                    if nodes[aid].op != TensorOp.INPUT:
                        src_ci = cluster_of_node.get(aid)
                        if src_ci is not None and src_ci != ci:
                            materialized.add(aid)
                if node.op in (TensorOp.GATHER, TensorOp.GATHER_WINDOW):
                    for aid in node.args:
                        if nodes[aid].op != TensorOp.INPUT:
                            materialized.add(aid)
                elif node.op in (TensorOp.SCATTER_ADD, TensorOp.SCATTER_ADD_WINDOW):
                    if nodes[node.args[1]].op != TensorOp.INPUT:
                        materialized.add(node.args[1])
                elif node.op == TensorOp.SCATTER_ADD_2D:
                    for idx_arg in (node.args[1], node.args[2]):
                        if nodes[idx_arg].op != TensorOp.INPUT:
                            materialized.add(idx_arg)

    workspaces: list[WorkspaceBuf] = []
    for nid in sorted(materialized):
        if nid in buf_of_node:
            continue
        node = nodes[nid]
        if nid in out_positions:
            buf_of_node[nid] = f"out_{out_positions[nid][0]}"
        else:
            ws_name = f"ws_{nid}"
            z_init = node.op == TensorOp.BATCH_REDUCE_SUM or (
                node.op in scatter_ops and is_zero_const(nodes[node.args[0]])
            )
            workspaces.append(WorkspaceBuf(ws_name, node.shape, node.dtype, z_init))
            buf_of_node[nid] = ws_name

    stages: list[KernelStage] = []
    outer_dtypes = [n.dtype for n in nodes]
    linalg_kinds = {
        TensorOp.MATMUL: SmallLinalgKind.MATMUL,
        TensorOp.CHOLESKY: SmallLinalgKind.CHOLESKY,
        TensorOp.TRSM: SmallLinalgKind.TRSM,
        TensorOp.LU_SOLVE: SmallLinalgKind.LU_SOLVE,
    }

    for cl in clusters:
        if cl.kind == "copy_input":
            nid = cl.node_ids[0]
            node = nodes[nid]
            for pos in out_positions[nid]:
                stages.append(
                    emit_copy_stage(
                        len(stages), buf_of_node[nid], None, f"out_{pos}", node.shape, node.dtype
                    )
                )
        elif cl.kind == "linalg":
            nid = cl.node_ids[0]
            node = nodes[nid]
            in_dmaps = tuple(
                compute_dim_map(nodes[a].shape, node.shape, cl.loop_dims) for a in node.args
            )
            lower_f = node.payload.lower if isinstance(node.payload, TrsmPayload) else True
            trans_f = node.payload.trans if isinstance(node.payload, TrsmPayload) else False
            dst_buf = buf_of_node[nid]
            stages.append(
                SmallLinalgStage(
                    len(stages),
                    cl.loop_dims,
                    linalg_kinds[node.op],
                    tuple(buf_of_node[a] for a in node.args),
                    in_dmaps,
                    tuple(nodes[a].shape.inner_shape for a in node.args),
                    dst_buf,
                    compute_dim_map(node.shape, node.shape, cl.loop_dims),
                    node.shape.inner_shape,
                    node.dtype,
                    lower_f,
                    trans_f,
                )
            )
            if nid in out_positions and len(out_positions[nid]) > 1:
                for pos in out_positions[nid][1:]:
                    stages.append(
                        emit_copy_stage(
                            len(stages), dst_buf, None, f"out_{pos}", node.shape, node.dtype
                        )
                    )
        elif cl.kind == "permute":
            nid = cl.node_ids[0]
            node = nodes[nid]
            assert isinstance(node.payload, BatchPermutePayload)
            src = nodes[node.args[0]]
            dst_buf = buf_of_node[nid]
            p_ndim = len(node.payload.perm)
            src_prefix = src.shape.dims[:p_ndim]
            tail_inner_list: list[int] = []
            for d in src.shape.dims[p_ndim:]:
                assert isinstance(d, int)
                tail_inner_list.append(d)
            stages.append(
                BatchPermuteStage(
                    len(stages),
                    buf_of_node[src.id],
                    dst_buf,
                    src_prefix,
                    node.payload.perm,
                    tuple(tail_inner_list),
                    node.dtype,
                )
            )
            if nid in out_positions and len(out_positions[nid]) > 1:
                for pos in out_positions[nid][1:]:
                    stages.append(
                        emit_copy_stage(
                            len(stages), dst_buf, None, f"out_{pos}", node.shape, node.dtype
                        )
                    )
        elif cl.kind == "scan":
            lower_scan_cluster(
                cl,
                nodes,
                scans_by_id,
                buf_of_node,
                out_positions,
                workspaces,
                stages,
                syms,
                seen_syms,
                custom_ops,
                name,
                lower_to_kernel_ir,
            )
        else:
            lower_batch_cluster(
                cl,
                nodes,
                regions_by_id,
                buf_of_node,
                materialized,
                out_positions,
                outer_dtypes,
                stages,
            )

    return KernelIR(
        name=name,
        sym_dims=tuple(syms),
        inputs=tuple(input_specs),
        outputs=tuple(output_specs),
        workspaces=tuple(workspaces),
        stages=tuple(stages),
        custom_ops=custom_ops,
    )


__all__ = ["lower_to_kernel_ir"]
