from __future__ import annotations

from typing import Any

import numpy as np

from ...exceptions import PDGCShapeError, PDGCTypeError
from ...typing.dtypes import is_float_dtype
from ...typing.shapes import HybridShape
from ..ir.tensor_ir import (
    AffineScatterAddPayload,
    AffineSlicePayload,
    BatchPermutePayload,
    BroadcastPayload,
    ConcatInnerPayload,
    CondOutPayload,
    ConstPayload,
    ElementwisePayload,
    EnvArgPayload,
    GatherPayload,
    GatherWindowPayload,
    InputPayload,
    LuSolvePayload,
    MatmulPayload,
    OpaqueCallPayload,
    OpPayload,
    ReducePayload,
    ReshapeInnerPayload,
    ScalarOp,
    ScatterAdd2DPayload,
    ScatterAddPayload,
    ScatterAddWindowPayload,
    SliceInnerPayload,
    TensorCondRegion,
    TensorGraph,
    TensorNode,
    TensorOp,
    TrsmPayload,
)


class GraphEmitter:
    def __init__(self, graph: TensorGraph) -> None:
        self.graph = graph

    def node(self, node_id: int) -> TensorNode:
        if node_id < 0 or node_id >= len(self.graph.nodes):
            raise PDGCShapeError(f"Node ID {node_id} out of range")
        return self.graph.nodes[node_id]

    def require_float_node(self, node_id: int, role: str) -> TensorNode:
        node = self.node(node_id)
        if not is_float_dtype(node.dtype):
            raise PDGCTypeError(f"{role} node {node_id} must have float dtype, got {node.dtype}")
        return node

    def next_call_id(self) -> int:
        max_id = -1
        for node in self.graph.nodes:
            if isinstance(node.payload, OpaqueCallPayload) and node.payload.call_id > max_id:
                max_id = node.payload.call_id
        return max_id + 1

    def add_node(
        self,
        op: TensorOp,
        args: tuple[int, ...],
        shape: HybridShape,
        dtype: np.dtype,
        payload: OpPayload,
    ) -> int:
        node_id = len(self.graph.nodes)
        self.graph.nodes.append(
            TensorNode(id=node_id, op=op, args=args, shape=shape, dtype=dtype, payload=payload)
        )
        return node_id

    def add_input(self, prefix: str, shape: HybridShape, dtype: np.dtype) -> int:
        existing_names: set[str] = set()
        max_index = -1
        max_argpos = -1
        for node in self.graph.nodes:
            if isinstance(node.payload, InputPayload):
                existing_names.add(node.payload.name)
                if node.payload.index > max_index:
                    max_index = node.payload.index
                if node.payload.argpos > max_argpos:
                    max_argpos = node.payload.argpos
        next_index = max_index + 1
        next_argpos = max_argpos + 1
        name = f"{prefix}_{next_index}"
        suffix = next_index
        while name in existing_names:
            suffix += 1
            name = f"{prefix}_{suffix}"
        return self.add_node(
            TensorOp.INPUT,
            (),
            shape,
            dtype,
            InputPayload(name=name, index=next_index, argpos=next_argpos, is_diff=False),
        )

    def add_env_arg(self, slot: int, shape: HybridShape, dtype: np.dtype) -> int:
        return self.add_node(TensorOp.ENV_ARG, (), shape, dtype, EnvArgPayload(slot=slot))

    def add_region(
        self,
        pred_id: int,
        env_ids: tuple[int, ...],
        true_graph: TensorGraph,
        false_graph: TensorGraph,
        true_outs: tuple[int, ...],
        false_outs: tuple[int, ...],
    ) -> int:
        region_id = len(self.graph.regions)
        self.graph.regions.append(
            TensorCondRegion(
                id=region_id,
                pred_id=pred_id,
                env_ids=env_ids,
                true_graph=true_graph,
                false_graph=false_graph,
                true_outs=true_outs,
                false_outs=false_outs,
            )
        )
        return region_id

    def add_cond_out(self, region_id: int, slot: int, shape: HybridShape, dtype: np.dtype) -> int:
        return self.add_node(
            TensorOp.COND_OUT, (), shape, dtype, CondOutPayload(region_id=region_id, slot=slot)
        )

    def const_fill(self, fill: Any, shape: HybridShape, dtype: np.dtype) -> int:
        return self.add_node(TensorOp.CONST, (), shape, dtype, ConstPayload(fill=fill))

    def const_value(self, value: Any, shape: HybridShape, dtype: np.dtype) -> int:
        arr = np.asarray(value, dtype=dtype)
        return self.add_node(TensorOp.CONST, (), shape, dtype, ConstPayload(value=arr))

    def elem(
        self,
        scalar_op: ScalarOp,
        args: tuple[int, ...],
        dtype: np.dtype | None = None,
    ) -> int:
        ref = self.node(args[-1])
        out_dtype = ref.dtype if dtype is None else dtype
        return self.add_node(
            TensorOp.ELEMENTWISE,
            args,
            ref.shape,
            out_dtype,
            ElementwisePayload(scalar_op=scalar_op),
        )

    def broadcast(self, node_id: int, target_shape: HybridShape) -> int:
        src = self.node(node_id)
        if src.shape == target_shape:
            return node_id
        return self.add_node(
            TensorOp.BROADCAST, (node_id,), target_shape, src.dtype, BroadcastPayload()
        )

    def reshape_inner(self, node_id: int, target_shape: HybridShape) -> int:
        src = self.node(node_id)
        if src.shape == target_shape:
            return node_id
        return self.add_node(
            TensorOp.RESHAPE_INNER, (node_id,), target_shape, src.dtype, ReshapeInnerPayload()
        )

    def slice_inner(
        self,
        node_id: int,
        index_map: tuple[int, ...],
        out_inner: tuple[int, ...],
    ) -> int:
        src = self.node(node_id)
        out_shape = HybridShape(src.shape.batch_dims + out_inner)
        return self.add_node(
            TensorOp.SLICE_INNER,
            (node_id,),
            out_shape,
            src.dtype,
            SliceInnerPayload(index_map=index_map, out_inner=out_inner),
        )

    def affine_slice(
        self,
        node_id: int,
        offset: int,
        out_inner: tuple[int, ...],
        strides: tuple[int, ...],
    ) -> int:
        src = self.node(node_id)
        out_shape = HybridShape(src.shape.batch_dims + out_inner)
        return self.add_node(
            TensorOp.AFFINE_SLICE,
            (node_id,),
            out_shape,
            src.dtype,
            AffineSlicePayload(offset=offset, out_inner=out_inner, strides=strides),
        )

    def affine_scatter_add(
        self,
        values_id: int,
        offset: int,
        target_inner: tuple[int, ...],
        strides: tuple[int, ...],
    ) -> int:
        val = self.node(values_id)
        out_shape = HybridShape(val.shape.batch_dims + target_inner)
        return self.add_node(
            TensorOp.AFFINE_SCATTER_ADD,
            (values_id,),
            out_shape,
            val.dtype,
            AffineScatterAddPayload(offset=offset, target_inner=target_inner, strides=strides),
        )

    def concat_inner(
        self,
        arg_ids: tuple[int, ...],
        axis: int,
        stack: bool,
        out_shape: HybridShape,
    ) -> int:
        dtype = self.node(arg_ids[0]).dtype
        return self.add_node(
            TensorOp.CONCAT_INNER,
            arg_ids,
            out_shape,
            dtype,
            ConcatInnerPayload(axis=axis, stack=stack),
        )

    def batch_permute(self, node_id: int, perm: tuple[int, ...]) -> int:
        src = self.node(node_id)
        if perm == tuple(range(len(perm))):
            return node_id
        k = len(perm)
        new_prefix = tuple(src.shape.dims[p] for p in perm)
        out_shape = HybridShape(new_prefix + src.shape.dims[k:])
        return self.add_node(
            TensorOp.BATCH_PERMUTE,
            (node_id,),
            out_shape,
            src.dtype,
            BatchPermutePayload(perm=perm),
        )

    def reduce(
        self,
        op: TensorOp,
        node_id: int,
        axes: tuple[int, ...],
        keepdims: bool,
    ) -> int:
        src = self.node(node_id)
        sorted_axes = tuple(sorted(axes))
        axis_set = set(sorted_axes)
        if keepdims:
            out_dims = tuple(1 if i in axis_set else d for i, d in enumerate(src.shape.dims))
        else:
            out_dims = tuple(d for i, d in enumerate(src.shape.dims) if i not in axis_set)
        return self.add_node(
            op,
            (node_id,),
            HybridShape(out_dims),
            src.dtype,
            ReducePayload(axes=sorted_axes, keepdims=keepdims, batch_ndim=src.shape.batch_ndim),
        )

    def matmul(
        self,
        a_id: int,
        b_id: int,
        out_shape: HybridShape,
        trans_a: bool = False,
        trans_b: bool = False,
    ) -> int:
        dtype = self.node(a_id).dtype
        return self.add_node(
            TensorOp.MATMUL,
            (a_id, b_id),
            out_shape,
            dtype,
            MatmulPayload(trans_a=trans_a, trans_b=trans_b),
        )

    def trsm(
        self,
        a_id: int,
        b_id: int,
        out_shape: HybridShape,
        lower: bool,
        trans: bool,
    ) -> int:
        dtype = self.node(a_id).dtype
        return self.add_node(
            TensorOp.TRSM, (a_id, b_id), out_shape, dtype, TrsmPayload(lower=lower, trans=trans)
        )

    def lu_solve(self, a_id: int, b_id: int, out_shape: HybridShape) -> int:
        dtype = self.node(a_id).dtype
        return self.add_node(TensorOp.LU_SOLVE, (a_id, b_id), out_shape, dtype, LuSolvePayload())

    def gather(self, table_id: int, idx_id: int, out_shape: HybridShape) -> int:
        dtype = self.node(table_id).dtype
        return self.add_node(TensorOp.GATHER, (table_id, idx_id), out_shape, dtype, GatherPayload())

    def gather_window(
        self,
        table_id: int,
        base_id: int,
        width: int,
        offset: int,
        out_shape: HybridShape,
    ) -> int:
        dtype = self.node(table_id).dtype
        return self.add_node(
            TensorOp.GATHER_WINDOW,
            (table_id, base_id),
            out_shape,
            dtype,
            GatherWindowPayload(width=width, offset=offset),
        )

    def scatter_add(self, target_id: int, idx_id: int, values_id: int) -> int:
        tgt = self.node(target_id)
        return self.add_node(
            TensorOp.SCATTER_ADD,
            (target_id, idx_id, values_id),
            tgt.shape,
            tgt.dtype,
            ScatterAddPayload(),
        )

    def scatter_add_window(
        self,
        target_id: int,
        base_id: int,
        values_id: int,
        width: int,
        offset: int,
    ) -> int:
        tgt = self.node(target_id)
        return self.add_node(
            TensorOp.SCATTER_ADD_WINDOW,
            (target_id, base_id, values_id),
            tgt.shape,
            tgt.dtype,
            ScatterAddWindowPayload(width=width, offset=offset),
        )

    def scatter_add_2d(
        self,
        target_id: int,
        row_idx_id: int,
        col_idx_id: int,
        values_id: int,
    ) -> int:
        tgt = self.node(target_id)
        return self.add_node(
            TensorOp.SCATTER_ADD_2D,
            (target_id, row_idx_id, col_idx_id, values_id),
            tgt.shape,
            tgt.dtype,
            ScatterAdd2DPayload(),
        )


__all__ = ["GraphEmitter"]
