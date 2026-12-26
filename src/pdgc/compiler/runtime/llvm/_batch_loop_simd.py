from __future__ import annotations

from math import prod
from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....typing.dtypes import is_bool_dtype, is_float_dtype
from ....typing.shapes import SymDim
from ...ir.kernel_ir import (
    BatchLoop,
    BufferSpec,
    DirectLoad,
    DirectStore,
    ReduceOpKind,
    ReduceStore,
    ScalarLoad,
    ScalarNode,
    StridedLoad,
    WorkspaceBuf,
)
from ...ir.op_registry import scalar_op_specs
from ...ir.tensor_ir import ScalarOp
from ._simd_emit import (
    declare_vec_ceil,
    declare_vec_fabs,
    declare_vec_floor,
    declare_vec_fmuladd,
    declare_vec_maximum,
    declare_vec_minimum,
    declare_vec_reduce_fadd,
    declare_vec_reduce_fmax,
    declare_vec_reduce_fmin,
    declare_vec_sqrt,
    detect_simd_width,
    emit_splat,
    emit_vec_load,
    emit_vec_store,
    vec_const,
    vec_type,
)
from .scalar_emit import dtype_to_llvm, emit_cast, llvm_const


def _is_stride1_axis(
    loop_dims: tuple[SymDim | int, ...],
    dim_map: tuple[int | None, ...],
    inner_shape: tuple[int, ...],
    axis: int,
) -> bool:
    if prod(inner_shape) != 1 or dim_map.count(axis) != 1:
        return False
    pos = dim_map.index(axis)
    return all(
        m is None or (isinstance(loop_dims[m], int) and loop_dims[m] == 1)
        for m in dim_map[pos + 1 :]
    )


def _simd_base_offset(
    builder: Any,
    loop_dims: tuple[SymDim | int, ...],
    dim_map: tuple[int | None, ...],
    outer_vars: list[Any],
    sym_vals: dict[SymDim, Any],
    inner_size: int,
) -> Any:
    i64 = ir.IntType(64)
    inner_ax = len(loop_dims) - 1
    off: Any = ir.Constant(i64, 0)
    for mapped in dim_map:
        if mapped is None:
            continue
        d = loop_dims[mapped]
        dim_len = sym_vals[d] if isinstance(d, SymDim) else ir.Constant(i64, int(d))
        idx_v = ir.Constant(i64, 0) if mapped == inner_ax else outer_vars[mapped]
        off = builder.add(builder.mul(off, dim_len), idx_v)
    return builder.mul(off, ir.Constant(i64, inner_size))


def check_simd_batch_loop(
    stage: BatchLoop,
    specs: dict[str, BufferSpec | WorkspaceBuf],
    module: ir.Module | None = None,
) -> tuple[np.dtype, int] | None:
    if not stage.loop_dims or stage.body.regions:
        return None
    if stage.scatters or stage.sparse_accums or stage.csc_accums or stage.strided_stores:
        return None
    if not stage.stores and not stage.reductions:
        return None

    out_dtypes = [st.dtype for st in stage.stores] + [rd.dtype for rd in stage.reductions]
    dt = out_dtypes[0]
    if not is_float_dtype(dt) or any(d != dt for d in out_dtypes):
        return None
    width = detect_simd_width(dt, module=module)
    if width <= 1:
        return None

    inner_ax = len(stage.loop_dims) - 1
    inner_dim = stage.loop_dims[inner_ax]
    if isinstance(inner_dim, int) and inner_dim < width:
        return None

    for ld in stage.loads:
        if not isinstance(ld, (DirectLoad, ScalarLoad, StridedLoad)) or ld.dtype != dt:
            return None
        if isinstance(ld, DirectLoad):
            if prod(ld.inner_shape) != 1:
                return None
            if inner_ax in ld.dim_map and (
                len(ld.node_ids) != 1
                or not _is_stride1_axis(stage.loop_dims, ld.dim_map, ld.inner_shape, inner_ax)
            ):
                return None
        elif isinstance(ld, StridedLoad):
            if prod(ld.inner_shape) != 1 or len(ld.node_ids) != 1:
                return None
            stride_map = dict(ld.axis_strides)
            if inner_ax in ld.dim_map:
                if (
                    inner_ax in stride_map
                    or ld.batch_inner_stride != 1
                    or not _is_stride1_axis(stage.loop_dims, ld.dim_map, (), inner_ax)
                ):
                    return None
            elif inner_ax in stride_map and stride_map[inner_ax] != 1:
                return None

    for st in stage.stores:
        if len(st.node_ids) != 1 or st.node_ids[0] is None:
            return None
        if not _is_stride1_axis(stage.loop_dims, st.dim_map, st.inner_shape, inner_ax):
            return None

    for red in stage.reductions:
        if prod(red.inner_shape) != 1 or inner_ax in red.out_dim_map:
            return None

    op_specs = scalar_op_specs()
    node_dtypes: dict[int, np.dtype] = {}
    for node in stage.body.nodes:
        node_dtypes[node.id] = node.dtype
        op = node.op
        if op in (ScalarOp.LOAD, ScalarOp.DIM_SIZE):
            if node.dtype != dt:
                return None
        elif op == ScalarOp.CONST:
            if node.dtype != dt and not is_bool_dtype(node.dtype):
                return None
        elif op == ScalarOp.CAST:
            src_dt = node_dtypes[int(node.args[0])]
            ok = (
                (src_dt == dt and node.dtype == dt)
                or (is_bool_dtype(src_dt) and node.dtype == dt)
                or (src_dt == dt and is_bool_dtype(node.dtype))
            )
            if not ok:
                return None
        elif op_specs[op].simd_vectorizable:
            if node.dtype != dt and not is_bool_dtype(node.dtype):
                return None
        else:
            return None

    return dt, width


def _analyze_fma_patterns(
    stage: BatchLoop,
    dtype: np.dtype,
) -> tuple[dict[int, tuple[int, int, int]], dict[tuple[int, int], tuple[int, int]], set[int]]:
    nodes_by_id: dict[int, ScalarNode] = {n.id: n for n in stage.body.nodes}
    uses: dict[int, int] = {n.id: 0 for n in stage.body.nodes}
    for n in stage.body.nodes:
        if n.op not in (ScalarOp.CONST, ScalarOp.LOAD, ScalarOp.DIM_SIZE):
            for arg in n.args:
                uses[int(arg)] += 1
    for st in stage.stores:
        for nid in st.node_ids:
            if nid is not None:
                uses[nid] += 1
    for red in stage.reductions:
        for nid in red.node_ids:
            if nid is not None:
                uses[nid] += 1

    fma_adds: dict[int, tuple[int, int, int]] = {}
    fma_reds: dict[tuple[int, int], tuple[int, int]] = {}
    fused_muls: set[int] = set()
    for n in stage.body.nodes:
        if n.op == ScalarOp.ADD and n.dtype == dtype:
            a_id, b_id = int(n.args[0]), int(n.args[1])
            if nodes_by_id[a_id].op == ScalarOp.MUL and uses[a_id] == 1 and a_id not in fused_muls:
                ma, mb = int(nodes_by_id[a_id].args[0]), int(nodes_by_id[a_id].args[1])
                fma_adds[n.id] = (ma, mb, b_id)
                fused_muls.add(a_id)
            elif (
                nodes_by_id[b_id].op == ScalarOp.MUL and uses[b_id] == 1 and b_id not in fused_muls
            ):
                ma, mb = int(nodes_by_id[b_id].args[0]), int(nodes_by_id[b_id].args[1])
                fma_adds[n.id] = (ma, mb, a_id)
                fused_muls.add(b_id)
    for r_idx, red in enumerate(stage.reductions):
        if red.kind != ReduceOpKind.SUM:
            continue
        for k, nid in enumerate(red.node_ids):
            if nid is None:
                continue
            if nodes_by_id[nid].op == ScalarOp.MUL and uses[nid] == 1 and nid not in fused_muls:
                ma, mb = int(nodes_by_id[nid].args[0]), int(nodes_by_id[nid].args[1])
                fma_reds[(r_idx, k)] = (ma, mb)
                fused_muls.add(nid)
    return fma_adds, fma_reds, fused_muls


def emit_simd_batch_loop(
    builder: Any,
    module: ir.Module,
    stage: BatchLoop,
    buf_ptrs: dict[str, Any],
    sym_vals: dict[SymDim, Any],
    outer_vars: list[Any],
    start_v: Any,
    end_v: Any,
    dtype: np.dtype,
    width: int,
    tag: str,
) -> Any:
    i64 = ir.IntType(64)
    fn = builder.function
    ty = dtype_to_llvm(dtype)
    vty = vec_type(dtype, width)
    fma_fn = declare_vec_fmuladd(module, dtype, width)
    inner_ax = len(stage.loop_dims) - 1
    cmp_ops = {
        ScalarOp.LT: "<", ScalarOp.LE: "<=", ScalarOp.GT: ">",
        ScalarOp.GE: ">=", ScalarOp.EQ: "==", ScalarOp.NE: "!=",
    }
    unary_vec_intr = {
        ScalarOp.ABS: declare_vec_fabs, ScalarOp.FLOOR: declare_vec_floor,
        ScalarOp.CEIL: declare_vec_ceil, ScalarOp.SQRT: declare_vec_sqrt,
    }

    count = builder.sub(end_v, start_v)
    vec_end = builder.add(start_v, builder.and_(count, ir.Constant(i64, -width)))
    run_vec_bb = fn.append_basic_block(f"{tag}_vrun")
    after_vec_bb = fn.append_basic_block(f"{tag}_vafter")
    builder.cbranch(builder.icmp_signed("<", start_v, vec_end), run_vec_bb, after_vec_bb)
    builder.position_at_end(run_vec_bb)

    fma_adds, fma_reds, fused_muls = _analyze_fma_patterns(stage, dtype)

    invariant_loads: dict[int, Any] = {}
    stride1_loads: list[tuple[DirectLoad | StridedLoad, Any]] = []
    for ld in stage.loads:
        if isinstance(ld, ScalarLoad):
            ptr = buf_ptrs[ld.buf_name]
            for k, nid in enumerate(ld.node_ids):
                invariant_loads[nid] = emit_splat(
                    builder, builder.load(builder.gep(ptr, [ir.Constant(i64, k)])), width
                )
        elif isinstance(ld, DirectLoad):
            ptr = buf_ptrs[ld.buf_name]
            if inner_ax not in ld.dim_map:
                base = _simd_base_offset(
                    builder,
                    stage.loop_dims,
                    ld.dim_map,
                    outer_vars,
                    sym_vals,
                    prod(ld.inner_shape),
                )
                for k, nid in enumerate(ld.node_ids):
                    pos = builder.add(base, ir.Constant(i64, k))
                    invariant_loads[nid] = emit_splat(
                        builder, builder.load(builder.gep(ptr, [pos])), width
                    )
            else:
                base = _simd_base_offset(
                    builder, stage.loop_dims, ld.dim_map, outer_vars, sym_vals, 1
                )
                stride1_loads.append((ld, builder.gep(ptr, [base])))
        elif isinstance(ld, StridedLoad):
            ptr = buf_ptrs[ld.buf_name]
            base = _simd_base_offset(
                builder,
                stage.loop_dims,
                ld.dim_map,
                outer_vars,
                sym_vals,
                ld.batch_inner_stride,
            )
            if ld.base_offset != 0:
                base = builder.add(base, ir.Constant(i64, ld.base_offset))
            has_inner_stride = inner_ax in ld.dim_map
            for ax, st in ld.axis_strides:
                if ax == inner_ax:
                    has_inner_stride = True
                else:
                    term = (
                        outer_vars[ax]
                        if st == 1
                        else builder.mul(outer_vars[ax], ir.Constant(i64, st))
                    )
                    base = builder.add(base, term)
            if has_inner_stride:
                stride1_loads.append((ld, builder.gep(ptr, [base])))
            else:
                invariant_loads[ld.node_ids[0]] = emit_splat(
                    builder, builder.load(builder.gep(ptr, [base])), width
                )

    store_bases: list[tuple[DirectStore, Any]] = []
    for st in stage.stores:
        base = _simd_base_offset(builder, stage.loop_dims, st.dim_map, outer_vars, sym_vals, 1)
        store_bases.append((st, builder.gep(buf_ptrs[st.buf_name], [base])))

    red_slots: list[tuple[int, ReduceStore, int, int, Any, Any]] = []
    for r_idx, red in enumerate(stage.reductions):
        init_scalar = (
            0.0
            if red.kind == ReduceOpKind.SUM
            else (float("-inf") if red.kind == ReduceOpKind.MAX else float("inf"))
        )
        init_vec = vec_const(dtype, width, init_scalar)
        base = _simd_base_offset(
            builder, stage.loop_dims, red.out_dim_map, outer_vars, sym_vals, prod(red.inner_shape)
        )
        for k, nid in enumerate(red.node_ids):
            if nid is not None:
                pos = builder.add(base, ir.Constant(i64, k))
                tgt_ptr = builder.gep(buf_ptrs[red.buf_name], [pos])
                red_slots.append((r_idx, red, k, nid, tgt_ptr, init_vec))

    pre_bb = builder.block
    cond_bb = fn.append_basic_block(f"{tag}_vc")
    body_bb = fn.append_basic_block(f"{tag}_vb")
    done_bb = fn.append_basic_block(f"{tag}_vd")
    builder.branch(cond_bb)
    builder.position_at_end(cond_bb)
    iv = builder.phi(i64)
    iv.add_incoming(start_v, pre_bb)
    red_phis: list[Any] = []
    for _, _, _, _, _, init_vec in red_slots:
        phi = builder.phi(vty)
        phi.add_incoming(init_vec, pre_bb)
        red_phis.append(phi)
    builder.cbranch(builder.icmp_signed("<", iv, vec_end), body_bb, done_bb)
    builder.position_at_end(body_bb)

    vals: dict[int, Any] = dict(invariant_loads)
    dtypes: dict[int, np.dtype] = {}
    for ld, base_ptr in stride1_loads:
        vals[ld.node_ids[0]] = emit_vec_load(builder, base_ptr, iv, dtype, width)

    for node in stage.body.nodes:
        dtypes[node.id] = node.dtype
        if node.id in fused_muls or node.op == ScalarOp.LOAD:
            continue
        op = node.op
        if op == ScalarOp.CONST:
            if is_bool_dtype(node.dtype):
                bval = 1 if bool(node.args[0]) else 0
                vals[node.id] = ir.Constant(ir.VectorType(ir.IntType(1), width), [bval] * width)
            else:
                vals[node.id] = vec_const(dtype, width, float(node.args[0]))
        elif op == ScalarOp.DIM_SIZE:
            s_val = emit_cast(builder, sym_vals[node.args[0]], np.dtype(np.int64), dtype)
            vals[node.id] = emit_splat(builder, s_val, width)
        elif op == ScalarOp.CAST:
            aid = int(node.args[0])
            src_dt = dtypes[aid]
            av = vals[aid]
            if src_dt == node.dtype:
                vals[node.id] = av
            elif is_bool_dtype(src_dt):
                vals[node.id] = builder.uitofp(av, vty)
            else:
                vals[node.id] = builder.fcmp_unordered("!=", av, vec_const(dtype, width, 0.0))
        elif op == ScalarOp.NEG:
            vals[node.id] = builder.fneg(vals[int(node.args[0])])
        elif op in unary_vec_intr:
            intr = unary_vec_intr[op](module, dtype, width)
            vals[node.id] = builder.call(intr, [vals[int(node.args[0])]])
        elif op == ScalarOp.SIGN:
            av = vals[int(node.args[0])]
            vz = vec_const(dtype, width, 0.0)
            vp = vec_const(dtype, width, 1.0)
            vn = vec_const(dtype, width, -1.0)
            is_nan = builder.fcmp_unordered("uno", av, av)
            gt = builder.fcmp_ordered(">", av, vz)
            lt = builder.fcmp_ordered("<", av, vz)
            vals[node.id] = builder.select(
                is_nan, av, builder.select(gt, vp, builder.select(lt, vn, vz))
            )
        elif op == ScalarOp.ADD:
            if node.id in fma_adds:
                ma, mb, mc = fma_adds[node.id]
                vals[node.id] = builder.call(fma_fn, [vals[ma], vals[mb], vals[mc]])
            else:
                vals[node.id] = builder.fadd(vals[int(node.args[0])], vals[int(node.args[1])])
        elif op == ScalarOp.SUB:
            vals[node.id] = builder.fsub(vals[int(node.args[0])], vals[int(node.args[1])])
        elif op == ScalarOp.MUL:
            vals[node.id] = builder.fmul(vals[int(node.args[0])], vals[int(node.args[1])])
        elif op == ScalarOp.DIV:
            vals[node.id] = builder.fdiv(vals[int(node.args[0])], vals[int(node.args[1])])
        elif op == ScalarOp.MAX:
            intr = declare_vec_maximum(module, dtype, width)
            vals[node.id] = builder.call(intr, [vals[int(node.args[0])], vals[int(node.args[1])]])
        elif op == ScalarOp.MIN:
            intr = declare_vec_minimum(module, dtype, width)
            vals[node.id] = builder.call(intr, [vals[int(node.args[0])], vals[int(node.args[1])]])
        elif op in cmp_ops:
            aid, bid = int(node.args[0]), int(node.args[1])
            av, bv = vals[aid], vals[bid]
            if is_bool_dtype(dtypes[aid]):
                vals[node.id] = builder.icmp_unsigned(cmp_ops[op], av, bv)
            elif op == ScalarOp.NE:
                vals[node.id] = builder.fcmp_unordered("!=", av, bv)
            else:
                vals[node.id] = builder.fcmp_ordered(cmp_ops[op], av, bv)
        elif op == ScalarOp.AND:
            vals[node.id] = builder.and_(vals[int(node.args[0])], vals[int(node.args[1])])
        elif op == ScalarOp.OR:
            vals[node.id] = builder.or_(vals[int(node.args[0])], vals[int(node.args[1])])
        elif op == ScalarOp.NOT:
            ones = ir.Constant(ir.VectorType(ir.IntType(1), width), [1] * width)
            vals[node.id] = builder.xor(vals[int(node.args[0])], ones)
        elif op == ScalarOp.SELECT:
            vals[node.id] = builder.select(
                vals[int(node.args[0])], vals[int(node.args[1])], vals[int(node.args[2])]
            )

    for st, base_ptr in store_bases:
        nid = st.node_ids[0]
        assert nid is not None
        out_v = vals[nid]
        if st.accumulate:
            out_v = builder.fadd(emit_vec_load(builder, base_ptr, iv, dtype, width), out_v)
        emit_vec_store(builder, out_v, base_ptr, iv, dtype, width)

    for slot, phi in zip(red_slots, red_phis):
        r_idx, red, k, nid, _, _ = slot
        if red.kind == ReduceOpKind.SUM:
            if (r_idx, k) in fma_reds:
                ma, mb = fma_reds[(r_idx, k)]
                nxt = builder.call(fma_fn, [vals[ma], vals[mb], phi])
            else:
                nxt = builder.fadd(phi, vals[nid])
        elif red.kind == ReduceOpKind.MAX:
            nxt = builder.call(declare_vec_maximum(module, dtype, width), [phi, vals[nid]])
        else:
            nxt = builder.call(declare_vec_minimum(module, dtype, width), [phi, vals[nid]])
        phi.add_incoming(nxt, body_bb)

    iv.add_incoming(builder.add(iv, ir.Constant(i64, width)), body_bb)
    builder.branch(cond_bb)
    builder.position_at_end(done_bb)

    for (_, red, _, _, tgt_ptr, _), phi in zip(red_slots, red_phis):
        old_s = builder.load(tgt_ptr)
        if red.kind == ReduceOpKind.SUM:
            red_s = builder.call(
                declare_vec_reduce_fadd(module, dtype, width), [llvm_const(dtype, 0.0), phi]
            )
            comb = builder.fadd(old_s, red_s)
        elif red.kind == ReduceOpKind.MAX:
            red_s = builder.call(declare_vec_reduce_fmax(module, dtype, width), [phi])
            intr = module.declare_intrinsic("llvm.maximum", [ty], ir.FunctionType(ty, [ty, ty]))
            comb = builder.call(intr, [old_s, red_s])
        else:
            red_s = builder.call(declare_vec_reduce_fmin(module, dtype, width), [phi])
            intr = module.declare_intrinsic("llvm.minimum", [ty], ir.FunctionType(ty, [ty, ty]))
            comb = builder.call(intr, [old_s, red_s])
        builder.store(comb, tgt_ptr)

    builder.branch(after_vec_bb)
    builder.position_at_end(after_vec_bb)
    return vec_end


__all__ = ["check_simd_batch_loop", "emit_simd_batch_loop"]
