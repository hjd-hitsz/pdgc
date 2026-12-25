from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....typing.dtypes import is_bool_dtype, is_float_dtype
from ....typing.shapes import HybridShape, SymDim
from ...ir.kernel_ir import (
    BatchLoop,
    BufferSpec,
    DirectLoad,
    ReduceOpKind,
    ReduceStore,
    ScalarLoad,
    ScalarNode,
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


def _is_stride1_dim0(shape: HybridShape, dim_map: tuple[int | None, ...]) -> bool:
    if shape.inner_size != 1 or dim_map.count(0) != 1:
        return False
    pos = dim_map.index(0)
    for idx, mapped in enumerate(dim_map):
        if idx != pos and mapped is not None:
            return False
    return all(dim == 1 for dim in shape.batch_dims[pos + 1 :])


def check_simd_batch_loop(
    stage: BatchLoop,
    specs: dict[str, BufferSpec | WorkspaceBuf],
) -> tuple[np.dtype, int] | None:
    if len(stage.loop_dims) != 1 or stage.body.regions:
        return None
    if stage.scatters or stage.sparse_accums or stage.csc_accums:
        return None
    if not stage.stores and not stage.reductions:
        return None

    out_dtypes = [st.dtype for st in stage.stores] + [rd.dtype for rd in stage.reductions]
    dt = out_dtypes[0]
    if not is_float_dtype(dt) or any(d != dt for d in out_dtypes):
        return None
    width = detect_simd_width(dt)
    if width <= 1:
        return None

    for ld in stage.loads:
        if not isinstance(ld, (DirectLoad, ScalarLoad)) or ld.dtype != dt:
            return None
        if isinstance(ld, DirectLoad) and 0 in ld.dim_map:
            if len(ld.node_ids) != 1 or not _is_stride1_dim0(specs[ld.buf_name].shape, ld.dim_map):
                return None

    for st in stage.stores:
        if len(st.node_ids) != 1 or st.node_ids[0] is None:
            return None
        if not _is_stride1_dim0(specs[st.buf_name].shape, st.dim_map):
            return None

    for red in stage.reductions:
        if 0 in red.out_dim_map:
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
    stride1_loads: list[DirectLoad] = []
    for ld in stage.loads:
        if isinstance(ld, ScalarLoad) or (isinstance(ld, DirectLoad) and 0 not in ld.dim_map):
            ptr = buf_ptrs[ld.buf_name]
            for k, nid in enumerate(ld.node_ids):
                invariant_loads[nid] = emit_splat(
                    builder, builder.load(builder.gep(ptr, [ir.Constant(i64, k)])), width
                )
        elif isinstance(ld, DirectLoad):
            stride1_loads.append(ld)

    red_slots: list[tuple[int, ReduceStore, int, int, Any, Any]] = []
    for r_idx, red in enumerate(stage.reductions):
        init_scalar = (
            0.0
            if red.kind == ReduceOpKind.SUM
            else (float("-inf") if red.kind == ReduceOpKind.MAX else float("inf"))
        )
        init_vec = vec_const(dtype, width, init_scalar)
        for k, nid in enumerate(red.node_ids):
            if nid is not None:
                red_slots.append((r_idx, red, k, nid, buf_ptrs[red.buf_name], init_vec))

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
    for ld in stride1_loads:
        vals[ld.node_ids[0]] = emit_vec_load(builder, buf_ptrs[ld.buf_name], iv, dtype, width)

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

    for st in stage.stores:
        nid = st.node_ids[0]
        assert nid is not None
        out_v = vals[nid]
        ptr = buf_ptrs[st.buf_name]
        if st.accumulate:
            out_v = builder.fadd(emit_vec_load(builder, ptr, iv, dtype, width), out_v)
        emit_vec_store(builder, out_v, ptr, iv, dtype, width)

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

    for (_, red, k, _, ptr, _), phi in zip(red_slots, red_phis):
        pos = builder.gep(ptr, [ir.Constant(i64, k)])
        old_s = builder.load(pos)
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
        builder.store(comb, pos)

    builder.branch(after_vec_bb)
    builder.position_at_end(after_vec_bb)
    return vec_end


__all__ = ["check_simd_batch_loop", "emit_simd_batch_loop"]
