from __future__ import annotations

from collections.abc import Callable
from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....exceptions import PDGCCompileError
from ....typing.dtypes import is_bool_dtype, is_float_dtype, is_int_dtype
from ....typing.shapes import SymDim
from ...ir.kernel_ir import ScalarGraph
from ...ir.op_registry import scalar_op_specs
from ...ir.tensor_ir import CustomOp, ScalarOp


def dtype_to_llvm(dtype: np.dtype) -> ir.Type:
    if dtype == np.dtype(np.float64):
        return ir.DoubleType()
    if dtype == np.dtype(np.float32):
        return ir.FloatType()
    if dtype == np.dtype(np.int64):
        return ir.IntType(64)
    if dtype == np.dtype(np.int32):
        return ir.IntType(32)
    if dtype == np.dtype(np.bool_):
        return ir.IntType(1)
    raise PDGCCompileError(f"Unsupported LLVM dtype: {dtype}")


def dtype_to_mem_llvm(dtype: np.dtype) -> ir.Type:
    if dtype == np.dtype(np.bool_):
        return ir.IntType(8)
    return dtype_to_llvm(dtype)


def llvm_const(dtype: np.dtype, value: Any) -> ir.Constant:
    ty = dtype_to_llvm(dtype)
    if is_float_dtype(dtype):
        return ir.Constant(ty, float(value))
    if is_bool_dtype(dtype):
        return ir.Constant(ty, 1 if bool(value) else 0)
    return ir.Constant(ty, int(value))


def emit_cast(
    builder: Any,
    val: Any,
    src_dtype: np.dtype,
    dst_dtype: np.dtype,
) -> Any:
    if src_dtype == dst_dtype:
        return val
    dst_ty = dtype_to_llvm(dst_dtype)
    if is_float_dtype(src_dtype):
        if is_float_dtype(dst_dtype):
            if src_dtype == np.dtype(np.float32):
                return builder.fpext(val, dst_ty)
            return builder.fptrunc(val, dst_ty)
        if is_int_dtype(dst_dtype):
            return builder.fptosi(val, dst_ty)
        return builder.fcmp_unordered("!=", val, llvm_const(src_dtype, 0.0))
    if is_int_dtype(src_dtype):
        if is_float_dtype(dst_dtype):
            return builder.sitofp(val, dst_ty)
        if is_int_dtype(dst_dtype):
            if src_dtype == np.dtype(np.int32):
                return builder.sext(val, dst_ty)
            return builder.trunc(val, dst_ty)
        return builder.icmp_signed("!=", val, llvm_const(src_dtype, 0))
    if is_float_dtype(dst_dtype):
        return builder.uitofp(val, dst_ty)
    return builder.zext(val, dst_ty)


def _declare_libm(
    module: ir.Module,
    fn_name: str,
    dtype: np.dtype,
    arity: int,
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty = dtype_to_llvm(dtype)
    return ir.Function(module, ir.FunctionType(ty, [ty] * arity), name=fn_name)


def _declare_binary_intrinsic(
    module: ir.Module,
    name: str,
    dtype: np.dtype,
) -> ir.Function:
    ty = dtype_to_llvm(dtype)
    return module.declare_intrinsic(name, [ty], ir.FunctionType(ty, [ty, ty]))


def _emit_opaque_call(
    builder: Any,
    entry_builder: Any,
    op: CustomOp,
    in_groups: tuple[tuple[int, ...], ...],
    vals: dict[int, Any],
) -> list[list[Any]]:
    if op.c_fwd_addr == 0:
        raise PDGCCompileError(
            f"CustomOp {op.name!r} has c_fwd_addr == 0 and cannot be compiled with LLVM"
        )
    i64 = ir.IntType(64)
    i8 = ir.IntType(8)
    i8p = i8.as_pointer()
    addr_val = ir.Constant(i64, int(op.c_fwd_addr))

    if (
        len(op.out_shapes) == 1
        and op.out_shapes[0].inner_size == 1
        and all(sh.inner_size == 1 for sh in op.in_shapes)
    ):
        arg_tys = [dtype_to_mem_llvm(dt) for dt in op.in_dtypes]
        ret_ty = dtype_to_mem_llvm(op.out_dtypes[0])
        fn_ptr = builder.inttoptr(addr_val, ir.FunctionType(ret_ty, arg_tys).as_pointer())
        call_args: list[Any] = []
        for grp, dt in zip(in_groups, op.in_dtypes):
            v = vals[grp[0]]
            if is_bool_dtype(dt):
                v = builder.zext(v, i8)
            call_args.append(v)
        ret = builder.call(fn_ptr, call_args)
        if is_bool_dtype(op.out_dtypes[0]):
            ret = builder.icmp_unsigned("!=", ret, ir.Constant(i8, 0))
        return [[ret]]

    n_in = len(op.in_shapes)
    n_out = len(op.out_shapes)
    in_ptrs = entry_builder.alloca(i8p, size=max(n_in, 1))
    out_ptrs = entry_builder.alloca(i8p, size=max(n_out, 1))
    for k, (grp, dt) in enumerate(zip(in_groups, op.in_dtypes)):
        mty = dtype_to_mem_llvm(dt)
        buf = entry_builder.alloca(mty, size=max(len(grp), 1))
        for j, nid in enumerate(grp):
            v = vals[nid]
            if is_bool_dtype(dt):
                v = builder.zext(v, i8)
            builder.store(v, builder.gep(buf, [ir.Constant(i64, j)]))
        builder.store(builder.bitcast(buf, i8p), builder.gep(in_ptrs, [ir.Constant(i64, k)]))

    out_bufs: list[tuple[Any, int, np.dtype]] = []
    for s, (sh, dt) in enumerate(zip(op.out_shapes, op.out_dtypes)):
        cnt = sh.inner_size
        mty = dtype_to_mem_llvm(dt)
        buf = entry_builder.alloca(mty, size=max(cnt, 1))
        builder.store(builder.bitcast(buf, i8p), builder.gep(out_ptrs, [ir.Constant(i64, s)]))
        out_bufs.append((buf, cnt, dt))

    fn_ty = ir.FunctionType(ir.VoidType(), [i8p.as_pointer(), i8p.as_pointer()])
    fn_ptr = builder.inttoptr(addr_val, fn_ty.as_pointer())
    builder.call(fn_ptr, [in_ptrs, out_ptrs])

    results: list[list[Any]] = []
    for buf, cnt, dt in out_bufs:
        slot_vals: list[Any] = []
        for j in range(cnt):
            v = builder.load(builder.gep(buf, [ir.Constant(i64, j)]))
            if is_bool_dtype(dt):
                v = builder.icmp_unsigned("!=", v, ir.Constant(i8, 0))
            slot_vals.append(v)
        results.append(slot_vals)
    return results


def emit_scalar_graph(
    builder: Any,
    entry_builder: Any,
    module: ir.Module,
    sgraph: ScalarGraph,
    load_vals: dict[int, Any],
    env_vals: list[Any],
    sym_vals: dict[SymDim, Any],
    custom_ops: dict[str, CustomOp],
    nvptx_math_emitter: Callable[..., Any] | None = None,
) -> dict[int, Any]:
    vals: dict[int, Any] = {}
    dtypes: dict[int, np.dtype] = {}
    regions_by_id = {r.id: r for r in sgraph.regions}
    cond_outs: dict[int, list[Any]] = {}
    opaque_cache: dict[int, list[list[Any]]] = {}
    op_specs = scalar_op_specs()
    is_nvptx = str(module.triple).startswith("nvptx")
    nvptx_math_ops = {
        ScalarOp.EXP,
        ScalarOp.EXPM1,
        ScalarOp.LOG,
        ScalarOp.LOG1P,
        ScalarOp.SIN,
        ScalarOp.COS,
        ScalarOp.TAN,
        ScalarOp.ARCSIN,
        ScalarOp.ARCCOS,
        ScalarOp.ARCTAN,
        ScalarOp.TANH,
        ScalarOp.SINH,
        ScalarOp.COSH,
        ScalarOp.ASINH,
        ScalarOp.ACOSH,
        ScalarOp.ATANH,
        ScalarOp.POW,
        ScalarOp.FMOD,
        ScalarOp.HYPOT,
        ScalarOp.ATAN2,
    }
    cmp_ops = {
        ScalarOp.LT: "<",
        ScalarOp.LE: "<=",
        ScalarOp.GT: ">",
        ScalarOp.GE: ">=",
        ScalarOp.EQ: "==",
        ScalarOp.NE: "!=",
    }

    for node in sgraph.nodes:
        op = node.op
        dt = node.dtype
        ty = dtype_to_llvm(dt)
        dtypes[node.id] = dt
        spec = op_specs[op]

        if op == ScalarOp.LOAD:
            vals[node.id] = load_vals[node.id]
        elif op == ScalarOp.CONST:
            vals[node.id] = llvm_const(dt, node.args[0])
        elif op == ScalarOp.ENV_ARG:
            vals[node.id] = env_vals[int(node.args[0])]
        elif op == ScalarOp.DIM_SIZE:
            vals[node.id] = emit_cast(builder, sym_vals[node.args[0]], np.dtype(np.int64), dt)
        elif op == ScalarOp.CAST:
            aid = int(node.args[0])
            vals[node.id] = emit_cast(builder, vals[aid], dtypes[aid], dt)
        elif op == ScalarOp.OPAQUE_CALL:
            if is_nvptx:
                raise PDGCCompileError("Opaque CustomOp is not supported on CUDA backend")
            op_name, call_id, out_slot, elem_idx, in_groups = node.args
            cid = int(call_id)
            if cid not in opaque_cache:
                opaque_cache[cid] = _emit_opaque_call(
                    builder, entry_builder, custom_ops[op_name], in_groups, vals
                )
            vals[node.id] = opaque_cache[cid][int(out_slot)][int(elem_idx)]
        elif op == ScalarOp.COND_OUT:
            rid, slot = int(node.args[0]), int(node.args[1])
            if rid not in cond_outs:
                reg = regions_by_id[rid]
                fn = builder.function
                then_bb = fn.append_basic_block(f"cond_{rid}_then")
                else_bb = fn.append_basic_block(f"cond_{rid}_else")
                merge_bb = fn.append_basic_block(f"cond_{rid}_merge")
                builder.cbranch(vals[reg.pred_id], then_bb, else_bb)
                c_env = [vals[eid] for eid in reg.env_ids]

                builder.position_at_end(then_bb)
                t_vals = emit_scalar_graph(
                    builder,
                    entry_builder,
                    module,
                    reg.true_graph,
                    {},
                    c_env,
                    sym_vals,
                    custom_ops,
                    nvptx_math_emitter=nvptx_math_emitter,
                )
                then_end = builder.block
                builder.branch(merge_bb)

                builder.position_at_end(else_bb)
                f_vals = emit_scalar_graph(
                    builder,
                    entry_builder,
                    module,
                    reg.false_graph,
                    {},
                    c_env,
                    sym_vals,
                    custom_ops,
                    nvptx_math_emitter=nvptx_math_emitter,
                )
                else_end = builder.block
                builder.branch(merge_bb)

                builder.position_at_end(merge_bb)
                phis: list[Any] = []
                for toid, foid in zip(reg.true_outs, reg.false_outs):
                    tv, fv = t_vals[toid], f_vals[foid]
                    phi = builder.phi(tv.type)
                    phi.add_incoming(tv, then_end)
                    phi.add_incoming(fv, else_end)
                    phis.append(phi)
                cond_outs[rid] = phis
            vals[node.id] = cond_outs[rid][slot]
        elif op == ScalarOp.NEG:
            a = vals[int(node.args[0])]
            vals[node.id] = (
                builder.fneg(a) if is_float_dtype(dt) else builder.sub(llvm_const(dt, 0), a)
            )
        elif op == ScalarOp.ABS:
            a = vals[int(node.args[0])]
            if is_float_dtype(dt) and spec.llvm_intrinsic is not None:
                vals[node.id] = builder.call(
                    module.declare_intrinsic(spec.llvm_intrinsic, [ty]), [a]
                )
            else:
                z = llvm_const(dt, 0)
                vals[node.id] = builder.select(builder.icmp_signed("<", a, z), builder.sub(z, a), a)
        elif op == ScalarOp.SIGN:
            a = vals[int(node.args[0])]
            if is_float_dtype(dt):
                z, pos, neg = llvm_const(dt, 0.0), llvm_const(dt, 1.0), llvm_const(dt, -1.0)
                is_nan = builder.fcmp_unordered("uno", a, a)
                gt = builder.fcmp_ordered(">", a, z)
                lt = builder.fcmp_ordered("<", a, z)
                res = builder.select(gt, pos, builder.select(lt, neg, z))
                vals[node.id] = builder.select(is_nan, a, res)
            else:
                z, pos, neg = llvm_const(dt, 0), llvm_const(dt, 1), llvm_const(dt, -1)
                gt = builder.icmp_signed(">", a, z)
                lt = builder.icmp_signed("<", a, z)
                vals[node.id] = builder.select(gt, pos, builder.select(lt, neg, z))
        elif is_nvptx and op in nvptx_math_ops and is_float_dtype(dt):
            if nvptx_math_emitter is None:
                raise PDGCCompileError(f"NVPTX math emitter required for op {op}")
            op_args = [vals[int(aid)] for aid in node.args]
            vals[node.id] = nvptx_math_emitter(builder, module, op, dt, op_args)
        elif spec.arity == 1 and spec.num_kind == "float":
            a = vals[int(node.args[0])]
            if spec.llvm_intrinsic is not None:
                vals[node.id] = builder.call(
                    module.declare_intrinsic(spec.llvm_intrinsic, [ty]), [a]
                )
            elif spec.libm_f64 is not None and spec.libm_f32 is not None:
                libm_name = spec.libm_f32 if dt == np.dtype(np.float32) else spec.libm_f64
                vals[node.id] = builder.call(_declare_libm(module, libm_name, dt, 1), [a])
            else:
                raise PDGCCompileError(f"Missing LLVM lowering for unary float op: {op}")
        elif op == ScalarOp.ADD:
            a, b = vals[int(node.args[0])], vals[int(node.args[1])]
            vals[node.id] = builder.fadd(a, b) if is_float_dtype(dt) else builder.add(a, b)
        elif op == ScalarOp.SUB:
            a, b = vals[int(node.args[0])], vals[int(node.args[1])]
            vals[node.id] = builder.fsub(a, b) if is_float_dtype(dt) else builder.sub(a, b)
        elif op == ScalarOp.MUL:
            a, b = vals[int(node.args[0])], vals[int(node.args[1])]
            vals[node.id] = builder.fmul(a, b) if is_float_dtype(dt) else builder.mul(a, b)
        elif op == ScalarOp.DIV:
            a, b = vals[int(node.args[0])], vals[int(node.args[1])]
            vals[node.id] = builder.fdiv(a, b) if is_float_dtype(dt) else builder.sdiv(a, b)
        elif op == ScalarOp.POW:
            a, b = vals[int(node.args[0])], vals[int(node.args[1])]
            assert spec.llvm_intrinsic is not None
            vals[node.id] = builder.call(
                _declare_binary_intrinsic(module, spec.llvm_intrinsic, dt), [a, b]
            )
        elif op == ScalarOp.FMOD:
            a, b = vals[int(node.args[0])], vals[int(node.args[1])]
            vals[node.id] = builder.frem(a, b) if is_float_dtype(dt) else builder.srem(a, b)
        elif op == ScalarOp.MAX:
            a, b = vals[int(node.args[0])], vals[int(node.args[1])]
            if is_float_dtype(dt) and spec.llvm_intrinsic is not None:
                vals[node.id] = builder.call(
                    _declare_binary_intrinsic(module, spec.llvm_intrinsic, dt), [a, b]
                )
            elif is_int_dtype(dt):
                vals[node.id] = builder.select(builder.icmp_signed(">", a, b), a, b)
            else:
                vals[node.id] = builder.or_(a, b)
        elif op == ScalarOp.MIN:
            a, b = vals[int(node.args[0])], vals[int(node.args[1])]
            if is_float_dtype(dt) and spec.llvm_intrinsic is not None:
                vals[node.id] = builder.call(
                    _declare_binary_intrinsic(module, spec.llvm_intrinsic, dt), [a, b]
                )
            elif is_int_dtype(dt):
                vals[node.id] = builder.select(builder.icmp_signed("<", a, b), a, b)
            else:
                vals[node.id] = builder.and_(a, b)
        elif spec.arity == 2 and spec.libm_f64 is not None and spec.libm_f32 is not None:
            a, b = vals[int(node.args[0])], vals[int(node.args[1])]
            libm_name = spec.libm_f32 if dt == np.dtype(np.float32) else spec.libm_f64
            vals[node.id] = builder.call(_declare_libm(module, libm_name, dt, 2), [a, b])
        elif op in cmp_ops:
            aid, bid = int(node.args[0]), int(node.args[1])
            a, b = vals[aid], vals[bid]
            adt = dtypes[aid]
            pred = cmp_ops[op]
            if is_float_dtype(adt):
                if op == ScalarOp.NE:
                    vals[node.id] = builder.fcmp_unordered("!=", a, b)
                else:
                    vals[node.id] = builder.fcmp_ordered(pred, a, b)
            elif is_bool_dtype(adt):
                vals[node.id] = builder.icmp_unsigned(pred, a, b)
            else:
                vals[node.id] = builder.icmp_signed(pred, a, b)
        elif op == ScalarOp.AND:
            vals[node.id] = builder.and_(vals[int(node.args[0])], vals[int(node.args[1])])
        elif op == ScalarOp.OR:
            vals[node.id] = builder.or_(vals[int(node.args[0])], vals[int(node.args[1])])
        elif op == ScalarOp.NOT:
            vals[node.id] = builder.xor(vals[int(node.args[0])], ir.Constant(ir.IntType(1), 1))
        elif op == ScalarOp.SELECT:
            c, t, f = vals[int(node.args[0])], vals[int(node.args[1])], vals[int(node.args[2])]
            vals[node.id] = builder.select(c, t, f)
        else:
            raise PDGCCompileError(f"Unsupported ScalarOp: {op}")

    return vals


__all__ = [
    "dtype_to_llvm",
    "dtype_to_mem_llvm",
    "llvm_const",
    "emit_cast",
    "emit_scalar_graph",
]
