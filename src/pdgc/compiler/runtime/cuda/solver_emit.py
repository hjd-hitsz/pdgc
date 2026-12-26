from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....exceptions import PDGCCompileError
from ....typing.pytree import FlatLayout, PyTreeDef
from ....typing.shapes import HybridShape, SymDim
from ...ir.kernel_ir import KernelIR
from ..llvm._solver_batched_newton import emit_batched_newton_one_fn
from ..llvm._solver_bfgs import emit_bfgs_fn
from ..llvm._solver_qp_dense import emit_qp_dense_core_fn
from ..llvm.kernel_emit import emit_kernel_into_module
from ..llvm.scalar_emit import dtype_to_llvm


def emit_cuda_batched_qp_module(
    n: int,
    m: int,
    dtype: np.dtype,
    *,
    entry_name: str = "pdgc_cuda_batched_qp",
) -> ir.Module:
    dt = np.dtype(dtype)
    ni, mi = int(n), int(m)
    module = ir.Module(name=f"pdgc_{entry_name}")
    module.triple = "nvptx64-nvidia-cuda"
    core_fn = emit_qp_dense_core_fn(module, dt, fn_name="__qp_core_dev", internal=True)

    ty, f64 = dtype_to_llvm(dt), ir.DoubleType()
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    tp, i8p, i32p, f64p = ty.as_pointer(), i8.as_pointer(), i32.as_pointer(), f64.as_pointer()
    arg_tys: list[ir.Type] = [
        *([tp] * 10), i8p, i64, i32, i32, f64, f64, f64, f64, f64, i32, i32p, f64p, i64,
    ]
    kfn = ir.Function(module, ir.FunctionType(ir.VoidType(), arg_tys), name=entry_name)
    kfn.calling_convention = "ptx_kernel"
    (
        p_ptr, q_ptr, a_ptr, l_ptr, u_ptr, lx_ptr, ux_ptr, x_ptr, y_ptr, z_ptr,
        ws_base, ws_stride, max_out, max_in, eps_abs, eps_rel,
        sigma_init, rho_init, delta_init, ruiz_iters, rc_out, stats_out, batch_size,
    ) = kfn.args

    entry_bb = kfn.append_basic_block("entry")
    run_bb = kfn.append_basic_block("run")
    exit_bb = kfn.append_basic_block("exit")
    b: Any = ir.IRBuilder(entry_bb)

    sreg_ty = ir.FunctionType(i32, ())
    ctaid = module.declare_intrinsic("llvm.nvvm.read.ptx.sreg.ctaid.x", (), sreg_ty)
    ntid = module.declare_intrinsic("llvm.nvvm.read.ptx.sreg.ntid.x", (), sreg_ty)
    tid_fn = module.declare_intrinsic("llvm.nvvm.read.ptx.sreg.tid.x", (), sreg_ty)
    bid = b.zext(b.call(ctaid, ()), i64)
    bdim = b.zext(b.call(ntid, ()), i64)
    tix = b.zext(b.call(tid_fn, ()), i64)
    tid = b.add(b.mul(bid, bdim), tix)
    b.cbranch(b.icmp_signed("<", tid, batch_size), run_bb, exit_bb)

    b.position_at_end(exit_bb)
    b.ret_void()

    b.position_at_end(run_bb)
    c_n, c_m = ir.Constant(i64, ni), ir.Constant(i64, mi)
    null_i8, null_tp = ir.Constant(i8p, None), ir.Constant(tp, None)
    if ni > 0:
        off_n = b.mul(tid, c_n)
        p_b = b.gep(p_ptr, [b.mul(tid, ir.Constant(i64, ni * ni))])
        q_b, lx_b, ux_b = b.gep(q_ptr, [off_n]), b.gep(lx_ptr, [off_n]), b.gep(ux_ptr, [off_n])
        x_b, z_b = b.gep(x_ptr, [off_n]), b.gep(z_ptr, [off_n])
    else:
        p_b = q_b = lx_b = ux_b = x_b = z_b = null_tp
    if mi > 0:
        off_m = b.mul(tid, c_m)
        a_b = b.gep(a_ptr, [b.mul(tid, ir.Constant(i64, mi * ni))]) if ni > 0 else null_tp
        l_b, u_b, y_b = b.gep(l_ptr, [off_m]), b.gep(u_ptr, [off_m]), b.gep(y_ptr, [off_m])
    else:
        a_b = l_b = u_b = y_b = null_tp

    ws_b = b.gep(ws_base, [b.mul(tid, ws_stride)])
    st_b = b.gep(stats_out, [b.mul(tid, ir.Constant(i64, 6))])
    rc_b = b.call(
        core_fn,
        [
            c_n, c_m, p_b, q_b, a_b, l_b, u_b, lx_b, ux_b, x_b, y_b, z_b,
            ws_b, ws_stride, max_out, max_in, eps_abs, eps_rel,
            sigma_init, rho_init, delta_init, ruiz_iters,
            null_i8, null_i8, null_tp, null_tp, st_b,
        ],
    )
    b.store(rc_b, b.gep(rc_out, [tid]))
    b.branch(exit_bb)
    return module


def emit_cuda_batched_bfgs_module(
    fg_ir: KernelIR,
    batch_dim: SymDim,
    local_dim: int,
    *,
    entry_name: str = "pdgc_cuda_batched_bfgs",
) -> ir.Module:
    if batch_dim not in fg_ir.sym_dims:
        raise PDGCCompileError(f"Batched BFGS batch_dim {batch_dim!r} not in fg_ir sym_dims")
    dt = np.dtype(fg_ir.inputs[0].dtype)
    n = int(local_dim)
    n_sym, n_ex = len(fg_ir.sym_dims), len(fg_ir.inputs) - 1
    b_idx = fg_ir.sym_dims.index(batch_dim)

    module = ir.Module(name=f"pdgc_{entry_name}")
    module.triple = "nvptx64-nvidia-cuda"
    fg_fn = emit_kernel_into_module(module, fg_ir, fn_name="__oracle_bfg_dev", internal=True)
    single_layout = FlatLayout.from_specs(PyTreeDef("leaf"), [HybridShape((n,))], [dt])
    one_fn = emit_bfgs_fn(
        module, fg_fn, fg_ir, single_layout,
        entry_name="__bfgs_one_dev", has_bounds=False, use_strong_wolfe=False, internal=True,
    )

    ty, f64 = dtype_to_llvm(dt), ir.DoubleType()
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    tp, i8p, i32p, f64p = ty.as_pointer(), i8.as_pointer(), i32.as_pointer(), f64.as_pointer()
    arg_tys: list[ir.Type] = [
        *([i64] * n_sym), *([i8p] * n_ex), tp, i8p, i64, i32, f64, i32p, f64p,
    ]
    kfn = ir.Function(module, ir.FunctionType(ir.VoidType(), arg_tys), name=entry_name)
    kfn.calling_convention = "ptx_kernel"
    sym_args = kfn.args[:n_sym]
    extra_ptrs = kfn.args[n_sym : n_sym + n_ex]
    x_ptr, ws_base, ws_stride, max_iter, tol, rc_out, stats_out = kfn.args[n_sym + n_ex :]

    entry_bb = kfn.append_basic_block("entry")
    run_bb = kfn.append_basic_block("run")
    exit_bb = kfn.append_basic_block("exit")
    b: Any = ir.IRBuilder(entry_bb)

    lsym = b.alloca(i64, size=max(n_sym, 1))
    ex_i = b.alloca(i8p, size=max(n_ex, 1))
    dummy = b.alloca(ty)

    sreg_ty = ir.FunctionType(i32, ())
    ctaid = module.declare_intrinsic("llvm.nvvm.read.ptx.sreg.ctaid.x", (), sreg_ty)
    ntid = module.declare_intrinsic("llvm.nvvm.read.ptx.sreg.ntid.x", (), sreg_ty)
    tid_fn = module.declare_intrinsic("llvm.nvvm.read.ptx.sreg.tid.x", (), sreg_ty)
    bid = b.zext(b.call(ctaid, ()), i64)
    bdim = b.zext(b.call(ntid, ()), i64)
    tix = b.zext(b.call(tid_fn, ()), i64)
    tid = b.add(b.mul(bid, bdim), tix)
    b.cbranch(b.icmp_signed("<", tid, sym_args[b_idx]), run_bb, exit_bb)

    b.position_at_end(exit_bb)
    b.ret_void()

    b.position_at_end(run_bb)
    z1, zf64 = ir.Constant(i64, 1), ir.Constant(f64, 0.0)
    svals = {sym: sym_args[i] for i, sym in enumerate(fg_ir.sym_dims)}
    for i in range(n_sym):
        b.store(z1 if i == b_idx else sym_args[i], b.gep(lsym, [ir.Constant(i64, i)]))
    for p, spec in enumerate(fg_ir.inputs[1:]):
        ep = extra_ptrs[p]
        if spec.shape.batch_dims and spec.shape.batch_dims[0] == batch_dim:
            stride: Any = ir.Constant(i64, spec.shape.inner_size * spec.dtype.itemsize)
            for bd in spec.shape.batch_dims[1:]:
                dlen = svals[bd] if isinstance(bd, SymDim) else ir.Constant(i64, int(bd))
                stride = b.mul(stride, dlen)
            ep = b.gep(ep, [b.mul(tid, stride)])
        b.store(ep, b.gep(ex_i, [ir.Constant(i64, p)]))

    x_b = b.gep(x_ptr, [b.mul(tid, ir.Constant(i64, n))])
    ws_b = b.gep(ws_base, [b.mul(tid, ws_stride)])
    st_b = b.gep(stats_out, [b.mul(tid, ir.Constant(i64, 4))])
    rc_b = b.call(
        one_fn,
        [lsym, ex_i, x_b, dummy, dummy, ws_b, ws_stride, max_iter, tol, zf64, zf64, st_b],
    )
    b.store(rc_b, b.gep(rc_out, [tid]))
    b.branch(exit_bb)
    return module


def emit_cuda_batched_newton_module(
    fgh_ir: KernelIR,
    batch_dim: SymDim,
    local_dim: int,
    *,
    entry_name: str = "pdgc_cuda_batched_newton",
) -> ir.Module:
    if len(fgh_ir.outputs) not in (2, 3):
        raise PDGCCompileError(
            f"Batched Newton oracle must have 2 or 3 outputs, got {len(fgh_ir.outputs)}"
        )
    if batch_dim not in fgh_ir.sym_dims:
        raise PDGCCompileError(f"Batched Newton batch_dim {batch_dim!r} not in fgh_ir sym_dims")
    dt = np.dtype(fgh_ir.inputs[0].dtype)
    n = int(local_dim)
    n_sym, n_ex = len(fgh_ir.sym_dims), len(fgh_ir.inputs) - 1
    b_idx = fgh_ir.sym_dims.index(batch_dim)

    module = ir.Module(name=f"pdgc_{entry_name}")
    module.triple = "nvptx64-nvidia-cuda"
    oracle_fn = emit_kernel_into_module(module, fgh_ir, fn_name="__oracle_bn_dev", internal=True)
    one_fn = emit_batched_newton_one_fn(
        module, oracle_fn, fgh_ir, batch_dim, n, fn_name="__bnewton_one_dev", internal=True,
    )

    ty, f64 = dtype_to_llvm(dt), ir.DoubleType()
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    tp, i8p, i32p, f64p = ty.as_pointer(), i8.as_pointer(), i32.as_pointer(), f64.as_pointer()
    arg_tys: list[ir.Type] = [
        *([i64] * n_sym), *([i8p] * n_ex), tp, i8p, i64, i32, f64, f64, i32p, f64p,
    ]
    kfn = ir.Function(module, ir.FunctionType(ir.VoidType(), arg_tys), name=entry_name)
    kfn.calling_convention = "ptx_kernel"
    sym_args = kfn.args[:n_sym]
    extra_ptrs = kfn.args[n_sym : n_sym + n_ex]
    x_ptr, ws_base, ws_stride, max_iter, tol, damping, rc_out, stats_out = kfn.args[n_sym + n_ex :]

    entry_bb = kfn.append_basic_block("entry")
    run_bb = kfn.append_basic_block("run")
    exit_bb = kfn.append_basic_block("exit")
    b: Any = ir.IRBuilder(entry_bb)

    lsym = b.alloca(i64, size=max(n_sym, 1))
    ex_i = b.alloca(i8p, size=max(n_ex, 1))

    sreg_ty = ir.FunctionType(i32, ())
    ctaid = module.declare_intrinsic("llvm.nvvm.read.ptx.sreg.ctaid.x", (), sreg_ty)
    ntid = module.declare_intrinsic("llvm.nvvm.read.ptx.sreg.ntid.x", (), sreg_ty)
    tid_fn = module.declare_intrinsic("llvm.nvvm.read.ptx.sreg.tid.x", (), sreg_ty)
    bid = b.zext(b.call(ctaid, ()), i64)
    bdim = b.zext(b.call(ntid, ()), i64)
    tix = b.zext(b.call(tid_fn, ()), i64)
    tid = b.add(b.mul(bid, bdim), tix)
    b.cbranch(b.icmp_signed("<", tid, sym_args[b_idx]), run_bb, exit_bb)

    b.position_at_end(exit_bb)
    b.ret_void()

    b.position_at_end(run_bb)
    z1 = ir.Constant(i64, 1)
    svals = {sym: sym_args[i] for i, sym in enumerate(fgh_ir.sym_dims)}
    for i in range(n_sym):
        b.store(z1 if i == b_idx else sym_args[i], b.gep(lsym, [ir.Constant(i64, i)]))
    for p, spec in enumerate(fgh_ir.inputs[1:]):
        ep = extra_ptrs[p]
        if spec.shape.batch_dims and spec.shape.batch_dims[0] == batch_dim:
            stride: Any = ir.Constant(i64, spec.shape.inner_size * spec.dtype.itemsize)
            for bd in spec.shape.batch_dims[1:]:
                dlen = svals[bd] if isinstance(bd, SymDim) else ir.Constant(i64, int(bd))
                stride = b.mul(stride, dlen)
            ep = b.gep(ep, [b.mul(tid, stride)])
        b.store(ep, b.gep(ex_i, [ir.Constant(i64, p)]))

    x_b = b.gep(x_ptr, [b.mul(tid, ir.Constant(i64, n))])
    ws_b = b.gep(ws_base, [b.mul(tid, ws_stride)])
    st_b = b.gep(stats_out, [b.mul(tid, ir.Constant(i64, 4))])
    rc_b = b.call(one_fn, [lsym, ex_i, x_b, ws_b, ws_stride, max_iter, tol, damping, st_b])
    b.store(rc_b, b.gep(rc_out, [tid]))
    b.branch(exit_bb)
    return module


__all__ = [
    "emit_cuda_batched_qp_module",
    "emit_cuda_batched_bfgs_module",
    "emit_cuda_batched_newton_module",
]
