from __future__ import annotations

from typing import Any

import numpy as np

from ..compiler.autodiff import jacfwd_graph, value_and_grad_graph
from ..compiler.autodiff._graph_ops import GraphEmitter
from ..compiler.autodiff._shape_ops import clone_tensor_graph
from ..compiler.ir.kernel_ir import BufferSpec, KernelIR
from ..compiler.ir.tensor_ir import GraphInputSpec, ScalarOp, TensorGraph, TracedProgram
from ..compiler.passes import optimize_and_lower
from ..compiler.passes.cse_dce import eliminate_cse_dce
from ..compiler.passes.sparse_pattern import (
    build_sparse_gn_kernel_ir,
    discover_sparse_gn_structure,
)
from ..compiler.runtime.abi import CompiledKernel, OracleBundle
from ..compiler.runtime.llvm._solver_sqp import (
    build_sparse_sqp_con_jac_kernel_ir,
    build_sparse_sqp_val_kernel_ir,
    discover_sparse_sqp_constraints,
    extract_sparse_sos_residuals,
)
from ..exceptions import PDGCCompileError, PDGCShapeError
from ..frontend.tracer.trace import trace_function
from ..typing.pytree import FlatLayout
from ..typing.shapes import HybridShape, SymDim
from ._bridge_graphs import (
    build_alm_kernels_ir,
    build_jacobian_kernel_ir,
    compile_solver_kernel,
    has_python_custom_op,
    pack_constraint_channel,
    reduce_all_to_scalar,
)
from ._native_alm_runner import build_native_alm_runner
from ._native_sqp_runner import build_native_sqp_dense_runner, build_native_sqp_sparse_runner
from .protocol import CompiledOracle, NativeSolverRunner, OracleCompileRequest


def resolved_bundle_layout(
    request: OracleCompileRequest,
    program: TracedProgram,
) -> tuple[
    FlatLayout,
    tuple[SymDim, ...],
    tuple[BufferSpec, ...],
    tuple[GraphInputSpec, ...],
    tuple[int, ...],
    tuple[int, ...],
]:
    x_specs = tuple(spec for spec in program.inputs if spec.argpos == 0)
    extra_specs = tuple(spec for spec in program.inputs if spec.argpos != 0)
    layout = FlatLayout.from_specs(
        request.flat_layout.treedef,
        [spec.shape for spec in x_specs],
        [spec.dtype for spec in x_specs],
    )
    param_specs = tuple(BufferSpec(spec.name, spec.shape, spec.dtype) for spec in extra_specs)
    x_ids = tuple(spec.node_id for spec in x_specs)
    extra_ids = tuple(spec.node_id for spec in extra_specs)
    return layout, program.sym_dims, param_specs, x_specs, x_ids, extra_ids


def _build_sqp_dense_con_jac_ir(
    graph: TensorGraph,
    con_id: int,
    x_ids: tuple[int, ...],
    total_n: int,
    name: str,
) -> KernelIR:
    jres = jacfwd_graph(graph, con_id, x_ids)
    em = GraphEmitter(jres.graph)
    c_sh = em.node(con_id).shape
    out_b = c_sh.batch_dims
    m_in = c_sh.inner_size
    if len(x_ids) == 1:
        j_flat = em.reshape_inner(jres.jac_ids[0], HybridShape((*out_b, m_in, total_n)))
    else:
        parts = tuple(
            em.reshape_inner(jid, HybridShape((*out_b, m_in, em.node(wid).shape.inner_size)))
            for jid, wid in zip(jres.jac_ids, x_ids)
        )
        j_flat = em.concat_inner(
            parts, axis=len(out_b) + 1, stack=False, out_shape=HybridShape((*out_b, m_in, total_n))
        )
    return optimize_and_lower(jres.graph, (jres.output_id, j_flat), name=name)


def _try_build_sqp_sparse_runner(
    graph: TensorGraph,
    r_ids: tuple[int, ...],
    eq_ids: tuple[int, ...],
    ineq_ids: tuple[int, ...],
    layout: FlatLayout,
    sym_dims: tuple[SymDim, ...],
    has_bounds: bool,
    cfg: dict[str, Any],
) -> NativeSolverRunner | None:
    gn_plan = discover_sparse_gn_structure(graph, r_ids, len(layout.blocks))
    if gn_plan is None:
        return None
    con_plan = discover_sparse_sqp_constraints(graph, eq_ids, ineq_ids, gn_plan)
    if con_plan is None:
        return None
    try:
        sp_gn_ir = build_sparse_gn_kernel_ir(gn_plan, name="sqp_sp_gn")
        sp_val_ir = build_sparse_sqp_val_kernel_ir(gn_plan, con_plan, name="sqp_sp_val")
        sp_cjac_ir = build_sparse_sqp_con_jac_kernel_ir(gn_plan, con_plan, name="sqp_sp_cjac")
    except PDGCCompileError:
        return None
    if (
        has_python_custom_op(sp_gn_ir)
        or has_python_custom_op(sp_val_ir)
        or (sp_cjac_ir is not None and has_python_custom_op(sp_cjac_ir))
        or len(sp_val_ir.inputs) != len(gn_plan.orig_inputs)
    ):
        return None
    known_syms = set(sym_dims) | {gn_plan.h_len_sym, con_plan.a_len_sym}
    used_syms = (
        set(sp_gn_ir.sym_dims)
        | set(sp_val_ir.sym_dims)
        | (set(sp_cjac_ir.sym_dims) if sp_cjac_ir is not None else set())
    )
    if not (used_syms <= known_syms):
        return None
    return build_native_sqp_sparse_runner(
        gn_plan, con_plan, sp_gn_ir, sp_val_ir, sp_cjac_ir, layout,
        has_bounds=has_bounds, constraint_tol=cfg.get("constraint_tol"),
        merit_eta=float(cfg.get("merit_eta", 1e-4)), merit_tau=float(cfg.get("merit_tau", 0.5)),
        merit_rho=float(cfg.get("merit_rho", 0.5)), max_ls_iter=int(cfg.get("max_ls_iter", 25)),
        qp_max_outer=int(cfg.get("qp_max_outer", 50)),
        qp_max_inner=int(cfg.get("qp_max_inner", 40)), qp_tol=cfg.get("qp_tol"),
    )


def _try_build_sqp_dense_runner(
    graph: TensorGraph,
    f_id: int,
    eq_ids: tuple[int, ...],
    ineq_ids: tuple[int, ...],
    x_ids: tuple[int, ...],
    fg_ir: KernelIR | None,
    layout: FlatLayout,
    sym_dims: tuple[SymDim, ...],
    has_bounds: bool,
    cfg: dict[str, Any],
) -> NativeSolverRunner | None:
    if fg_ir is None or has_python_custom_op(fg_ir):
        return None
    if not all(blk.shape.is_static for blk in layout.blocks):
        return None
    val_graph = clone_tensor_graph(graph)
    val_em = GraphEmitter(val_graph)
    h_packed = pack_constraint_channel(val_em, eq_ids, layout.dtype)
    c_packed = pack_constraint_channel(val_em, ineq_ids, layout.dtype)
    if h_packed is None or c_packed is None:
        return None
    h_id, _, eq_expr = h_packed
    c_id, _, ineq_expr = c_packed
    val_ir = optimize_and_lower(val_graph, (f_id, h_id, c_id), name="sqp_dn_val")
    if has_python_custom_op(val_ir):
        return None
    total_n = sum(blk.shape.inner_size for blk in layout.blocks)
    eq_jac_ir: KernelIR | None = None
    ineq_jac_ir: KernelIR | None = None
    if eq_ids and total_n > 0:
        eq_jac_ir = _build_sqp_dense_con_jac_ir(val_graph, h_id, x_ids, total_n, "sqp_dn_eq")
        if has_python_custom_op(eq_jac_ir):
            return None
    if ineq_ids and total_n > 0:
        ineq_jac_ir = _build_sqp_dense_con_jac_ir(val_graph, c_id, x_ids, total_n, "sqp_dn_in")
        if has_python_custom_op(ineq_jac_ir):
            return None
    used_syms: set[SymDim] = (
        set(fg_ir.sym_dims)
        | set(val_ir.sym_dims)
        | {d for expr in (eq_expr, ineq_expr) for t in expr.terms for d in t.dims}
    )
    if eq_jac_ir is not None:
        used_syms |= set(eq_jac_ir.sym_dims)
    if ineq_jac_ir is not None:
        used_syms |= set(ineq_jac_ir.sym_dims)
    if not (used_syms <= set(sym_dims)):
        return None
    return build_native_sqp_dense_runner(
        fg_ir, val_ir, eq_jac_ir, ineq_jac_ir, layout, eq_expr, ineq_expr,
        has_bounds=has_bounds, constraint_tol=cfg.get("constraint_tol"),
        merit_eta=float(cfg.get("merit_eta", 1e-4)), merit_tau=float(cfg.get("merit_tau", 0.5)),
        merit_rho=float(cfg.get("merit_rho", 0.5)), max_ls_iter=int(cfg.get("max_ls_iter", 25)),
        qp_max_outer=int(cfg.get("qp_max_outer", 50)),
        qp_max_inner=int(cfg.get("qp_max_inner", 40)), qp_tol=cfg.get("qp_tol"),
    )


def _synth_sos_objective(
    graph: TensorGraph, r_ids: tuple[int, ...], dtype: np.dtype
) -> tuple[TensorGraph, int]:
    cloned = clone_tensor_graph(graph)
    em = GraphEmitter(cloned)
    total: int | None = None
    for rid in r_ids:
        sq = reduce_all_to_scalar(em, em.elem(ScalarOp.MUL, (rid, rid)))
        total = sq if total is None else em.elem(ScalarOp.ADD, (total, sq))
    assert total is not None
    half = em.const_fill(0.5, HybridShape(()), dtype)
    return cloned, em.elem(ScalarOp.MUL, (half, total))


def compile_constrained(
    request: OracleCompileRequest,
    trace_dyn: dict[int | str, Any] | None,
    static_argnums: tuple[int, ...],
) -> CompiledOracle:
    req_set = set(request.required_oracles)
    backend = request.options.backend
    cfg = request.solver_config
    res_fn = cfg.get("residual_fun") if request.solver_name == "sqp" else None
    obj_fn = request.fun
    eq_fn = request.eq_fun
    ineq_fn = request.ineq_fun

    def combined(p: Any, *a: Any) -> tuple[Any, Any, Any]:
        head = res_fn(p, *a) if res_fn is not None else obj_fn(p, *a)
        return (
            head,
            None if eq_fn is None else eq_fn(p, *a),
            None if ineq_fn is None else ineq_fn(p, *a),
        )

    program = trace_function(
        combined,
        (request.sample_params, *request.sample_args),
        argnums=0,
        dynamic_axes=trace_dyn,
        static_argnums=static_argnums,
        static_argnames=(),
    )
    layout, sym_dims, param_specs, _, x_ids, extra_ids = resolved_bundle_layout(request, program)
    head_td, eq_td, ineq_td = program.out_treedef.children
    n_head, n_eq, n_ineq = head_td.num_leaves, eq_td.num_leaves, ineq_td.num_leaves
    head_ids = program.output_ids[:n_head]
    eq_ids = program.output_ids[n_head : n_head + n_eq]
    ineq_ids = program.output_ids[n_head + n_eq : n_head + n_eq + n_ineq]

    work_graph = program.graph
    native_runner: NativeSolverRunner | None = None
    allow_sqp_native = (
        request.solver_name == "sqp"
        and backend == "llvm"
        and not bool(cfg.get("has_custom_qp_subsolver", False))
    )

    if res_fn is not None:
        if n_head == 0:
            raise PDGCShapeError("SQP residual_fun must return at least 1 output leaf")
        if allow_sqp_native:
            native_runner = _try_build_sqp_sparse_runner(
                work_graph, head_ids, eq_ids, ineq_ids, layout, sym_dims, request.has_bounds, cfg
            )
        if native_runner is not None:
            bundle = OracleBundle(layout, sym_dims, param_specs, backend)
            return CompiledOracle(bundle=bundle, native_runner=native_runner)
        work_graph, f_id = _synth_sos_objective(work_graph, head_ids, layout.dtype)
    else:
        if n_head != 1:
            raise PDGCShapeError(f"Constrained objective must have 1 output leaf, got {n_head}")
        f_id = head_ids[0]

    fg_ir: KernelIR | None = None
    if allow_sqp_native:
        if all(blk.shape.is_static for blk in layout.blocks):
            vg = value_and_grad_graph(work_graph, f_id, x_ids)
            fg_ir = optimize_and_lower(vg.graph, (vg.value_id, *vg.grad_ids), name="sqp_fg")
            native_runner = _try_build_sqp_dense_runner(
                work_graph, f_id, eq_ids, ineq_ids, x_ids, fg_ir,
                layout, sym_dims, request.has_bounds, cfg,
            )
        elif (
            len(layout.blocks) == 1
            and len(layout.blocks[0].shape.batch_dims) == 1
            and isinstance(layout.blocks[0].shape.batch_dims[0], SymDim)
            and layout.blocks[0].shape.inner_size > 0
        ):
            sos = extract_sparse_sos_residuals(work_graph, f_id)
            if sos is not None:
                sos_graph, sos_r_ids = sos
                native_runner = _try_build_sqp_sparse_runner(
                    sos_graph, sos_r_ids, eq_ids, ineq_ids, layout, sym_dims,
                    request.has_bounds, cfg,
                )
        if native_runner is not None:
            bundle = OracleBundle(layout, sym_dims, param_specs, backend)
            return CompiledOracle(bundle=bundle, native_runner=native_runner)

    f_kernel: CompiledKernel | None = None
    fg_kernel: CompiledKernel | None = None
    eq_kernel: CompiledKernel | None = None
    ineq_kernel: CompiledKernel | None = None
    alm_fg_kernel: CompiledKernel | None = None

    if "f" in req_set:
        f_ir = optimize_and_lower(work_graph, (f_id,), name=f"{request.solver_name}_f")
        f_kernel = compile_solver_kernel(f_ir, backend)

    if "fg" in req_set:
        if fg_ir is None:
            vg = value_and_grad_graph(work_graph, f_id, x_ids)
            fg_ir = optimize_and_lower(
                vg.graph, (vg.value_id, *vg.grad_ids), name=f"{request.solver_name}_fg"
            )
        fg_kernel = compile_solver_kernel(fg_ir, backend)

    if "eq" in req_set and eq_ids:
        eq_g, eq_o = eliminate_cse_dce(work_graph, eq_ids)
        eq_ir = build_jacobian_kernel_ir(eq_g, eq_o, x_ids, name="con_eq")
        if eq_ir is None:
            eq_ir = optimize_and_lower(eq_g, eq_o, name="con_eq_val")
        eq_kernel = compile_solver_kernel(eq_ir, backend)

    if "ineq" in req_set and ineq_ids:
        in_g, in_o = eliminate_cse_dce(work_graph, ineq_ids)
        ineq_ir = build_jacobian_kernel_ir(in_g, in_o, x_ids, name="con_ineq")
        if ineq_ir is None:
            ineq_ir = optimize_and_lower(in_g, in_o, name="con_ineq_val")
        ineq_kernel = compile_solver_kernel(ineq_ir, backend)

    if "alm_fg" in req_set:
        inner_solver = str(cfg.get("inner_solver", "lbfgs"))
        want_ncg = (
            backend == "llvm"
            and request.solver_name == "augmented_lagrangian"
            and inner_solver == "newton_cg"
            and not request.has_bounds
        )
        alm_built = build_alm_kernels_ir(
            work_graph, f_id, eq_ids, ineq_ids, x_ids, extra_ids, layout.dtype, need_hvp=want_ncg
        )
        if alm_built is not None:
            alm_fg_ir, alm_hvp_ir, con_ir, eq_expr, ineq_expr = alm_built
            alm_fg_kernel = compile_solver_kernel(alm_fg_ir, backend)
            can_lbfgs = (
                backend == "llvm"
                and request.solver_name == "augmented_lagrangian"
                and inner_solver in ("lbfgs", "lbfgsb")
                and not has_python_custom_op(alm_fg_ir)
                and not has_python_custom_op(con_ir)
                and set(con_ir.sym_dims) <= set(alm_fg_ir.sym_dims)
            )
            can_ncg = (
                want_ncg
                and alm_hvp_ir is not None
                and not has_python_custom_op(alm_fg_ir)
                and not has_python_custom_op(alm_hvp_ir)
                and not has_python_custom_op(con_ir)
                and set(con_ir.sym_dims) <= set(alm_fg_ir.sym_dims)
                and set(alm_hvp_ir.sym_dims) <= set(alm_fg_ir.sym_dims)
            )
            if can_lbfgs or can_ncg:
                native_runner = build_native_alm_runner(
                    alm_fg_ir,
                    con_ir,
                    f_kernel,
                    layout,
                    eq_expr,
                    ineq_expr,
                    inner_method=inner_solver,
                    alm_hvp_ir=alm_hvp_ir if can_ncg else None,
                    history_size=int(cfg.get("history_size", 10)),
                    has_bounds=request.has_bounds,
                    inner_max_iter=int(cfg.get("inner_max_iter", 100)),
                    init_rho=float(cfg.get("init_rho", 1.0)),
                    rho_scale=float(cfg.get("rho_scale", 5.0)),
                    max_rho=float(cfg.get("max_rho", 1e8)),
                    constraint_tol=cfg.get("constraint_tol"),
                    cg_max_iter=int(cfg.get("cg_max_iter", 50)),
                )

    bundle = OracleBundle(
        flat_layout=layout,
        sym_dims=sym_dims,
        param_specs=param_specs,
        backend=backend,
        f_kernel=f_kernel,
        fg_kernel=fg_kernel,
        eq_kernel=eq_kernel,
        ineq_kernel=ineq_kernel,
        alm_fg_kernel=alm_fg_kernel,
    )
    return CompiledOracle(bundle=bundle, native_runner=native_runner)


__all__ = ["resolved_bundle_layout", "compile_constrained"]
