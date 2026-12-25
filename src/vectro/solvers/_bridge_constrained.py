from __future__ import annotations

from typing import Any

from ..compiler.autodiff import value_and_grad_graph
from ..compiler.ir.kernel_ir import BufferSpec
from ..compiler.ir.tensor_ir import GraphInputSpec, TracedProgram
from ..compiler.passes import optimize_and_lower
from ..compiler.runtime.abi import CompiledKernel, OracleBundle
from ..exceptions import VectroShapeError
from ..frontend.tracer.trace import trace_function
from ..typing.pytree import FlatLayout
from ..typing.shapes import SymDim
from ._bridge_graphs import (
    build_alm_kernels_ir,
    build_jacobian_kernel_ir,
    compile_solver_kernel,
    has_python_custom_op,
)
from ._native_alm_runner import build_native_alm_runner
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


def compile_constrained(
    request: OracleCompileRequest,
    trace_dyn: dict[int | str, Any] | None,
    static_argnums: tuple[int, ...],
) -> CompiledOracle:
    req_set = set(request.required_oracles)
    backend = request.options.backend
    cfg = request.solver_config
    obj_fn = request.fun
    eq_fn = request.eq_fun
    ineq_fn = request.ineq_fun

    def combined(p: Any, *a: Any) -> tuple[Any, Any, Any]:
        return (
            obj_fn(p, *a),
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
    f_td, eq_td, ineq_td = program.out_treedef.children
    if f_td.num_leaves != 1:
        raise VectroShapeError(
            f"Constrained objective must have 1 output leaf, got {f_td.num_leaves}"
        )
    f_id = program.output_ids[0]
    n_eq = eq_td.num_leaves
    n_ineq = ineq_td.num_leaves
    eq_ids = program.output_ids[1 : 1 + n_eq]
    ineq_ids = program.output_ids[1 + n_eq : 1 + n_eq + n_ineq]

    f_kernel: CompiledKernel | None = None
    fg_kernel: CompiledKernel | None = None
    eq_kernel: CompiledKernel | None = None
    ineq_kernel: CompiledKernel | None = None
    alm_fg_kernel: CompiledKernel | None = None

    if "f" in req_set:
        f_ir = optimize_and_lower(program.graph, (f_id,), name=f"{request.solver_name}_f")
        f_kernel = compile_solver_kernel(f_ir, backend)

    if "fg" in req_set:
        vg = value_and_grad_graph(program.graph, f_id, x_ids)
        fg_ir = optimize_and_lower(
            vg.graph, (vg.value_id, *vg.grad_ids), name=f"{request.solver_name}_fg"
        )
        fg_kernel = compile_solver_kernel(fg_ir, backend)

    if "eq" in req_set and eq_ids:
        eq_ir = build_jacobian_kernel_ir(program.graph, eq_ids, x_ids, name="con_eq")
        if eq_ir is None:
            eq_ir = optimize_and_lower(program.graph, eq_ids, name="con_eq_val")
        eq_kernel = compile_solver_kernel(eq_ir, backend)

    if "ineq" in req_set and ineq_ids:
        ineq_ir = build_jacobian_kernel_ir(program.graph, ineq_ids, x_ids, name="con_ineq")
        if ineq_ir is None:
            ineq_ir = optimize_and_lower(program.graph, ineq_ids, name="con_ineq_val")
        ineq_kernel = compile_solver_kernel(ineq_ir, backend)

    native_runner: NativeSolverRunner | None = None
    if "alm_fg" in req_set:
        inner_solver = str(cfg.get("inner_solver", "lbfgs"))
        want_ncg = (
            backend == "llvm"
            and request.solver_name == "augmented_lagrangian"
            and inner_solver == "newton_cg"
            and not request.has_bounds
        )
        alm_built = build_alm_kernels_ir(
            program.graph,
            f_id,
            eq_ids,
            ineq_ids,
            x_ids,
            extra_ids,
            layout.dtype,
            need_hvp=want_ncg,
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
