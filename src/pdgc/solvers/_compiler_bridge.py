from __future__ import annotations

import numpy as np

from ..compiler.autodiff import (
    hvp_graph,
    jacfwd_graph,
    jvp_graph,
    value_and_grad_graph,
    vjp_graph,
)
from ..compiler.autodiff._graph_ops import GraphEmitter
from ..compiler.autodiff._shape_ops import clone_tensor_graph
from ..compiler.ir.kernel_ir import KernelIR
from ..compiler.ir.tensor_ir import TensorOp, TracedProgram
from ..compiler.passes import optimize_and_lower
from ..compiler.passes.sparse_pattern import (
    RetractSpec,
    build_sparse_cost_kernel_ir,
    build_sparse_gn_kernel_ir,
    discover_sparse_gn_structure,
)
from ..compiler.runtime.abi import CompiledKernel, OracleBundle
from ..exceptions import PDGCCompileError, PDGCShapeError
from ..frontend.tracer.trace import trace_function
from ..typing.pytree import tree_flatten, tree_unflatten
from ..typing.shapes import HybridShape, SymDim
from ._bridge_constrained import compile_constrained, resolved_bundle_layout
from ._bridge_graphs import (
    build_fgh_kernel_ir,
    build_gn_kernel_ir,
    build_jacobian_kernel_ir,
    build_trace_dynamic_axes,
    compile_solver_kernel,
    has_python_custom_op,
    reindex_graph_inputs,
)
from ._cuda_runners import (
    build_cuda_batched_bfgs_runner,
    build_cuda_batched_newton_runner,
)
from ._native_extra_runners import (
    build_native_batched_bfgs_runner,
    build_native_bfgs_runner,
    build_native_dense_newton_runner,
    build_native_tr_ncg_runner,
)
from ._native_lm_runner import build_native_lm_dense_runner, build_native_lm_sparse_runner
from ._native_runners import (
    build_native_batched_newton_runner,
    build_native_lbfgs_runner,
    build_native_newton_cg_runner,
)
from .protocol import CompiledOracle, NativeSolverRunner, OracleCompileRequest


def _compile_unconstrained(
    request: OracleCompileRequest,
    program: TracedProgram,
) -> CompiledOracle:
    req_set = set(request.required_oracles)
    backend, cfg = request.options.backend, request.solver_config
    layout, sym_dims, param_specs, _, x_ids, extra_ids = resolved_bundle_layout(request, program)
    if len(program.output_ids) != 1:
        raise PDGCShapeError(
            f"Scalar objective for {request.solver_name} must have 1 output leaf, "
            f"got {len(program.output_ids)}"
        )
    f_id = program.output_ids[0]
    f_kernel = fg_kernel = hvp_kernel = None
    fg_ir = hvp_ir = None

    if "f" in req_set:
        f_ir = optimize_and_lower(program.graph, (f_id,), name=f"{request.solver_name}_f")
        f_kernel = compile_solver_kernel(f_ir, backend)
    if "fg" in req_set:
        vg = value_and_grad_graph(program.graph, f_id, x_ids)
        fg_ir = optimize_and_lower(
            vg.graph, (vg.value_id, *vg.grad_ids), name=f"{request.solver_name}_fg"
        )
        fg_kernel = compile_solver_kernel(fg_ir, backend)
    if "hvp" in req_set:
        hres = hvp_graph(program.graph, f_id, x_ids)
        hvp_re = reindex_graph_inputs(hres.graph, (*x_ids, *hres.tangent_input_ids, *extra_ids))
        hvp_ir = optimize_and_lower(hvp_re, hres.hvp_ids, name=f"{request.solver_name}_hvp")
        hvp_kernel = compile_solver_kernel(hvp_ir, backend)

    native_runner: NativeSolverRunner | None = None
    if backend == "llvm":
        sname = request.solver_name
        use_wolfe = str(cfg.get("line_search", "wolfe")) == "wolfe" and not request.has_bounds
        if sname in ("lbfgs", "lbfgsb") and fg_ir is not None and not has_python_custom_op(fg_ir):
            native_runner = build_native_lbfgs_runner(
                fg_ir,
                layout,
                history_size=int(cfg.get("history_size", 10)),
                has_bounds=request.has_bounds,
                use_strong_wolfe=use_wolfe,
            )
        elif sname == "bfgs" and fg_ir is not None and not has_python_custom_op(fg_ir):
            native_runner = build_native_bfgs_runner(
                fg_ir, layout, has_bounds=request.has_bounds, use_strong_wolfe=use_wolfe
            )
        elif sname == "dense_newton" and not request.has_bounds:
            fgh_ir = build_fgh_kernel_ir(program.graph, f_id, x_ids, name="dense_newton_fgh")
            if fgh_ir is not None and not has_python_custom_op(fgh_ir):
                native_runner = build_native_dense_newton_runner(
                    fgh_ir, layout, init_reg=float(cfg.get("init_reg", 1e-8))
                )
        elif (
            sname in ("newton_cg", "trust_region_newton_cg")
            and not request.has_bounds
            and fg_ir is not None
            and hvp_ir is not None
            and not has_python_custom_op(fg_ir)
            and not has_python_custom_op(hvp_ir)
            and set(hvp_ir.sym_dims) <= set(fg_ir.sym_dims)
        ):
            if sname == "newton_cg":
                native_runner = build_native_newton_cg_runner(
                    fg_ir, hvp_ir, layout, cg_max_iter=cfg.get("cg_max_iter")
                )
            else:
                native_runner = build_native_tr_ncg_runner(
                    fg_ir,
                    hvp_ir,
                    layout,
                    init_radius=float(cfg.get("init_radius", 1.0)),
                    max_radius=float(cfg.get("max_radius", 1e3)),
                    min_radius=float(cfg.get("min_radius", 1e-12)),
                    eta=float(cfg.get("eta", 1e-4)),
                    cg_max_iter=cfg.get("cg_max_iter"),
                )

    bundle = OracleBundle(
        flat_layout=layout,
        sym_dims=sym_dims,
        param_specs=param_specs,
        backend=backend,
        f_kernel=f_kernel,
        fg_kernel=fg_kernel,
        hvp_kernel=hvp_kernel,
    )
    return CompiledOracle(bundle=bundle, native_runner=native_runner)


def _compile_batched(
    request: OracleCompileRequest,
    program: TracedProgram,
) -> CompiledOracle:
    req_set = set(request.required_oracles)
    backend, cfg = request.options.backend, request.solver_config
    layout, sym_dims, param_specs, x_specs, x_ids, _ = resolved_bundle_layout(request, program)
    if len(program.output_ids) != 1:
        raise PDGCShapeError(
            f"Batched objective for {request.solver_name} must have 1 output leaf, "
            f"got {len(program.output_ids)}"
        )
    f_id = program.output_ids[0]
    f_kernel: CompiledKernel | None = None
    fg_kernel: CompiledKernel | None = None
    fg_ir: KernelIR | None = None

    cloned = clone_tensor_graph(program.graph)
    em = GraphEmitter(cloned)
    loss_id = em.reduce(TensorOp.BATCH_REDUCE_SUM, f_id, (0,), keepdims=False)
    vg = value_and_grad_graph(cloned, loss_id, x_ids)
    if backend == "cuda":
        if request.has_bounds:
            raise PDGCCompileError(
                f"{request.solver_name} with bounds is not supported on CUDA backend"
            )
        single_cuda_x = (
            len(x_specs) == 1
            and len(x_specs[0].shape.batch_dims) == 1
            and isinstance(x_specs[0].shape.batch_dims[0], SymDim)
            and x_specs[0].shape.inner_size > 0
            and program.graph.nodes[f_id].shape.inner_size == 1
        )
        if not single_cuda_x:
            raise PDGCCompileError(
                f"{request.solver_name} on CUDA backend requires a single batched decision "
                "array with positive static inner size and scalar per-batch objective"
            )
        batch_dim = x_specs[0].shape.batch_dims[0]
        assert isinstance(batch_dim, SymDim)
        local_dim = x_specs[0].shape.inner_size
        if request.solver_name == "batched_bfgs":
            fg_ir = optimize_and_lower(
                vg.graph, (f_id, *vg.grad_ids), name=f"{request.solver_name}_fg"
            )
            if has_python_custom_op(fg_ir):
                raise PDGCCompileError("Python custom_op is not supported on CUDA backend")
            if batch_dim not in fg_ir.sym_dims:
                raise PDGCCompileError(
                    f"batched_bfgs on CUDA backend requires dynamic batch dim {batch_dim.name!r} "
                    "in lowered kernel IR"
                )
            native_runner = build_cuda_batched_bfgs_runner(fg_ir, batch_dim, local_dim, layout)
            bundle = OracleBundle(
                flat_layout=layout,
                sym_dims=sym_dims,
                param_specs=param_specs,
                backend=backend,
            )
            return CompiledOracle(bundle=bundle, native_runner=native_runner)
        jf = jacfwd_graph(vg.graph, vg.grad_ids[0], (x_ids[0],))
        jem = GraphEmitter(jf.graph)
        g_flat = jem.reshape_inner(vg.grad_ids[0], HybridShape((batch_dim, local_dim)))
        h_flat = jem.reshape_inner(
            jf.jac_ids[0], HybridShape((batch_dim, local_dim, local_dim))
        )
        fgh_ir = optimize_and_lower(jf.graph, (f_id, g_flat, h_flat), name="batched_newton_fgh")
        if has_python_custom_op(fgh_ir):
            raise PDGCCompileError("Python custom_op is not supported on CUDA backend")
        if batch_dim not in fgh_ir.sym_dims:
            raise PDGCCompileError(
                f"batched_newton on CUDA backend requires dynamic batch dim {batch_dim.name!r} "
                "in lowered kernel IR"
            )
        native_runner = build_cuda_batched_newton_runner(
            fgh_ir,
            batch_dim,
            local_dim,
            layout,
            init_reg=float(cfg.get("init_reg", 1e-8)),
        )
        bundle = OracleBundle(
            flat_layout=layout,
            sym_dims=sym_dims,
            param_specs=param_specs,
            backend=backend,
        )
        return CompiledOracle(bundle=bundle, native_runner=native_runner)

    if "f" in req_set:
        f_ir = optimize_and_lower(program.graph, (f_id,), name=f"{request.solver_name}_f")
        f_kernel = compile_solver_kernel(f_ir, backend)

    if "fg" in req_set:
        fg_ir = optimize_and_lower(vg.graph, (f_id, *vg.grad_ids), name=f"{request.solver_name}_fg")
        fg_kernel = compile_solver_kernel(fg_ir, backend)

    native_runner: NativeSolverRunner | None = None
    single_batched_x = (
        backend == "llvm"
        and not request.has_bounds
        and len(x_specs) == 1
        and len(x_specs[0].shape.batch_dims) == 1
        and isinstance(x_specs[0].shape.batch_dims[0], SymDim)
        and x_specs[0].shape.inner_size > 0
        and program.graph.nodes[f_id].shape.inner_size == 1
    )
    if single_batched_x:
        batch_dim = x_specs[0].shape.batch_dims[0]
        assert isinstance(batch_dim, SymDim)
        local_dim = x_specs[0].shape.inner_size
        if (
            request.solver_name == "batched_bfgs"
            and fg_ir is not None
            and not has_python_custom_op(fg_ir)
            and batch_dim in fg_ir.sym_dims
        ):
            native_runner = build_native_batched_bfgs_runner(fg_ir, batch_dim, local_dim, layout)
        elif request.solver_name == "batched_newton":
            jf = jacfwd_graph(vg.graph, vg.grad_ids[0], (x_ids[0],))
            jem = GraphEmitter(jf.graph)
            g_flat = jem.reshape_inner(vg.grad_ids[0], HybridShape((batch_dim, local_dim)))
            h_flat = jem.reshape_inner(
                jf.jac_ids[0], HybridShape((batch_dim, local_dim, local_dim))
            )
            fgh_ir = optimize_and_lower(jf.graph, (f_id, g_flat, h_flat), name="batched_newton_fgh")
            if not has_python_custom_op(fgh_ir) and batch_dim in fgh_ir.sym_dims:
                native_runner = build_native_batched_newton_runner(
                    fgh_ir,
                    batch_dim,
                    local_dim,
                    layout,
                    init_reg=float(cfg.get("init_reg", 1e-8)),
                )

    bundle = OracleBundle(
        flat_layout=layout,
        sym_dims=sym_dims,
        param_specs=param_specs,
        backend=backend,
        f_kernel=f_kernel,
        fg_kernel=fg_kernel,
    )
    return CompiledOracle(bundle=bundle, native_runner=native_runner)


def _compile_least_squares(
    request: OracleCompileRequest,
    program: TracedProgram,
) -> CompiledOracle:
    req_set = set(request.required_oracles)
    backend, cfg = request.options.backend, request.solver_config
    layout, sym_dims, param_specs, _, x_ids, extra_ids = resolved_bundle_layout(request, program)
    r_ids = program.output_ids
    lin_name = str(cfg.get("linear_solver", "dense"))
    solver_mode = 0 if request.solver_name == "levenberg_marquardt" else 1
    use_diag_damp = solver_mode == 0 and str(cfg.get("damping", "diagonal")) == "diagonal"
    damping_mode = 1 if use_diag_damp else 0
    tau = float(cfg.get("tau", 1e-3)) if solver_mode == 0 else float(cfg.get("damping", 1e-8))
    max_inner = int(cfg.get("max_inner_steps", 20))

    native_runner: NativeSolverRunner | None = None
    r_ir: KernelIR | None = None
    gn_ir: KernelIR | None = None

    if backend == "llvm" and not request.has_bounds and lin_name != "custom":
        retract_fn = cfg.get("retract_fn")
        raw_td = cfg.get("tangent_dim")
        leaf_tdims: tuple[int, ...] | None = None
        if retract_fn is not None:
            if raw_td is None:
                leaf_tdims = tuple(blk.shape.inner_size for blk in layout.blocks)
            elif isinstance(raw_td, int):
                if len(layout.blocks) != 1:
                    raise ValueError("tangent_dim must match number of decision leaves")
                leaf_tdims = (int(raw_td),)
            else:
                leaf_tdims = tuple(int(t) for t in raw_td)
                if len(leaf_tdims) != len(layout.blocks):
                    raise ValueError("tangent_dim length must match decision leaves")
        plan = discover_sparse_gn_structure(
            program.graph, r_ids, len(layout.blocks), leaf_tangent_dims=leaf_tdims
        )
        if plan is not None:
            retract_spec: RetractSpec | None = None
            retract_ir: KernelIR | None = None
            if retract_fn is not None:
                assert leaf_tdims is not None
                s_leaves, treedef = tree_flatten(request.sample_params)
                s_arrs = tuple(np.asarray(lf) for lf in s_leaves)
                d_arrs = tuple(
                    np.zeros((arr.shape[0], td), dtype=arr.dtype)
                    for arr, td in zip(s_arrs, leaf_tdims)
                )
                n_lf = len(s_arrs)

                def _flat_retract(*flat_args: object) -> object:
                    xs_in = tree_unflatten(treedef, list(flat_args[:n_lf]))
                    ds_in = tree_unflatten(treedef, list(flat_args[n_lf:]))
                    return retract_fn(xs_in, ds_in)

                r_dyn: dict[int | str, dict[int, SymDim]] = {}
                for lf_i, v_sym in enumerate(plan.leaf_vertex_dims):
                    r_dyn[lf_i] = {0: v_sym}
                    r_dyn[n_lf + lf_i] = {0: v_sym}
                r_prog = trace_function(
                    _flat_retract,
                    (*s_arrs, *d_arrs),
                    argnums=tuple(range(2 * n_lf)),
                    dynamic_axes=r_dyn,
                )
                retract_ir = optimize_and_lower(
                    r_prog.graph, r_prog.output_ids, name=f"{request.solver_name}_retract"
                )
                retract_spec = RetractSpec(retract_fn, trace_function, s_arrs, leaf_tdims, treedef)
            try:
                sp_gn_ir = build_sparse_gn_kernel_ir(
                    plan, name=f"{request.solver_name}_sp_gn", retract_spec=retract_spec
                )
                sp_cost_ir = build_sparse_cost_kernel_ir(plan, name=f"{request.solver_name}_sp_c")
            except PDGCCompileError:
                sp_gn_ir = sp_cost_ir = None
            retract_ok = retract_ir is None or (
                sp_gn_ir is not None
                and not has_python_custom_op(retract_ir)
                and set(retract_ir.sym_dims) <= set(sp_gn_ir.sym_dims)
            )
            if (
                sp_gn_ir is not None
                and sp_cost_ir is not None
                and not has_python_custom_op(sp_gn_ir)
                and not has_python_custom_op(sp_cost_ir)
                and retract_ok
                and len(sp_cost_ir.inputs) == len(plan.orig_inputs)
                and set(sp_cost_ir.sym_dims) <= set(sp_gn_ir.sym_dims)
            ):
                native_runner = build_native_lm_sparse_runner(
                    plan,
                    sp_gn_ir,
                    sp_cost_ir,
                    layout,
                    solver_mode=solver_mode,
                    lin_mode=1 if lin_name == "cg" else 0,
                    tau=tau,
                    damping_mode=damping_mode,
                    retract_ir=retract_ir,
                    max_inner_steps=max_inner,
                    cg_max_iter=cfg.get("cg_max_iter"),
                    cg_tol=float(cfg.get("cg_tol", 1e-6)),
                )
        elif len(layout.blocks) == 1 and layout.blocks[0].shape.is_static and len(r_ids) == 1:
            r_ir = optimize_and_lower(program.graph, r_ids, name=f"{request.solver_name}_r")
            gn_ir = build_gn_kernel_ir(program.graph, r_ids, x_ids, f"{request.solver_name}_gn")
            if (
                gn_ir is not None
                and not has_python_custom_op(gn_ir)
                and not has_python_custom_op(r_ir)
                and set(r_ir.sym_dims) <= set(gn_ir.sym_dims)
            ):
                native_runner = build_native_lm_dense_runner(
                    gn_ir, r_ir, layout, solver_mode=solver_mode, tau=tau, max_inner_steps=max_inner
                )

    r_kernel = rj_kernel = gn_kernel = jvp_kernel = vjp_kernel = None
    if native_runner is None:
        if "r" in req_set:
            if r_ir is None:
                r_ir = optimize_and_lower(program.graph, r_ids, name=f"{request.solver_name}_r")
            r_kernel = compile_solver_kernel(r_ir, backend)
        if "gn" in req_set:
            if gn_ir is None:
                gn_ir = build_gn_kernel_ir(program.graph, r_ids, x_ids, f"{request.solver_name}_gn")
            if gn_ir is not None:
                gn_kernel = compile_solver_kernel(gn_ir, backend)
        if "rj" in req_set and gn_kernel is None:
            rj_ir = build_jacobian_kernel_ir(
                program.graph, r_ids, x_ids, f"{request.solver_name}_rj"
            )
            if rj_ir is not None:
                rj_kernel = compile_solver_kernel(rj_ir, backend)
        need_mf = ("jvp" in req_set or "vjp" in req_set) or (
            gn_kernel is None and rj_kernel is None
        )
        if need_mf:
            jres = jvp_graph(program.graph, r_ids, x_ids)
            jvp_re = reindex_graph_inputs(jres.graph, (*x_ids, *jres.tangent_input_ids, *extra_ids))
            jvp_ir = optimize_and_lower(
                jvp_re, jres.tangent_output_ids, name=f"{request.solver_name}_jvp"
            )
            jvp_kernel = compile_solver_kernel(jvp_ir, backend)
            vres = vjp_graph(program.graph, r_ids, x_ids)
            vjp_re = reindex_graph_inputs(
                vres.graph, (*x_ids, *vres.cotangent_input_ids, *extra_ids)
            )
            vjp_ir = optimize_and_lower(
                vjp_re, vres.grad_output_ids, name=f"{request.solver_name}_vjp"
            )
            vjp_kernel = compile_solver_kernel(vjp_ir, backend)

    bundle = OracleBundle(
        flat_layout=layout,
        sym_dims=sym_dims,
        param_specs=param_specs,
        backend=backend,
        r_kernel=r_kernel,
        rj_kernel=rj_kernel,
        gn_kernel=gn_kernel,
        jvp_kernel=jvp_kernel,
        vjp_kernel=vjp_kernel,
    )
    return CompiledOracle(bundle=bundle, native_runner=native_runner)


class DefaultOracleCompiler:
    def __call__(self, request: OracleCompileRequest) -> CompiledOracle:
        if request.options.backend == "cuda" and request.solver_name not in (
            "batched_bfgs",
            "batched_newton",
        ):
            raise PDGCCompileError(
                f"Solver {request.solver_name!r} is not supported on CUDA backend; "
                "supported CUDA solvers are BatchedBFGS, BatchedNewton, and BatchedQP"
            )
        batch_zero = request.solver_name in ("batched_bfgs", "batched_newton")
        static_pos_set = set(request.static_argnums) | set(request.static_arg_positions)
        effective_static = tuple(sorted(static_pos_set))
        trace_dyn = build_trace_dynamic_axes(
            request.dynamic_axes,
            request.flat_layout.blocks,
            request.flat_layout.treedef,
            request.param_specs,
            request.sample_args,
            static_pos_set,
            batch_zero,
        )
        if request.solver_name in ("augmented_lagrangian", "sqp"):
            return compile_constrained(request, trace_dyn, effective_static)

        program = trace_function(
            request.fun,
            (request.sample_params, *request.sample_args),
            argnums=0,
            dynamic_axes=trace_dyn,
            static_argnums=effective_static,
            static_argnames=request.static_argnames,
        )
        if batch_zero:
            return _compile_batched(request, program)
        if request.solver_name in ("gauss_newton", "levenberg_marquardt"):
            return _compile_least_squares(request, program)
        return _compile_unconstrained(request, program)


__all__ = ["DefaultOracleCompiler"]
