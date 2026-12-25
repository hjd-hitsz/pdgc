from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any

from ..compiler.autodiff import (
    hessian_graph,
    hvp_graph,
    jacfwd_graph,
    jacrev_graph,
    jvp_graph,
    value_and_grad_graph,
    vjp_graph,
)
from ..compiler.ir.tensor_ir import GraphInputSpec
from ..compiler.passes import optimize_and_lower
from ..compiler.runtime.abi import CompiledKernel
from ..exceptions import VectroShapeError
from ..typing.pytree import PyTreeDef, tree_flatten, tree_unflatten
from ._api_core import (
    CompiledEntry,
    compile_kernel_for_backend,
    match_specs_and_dims,
    normalize_argnums_spec,
    normalize_static_args,
    split_call_inputs,
    unflatten_wrt_outputs,
    validate_tangent_trees,
)
from .tracer.trace import trace_function


def _has_aux_split(
    program: Any,
    has_aux: bool,
) -> tuple[int, tuple[int, ...], PyTreeDef | None]:
    if not has_aux:
        loss_id = program.output_ids[0] if program.output_ids else -1
        return loss_id, (), None
    td = program.out_treedef
    if td.kind != "tuple" or len(td.children) != 2:
        raise VectroShapeError("has_aux=True requires function output to be a 2-tuple")
    loss_td, aux_td = td.children
    if loss_td.num_leaves != 1:
        raise VectroShapeError(
            f"has_aux=True requires a single-leaf loss, got {loss_td.num_leaves} leaves"
        )
    return program.output_ids[0], program.output_ids[1:], aux_td


def compile_entry_for_mode(
    fn: Callable[..., Any],
    mode: str,
    primal_args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    argnums: tuple[int, ...],
    argnums_is_int: bool,
    dynamic_axes: Mapping[Any, Any] | None,
    static_argnums: tuple[int, ...],
    static_argnames: tuple[str, ...],
    backend: str,
    has_aux: bool = False,
) -> CompiledEntry:
    if has_aux and mode not in ("grad", "value_and_grad"):
        raise ValueError("has_aux=True is only supported for grad and value_and_grad")
    trace_argnums: tuple[int, ...] = () if mode == "jit" else argnums
    eff_dyn: dict[Any, Any] | None = None if dynamic_axes is None else dict(dynamic_axes)
    if mode == "hessian":
        params = list(inspect.signature(fn).parameters.values())
        pos_names = [
            p.name
            for p in params
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if eff_dyn is None:
            eff_dyn = {}
        for ap in argnums:
            pname = pos_names[ap] if ap < len(pos_names) else None
            if ap not in eff_dyn and (pname is None or pname not in eff_dyn):
                _, arg_td = tree_flatten(primal_args[ap])
                eff_dyn[ap] = tree_unflatten(arg_td, [{} for _ in range(arg_td.num_leaves)])
    program = trace_function(
        fn,
        primal_args,
        argnums=trace_argnums,
        dynamic_axes=eff_dyn,
        static_argnums=static_argnums,
        static_argnames=static_argnames,
        example_kwargs=kwargs if kwargs else None,
    )
    wrt_specs: list[GraphInputSpec] = []
    wrt_arg_trees: list[tuple[PyTreeDef, int]] = []
    if mode != "jit":
        for ap in argnums:
            ap_specs = [spec for spec in program.inputs if spec.argpos == ap]
            _, arg_td = tree_flatten(primal_args[ap])
            wrt_arg_trees.append((arg_td, len(ap_specs)))
            wrt_specs.extend(ap_specs)
    wrt_node_ids = tuple(spec.node_id for spec in wrt_specs)
    fn_label = getattr(fn, "__name__", "fn")
    loss_id, aux_ids, aux_td = _has_aux_split(program, has_aux)
    tangent_specs: tuple[GraphInputSpec, ...] = ()
    kernels: tuple[CompiledKernel, ...]

    if mode == "jit":
        kir = optimize_and_lower(program.graph, program.output_ids, name=f"jit_{fn_label}")
        kernels = (compile_kernel_for_backend(kir, backend),)
    elif mode == "grad":
        if not has_aux and len(program.output_ids) != 1:
            raise VectroShapeError(
                f"grad requires scalar single-leaf output, got {len(program.output_ids)} leaves"
            )
        vg = value_and_grad_graph(program.graph, loss_id, wrt_node_ids)
        outs = (*vg.grad_ids, *aux_ids) if has_aux else vg.grad_ids
        kir = optimize_and_lower(vg.graph, outs, name=f"grad_{fn_label}")
        kernels = (compile_kernel_for_backend(kir, backend),)
    elif mode == "value_and_grad":
        if not has_aux and len(program.output_ids) != 1:
            raise VectroShapeError(
                "value_and_grad requires scalar single-leaf output, "
                f"got {len(program.output_ids)} leaves"
            )
        vg = value_and_grad_graph(program.graph, loss_id, wrt_node_ids)
        outs = (
            (vg.value_id, *vg.grad_ids, *aux_ids)
            if has_aux
            else (vg.value_id, *vg.grad_ids)
        )
        kir = optimize_and_lower(vg.graph, outs, name=f"vg_{fn_label}")
        kernels = (compile_kernel_for_backend(kir, backend),)
    elif mode == "hvp":
        if len(program.output_ids) != 1:
            raise VectroShapeError(
                f"hvp requires scalar single-leaf output, got {len(program.output_ids)} leaves"
            )
        hres = hvp_graph(program.graph, program.output_ids[0], wrt_node_ids)
        kir = optimize_and_lower(hres.graph, hres.hvp_ids, name=f"hvp_{fn_label}")
        kernels = (compile_kernel_for_backend(kir, backend),)
        tangent_specs = tuple(wrt_specs)
    elif mode == "vjp":
        fwd_kir = optimize_and_lower(
            program.graph, program.output_ids, name=f"vjp_fwd_{fn_label}"
        )
        fwd_kernel = compile_kernel_for_backend(fwd_kir, backend)
        vres = vjp_graph(program.graph, program.output_ids, wrt_node_ids)
        bwd_kir = optimize_and_lower(
            vres.graph, vres.grad_output_ids, name=f"vjp_bwd_{fn_label}"
        )
        bwd_kernel = compile_kernel_for_backend(bwd_kir, backend)
        kernels = (fwd_kernel, bwd_kernel)
    elif mode == "jvp":
        jres = jvp_graph(program.graph, program.output_ids, wrt_node_ids)
        kir = optimize_and_lower(
            jres.graph,
            (*jres.output_ids, *jres.tangent_output_ids),
            name=f"jvp_{fn_label}",
        )
        kernels = (compile_kernel_for_backend(kir, backend),)
        tangent_specs = tuple(wrt_specs)
    elif mode in ("jacrev", "jacfwd"):
        jac_fn = jacrev_graph if mode == "jacrev" else jacfwd_graph
        built: list[CompiledKernel] = []
        for out_idx, oid in enumerate(program.output_ids):
            jres = jac_fn(program.graph, oid, wrt_node_ids)
            kir = optimize_and_lower(
                jres.graph, jres.jac_ids, name=f"{mode}_{fn_label}_{out_idx}"
            )
            built.append(compile_kernel_for_backend(kir, backend))
        kernels = tuple(built)
    elif mode == "hessian":
        if len(program.output_ids) != 1:
            raise VectroShapeError(
                f"hessian requires scalar single-leaf output, got {len(program.output_ids)} leaves"
            )
        hres = hessian_graph(program.graph, program.output_ids[0], wrt_node_ids)
        block_ids = tuple(bid for row in hres.hessian_ids for bid in row)
        kir = optimize_and_lower(hres.graph, block_ids, name=f"hessian_{fn_label}")
        kernels = (compile_kernel_for_backend(kir, backend),)
    else:
        raise ValueError(f"Unsupported transform mode: {mode!r}")

    cache_key: tuple[Any, ...] = (
        mode,
        argnums,
        argnums_is_int,
        has_aux,
        backend,
        program.signature_key,
    )
    return CompiledEntry(
        cache_key=cache_key,
        program=program,
        kernels=kernels,
        wrt_arg_trees=tuple(wrt_arg_trees),
        tangent_specs=tangent_specs,
        argnums_is_int=argnums_is_int,
        mode=mode,
        has_aux=has_aux,
        aux_treedef=aux_td if has_aux else None,
    )


__all__ = [
    "CompiledEntry",
    "normalize_argnums_spec",
    "normalize_static_args",
    "compile_kernel_for_backend",
    "split_call_inputs",
    "validate_tangent_trees",
    "match_specs_and_dims",
    "unflatten_wrt_outputs",
    "compile_entry_for_mode",
]
