from __future__ import annotations

from typing import Any

from ..exceptions import VectroCompileError, VectroShapeError
from ..typing.pytree import PyTreeDef, tree_unflatten
from ._api_core import CompiledEntry, unflatten_wrt_outputs


def _render_hessian(
    flat_outs: tuple[Any, ...],
    wrt_arg_trees: tuple[tuple[PyTreeDef, int], ...],
    argnums_is_int: bool,
) -> Any:
    counts = [count for _, count in wrt_arg_trees]
    tds = [td for td, _ in wrt_arg_trees]
    total = sum(counts)
    if len(flat_outs) != total * total:
        raise VectroShapeError(
            f"hessian kernel returned {len(flat_outs)} blocks, expected {total * total}"
        )
    offsets: list[int] = []
    acc = 0
    for count in counts:
        offsets.append(acc)
        acc += count
    blocks = [
        [flat_outs[i * total + j] for j in range(total)] for i in range(total)
    ]
    if argnums_is_int:
        td = tds[0]
        outer_leaves: list[Any] = []
        for ip in range(counts[0]):
            inner_leaves = [blocks[ip][offsets[0] + j] for j in range(counts[0])]
            outer_leaves.append(tree_unflatten(td, inner_leaves))
        return tree_unflatten(td, outer_leaves)
    outer_entries: list[Any] = []
    for p in range(len(counts)):
        leaves_for_p: list[Any] = []
        for ip in range(offsets[p], offsets[p] + counts[p]):
            arms: list[Any] = []
            for q in range(len(counts)):
                q_blocks = [
                    blocks[ip][offsets[q] + j] for j in range(counts[q])
                ]
                arms.append(tree_unflatten(tds[q], q_blocks))
            leaves_for_p.append(tuple(arms))
        outer_entries.append(tree_unflatten(tds[p], leaves_for_p))
    return tuple(outer_entries)


def render_single_kernel_output(entry: CompiledEntry, outs: tuple[Any, ...]) -> Any:
    mode = entry.mode
    if mode == "jit":
        return tree_unflatten(entry.program.out_treedef, outs)
    if mode == "grad":
        n_grads = sum(count for _, count in entry.wrt_arg_trees)
        grads = unflatten_wrt_outputs(
            outs[:n_grads], entry.wrt_arg_trees, entry.argnums_is_int
        )
        if entry.has_aux:
            if entry.aux_treedef is None:
                raise VectroCompileError("has_aux entry missing aux_treedef")
            aux = tree_unflatten(entry.aux_treedef, outs[n_grads:])
            return grads, aux
        return grads
    if mode == "value_and_grad":
        n_grads = sum(count for _, count in entry.wrt_arg_trees)
        if entry.has_aux:
            if entry.aux_treedef is None:
                raise VectroCompileError("has_aux entry missing aux_treedef")
            loss_td = entry.program.out_treedef.children[0]
            value = tree_unflatten(loss_td, (outs[0],))
            grads = unflatten_wrt_outputs(
                outs[1 : 1 + n_grads], entry.wrt_arg_trees, entry.argnums_is_int
            )
            aux = tree_unflatten(entry.aux_treedef, outs[1 + n_grads :])
            return (value, aux), grads
        value = tree_unflatten(entry.program.out_treedef, (outs[0],))
        grads = unflatten_wrt_outputs(
            outs[1:], entry.wrt_arg_trees, entry.argnums_is_int
        )
        return value, grads
    if mode == "hvp":
        return unflatten_wrt_outputs(outs, entry.wrt_arg_trees, entry.argnums_is_int)
    if mode == "hessian":
        return _render_hessian(outs, entry.wrt_arg_trees, entry.argnums_is_int)
    raise VectroCompileError(f"Unsupported single-kernel mode: {mode!r}")


__all__ = ["render_single_kernel_output"]
