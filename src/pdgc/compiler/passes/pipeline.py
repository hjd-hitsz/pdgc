from __future__ import annotations

from collections.abc import Sequence

from ..ir.kernel_ir import KernelIR
from ..ir.tensor_ir import TensorGraph
from ._custom_ad_inline import inline_custom_ad_graph
from .cluster import fuse_cond_regions
from .cse_dce import eliminate_cse_dce
from .lower import lower_to_kernel_ir
from .simplify import simplify_graph


def optimize_graph(
    graph: TensorGraph,
    output_ids: Sequence[int],
) -> tuple[TensorGraph, tuple[int, ...]]:
    graph, output_ids = inline_custom_ad_graph(graph, output_ids)
    cur_g, cur_o = eliminate_cse_dce(graph, output_ids)
    for _ in range(4):
        g_simp, o_simp = simplify_graph(cur_g, cur_o)
        g_next, o_next = eliminate_cse_dce(g_simp, o_simp)
        if len(g_next.nodes) == len(cur_g.nodes) and g_next.nodes == cur_g.nodes:
            cur_g, cur_o = g_next, o_next
            break
        cur_g, cur_o = g_next, o_next
    g_fused, o_fused = fuse_cond_regions(cur_g, cur_o)
    return eliminate_cse_dce(g_fused, o_fused)


def optimize_and_lower(
    graph: TensorGraph,
    output_ids: Sequence[int],
    name: str = "kernel",
) -> KernelIR:
    opt_graph, opt_outs = optimize_graph(graph, output_ids)
    return lower_to_kernel_ir(opt_graph, opt_outs, name=name)


__all__ = ["optimize_graph", "optimize_and_lower"]
