from __future__ import annotations

from dataclasses import dataclass

from ...exceptions import VectroShapeError
from ..ir.tensor_ir import ScalarOp, TensorGraph
from ._graph_ops import GraphEmitter
from .vjp import VJPResult, vjp_graph


@dataclass(frozen=True)
class ImplicitVJPGraphs:
    adjoint_x: VJPResult
    neg_adjoint_theta: VJPResult


def implicit_vjp_graphs(
    optimality_graph: TensorGraph,
    opt_out_id: int,
    x_node_ids: tuple[int, ...],
    theta_node_ids: tuple[int, ...],
) -> ImplicitVJPGraphs:
    if not x_node_ids:
        raise VectroShapeError("implicit_vjp_graphs requires non-empty x_node_ids")
    if not theta_node_ids:
        raise VectroShapeError("implicit_vjp_graphs requires non-empty theta_node_ids")

    adjoint_x = vjp_graph(optimality_graph, (opt_out_id,), x_node_ids)
    raw_theta = vjp_graph(optimality_graph, (opt_out_id,), theta_node_ids)
    em = GraphEmitter(raw_theta.graph)
    neg_grad_ids = tuple(em.elem(ScalarOp.NEG, (gid,)) for gid in raw_theta.grad_output_ids)
    neg_adjoint_theta = VJPResult(
        graph=raw_theta.graph,
        output_ids=raw_theta.output_ids,
        cotangent_input_ids=raw_theta.cotangent_input_ids,
        grad_output_ids=neg_grad_ids,
    )
    return ImplicitVJPGraphs(adjoint_x=adjoint_x, neg_adjoint_theta=neg_adjoint_theta)


__all__ = ["ImplicitVJPGraphs", "implicit_vjp_graphs"]
