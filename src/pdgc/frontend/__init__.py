from __future__ import annotations

from .api import (
    CompiledFunction,
    grad,
    hessian,
    hvp,
    jacfwd,
    jacrev,
    jit,
    jvp,
    value_and_grad,
    vjp,
)
from .graph_builder import GraphBuilder, TracedArray
from .ops.control_flow import cond
from .ops.custom import custom_op
from .ops.custom_ad import custom_jvp, custom_vjp, stop_gradient
from .ops.indexing import logsumexp, scatter_add, scatter_add_2d
from .ops.linalg import trsm
from .ops.qp_diff import QPDiffStats, qp_diff_stats, qp_solve, qp_solve_sparse
from .ops.scan import scan
from .ops.vmap import VMapFunction, vmap
from .tracer.dim_inference import DimInference
from .tracer.trace import trace_function

__all__ = [
    "GraphBuilder",
    "TracedArray",
    "DimInference",
    "trace_function",
    "CompiledFunction",
    "jit",
    "grad",
    "value_and_grad",
    "vjp",
    "jvp",
    "hvp",
    "hessian",
    "jacrev",
    "jacfwd",
    "cond",
    "scatter_add",
    "scatter_add_2d",
    "custom_op",
    "custom_vjp",
    "custom_jvp",
    "stop_gradient",
    "trsm",
    "QPDiffStats",
    "qp_diff_stats",
    "qp_solve",
    "qp_solve_sparse",
    "logsumexp",
    "scan",
    "VMapFunction",
    "vmap",
]
