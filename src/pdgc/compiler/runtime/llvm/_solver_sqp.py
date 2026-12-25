from __future__ import annotations

from ._solver_sqp_dense import emit_sqp_dense_module, sqp_dense_workspace_bytes
from ._solver_sqp_sparse import emit_sqp_sparse_module, sqp_sparse_workspace_bytes
from ._solver_sqp_sparse_ir import (
    SparseSQPConstraintPlan,
    build_sparse_sqp_con_jac_kernel_ir,
    build_sparse_sqp_val_kernel_ir,
    discover_sparse_sqp_constraints,
    extract_sparse_sos_residuals,
)
from ._solver_sqp_sparse_sym import SparseSQPTopology, analyze_sparse_sqp_topology

__all__ = [
    "SparseSQPConstraintPlan",
    "SparseSQPTopology",
    "extract_sparse_sos_residuals",
    "discover_sparse_sqp_constraints",
    "build_sparse_sqp_val_kernel_ir",
    "build_sparse_sqp_con_jac_kernel_ir",
    "analyze_sparse_sqp_topology",
    "sqp_dense_workspace_bytes",
    "emit_sqp_dense_module",
    "sqp_sparse_workspace_bytes",
    "emit_sqp_sparse_module",
]
