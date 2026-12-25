from __future__ import annotations

from ._solver_alm import (
    alm_lbfgs_workspace_bytes,
    alm_newton_cg_workspace_bytes,
    alm_workspace_bytes,
    emit_alm_lbfgs_module,
    emit_alm_module,
    emit_alm_newton_cg_module,
)
from ._solver_batched_newton import batched_newton_workspace_bytes, emit_batched_newton_module
from ._solver_bfgs import (
    batched_bfgs_workspace_bytes,
    bfgs_workspace_bytes,
    emit_batched_bfgs_module,
    emit_bfgs_module,
)
from ._solver_dense_newton import dense_newton_workspace_bytes, emit_dense_newton_module
from ._solver_lbfgs import emit_lbfgs_module, lbfgs_workspace_bytes
from ._solver_lm import (
    emit_lm_dense_module,
    emit_lm_sparse_module,
    lm_dense_workspace_bytes,
    lm_sparse_workspace_bytes,
)
from ._solver_newton_cg import (
    emit_newton_cg_module,
    emit_trust_region_newton_cg_module,
    newton_cg_workspace_bytes,
    trust_region_newton_cg_workspace_bytes,
)

__all__ = [
    "lbfgs_workspace_bytes",
    "bfgs_workspace_bytes",
    "batched_bfgs_workspace_bytes",
    "dense_newton_workspace_bytes",
    "lm_sparse_workspace_bytes",
    "lm_dense_workspace_bytes",
    "alm_lbfgs_workspace_bytes",
    "alm_newton_cg_workspace_bytes",
    "alm_workspace_bytes",
    "newton_cg_workspace_bytes",
    "trust_region_newton_cg_workspace_bytes",
    "batched_newton_workspace_bytes",
    "emit_lbfgs_module",
    "emit_bfgs_module",
    "emit_batched_bfgs_module",
    "emit_dense_newton_module",
    "emit_lm_sparse_module",
    "emit_lm_dense_module",
    "emit_newton_cg_module",
    "emit_trust_region_newton_cg_module",
    "emit_batched_newton_module",
    "emit_alm_module",
    "emit_alm_lbfgs_module",
    "emit_alm_newton_cg_module",
]
