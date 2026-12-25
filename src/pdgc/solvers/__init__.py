from __future__ import annotations

from ._compiler_bridge import DefaultOracleCompiler
from .base import Solver, SolverOptions, SolverResult, SolverState, SolverStatus
from .constrained import SQP, AugmentedLagrangian
from .least_squares import GaussNewton, LevenbergMarquardt
from .qp import (
    QP,
    BatchedQP,
    BatchedQPResult,
    ParametricQP,
    ParametricQPPlan,
    QPOptions,
    QPProblem,
    QPResult,
    QPStatus,
    QPWarmStart,
)
from .unconstrained import (
    BFGS,
    LBFGS,
    LBFGSB,
    BatchedBFGS,
    BatchedNewton,
    DenseNewton,
    NewtonCG,
    TrustRegionNewtonCG,
)

__all__ = [
    "SolverStatus",
    "SolverOptions",
    "SolverState",
    "SolverResult",
    "Solver",
    "DefaultOracleCompiler",
    "LBFGS",
    "LBFGSB",
    "BFGS",
    "BatchedBFGS",
    "DenseNewton",
    "BatchedNewton",
    "NewtonCG",
    "TrustRegionNewtonCG",
    "GaussNewton",
    "LevenbergMarquardt",
    "AugmentedLagrangian",
    "SQP",
    "QPStatus",
    "QPOptions",
    "QPWarmStart",
    "QPProblem",
    "QPResult",
    "BatchedQPResult",
    "QP",
    "ParametricQP",
    "ParametricQPPlan",
    "BatchedQP",
]
