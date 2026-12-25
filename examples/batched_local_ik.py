from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

import vectro as vt


@dataclass(frozen=True)
class BatchedIKScenario:
    q_init: np.ndarray
    target_pose: np.ndarray
    q_nom: np.ndarray
    link_lengths: np.ndarray


def forward_kinematics_4d(q: Any, link_lengths: Any) -> Any:
    a1 = q[:, 0]
    a2 = a1 + q[:, 1]
    a3 = a2 + q[:, 2]
    a4 = a3 + q[:, 3]
    px = (
        link_lengths[0] * np.cos(a1)
        + link_lengths[1] * np.cos(a2)
        + link_lengths[2] * np.cos(a3)
        + link_lengths[3] * np.cos(a4)
    )
    py = (
        link_lengths[0] * np.sin(a1)
        + link_lengths[1] * np.sin(a2)
        + link_lengths[2] * np.sin(a3)
        + link_lengths[3] * np.sin(a4)
    )
    return np.stack([px, py, a4], axis=1)


def build_batched_ik_scenario(batch_size: int, *, seed: int = 123) -> BatchedIKScenario:
    link_lengths = np.array([1.0, 0.85, 0.7, 0.55], dtype=np.float64)
    if batch_size == 0:
        return BatchedIKScenario(
            q_init=np.empty((0, 4), dtype=np.float64),
            target_pose=np.empty((0, 3), dtype=np.float64),
            q_nom=np.empty((0, 4), dtype=np.float64),
            link_lengths=link_lengths,
        )
    rng = np.random.default_rng(seed)
    q_true = rng.uniform(-0.8, 0.8, size=(batch_size, 4))
    target_pose = np.asarray(forward_kinematics_4d(q_true, link_lengths), dtype=np.float64)
    q_init = q_true + rng.normal(scale=0.18, size=(batch_size, 4))
    q_nom = np.zeros((batch_size, 4), dtype=np.float64)
    return BatchedIKScenario(
        q_init=q_init.astype(np.float64),
        target_pose=target_pose,
        q_nom=q_nom,
        link_lengths=link_lengths,
    )


def batched_ik_objective(
    q: Any,
    target_pose: Any,
    q_nom: Any,
    link_lengths: Any,
) -> Any:
    fk = forward_kinematics_4d(q, link_lengths)
    pos_err = fk[:, :2] - target_pose[:, :2]
    ang_err = fk[:, 2] - target_pose[:, 2]
    reg_err = q - q_nom
    return (
        0.5 * np.sum(pos_err * pos_err, axis=1)
        + 0.25 * (1.0 - np.cos(ang_err))
        + 0.005 * np.sum(reg_err * reg_err, axis=1)
    )


def make_batched_newton_ik_solver(
    *,
    max_iter: int = 80,
    tol: float = 1e-6,
    backend: str = "llvm",
) -> vt.BatchedNewton:
    dyn = {0: {0: "B"}, 1: {0: "B"}, 2: {0: "B"}}
    opts = vt.SolverOptions(max_iter=max_iter, tol=tol, gtol=tol, backend=backend)
    return vt.BatchedNewton(
        batched_ik_objective,
        dynamic_axes=dyn,
        options=opts,
    )


def make_batched_bfgs_ik_solver(
    *,
    max_iter: int = 120,
    tol: float = 1e-6,
    backend: str = "llvm",
) -> vt.BatchedBFGS:
    dyn = {0: {0: "B"}, 1: {0: "B"}, 2: {0: "B"}}
    opts = vt.SolverOptions(max_iter=max_iter, tol=tol, gtol=tol, backend=backend)
    return vt.BatchedBFGS(
        batched_ik_objective,
        dynamic_axes=dyn,
        options=opts,
    )


def solve_batched_ik_scenario(
    solver: vt.BatchedNewton | vt.BatchedBFGS,
    scenario: BatchedIKScenario,
) -> vt.SolverResult:
    return solver.run(
        scenario.q_init,
        scenario.target_pose,
        scenario.q_nom,
        scenario.link_lengths,
    )


__all__ = [
    "BatchedIKScenario",
    "forward_kinematics_4d",
    "build_batched_ik_scenario",
    "batched_ik_objective",
    "make_batched_newton_ik_solver",
    "make_batched_bfgs_ik_solver",
    "solve_batched_ik_scenario",
]
