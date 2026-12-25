from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import pdgc as pg


@dataclass(frozen=True)
class BatchedCBFScenario:
    P: np.ndarray
    q: np.ndarray
    A: np.ndarray
    l: np.ndarray
    u: np.ndarray
    lx: np.ndarray
    ux: np.ndarray
    u_nom: np.ndarray


def build_batched_cbf_scenario(
    batch_size: int,
    *,
    num_controls: int = 4,
    num_barriers: int = 6,
    u_max: float = 2.0,
    seed: int = 123,
) -> BatchedCBFScenario:
    if batch_size < 0:
        raise ValueError("batch_size must be >= 0")
    if num_controls < 1 or num_barriers < 0:
        raise ValueError("num_controls must be >= 1 and num_barriers >= 0")

    n, m = num_controls, num_barriers
    if batch_size == 0:
        return BatchedCBFScenario(
            P=np.empty((0, n, n), dtype=np.float64),
            q=np.empty((0, n), dtype=np.float64),
            A=np.empty((0, m, n), dtype=np.float64),
            l=np.empty((0, m), dtype=np.float64),
            u=np.empty((0, m), dtype=np.float64),
            lx=np.empty((0, n), dtype=np.float64),
            ux=np.empty((0, n), dtype=np.float64),
            u_nom=np.empty((0, n), dtype=np.float64),
        )

    rng = np.random.default_rng(seed + batch_size)
    factors = rng.normal(scale=0.15, size=(batch_size, n, n))
    P = np.einsum("bik,bjk->bij", factors, factors) + np.eye(n, dtype=np.float64)[None, :, :]
    u_nom = rng.uniform(-1.8, 1.8, size=(batch_size, n)).astype(np.float64)
    q = -np.einsum("bij,bj->bi", P, u_nom)

    raw_a = rng.normal(size=(batch_size, m, n))
    norms = np.linalg.norm(raw_a, axis=2, keepdims=True)
    A = (raw_a / np.maximum(norms, 1e-8)).astype(np.float64)
    u_safe = rng.uniform(-0.35, 0.35, size=(batch_size, n)).astype(np.float64)
    margin = rng.uniform(0.08, 0.55, size=(batch_size, m)).astype(np.float64)
    u_bnd = np.einsum("bmj,bj->bm", A, u_safe) + margin
    l_bnd = np.full((batch_size, m), -np.inf, dtype=np.float64)
    lx = np.full((batch_size, n), -u_max, dtype=np.float64)
    ux = np.full((batch_size, n), u_max, dtype=np.float64)
    return BatchedCBFScenario(
        P=np.ascontiguousarray(P, dtype=np.float64),
        q=np.ascontiguousarray(q, dtype=np.float64),
        A=np.ascontiguousarray(A, dtype=np.float64),
        l=l_bnd,
        u=np.ascontiguousarray(u_bnd, dtype=np.float64),
        lx=lx,
        ux=ux,
        u_nom=u_nom,
    )


def make_batched_cbf_solver(
    *,
    num_controls: int = 4,
    num_barriers: int = 6,
    eps_abs: float = 1e-8,
    eps_rel: float = 1e-8,
    max_outer: int = 60,
    max_inner: int = 40,
) -> pg.BatchedQP:
    return pg.BatchedQP(
        num_controls,
        num_barriers,
        eps_abs=eps_abs,
        eps_rel=eps_rel,
        max_outer=max_outer,
        max_inner=max_inner,
    )


def solve_batched_cbf_scenario(
    solver: pg.BatchedQP,
    scenario: BatchedCBFScenario,
    *,
    warm_start: pg.QPWarmStart | None = None,
) -> pg.BatchedQPResult:
    return solver.solve(
        scenario.P,
        scenario.q,
        scenario.A,
        scenario.l,
        scenario.u,
        scenario.lx,
        scenario.ux,
        warm_start=warm_start,
    )


__all__ = [
    "BatchedCBFScenario",
    "build_batched_cbf_scenario",
    "make_batched_cbf_solver",
    "solve_batched_cbf_scenario",
]
