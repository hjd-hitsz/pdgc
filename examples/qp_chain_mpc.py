from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse as sp_sparse

import pdgc as pg
from examples.rk4_nonlinear_mpc import (
    BicycleMPCScenario,
    mpc_eq_constraints,
    mpc_objective,
)


@dataclass(frozen=True)
class ChainMPCScenario:
    init_vars: dict[str, np.ndarray]
    idx_t: np.ndarray
    f_mat: np.ndarray
    g_mat: np.ndarray
    c_vec: np.ndarray
    x_init: np.ndarray
    x_ref: np.ndarray
    stage_c: np.ndarray
    stage_d: np.ndarray
    stage_b: np.ndarray
    lb_x: np.ndarray
    ub_x: np.ndarray
    lb_u: np.ndarray
    ub_u: np.ndarray


def build_chain_mpc_scenario(
    horizon: int,
    *,
    dt: float = 0.1,
    wheelbase: float = 1.5,
    corridor_margin: float = 0.9,
) -> ChainMPCScenario:
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    tp1 = horizon + 1
    x_init = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    t_grid = np.linspace(0.0, 1.0, tp1)
    y_ref = 0.8 * np.sin(0.5 * np.pi * t_grid)
    vx_ref = 1.2 + 0.3 * np.sin(np.pi * t_grid)
    yaw_ref = np.arctan2(np.gradient(y_ref, dt), np.maximum(vx_ref, 0.5))
    x_ref = np.stack([1.2 * dt * np.arange(tp1), y_ref, yaw_ref, vx_ref], axis=1).astype(
        np.float64
    )
    u_ref = np.zeros((horizon, 2), dtype=np.float64)
    if horizon > 0:
        u_ref[:, 0] = np.clip((vx_ref[1:] - vx_ref[:-1]) / dt, -1.5, 1.5)
        dyaw = np.diff(yaw_ref) / dt
        u_ref[:, 1] = np.clip(np.arctan(dyaw * wheelbase / np.maximum(vx_ref[:-1], 0.5)), -0.4, 0.4)

    f_mat = np.zeros((horizon, 4, 4), dtype=np.float64)
    g_mat = np.zeros((horizon, 4, 2), dtype=np.float64)
    c_vec = np.zeros((horizon, 4), dtype=np.float64)
    for t in range(horizon):
        xr, ur = x_ref[t], u_ref[t]
        yaw, vel, steer = float(xr[2]), float(xr[3]), float(ur[1])
        cos_y, sin_y = float(np.cos(yaw)), float(np.sin(yaw))
        tan_s = float(np.tan(steer))
        sec2_s = 1.0 + tan_s * tan_s

        a_c = np.array(
            [
                [0.0, 0.0, -vel * sin_y, cos_y],
                [0.0, 0.0, vel * cos_y, sin_y],
                [0.0, 0.0, 0.0, tan_s / wheelbase],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        b_c = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, (vel / wheelbase) * sec2_s],
                [1.0, 0.0],
            ],
            dtype=np.float64,
        )
        f_nom = np.array(
            [vel * cos_y, vel * sin_y, (vel / wheelbase) * tan_s, float(ur[0])],
            dtype=np.float64,
        )
        f_mat[t] = np.eye(4, dtype=np.float64) + dt * a_c
        g_mat[t] = dt * b_c
        c_vec[t] = xr + dt * f_nom - f_mat[t] @ xr - g_mat[t] @ ur

    stage_c = np.zeros((horizon, 4), dtype=np.float64)
    stage_c[:, 1] = np.where(np.arange(horizon) % 2 == 0, 1.0, -1.0)
    stage_d = np.zeros((horizon, 2), dtype=np.float64)
    stage_d[:, 1] = 0.25
    stage_b = np.sum(stage_c * x_ref[:-1], axis=1) + corridor_margin

    init_x = x_ref.copy()
    init_x[0] = x_init
    return ChainMPCScenario(
        init_vars={"X": init_x, "U": np.zeros((horizon, 2), dtype=np.float64)},
        idx_t=np.arange(horizon, dtype=np.int32),
        f_mat=f_mat,
        g_mat=g_mat,
        c_vec=c_vec,
        x_init=x_init,
        x_ref=x_ref,
        stage_c=stage_c,
        stage_d=stage_d,
        stage_b=stage_b,
        lb_x=np.array([-50.0, -20.0, -np.pi, -2.0], dtype=np.float64),
        ub_x=np.array([50.0, 20.0, np.pi, 6.0], dtype=np.float64),
        lb_u=np.array([-2.5, -0.6], dtype=np.float64),
        ub_u=np.array([2.5, 0.6], dtype=np.float64),
    )


def chain_mpc_objective(
    vars_dict: dict[str, Any],
    idx_t: Any,
    f_mat: Any,
    g_mat: Any,
    c_vec: Any,
    x_init: Any,
    x_ref: Any,
    stage_c: Any,
    stage_d: Any,
    stage_b: Any,
) -> Any:
    states, ctrls = vars_dict["X"], vars_dict["U"]
    w_state = np.array([2.0, 4.0, 1.5, 1.0], dtype=np.float64)
    w_term = np.array([8.0, 10.0, 4.0, 2.0], dtype=np.float64)
    w_ctrl = np.array([0.2, 0.8], dtype=np.float64)
    stage_err = states - x_ref
    term_err = states[-1] - x_ref[-1]
    return (
        0.5 * np.sum(w_state * stage_err * stage_err)
        + 0.5 * np.sum(w_term * term_err * term_err)
        + 0.5 * np.sum(w_ctrl * ctrls * ctrls)
    )


def chain_mpc_eq(
    vars_dict: dict[str, Any],
    idx_t: Any,
    f_mat: Any,
    g_mat: Any,
    c_vec: Any,
    x_init: Any,
    x_ref: Any,
    stage_c: Any,
    stage_d: Any,
    stage_b: Any,
) -> tuple[Any, Any]:
    states, ctrls = vars_dict["X"], vars_dict["U"]
    xw = states[idx_t[:, None] + np.arange(2, dtype=np.int32)]
    fx = (f_mat @ xw[:, 0, :][:, :, None])[:, :, 0]
    gu = (g_mat @ ctrls[:, :, None])[:, :, 0]
    return xw[:, 1, :] - fx - gu - c_vec, states[0] - x_init


def chain_mpc_ineq(
    vars_dict: dict[str, Any],
    idx_t: Any,
    f_mat: Any,
    g_mat: Any,
    c_vec: Any,
    x_init: Any,
    x_ref: Any,
    stage_c: Any,
    stage_d: Any,
    stage_b: Any,
) -> Any:
    states, ctrls = vars_dict["X"], vars_dict["U"]
    return np.sum(stage_c * states[idx_t], axis=1) + np.sum(stage_d * ctrls, axis=1) - stage_b


def make_chain_mpc_qp(
    *,
    eps_abs: float = 1e-8,
    eps_rel: float = 1e-8,
    max_outer: int = 80,
    max_inner: int = 50,
) -> pg.ParametricQP:
    dyn = {
        0: {"X": {0: "Tp1"}, "U": {0: "T"}},
        1: {0: "T"},
        2: {0: "T"},
        3: {0: "T"},
        4: {0: "T"},
        6: {0: "Tp1"},
        7: {0: "T"},
        8: {0: "T"},
        9: {0: "T"},
    }
    return pg.ParametricQP(
        chain_mpc_objective,
        eq_fun=chain_mpc_eq,
        ineq_fun=chain_mpc_ineq,
        bounds=(
            {
                "X": np.array([-50.0, -20.0, -np.pi, -2.0], dtype=np.float64),
                "U": np.array([-2.5, -0.6], dtype=np.float64),
            },
            {
                "X": np.array([50.0, 20.0, np.pi, 6.0], dtype=np.float64),
                "U": np.array([2.5, 0.6], dtype=np.float64),
            },
        ),
        dynamic_axes=dyn,
        eps_abs=eps_abs,
        eps_rel=eps_rel,
        max_outer=max_outer,
        max_inner=max_inner,
    )


def solve_chain_mpc_qp(
    solver: pg.ParametricQP,
    scenario: ChainMPCScenario,
    *,
    warm_start: pg.QPWarmStart | None = None,
) -> pg.QPResult:
    return solver.run(
        scenario.init_vars,
        scenario.idx_t,
        scenario.f_mat,
        scenario.g_mat,
        scenario.c_vec,
        scenario.x_init,
        scenario.x_ref,
        scenario.stage_c,
        scenario.stage_d,
        scenario.stage_b,
        warm_start=warm_start,
    )


def assemble_chain_mpc_sparse_qp(
    scenario: ChainMPCScenario,
) -> tuple[
    sp_sparse.csc_matrix,
    np.ndarray,
    sp_sparse.csc_matrix,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    horizon = int(scenario.idx_t.shape[0])
    tp1 = horizon + 1
    nx = tp1 * 4
    nu = horizon * 2
    n = nx + nu
    w_state = np.array([2.0, 4.0, 1.5, 1.0], dtype=np.float64)
    w_term = np.array([8.0, 10.0, 4.0, 2.0], dtype=np.float64)
    w_ctrl = np.array([0.2, 0.8], dtype=np.float64)

    p_diag = np.empty(n, dtype=np.float64)
    p_diag[:nx] = np.tile(w_state, tp1)
    p_diag[nx - 4 : nx] += w_term
    p_diag[nx:] = np.tile(w_ctrl, horizon)
    p_csc = sp_sparse.csc_matrix(sp_sparse.diags(p_diag, format="csc"))

    q_vec = np.zeros(n, dtype=np.float64)
    q_vec[:nx] = -(np.tile(w_state, tp1) * scenario.x_ref.reshape(-1))
    q_vec[nx - 4 : nx] -= w_term * scenario.x_ref[-1]

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    m_dyn = horizon * 4
    m_init = 4
    m_in = horizon
    m = m_dyn + m_init + m_in
    l_vec = np.empty(m, dtype=np.float64)
    u_vec = np.empty(m, dtype=np.float64)

    for t in range(horizon):
        r0 = t * 4
        for i in range(4):
            rows.append(r0 + i)
            cols.append((t + 1) * 4 + i)
            data.append(1.0)
            for j in range(4):
                val = -float(scenario.f_mat[t, i, j])
                if val != 0.0:
                    rows.append(r0 + i)
                    cols.append(t * 4 + j)
                    data.append(val)
            for j in range(2):
                val = -float(scenario.g_mat[t, i, j])
                if val != 0.0:
                    rows.append(r0 + i)
                    cols.append(nx + t * 2 + j)
                    data.append(val)
        l_vec[r0 : r0 + 4] = scenario.c_vec[t]
        u_vec[r0 : r0 + 4] = scenario.c_vec[t]

    for i in range(4):
        rows.append(m_dyn + i)
        cols.append(i)
        data.append(1.0)
    l_vec[m_dyn : m_dyn + 4] = scenario.x_init
    u_vec[m_dyn : m_dyn + 4] = scenario.x_init

    for t in range(horizon):
        rr = m_dyn + m_init + t
        for j in range(4):
            val = float(scenario.stage_c[t, j])
            if val != 0.0:
                rows.append(rr)
                cols.append(t * 4 + j)
                data.append(val)
        for j in range(2):
            val = float(scenario.stage_d[t, j])
            if val != 0.0:
                rows.append(rr)
                cols.append(nx + t * 2 + j)
                data.append(val)
        l_vec[rr] = -np.inf
        u_vec[rr] = float(scenario.stage_b[t])

    a_csc = sp_sparse.csc_matrix((data, (rows, cols)), shape=(m, n), dtype=np.float64)
    lx = np.concatenate([np.tile(scenario.lb_x, tp1), np.tile(scenario.lb_u, horizon)])
    ux = np.concatenate([np.tile(scenario.ub_x, tp1), np.tile(scenario.ub_u, horizon)])
    return p_csc, q_vec, a_csc, l_vec, u_vec, lx, ux


def make_mpc_sqp_solver(
    scenario: BicycleMPCScenario,
    *,
    max_iter: int = 50,
    tol: float = 1e-4,
    backend: str = "llvm",
) -> pg.SQP:
    def obj(
        vars_dict: dict[str, Any],
        idx_curr: Any,
        idx_next: Any,
        x_init: Any,
        x_goal: Any,
    ) -> Any:
        return mpc_objective(
            vars_dict,
            idx_curr,
            idx_next,
            x_init,
            x_goal,
            dt=scenario.dt,
            wheelbase=scenario.wheelbase,
        )

    def eq_c(
        vars_dict: dict[str, Any],
        idx_curr: Any,
        idx_next: Any,
        x_init: Any,
        x_goal: Any,
    ) -> Any:
        return mpc_eq_constraints(
            vars_dict,
            idx_curr,
            idx_next,
            x_init,
            x_goal,
            dt=scenario.dt,
            wheelbase=scenario.wheelbase,
        )

    dyn = {"X": {0: "T"}, "U": {0: "Tm1"}, 1: {0: "Tm1"}, 2: {0: "Tm1"}}
    opts = pg.SolverOptions(max_iter=max_iter, tol=tol, gtol=tol, backend=backend)
    return pg.SQP(
        obj,
        eq_fun=eq_c,
        bounds=(scenario.lb_vars, scenario.ub_vars),
        constraint_tol=tol,
        dynamic_axes=dyn,
        options=opts,
    )


__all__ = [
    "ChainMPCScenario",
    "build_chain_mpc_scenario",
    "chain_mpc_objective",
    "chain_mpc_eq",
    "chain_mpc_ineq",
    "make_chain_mpc_qp",
    "solve_chain_mpc_qp",
    "assemble_chain_mpc_sparse_qp",
    "make_mpc_sqp_solver",
]
