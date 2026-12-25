from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

import vectro as vt


@dataclass(frozen=True)
class BicycleMPCScenario:
    init_vars: dict[str, np.ndarray]
    lb_vars: dict[str, np.ndarray]
    ub_vars: dict[str, np.ndarray]
    idx_curr: np.ndarray
    idx_next: np.ndarray
    x_init: np.ndarray
    x_goal: np.ndarray
    dt: float
    wheelbase: float


def build_mpc_scenario(
    horizon: int,
    *,
    dt: float = 0.1,
    wheelbase: float = 1.5,
) -> BicycleMPCScenario:
    if horizon < 3:
        raise ValueError("horizon must be >= 3")
    tm1 = horizon - 1
    x_init = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    x_goal = np.array([0.1 * tm1 * 1.4, 0.8, 0.0, 1.2], dtype=np.float64)
    alpha = np.linspace(0.0, 1.0, horizon)
    x_guess = (1.0 - alpha[:, None]) * x_init[None, :] + alpha[:, None] * x_goal[None, :]
    u_guess = np.zeros((tm1, 2), dtype=np.float64)

    lb_x = np.array([-50.0, -20.0, -np.pi, -2.0], dtype=np.float64)
    ub_x = np.array([50.0, 20.0, np.pi, 6.0], dtype=np.float64)
    lb_u = np.array([-2.5, -0.6], dtype=np.float64)
    ub_u = np.array([2.5, 0.6], dtype=np.float64)
    return BicycleMPCScenario(
        init_vars={"X": x_guess, "U": u_guess},
        lb_vars={"X": lb_x, "U": lb_u},
        ub_vars={"X": ub_x, "U": ub_u},
        idx_curr=np.arange(tm1, dtype=np.int32),
        idx_next=np.arange(1, horizon, dtype=np.int32),
        x_init=x_init,
        x_goal=x_goal,
        dt=dt,
        wheelbase=wheelbase,
    )


def _bicycle_rhs(state: Any, ctrl: Any, wheelbase: float) -> Any:
    yaw = state[:, 2]
    vel = state[:, 3]
    acc = ctrl[:, 0]
    steer = ctrl[:, 1]
    dx = vel * np.cos(yaw)
    dy = vel * np.sin(yaw)
    dyaw = (vel / wheelbase) * np.tan(steer)
    dv = acc
    return np.stack([dx, dy, dyaw, dv], axis=1)


def _rk4_step(state: Any, ctrl: Any, dt: float, wheelbase: float) -> Any:
    k1 = _bicycle_rhs(state, ctrl, wheelbase)
    k2 = _bicycle_rhs(state + 0.5 * dt * k1, ctrl, wheelbase)
    k3 = _bicycle_rhs(state + 0.5 * dt * k2, ctrl, wheelbase)
    k4 = _bicycle_rhs(state + dt * k3, ctrl, wheelbase)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def mpc_objective(
    vars_dict: dict[str, Any],
    idx_curr: Any,
    idx_next: Any,
    x_init: Any,
    x_goal: Any,
    dt: float = 0.1,
    wheelbase: float = 1.5,
) -> Any:
    states = vars_dict["X"]
    ctrls = vars_dict["U"]
    x_term = states[-1]
    term_err = x_term - x_goal
    term_w = np.array([6.0, 6.0, 4.0, 2.0], dtype=np.float64)
    ctrl_w = np.array([0.1, 0.4], dtype=np.float64)
    return 0.5 * np.sum(term_w * term_err * term_err) + 0.5 * np.sum(ctrl_w * ctrls * ctrls)


def mpc_eq_constraints(
    vars_dict: dict[str, Any],
    idx_curr: Any,
    idx_next: Any,
    x_init: Any,
    x_goal: Any,
    dt: float = 0.1,
    wheelbase: float = 1.5,
) -> Any:
    states = vars_dict["X"]
    ctrls = vars_dict["U"]
    xk = states[idx_curr]
    xk1 = states[idx_next]
    defect = xk1 - _rk4_step(xk, ctrls, dt, wheelbase)
    init_err = states[0] - x_init
    eq = vt.scatter_add(np.zeros_like(states), idx_next, defect)
    return vt.scatter_add(eq, np.array([0], dtype=np.int32), init_err[None, :])


def make_mpc_alm_solver(
    scenario: BicycleMPCScenario,
    *,
    inner_solver: str = "lbfgsb",
    max_iter: int = 35,
    inner_max_iter: int = 200,
    tol: float = 1e-4,
    backend: str = "llvm",
) -> vt.AugmentedLagrangian:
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
    opts = vt.SolverOptions(max_iter=max_iter, tol=tol, gtol=tol, backend=backend)
    return vt.AugmentedLagrangian(
        obj,
        eq_fun=eq_c,
        bounds=(scenario.lb_vars, scenario.ub_vars),
        inner_solver=inner_solver,
        inner_max_iter=inner_max_iter,
        init_rho=5.0,
        rho_scale=5.0,
        constraint_tol=tol,
        dynamic_axes=dyn,
        options=opts,
    )


def solve_mpc_scenario(
    solver: vt.AugmentedLagrangian,
    scenario: BicycleMPCScenario,
) -> vt.SolverResult:
    return solver.run(
        scenario.init_vars,
        scenario.idx_curr,
        scenario.idx_next,
        scenario.x_init,
        scenario.x_goal,
    )


__all__ = [
    "BicycleMPCScenario",
    "build_mpc_scenario",
    "mpc_objective",
    "mpc_eq_constraints",
    "make_mpc_alm_solver",
    "solve_mpc_scenario",
]
