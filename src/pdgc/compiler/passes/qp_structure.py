from __future__ import annotations

import numpy as np

from ...exceptions import PDGCCompileError
from ..ir import tensor_ir as tir
from ._qp_chain_extract import extract_chain_qp_plan
from ._qp_dense_extract import extract_dense_qp_plan
from ._qp_plan_types import (
    QPBandedPlan,
    QPChainConChannel,
    QPChainPlan,
    QPChannelSpec,
    QPDensePlan,
    QPLocalConTerm,
    QPObjTerm,
    QPSparsePlan,
)
from ._qp_sparse_extract import extract_sparse_or_banded_qp_plan
from .pipeline import optimize_graph


def _expand_bound_ids(
    raw_ids: tuple[int, ...] | None,
    count: int,
    label: str,
) -> tuple[int | None, ...]:
    if raw_ids is None:
        return (None,) * count
    if len(raw_ids) == 1 and count > 1:
        return (raw_ids[0],) * count
    if len(raw_ids) != count:
        raise PDGCCompileError(f"{label} leaf count {len(raw_ids)} != target count {count}")
    return tuple(raw_ids)


def discover_sparse_qp_structure(
    graph: tir.TensorGraph,
    x_ids: tuple[int, ...],
    theta_ids: tuple[int, ...],
    f_id: int,
    eq_ids: tuple[int, ...],
    ineq_ids: tuple[int, ...],
    dtype: np.dtype,
    *,
    l_in_ids: tuple[int, ...] | None = None,
    u_in_ids: tuple[int, ...] | None = None,
    lx_ids: tuple[int, ...] | None = None,
    ux_ids: tuple[int, ...] | None = None,
    normal_fold_max_dim: int = 16,
    linear_solver: str = "auto",
) -> QPDensePlan | QPBandedPlan | QPSparsePlan | QPChainPlan:
    all_raw = [f_id, *eq_ids, *ineq_ids]
    l_off = len(all_raw)
    if l_in_ids is not None:
        all_raw.extend(l_in_ids)
    u_off = len(all_raw)
    if u_in_ids is not None:
        all_raw.extend(u_in_ids)
    lx_off = len(all_raw)
    if lx_ids is not None:
        all_raw.extend(lx_ids)
    ux_off = len(all_raw)
    if ux_ids is not None:
        all_raw.extend(ux_ids)

    opt_g, opt_outs = optimize_graph(graph, all_raw)
    in_by_pos = {
        getattr(nd.payload, "index"): nd.id for nd in opt_g.nodes if nd.op == tir.TensorOp.INPUT
    }
    opt_x_ids = tuple(in_by_pos[getattr(graph.nodes[wid].payload, "index")] for wid in x_ids)
    opt_theta_ids = tuple(
        in_by_pos[getattr(graph.nodes[tid].payload, "index")] for tid in theta_ids
    )
    opt_f = opt_outs[0]
    n_eq, n_in = len(eq_ids), len(ineq_ids)
    opt_eq = opt_outs[1 : 1 + n_eq]
    opt_in = opt_outs[1 + n_eq : 1 + n_eq + n_in]
    opt_l_in = opt_outs[l_off:u_off] if l_in_ids is not None else None
    opt_u_in = opt_outs[u_off:lx_off] if u_in_ids is not None else None
    opt_lx = opt_outs[lx_off:ux_off] if lx_ids is not None else None
    opt_ux = opt_outs[ux_off:] if ux_ids is not None else None

    if all(opt_g.nodes[wid].shape.is_static for wid in opt_x_ids):
        if linear_solver in ("banded", "chain", "qdldl", "block_ldl"):
            raise PDGCCompileError(
                f"linear_solver={linear_solver!r} requires dynamic structured decision variables"
            )
        return extract_dense_qp_plan(
            opt_g, opt_x_ids, opt_theta_ids, opt_f, opt_eq, opt_in,
            opt_l_in, opt_u_in, opt_lx, opt_ux, dtype,
        )

    l_in_exp = _expand_bound_ids(opt_l_in, n_in, "ineq_bounds lower")
    u_in_exp = _expand_bound_ids(opt_u_in, n_in, "ineq_bounds upper")

    if len(opt_x_ids) == 2 and linear_solver in ("auto", "chain"):
        lx_exp = _expand_bound_ids(opt_lx, 2, "bounds lower")
        ux_exp = _expand_bound_ids(opt_ux, 2, "bounds upper")
        chain_plan = extract_chain_qp_plan(
            opt_g, (opt_x_ids[0], opt_x_ids[1]), opt_theta_ids, opt_f, opt_eq, opt_in,
            l_in_exp, u_in_exp, (lx_exp[0], lx_exp[1]), (ux_exp[0], ux_exp[1]), dtype,
        )
        if chain_plan is not None:
            return chain_plan
        if linear_solver == "chain":
            raise PDGCCompileError("Problem does not match sequential chain QP structure")

    if len(opt_x_ids) == 1 and linear_solver in ("auto", "banded", "qdldl", "block_ldl"):
        lx_one = opt_lx[0] if opt_lx is not None else None
        ux_one = opt_ux[0] if opt_ux is not None else None
        sp_plan = extract_sparse_or_banded_qp_plan(
            opt_g, opt_x_ids[0], opt_theta_ids, opt_f, opt_eq, opt_in,
            l_in_exp, u_in_exp, lx_one, ux_one, dtype,
            normal_fold_max_dim=normal_fold_max_dim, linear_solver=linear_solver,
        )
        if sp_plan is not None:
            return sp_plan

    raise PDGCCompileError(
        "Unsupported dynamic decision structure for ParametricQP; expected static leaves, "
        "single dynamic vertex array (V, d_x), or sequential chain pair ((Tp1, d_z), (T, d_w))"
    )


__all__ = [
    "QPChannelSpec",
    "QPDensePlan",
    "QPObjTerm",
    "QPLocalConTerm",
    "QPBandedPlan",
    "QPSparsePlan",
    "QPChainConChannel",
    "QPChainPlan",
    "discover_sparse_qp_structure",
]
