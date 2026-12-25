from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp_sparse

from ....exceptions import PDGCBoundsError
from ....typing.shapes import SymDim
from ...passes._sparse_symbolic import SparseGNPlan, SparseResidualTerm, SymbolicSparseFactor
from ._solver_qp_sparse_sym import SparseKKTSymbolic, build_sparse_kkt_symbolic
from ._solver_sqp_sparse_ir import SparseSQPConstraintPlan


@dataclass(frozen=True)
class SparseSQPTopology:
    n: int
    m_eq: int
    m_ineq: int
    m: int
    p_fac: SymbolicSparseFactor
    a_ap: np.ndarray
    a_ai: np.ndarray
    a_nnz: int
    a_smaps: tuple[np.ndarray, ...]
    kkt_sym: SparseKKTSymbolic


def analyze_sparse_sqp_topology(
    gn_plan: SparseGNPlan,
    con_plan: SparseSQPConstraintPlan,
    dim_values: dict[SymDim, int],
    extra_args: Sequence[np.ndarray],
    *,
    use_rcm: bool = True,
) -> SparseSQPTopology:
    p_fac = gn_plan.analyze(dim_values, extra_args, use_rcm=False)
    v_cnt, d_x, n = int(dim_values[gn_plan.vertex_dim]), gn_plan.block_size, p_fac.n
    offsets = np.arange(d_x, dtype=np.int64)
    m_eq, m_tot = 0, 0
    term_data: list[tuple[SparseResidualTerm, int, int, np.ndarray]] = []

    for t_i, term in enumerate(con_plan.terms):
        e_cnt = 1 if term.batch_dim is None else int(dim_values[term.batch_dim])
        row_off = m_tot
        m_t = e_cnt * term.res_dim
        m_tot += m_t
        if t_i < con_plan.n_eq_terms:
            m_eq += m_t
        if term.local_dim == 0:
            continue
        cols: list[np.ndarray] = []
        for acc in term.accesses:
            if acc.kind == "direct":
                cols.append(np.arange(v_cnt, dtype=np.int64)[:, None])
            elif acc.kind == "gather" and acc.idx_kind == "input":
                assert acc.idx_input_pos is not None
                arr = np.asarray(extra_args[acc.idx_input_pos - 1], dtype=np.int64)
                cols.append(arr.reshape(e_cnt, acc.num_blocks))
            elif acc.kind == "gather":
                use_abs = acc.idx_kind == "const" and acc.const_index >= 0
                val = acc.const_index if use_abs else v_cnt + acc.const_index
                cols.append(np.full((e_cnt, 1), val, dtype=np.int64))
            else:
                assert acc.idx_input_pos is not None
                base = np.asarray(extra_args[acc.idx_input_pos - 1], dtype=np.int64).reshape(
                    e_cnt, 1
                )
                offs = np.arange(acc.offset, acc.offset + acc.width, dtype=np.int64)[None, :]
                cols.append(base + offs)
        bi = (
            np.concatenate(cols, axis=1)
            if e_cnt > 0
            else np.empty((0, term.local_dim // d_x), dtype=np.int64)
        )
        if bi.size > 0 and (int(bi.min()) < 0 or int(bi.max()) >= v_cnt):
            raise PDGCBoundsError(f"Constraint block index out of range [0, {v_cnt})")
        term_data.append((term, e_cnt, row_off, bi))

    m_ineq = m_tot - m_eq
    key_parts: list[np.ndarray] = []
    raw_keys_per_term: list[np.ndarray | None] = []
    for term, e_cnt, row_off, bi in term_data:
        if e_cnt == 0 or n == 0 or m_tot == 0:
            raw_keys_per_term.append(None)
            continue
        g_rows = (
            row_off
            + np.arange(e_cnt, dtype=np.int64)[:, None] * term.res_dim
            + np.arange(term.res_dim, dtype=np.int64)[None, :]
        )
        g_cols = (bi[:, :, None] * d_x + offsets[None, None, :]).reshape(e_cnt, term.local_dim)
        t_keys = (g_cols[:, None, :] * m_tot + g_rows[:, :, None]).reshape(
            e_cnt, term.res_dim * term.local_dim
        )
        key_parts.append(t_keys.reshape(-1))
        raw_keys_per_term.append(t_keys)

    if key_parts:
        a_keys = np.unique(np.concatenate(key_parts))
        a_nnz = int(a_keys.size)
        a_ai = (a_keys % m_tot).astype(np.int64)
        a_ap = np.empty(n + 1, dtype=np.int64)
        a_ap[0] = 0
        np.cumsum(np.bincount(a_keys // m_tot, minlength=n), out=a_ap[1:])
    else:
        a_keys = np.empty(0, dtype=np.int64)
        a_nnz = 0
        a_ai = np.empty(0, dtype=np.int64)
        a_ap = np.zeros(n + 1, dtype=np.int64)

    a_smaps: list[np.ndarray] = []
    for (term, _ec, _ro, _bi), t_keys in zip(term_data, raw_keys_per_term):
        a_blk = term.res_dim * term.local_dim
        if t_keys is None:
            sh = (a_blk,) if term.batch_dim is None else (0, a_blk)
            a_smaps.append(np.empty(sh, dtype=np.int32))
        else:
            sm = np.searchsorted(a_keys, t_keys).astype(np.int32)
            a_smaps.append(
                np.ascontiguousarray(sm[0] if term.batch_dim is None else sm, dtype=np.int32)
            )

    p_csc = sp_sparse.csc_matrix(
        (np.ones(p_fac.nnz, dtype=np.float64), p_fac.Ai, p_fac.Ap), shape=(n, n)
    )
    a_csc = sp_sparse.csc_matrix(
        (np.ones(a_nnz, dtype=np.float64), a_ai, a_ap), shape=(m_tot, n)
    )
    kkt_sym = build_sparse_kkt_symbolic(n, m_tot, p_csc, a_csc, use_rcm=use_rcm)
    return SparseSQPTopology(
        n, m_eq, m_ineq, m_tot, p_fac, a_ap, a_ai, a_nnz, tuple(a_smaps), kkt_sym
    )


__all__ = ["SparseSQPTopology", "analyze_sparse_sqp_topology"]
