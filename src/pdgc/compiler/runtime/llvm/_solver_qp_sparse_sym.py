from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse as sp_sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee

from ...passes._sparse_symbolic import qdldl_symbolic
from ._ir_kit import WorkspaceLayoutBuilder


@dataclass(frozen=True)
class SparseKKTSymbolic:
    n: int
    m: int
    kkt_nnz: int
    kkt_lnnz: int
    Ap: np.ndarray
    Ai: np.ndarray
    etree: np.ndarray
    Lnz: np.ndarray
    Lp: np.ndarray
    Li: np.ndarray
    perm: np.ndarray
    inv_perm: np.ndarray
    col_signs: np.ndarray
    p_to_kkt: np.ndarray
    a_to_kkt: np.ndarray
    a_row_idx: np.ndarray


def build_sparse_kkt_symbolic(
    n: int,
    m: int,
    p_csc: sp_sparse.csc_matrix,
    a_csc: sp_sparse.csc_matrix,
    *,
    use_rcm: bool = True,
) -> SparseKKTSymbolic:
    ni, mi = int(n), int(m)
    if p_csc.shape != (ni, ni):
        raise ValueError(f"Expected P shape ({ni}, {ni}), got {p_csc.shape}")
    if a_csc.shape != (mi, ni):
        raise ValueError(f"Expected A shape ({mi}, {ni}), got {a_csc.shape}")
    n_tot = ni + mi
    if n_tot == 0:
        e64, z1 = np.empty(0, dtype=np.int64), np.zeros(1, dtype=np.int64)
        return SparseKKTSymbolic(
            0, 0, 0, 0, z1, e64, e64, e64, z1.copy(), e64, e64, e64,
            np.empty(0, dtype=np.int8), e64, e64, e64,
        )
    p_cols = np.repeat(np.arange(ni, dtype=np.int64), np.diff(p_csc.indptr))
    p_rows = p_csc.indices.astype(np.int64)
    if p_rows.size > 0 and np.any(p_rows > p_cols):
        raise ValueError("P must be upper-triangular CSC (row <= col)")
    a_cols = np.repeat(np.arange(ni, dtype=np.int64), np.diff(a_csc.indptr))
    a_rows = a_csc.indices.astype(np.int64)

    diag_idx = np.arange(n_tot, dtype=np.int64)
    adj_r = np.concatenate([diag_idx, p_rows, p_cols, a_cols, ni + a_rows])
    adj_c = np.concatenate([diag_idx, p_cols, p_rows, ni + a_rows, a_cols])
    adj = sp_sparse.csc_matrix(
        (np.ones(adj_r.size, dtype=np.int8), (adj_r, adj_c)), shape=(n_tot, n_tot)
    )
    adj.sum_duplicates()
    perm = (
        np.asarray(reverse_cuthill_mckee(adj, symmetric_mode=True), dtype=np.int64)
        if (use_rcm and n_tot > 1)
        else np.arange(n_tot, dtype=np.int64)
    )
    inv_perm = np.empty(n_tot, dtype=np.int64)
    inv_perm[perm] = np.arange(n_tot, dtype=np.int64)
    col_signs = np.where(perm < ni, 1, -1).astype(np.int8)

    d_keys = diag_idx * n_tot + diag_idx
    pr, pc = inv_perm[p_rows], inv_perm[p_cols]
    p_keys = np.maximum(pr, pc) * n_tot + np.minimum(pr, pc)
    if np.unique(p_keys).size != p_keys.size:
        raise ValueError("P CSC must have unique upper-triangular entries")
    ar, ac = inv_perm[a_cols], inv_perm[ni + a_rows]
    a_keys = np.maximum(ar, ac) * n_tot + np.minimum(ar, ac)
    if np.unique(a_keys).size != a_keys.size:
        raise ValueError("A CSC must have unique entries")

    all_keys = np.unique(np.concatenate([d_keys, p_keys, a_keys]))
    kkt_ai = (all_keys % n_tot).astype(np.int64)
    kkt_ap = np.empty(n_tot + 1, dtype=np.int64)
    kkt_ap[0] = 0
    np.cumsum(np.bincount(all_keys // n_tot, minlength=n_tot), out=kkt_ap[1:])
    p_to_kkt = np.searchsorted(all_keys, p_keys).astype(np.int64)
    a_to_kkt = np.searchsorted(all_keys, a_keys).astype(np.int64)
    etree, lnz, lp, li = qdldl_symbolic(n_tot, kkt_ap, kkt_ai)
    return SparseKKTSymbolic(
        ni, mi, int(all_keys.size), int(lp[n_tot]), kkt_ap, kkt_ai, etree, lnz, lp, li,
        perm, inv_perm, col_signs, p_to_kkt, a_to_kkt, np.ascontiguousarray(a_rows),
    )


def qp_sparse_ws_builder(
    n_c: Any, m_c: Any, nt_c: Any, p_c: Any, a_c: Any, kn_c: Any, kl_c: Any, dtype: np.dtype
) -> WorkspaceLayoutBuilder:
    wb = WorkspaceLayoutBuilder(64)
    for nm, cnt in (
        ("ps_ax", p_c), ("as_ax", a_c), ("qs", n_c), ("ls", m_c), ("us", m_c),
        ("lxs", n_c), ("uxs", n_c), ("dx_sc", n_c), ("ey_sc", m_c),
        ("xs", n_c), ("ys", m_c), ("zs", n_c), ("xbar", n_c), ("ybar", m_c), ("zbar", n_c),
        ("px_s", n_c), ("ax_s", m_c), ("aty_s", n_c), ("rx", n_c), ("ry", m_c),
        ("dx", n_c), ("dnu", m_c), ("pdx", n_c), ("dax", m_c),
        ("wn1", n_c), ("wn2", n_c), ("wm1", m_c),
        ("kkt_ax", kn_c), ("dshift", nt_c), ("rhsp", nt_c), ("d_ws", nt_c), ("yw_ws", nt_c),
    ):
        wb.add(nm, cnt, dtype)
    i64_dt, i8_dt = np.dtype(np.int64), np.dtype(np.uint8)
    for nm, cnt in (("li_ws", kl_c), ("iw_ws", nt_c), ("lnx_ws", nt_c)):
        wb.add(nm, cnt, i64_dt)
    for nm, cnt in (("bw_ws", nt_c), ("is_eq", m_c), ("p_act_in", m_c), ("p_act_bx", n_c)):
        wb.add(nm, cnt, i8_dt)
    return wb


def qp_sparse_workspace_bytes(
    n: int, m: int, p_nnz: int, a_nnz: int, kkt_nnz: int, kkt_lnnz: int, dtype: np.dtype
) -> int:
    wb = qp_sparse_ws_builder(
        max(int(n), 1), max(int(m), 1), max(int(n) + int(m), 1),
        max(int(p_nnz), 1), max(int(a_nnz), 1), max(int(kkt_nnz), 1), max(int(kkt_lnnz), 1),
        np.dtype(dtype),
    )
    return wb.total_bytes()


__all__ = [
    "SparseKKTSymbolic",
    "build_sparse_kkt_symbolic",
    "qp_sparse_ws_builder",
    "qp_sparse_workspace_bytes",
]
