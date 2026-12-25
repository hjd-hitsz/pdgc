from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp_sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee

from ...exceptions import PDGCBoundsError


@dataclass(frozen=True)
class BlockSymbolicFactor:
    num_blocks: int
    block_size: int
    bnnz: int
    blnnz: int
    bperm: np.ndarray
    binv_perm: np.ndarray
    BAp: np.ndarray
    BAi: np.ndarray
    Bdiag_pos: np.ndarray
    Betree: np.ndarray
    BLnz: np.ndarray
    BLp: np.ndarray
    BLi: np.ndarray


def qdldl_symbolic(
    n: int, ap: np.ndarray, ai: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    etree, lnz, work = [-1] * n, [0] * n, [-1] * n
    ap_l, ai_l = ap.tolist(), ai.tolist()
    for k in range(n):
        work[k] = k
        for p in range(ap_l[k], ap_l[k + 1]):
            i = ai_l[p]
            while i < k and work[i] != k:
                if etree[i] == -1:
                    etree[i] = k
                lnz[i] += 1
                work[i] = k
                i = etree[i]
    lp_arr = np.empty(n + 1, dtype=np.int64)
    lp_arr[0] = 0
    lnz_arr = np.asarray(lnz, dtype=np.int64)
    if n > 0:
        np.cumsum(lnz_arr, out=lp_arr[1:])
    li, lnext, work = [0] * int(lp_arr[n]), lp_arr[:-1].tolist(), [-1] * n
    for k in range(n):
        work[k] = k
        for p in range(ap_l[k], ap_l[k + 1]):
            i = ai_l[p]
            while i < k and work[i] != k:
                li[lnext[i]] = k
                lnext[i] += 1
                work[i] = k
                i = etree[i]
    return np.asarray(etree, dtype=np.int64), lnz_arr, lp_arr, np.asarray(li, dtype=np.int64)


def detect_banded_half_bandwidth(
    num_blocks: int,
    row_blocks: np.ndarray | Sequence[int],
    col_blocks: np.ndarray | Sequence[int],
) -> int:
    v_cnt = int(num_blocks)
    if v_cnt < 0:
        raise ValueError(f"num_blocks must be non-negative, got {v_cnt}")
    r = np.asarray(row_blocks, dtype=np.int64).reshape(-1)
    c = np.asarray(col_blocks, dtype=np.int64).reshape(-1)
    if r.size != c.size:
        raise ValueError(f"row_blocks and col_blocks length mismatch: {r.size} vs {c.size}")
    if r.size == 0:
        return 0
    if int(r.min()) < 0 or int(r.max()) >= v_cnt or int(c.min()) < 0 or int(c.max()) >= v_cnt:
        raise PDGCBoundsError(f"Block index out of range [0, {v_cnt})")
    return int(np.max(np.abs(r - c)))


def analyze_block_sparse_pattern(
    num_blocks: int,
    block_size: int,
    block_edges: sp_sparse.csc_matrix | Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    use_rcm: bool = True,
) -> BlockSymbolicFactor:
    v_cnt, d_blk = int(num_blocks), int(block_size)
    if v_cnt < 0:
        raise ValueError(f"num_blocks must be non-negative, got {v_cnt}")
    if d_blk <= 0:
        raise ValueError(f"block_size must be positive, got {d_blk}")

    if v_cnt == 0:
        e64, ap0 = np.empty(0, dtype=np.int64), np.zeros(1, dtype=np.int64)
        return BlockSymbolicFactor(
            0, d_blk, 0, 0, e64, e64, ap0, e64, e64, e64, e64, ap0.copy(), e64
        )

    row_parts: list[np.ndarray] = [np.arange(v_cnt, dtype=np.int64)]
    col_parts: list[np.ndarray] = [np.arange(v_cnt, dtype=np.int64)]
    if sp_sparse.issparse(block_edges):
        coo = sp_sparse.coo_matrix(block_edges)
        if coo.shape != (v_cnt, v_cnt):
            raise ValueError(
                f"Expected sparse block pattern shape {(v_cnt, v_cnt)}, got {coo.shape}"
            )
        r_arr = coo.row.astype(np.int64)
        c_arr = coo.col.astype(np.int64)
        if r_arr.size > 0:
            row_parts.extend((r_arr, c_arr))
            col_parts.extend((c_arr, r_arr))
    elif isinstance(block_edges, Sequence):
        for rb, cb in block_edges:
            r_arr = np.asarray(rb, dtype=np.int64).reshape(-1)
            c_arr = np.asarray(cb, dtype=np.int64).reshape(-1)
            if r_arr.size != c_arr.size:
                raise ValueError(
                    f"Edge block index length mismatch: {r_arr.size} vs {c_arr.size}"
                )
            if r_arr.size > 0:
                if (
                    int(r_arr.min()) < 0
                    or int(r_arr.max()) >= v_cnt
                    or int(c_arr.min()) < 0
                    or int(c_arr.max()) >= v_cnt
                ):
                    raise PDGCBoundsError(f"Block index out of range [0, {v_cnt})")
                row_parts.extend((r_arr, c_arr))
                col_parts.extend((c_arr, r_arr))

    all_r = np.concatenate(row_parts)
    all_c = np.concatenate(col_parts)
    v_adj = sp_sparse.csc_matrix(
        (np.ones(all_r.size, dtype=np.int8), (all_r, all_c)), shape=(v_cnt, v_cnt)
    )
    v_adj.sum_duplicates()
    bperm = (
        np.asarray(reverse_cuthill_mckee(v_adj, symmetric_mode=True), dtype=np.int64)
        if (use_rcm and v_cnt > 1)
        else np.arange(v_cnt, dtype=np.int64)
    )
    binv_perm = np.empty(v_cnt, dtype=np.int64)
    binv_perm[bperm] = np.arange(v_cnt, dtype=np.int64)

    upper_csc = sp_sparse.csc_matrix(sp_sparse.triu(v_adj[bperm, :][:, bperm], format="csc"))
    upper_csc.sum_duplicates()
    upper_csc.sort_indices()
    bap = upper_csc.indptr.astype(np.int64)
    bai = upper_csc.indices.astype(np.int64)
    bdiag_pos = bap[1:] - 1
    betree, blnz, blp, bli = qdldl_symbolic(v_cnt, bap, bai)
    return BlockSymbolicFactor(
        v_cnt,
        d_blk,
        int(bai.size),
        int(blp[v_cnt]),
        bperm,
        binv_perm,
        bap,
        bai,
        bdiag_pos,
        betree,
        blnz,
        blp,
        bli,
    )


__all__ = [
    "BlockSymbolicFactor",
    "qdldl_symbolic",
    "detect_banded_half_bandwidth",
    "analyze_block_sparse_pattern",
]
