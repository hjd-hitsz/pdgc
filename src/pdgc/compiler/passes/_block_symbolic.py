from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp_sparse
from scipy.sparse.linalg import splu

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


def compute_fill_reducing_perm(v_adj: sp_sparse.csc_matrix) -> np.ndarray:
    assert v_adj.shape is not None
    v_cnt = int(v_adj.shape[0])
    if v_cnt <= 2:
        return np.arange(v_cnt, dtype=np.int64)
    pat = v_adj.tocsc().copy()
    pat.sum_duplicates()
    pat.sort_indices()
    pat.data = np.ones(pat.data.size, dtype=np.float64)
    eye = sp_sparse.eye(v_cnt, format="csc", dtype=np.float64)
    pat = (pat + eye).tocsc()
    pat.sum_duplicates()
    pat.data = np.ones(pat.data.size, dtype=np.float64)
    deg = np.diff(pat.indptr) - 1
    max_deg = int(deg.max()) if deg.size > 0 else 0
    if v_cnt >= 16 and max_deg >= 12:
        thresh = max(8, max_deg // 4)
        low_mask = deg <= thresh
        low_idx = np.flatnonzero(low_mask)
        if 0 < low_idx.size < v_cnt:
            sub_ll = pat[low_idx, :][:, low_idx]
            if sub_ll.nnz == low_idx.size:
                high_idx = np.flatnonzero(~low_mask)
                a_lh = pat[low_idx, :][:, high_idx]
                schur_adj = (pat[high_idx, :][:, high_idx] + (a_lh.T @ a_lh)).tocsc()
                high_perm = compute_fill_reducing_perm(schur_adj)
                return np.concatenate([low_idx, high_idx[high_perm]]).astype(np.int64)
    diag_shift = sp_sparse.diags(deg.astype(np.float64) + 2.0, format="csc")
    spd = (pat + diag_shift).tocsc()
    lu = splu(spd, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)
    return np.argsort(lu.perm_c).astype(np.int64)


def expand_block_symbolic_to_scalar(
    blk_sizes: np.ndarray,
    betree: np.ndarray,
    blp: np.ndarray,
    bli: np.ndarray,
    *,
    build_li: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    v_cnt = int(blk_sizes.size)
    if v_cnt == 0:
        e64 = np.empty(0, dtype=np.int64)
        return e64, e64, np.zeros(1, dtype=np.int64), e64
    bs = np.asarray(blk_sizes, dtype=np.int64)
    offs = np.empty(v_cnt + 1, dtype=np.int64)
    offs[0] = 0
    np.cumsum(bs, out=offs[1:])
    n = int(offs[v_cnt])

    etree = np.empty(n, dtype=np.int64)
    lnz = np.empty(n, dtype=np.int64)
    blnz = np.diff(blp)
    if np.all(bs == bs[0]):
        d = int(bs[0])
        c_arr = np.arange(d, dtype=np.int64)
        base_cols = offs[:-1, None] + c_arr[None, :]
        etree_2d = base_cols + 1
        last_et = np.where(betree >= 0, betree * d, -1)
        etree_2d[:, d - 1] = last_et
        etree = etree_2d.reshape(n)
        lnz_2d = (d - 1 - c_arr)[None, :] + (blnz * d)[:, None]
        lnz = lnz_2d.reshape(n)
    else:
        for k in range(v_cnt):
            c0, dk = int(offs[k]), int(bs[k])
            ps, pe = int(blp[k]), int(blp[k + 1])
            off_cnt = int(bs[bli[ps:pe]].sum()) if pe > ps else 0
            for c in range(dk):
                etree[c0 + c] = (
                    c0 + c + 1
                    if c < dk - 1
                    else (int(offs[int(betree[k])]) if int(betree[k]) >= 0 else -1)
                )
                lnz[c0 + c] = (dk - 1 - c) + off_cnt

    lp = np.empty(n + 1, dtype=np.int64)
    lp[0] = 0
    np.cumsum(lnz, out=lp[1:])
    if not build_li:
        return etree, lnz, lp, np.empty(0, dtype=np.int64)

    lnnz = int(lp[n])
    li = np.empty(lnnz, dtype=np.int64)
    if np.all(bs == bs[0]):
        d = int(bs[0])
        if lnnz > 0:
            off_rows_2d = bli[:, None] * d + np.arange(d, dtype=np.int64)[None, :]
            if d == 1:
                li[:] = bli
            else:
                off_flat = off_rows_2d.reshape(-1)
                blp_sc = blp * d
                for k in range(v_cnt):
                    c0 = k * d
                    os_, oe = int(blp_sc[k]), int(blp_sc[k + 1])
                    off_slice = off_flat[os_:oe]
                    for c in range(d):
                        p0 = int(lp[c0 + c])
                        rem = d - 1 - c
                        if rem > 0:
                            li[p0 : p0 + rem] = np.arange(c0 + c + 1, c0 + d, dtype=np.int64)
                        if oe > os_:
                            li[p0 + rem : p0 + rem + (oe - os_)] = off_slice
    else:
        for k in range(v_cnt):
            c0, dk = int(offs[k]), int(bs[k])
            ps, pe = int(blp[k]), int(blp[k + 1])
            off_parts = [
                np.arange(int(offs[int(r)]), int(offs[int(r) + 1]), dtype=np.int64)
                for r in bli[ps:pe]
            ]
            off_arr = np.concatenate(off_parts) if off_parts else np.empty(0, dtype=np.int64)
            for c in range(dk):
                p0 = int(lp[c0 + c])
                rem = dk - 1 - c
                if rem > 0:
                    li[p0 : p0 + rem] = np.arange(c0 + c + 1, c0 + dk, dtype=np.int64)
                if off_arr.size > 0:
                    li[p0 + rem : p0 + rem + off_arr.size] = off_arr
    return etree, lnz, lp, li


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
        compute_fill_reducing_perm(v_adj)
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
    "compute_fill_reducing_perm",
    "expand_block_symbolic_to_scalar",
    "qdldl_symbolic",
    "detect_banded_half_bandwidth",
    "analyze_block_sparse_pattern",
]
