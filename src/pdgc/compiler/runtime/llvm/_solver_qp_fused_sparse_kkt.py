from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import llvmlite.ir as ir
import numpy as np
from scipy import sparse as sp_sparse

from ....exceptions import PDGCBoundsError
from ....typing.shapes import SymDim
from ...passes._qp_plan_types import QPSparsePlan
from ...passes._sparse_symbolic import SparseVarAccess
from ._ir_kit import emit_counted_loop
from ._solver_common import emit_vec_fill
from ._solver_qp_sparse_sym import SparseKKTSymbolic, build_sparse_kkt_symbolic
from .scalar_emit import llvm_const


@dataclass(frozen=True)
class SparseFusedSymbolic:
    kkt: SparseKKTSymbolic
    p_ap: np.ndarray
    p_ai: np.ndarray
    p_nnz: int
    p_buf_size: int
    a_ap: np.ndarray
    a_ai: np.ndarray
    a_nnz: int
    base_smaps: tuple[np.ndarray, ...]
    local_kkt_smaps: tuple[np.ndarray, ...]
    saddle_smaps: tuple[np.ndarray, ...]


def _extract_term_block_indices(
    v_cnt: int,
    e_cnt: int,
    accesses: tuple[SparseVarAccess, ...],
    acc_theta_info: tuple[tuple[int | None, np.dtype | None], ...],
    extra_args: Sequence[np.ndarray],
) -> np.ndarray:
    if e_cnt == 0:
        nb = sum(a.num_blocks for a in accesses)
        return np.empty((0, nb), dtype=np.int64)
    cols: list[np.ndarray] = []
    for pos, acc in enumerate(accesses):
        tpos = acc_theta_info[pos][0] if pos < len(acc_theta_info) else (
            acc.idx_input_pos - 1 if acc.idx_input_pos is not None else None
        )
        if acc.kind == "direct":
            cols.append(np.arange(v_cnt, dtype=np.int64)[:, None])
        elif acc.kind == "gather" and acc.idx_kind == "input":
            assert tpos is not None
            arr = np.asarray(extra_args[tpos], dtype=np.int64)
            cols.append(arr.reshape(e_cnt, acc.num_blocks))
        elif acc.kind == "gather":
            use_abs = acc.idx_kind == "const" and acc.const_index >= 0
            val = acc.const_index if use_abs else v_cnt + acc.const_index
            cols.append(np.full((e_cnt, 1), val, dtype=np.int64))
        else:
            assert tpos is not None
            base = np.asarray(extra_args[tpos], dtype=np.int64).reshape(e_cnt, 1)
            offs = np.arange(acc.offset, acc.offset + acc.width, dtype=np.int64)[None, :]
            cols.append(base + offs)
    bi = np.concatenate(cols, axis=1)
    if bi.size > 0 and (int(bi.min()) < 0 or int(bi.max()) >= v_cnt):
        raise PDGCBoundsError(f"Block index out of range [0, {v_cnt})")
    return bi


def build_sparse_fused_symbolic(
    plan: QPSparsePlan,
    dim_values: dict[SymDim, int],
    extra_args: Sequence[np.ndarray],
    *,
    use_rcm: bool = True,
) -> SparseFusedSymbolic:
    v_cnt = int(dim_values[plan.vertex_dim])
    d_x = plan.block_size
    n = v_cnt * d_x
    offsets = np.arange(d_x, dtype=np.int64)

    base_bis: list[np.ndarray] = []
    for t in plan.base_terms:
        if t.local_dim == 0:
            continue
        e_cnt = 1 if t.batch_dim is None else int(dim_values[t.batch_dim])
        base_bis.append(_extract_term_block_indices(v_cnt, e_cnt, t.accesses, (), extra_args))

    local_bis: list[np.ndarray] = []
    for lt in plan.local_terms:
        e_cnt = 1 if lt.batch_dim is None else int(dim_values[lt.batch_dim])
        local_bis.append(
            _extract_term_block_indices(v_cnt, e_cnt, lt.accesses, lt.acc_theta_info, extra_args)
        )

    if n == 0:
        p_keys = np.empty(0, dtype=np.int64)
        p_ap = np.zeros(1, dtype=np.int64)
        p_ai = np.empty(0, dtype=np.int64)
        p_csc = sp_sparse.csc_matrix((0, 0), dtype=np.float64)
    else:
        v_rows: list[np.ndarray] = [np.arange(v_cnt, dtype=np.int64)]
        v_cols: list[np.ndarray] = [np.arange(v_cnt, dtype=np.int64)]
        for bi in (*base_bis, *local_bis):
            if bi.shape[0] > 0 and bi.shape[1] > 1:
                k_cnt = bi.shape[1]
                for a in range(k_cnt):
                    for b in range(a + 1, k_cnt):
                        v_rows.extend((bi[:, a], bi[:, b]))
                        v_cols.extend((bi[:, b], bi[:, a]))
        all_r, all_c = np.concatenate(v_rows), np.concatenate(v_cols)
        ones_v = np.ones(all_r.size, dtype=np.int8)
        upper_b = sp_sparse.triu(
            sp_sparse.coo_matrix((ones_v, (all_r, all_c)), shape=(v_cnt, v_cnt)),
            format="coo",
        )
        rb, cb = upper_b.row.astype(np.int64), upper_b.col.astype(np.int64)
        dmask = rb == cb
        key_parts: list[np.ndarray] = []
        if np.any(dmask):
            du, dv = np.triu_indices(d_x)
            db = rb[dmask]
            key_parts.append(
                (db[:, None] * d_x + dv[None, :]).reshape(-1) * n
                + (db[:, None] * d_x + du[None, :]).reshape(-1)
            )
        if np.any(~dmask):
            or_b, oc_b = rb[~dmask], cb[~dmask]
            key_parts.append(
                (oc_b[:, None] * d_x + np.tile(offsets, d_x)[None, :]).reshape(-1) * n
                + (or_b[:, None] * d_x + np.repeat(offsets, d_x)[None, :]).reshape(-1)
            )
        p_keys = np.unique(np.concatenate(key_parts))
        p_ai = (p_keys % n).astype(np.int64)
        p_ap = np.empty(n + 1, dtype=np.int64)
        p_ap[0] = 0
        np.cumsum(np.bincount(p_keys // n, minlength=n), out=p_ap[1:])
        p_csc = sp_sparse.csc_matrix(
            (np.ones(p_keys.size, dtype=np.float64), p_ai, p_ap), shape=(n, n)
        )

    p_nnz = int(p_ai.size)
    p_diag_pos = p_ap[1:] - 1 if n > 0 else np.empty(0, dtype=np.int64)
    p_buf_size = p_nnz + 1 if plan.uses_base_sink else p_nnz

    def _build_sym_smap(
        bi: np.ndarray,
        is_static: bool,
        sl_pairs: tuple[tuple[int, int], ...],
        out_map: np.ndarray | None,
        sink_idx: int,
    ) -> np.ndarray:
        e_cnt, k_cnt = bi.shape
        d_loc = k_cnt * d_x
        blk_nnz = d_loc * (d_loc + 1) // 2 + len(sl_pairs)
        if e_cnt == 0 or n == 0:
            return np.empty((blk_nnz,) if is_static else (0, blk_nnz), dtype=np.int32)
        g_idx = (bi[:, :, None] * d_x + offsets[None, None, :]).reshape(e_cnt, d_loc)
        uu, vv = np.triu_indices(d_loc)
        gu, gv = g_idx[:, uu], g_idx[:, vv]
        pos_p = np.searchsorted(p_keys, np.maximum(gu, gv) * n + np.minimum(gu, gv))
        smap = (out_map[pos_p] if out_map is not None else pos_p).astype(np.int32)
        if sl_pairs:
            su = np.array([pr[0] for pr in sl_pairs], dtype=np.int64)
            sv = np.array([pr[1] for pr in sl_pairs], dtype=np.int64)
            gus, gvs = g_idx[:, su], g_idx[:, sv]
            d_slot = out_map[p_diag_pos[gus]] if out_map is not None else p_diag_pos[gus]
            smap_x = np.where(gus == gvs, d_slot, sink_idx).astype(np.int32)
            smap = np.concatenate([smap, smap_x], axis=1)
        return np.ascontiguousarray(smap[0] if is_static else smap, dtype=np.int32)

    base_smaps: list[np.ndarray] = []
    bi_iter = iter(base_bis)
    for t in plan.base_terms:
        if t.local_dim == 0:
            continue
        base_smaps.append(
            _build_sym_smap(next(bi_iter), t.batch_dim is None, t.self_loop_pairs, None, p_nnz)
        )

    m_sad = 0
    sad_key_parts: list[np.ndarray] = []
    sad_raw_keys: list[tuple[np.ndarray, np.ndarray, int, int]] = []
    for st in plan.saddle_terms:
        e_cnt = 1 if st.batch_dim is None else int(dim_values[st.batch_dim])
        m_s = e_cnt * st.res_dim
        if st.is_global:
            if v_cnt > 0 and m_s > 0:
                vs = np.arange(v_cnt, dtype=np.int64)[:, None, None]
                rs = np.arange(st.res_dim, dtype=np.int64)[None, :, None]
                cs = offsets[None, None, :]
                col_g = (vs * d_x + cs)
                row_g = m_sad + rs
                col_f = np.broadcast_to(col_g, (v_cnt, st.res_dim, d_x)).reshape(-1)
                row_f = np.broadcast_to(row_g, (v_cnt, st.res_dim, d_x)).reshape(-1)
                sad_raw_keys.append((col_f, row_f, m_s, v_cnt * st.res_dim * d_x))
            else:
                empty_i = np.empty(0, dtype=np.int64)
                sad_raw_keys.append((empty_i, empty_i, m_s, 0))
        else:
            bi = _extract_term_block_indices(
                v_cnt, e_cnt, st.accesses, st.acc_theta_info, extra_args
            )
            if e_cnt > 0 and st.local_dim > 0:
                g_cols = (bi[:, :, None] * d_x + offsets[None, None, :]).reshape(
                    e_cnt, 1, st.local_dim
                )
                e_rows = (
                    m_sad
                    + np.arange(e_cnt, dtype=np.int64)[:, None] * st.res_dim
                    + np.arange(st.res_dim, dtype=np.int64)[None, :]
                )[:, :, None]
                col_f = np.broadcast_to(g_cols, (e_cnt, st.res_dim, st.local_dim)).reshape(-1)
                row_f = np.broadcast_to(e_rows, (e_cnt, st.res_dim, st.local_dim)).reshape(-1)
                sad_raw_keys.append((col_f, row_f, m_s, e_cnt * st.res_dim * st.local_dim))
            else:
                empty_i = np.empty(0, dtype=np.int64)
                sad_raw_keys.append((empty_i, empty_i, m_s, 0))
        m_sad += m_s

    if m_sad == 0 or n == 0 or not any(c.size > 0 for c, _, _, _ in sad_raw_keys):
        a_ap = np.zeros(n + 1, dtype=np.int64)
        a_ai = np.empty(0, dtype=np.int64)
        a_csc = sp_sparse.csc_matrix((m_sad, n), dtype=np.float64)
        saddle_smaps = tuple(np.empty(0, dtype=np.int32) for _ in plan.saddle_terms)
    else:
        for col_f, row_f, _, _ in sad_raw_keys:
            if col_f.size > 0:
                sad_key_parts.append(col_f * m_sad + row_f)
        a_keys = np.unique(np.concatenate(sad_key_parts))
        a_ai = (a_keys % m_sad).astype(np.int64)
        a_ap = np.empty(n + 1, dtype=np.int64)
        a_ap[0] = 0
        np.cumsum(np.bincount(a_keys // m_sad, minlength=n), out=a_ap[1:])
        a_csc = sp_sparse.csc_matrix(
            (np.ones(a_keys.size, dtype=np.float64), a_ai, a_ap), shape=(m_sad, n)
        )
        saddle_smaps = tuple(
            np.ascontiguousarray(
                np.searchsorted(a_keys, col_f * m_sad + row_f), dtype=np.int32
            )
            if col_f.size > 0
            else np.empty(0, dtype=np.int32)
            for col_f, row_f, _, _ in sad_raw_keys
        )

    kkt = build_sparse_kkt_symbolic(n, m_sad, p_csc, a_csc, use_rcm=use_rcm)
    local_kkt_smaps = tuple(
        _build_sym_smap(
            bi, lt.batch_dim is None, lt.self_loop_pairs, kkt.p_to_kkt, kkt.kkt_nnz
        )
        for lt, bi in zip(plan.local_terms, local_bis)
    )
    return SparseFusedSymbolic(
        kkt=kkt,
        p_ap=p_ap,
        p_ai=p_ai,
        p_nnz=p_nnz,
        p_buf_size=p_buf_size,
        a_ap=a_ap,
        a_ai=a_ai,
        a_nnz=int(a_ai.size),
        base_smaps=tuple(base_smaps),
        local_kkt_smaps=local_kkt_smaps,
        saddle_smaps=saddle_smaps,
    )


def emit_sparse_fused_kkt_assemble(
    b: Any,
    plan: QPSparsePlan,
    n_v: Any,
    m_sad: Any,
    p_nnz: Any,
    a_nnz: Any,
    kkt_nnz: Any,
    p_ax: Any,
    a_ax: Any,
    p_to_k: Any,
    a_to_k: Any,
    a_row: Any,
    perm_p: Any,
    act_sad: Any,
    act_loc: Any,
    act_bx: Any,
    is_eq_sad: Any,
    e_loc_counts: Sequence[Any],
    a_loc_ptrs: Sequence[Any],
    l_smap_ptrs: Sequence[Any],
    sigma: Any,
    delta: Any,
    rho: Any,
    kkt_ax: Any,
    dshift: Any,
) -> None:
    dt = plan.dtype
    i8, i64 = ir.IntType(8), ir.IntType(64)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    zf, one_f, neg1 = llvm_const(dt, 0.0), llvm_const(dt, 1.0), llvm_const(dt, -1.0)
    neg_inv_r, neg_d = b.fneg(b.fdiv(one_f, rho)), b.fneg(delta)
    fn = b.function

    emit_vec_fill(b, kkt_ax, zf, b.add(kkt_nnz, z1), "ska_z")
    with emit_counted_loop(b, z0, p_nnz, 1, "ska_p") as idx:
        b.store(b.load(b.gep(p_ax, [idx])), b.gep(kkt_ax, [b.load(b.gep(p_to_k, [idx]))]))
    with emit_counted_loop(b, z0, a_nnz, 1, "ska_a") as idx:
        row = b.load(b.gep(a_row, [idx]))
        a_act = b.icmp_signed("!=", b.load(b.gep(act_sad, [row])), ir.Constant(i8, 0))
        val = b.select(a_act, b.load(b.gep(a_ax, [idx])), zf)
        b.store(val, b.gep(kkt_ax, [b.load(b.gep(a_to_k, [idx]))]))

    row_base: Any = z0
    for t, ec, a_p, sm_p in zip(plan.local_terms, e_loc_counts, a_loc_ptrs, l_smap_ptrs):
        c_r = ir.Constant(i64, t.res_dim)
        c_rld = ir.Constant(i64, t.res_dim * t.local_dim)
        c_bnnz = ir.Constant(i64, t.block_nnz)
        with emit_counted_loop(b, z0, ec, 1, f"ska_l{t.term_index}") as ev:
            ae_b = b.mul(ev, c_rld)
            re_b = b.add(row_base, b.mul(ev, c_r))
            sm_b = b.mul(ev, c_bnnz)
            for r in range(t.res_dim):
                ri = b.add(re_b, ir.Constant(i64, r))
                is_act = b.icmp_signed("!=", b.load(b.gep(act_loc, [ri])), ir.Constant(i8, 0))
                do_bb = fn.append_basic_block(f"skl_d_{t.term_index}_{r}")
                nx_bb = fn.append_basic_block(f"skl_n_{t.term_index}_{r}")
                b.cbranch(is_act, do_bb, nx_bb)
                b.position_at_end(do_bb)
                ar_o = b.add(ae_b, ir.Constant(i64, r * t.local_dim))
                a_vals = [
                    b.load(b.gep(a_p, [b.add(ar_o, ir.Constant(i64, u))]))
                    for u in range(t.local_dim)
                ]
                ra_vals = [b.fmul(rho, v) for v in a_vals]
                p_k = 0
                for u in range(t.local_dim):
                    for v in range(u, t.local_dim):
                        sm_i = b.add(sm_b, ir.Constant(i64, p_k))
                        pos = b.sext(b.load(b.gep(sm_p, [sm_i])), i64)
                        kp = b.gep(kkt_ax, [pos])
                        b.store(b.fadd(b.load(kp), b.fmul(ra_vals[u], a_vals[v])), kp)
                        p_k += 1
                for u, v in t.self_loop_pairs:
                    sm_i = b.add(sm_b, ir.Constant(i64, p_k))
                    pos = b.sext(b.load(b.gep(sm_p, [sm_i])), i64)
                    kp = b.gep(kkt_ax, [pos])
                    b.store(b.fadd(b.load(kp), b.fmul(ra_vals[u], a_vals[v])), kp)
                    p_k += 1
                b.branch(nx_bb)
                b.position_at_end(nx_bb)
        row_base = b.add(row_base, b.mul(ec, c_r))

    with emit_counted_loop(b, z0, b.add(n_v, m_sad), 1, "ska_d") as k:
        orig = b.load(b.gep(perm_p, [k]))
        pr_bb, du_bb, nx_bb = (fn.append_basic_block(s) for s in ("skd_p", "skd_d", "skd_n"))
        b.cbranch(b.icmp_signed("<", orig, n_v), pr_bb, du_bb)
        b.position_at_end(pr_bb)
        ba = b.icmp_signed("!=", b.load(b.gep(act_bx, [orig])), ir.Constant(i8, 0))
        b.store(b.fadd(sigma, b.select(ba, rho, zf)), b.gep(dshift, [k]))
        b.branch(nx_bb)
        b.position_at_end(du_bb)
        row = b.sub(orig, n_v)
        eq_on = b.icmp_signed("!=", b.load(b.gep(is_eq_sad, [row])), ir.Constant(i8, 0))
        in_on = b.icmp_signed("!=", b.load(b.gep(act_sad, [row])), ir.Constant(i8, 0))
        d_val = b.select(eq_on, neg_d, b.select(in_on, neg_inv_r, neg1))
        b.store(d_val, b.gep(dshift, [k]))
        b.branch(nx_bb)
        b.position_at_end(nx_bb)


__all__ = [
    "SparseFusedSymbolic",
    "build_sparse_fused_symbolic",
    "emit_sparse_fused_kkt_assemble",
]
