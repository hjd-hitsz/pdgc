from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp_sparse

from ...exceptions import PDGCBoundsError
from ...typing.dtypes import is_int_dtype
from ...typing.shapes import HybridShape, SymDim
from ..ir.kernel_ir import BufferSpec
from ..ir.tensor_ir import (
    ConstPayload,
    DimSizePayload,
    ElementwisePayload,
    InputPayload,
    ScalarOp,
    TensorGraph,
    TensorNode,
    TensorOp,
)
from ._block_symbolic import (
    BlockSymbolicFactor,
    analyze_block_sparse_pattern,
    compute_fill_reducing_perm,
    detect_banded_half_bandwidth,
    expand_block_symbolic_to_scalar,
    qdldl_symbolic,
)


@dataclass(frozen=True)
class SparseTermIndices:
    block_indices: np.ndarray
    is_static_term: bool = False
    self_loop_pairs: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class SymbolicSparseFactor:
    n: int
    nnz: int
    lnnz: int
    h_buf_size: int
    perm: np.ndarray
    inv_perm: np.ndarray
    Ap: np.ndarray
    Ai: np.ndarray
    diag_pos: np.ndarray
    etree: np.ndarray
    Lnz: np.ndarray
    Lp: np.ndarray
    Li: np.ndarray
    scatter_maps: tuple[np.ndarray, ...]
    block_factor: BlockSymbolicFactor | None = None


@dataclass(frozen=True)
class SparseVarAccess:
    kind: str
    orig_node_id: int
    num_blocks: int
    idx_kind: str
    idx_input_pos: int | None
    idx_buf_name: str | None
    idx_inner_shape: tuple[int, ...]
    const_index: int
    width: int
    offset: int
    leaf_index: int = 0


@dataclass(frozen=True)
class SparseResidualTerm:
    term_index: int
    output_id: int
    batch_dim: SymDim | None
    res_dim: int
    accesses: tuple[SparseVarAccess, ...]
    local_dim: int
    self_loop_pairs: tuple[tuple[int, int], ...]
    block_nnz: int
    scatter_map_name: str


@dataclass(frozen=True)
class SparseGNPlan:
    graph: TensorGraph
    output_ids: tuple[int, ...]
    x_node_id: int
    vertex_dim: SymDim
    block_size: int
    x_shape: HybridShape
    dtype: np.dtype
    orig_inputs: tuple[BufferSpec, ...]
    terms: tuple[SparseResidualTerm, ...]
    h_len_sym: SymDim
    uses_sink: bool
    leaf_node_ids: tuple[int, ...] = ()
    leaf_vertex_dims: tuple[SymDim, ...] = ()
    leaf_state_shapes: tuple[HybridShape, ...] = ()
    leaf_block_sizes: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.leaf_node_ids:
            object.__setattr__(self, "leaf_node_ids", (self.x_node_id,))
        if not self.leaf_vertex_dims:
            object.__setattr__(self, "leaf_vertex_dims", (self.vertex_dim,))
        if not self.leaf_state_shapes:
            object.__setattr__(self, "leaf_state_shapes", (self.x_shape,))
        if not self.leaf_block_sizes:
            object.__setattr__(self, "leaf_block_sizes", (self.block_size,))

    def active_terms(self) -> tuple[SparseResidualTerm, ...]:
        return tuple(t for t in self.terms if t.local_dim > 0)

    def analyze(
        self,
        dim_values: dict[SymDim, int],
        extra_args: Sequence[np.ndarray],
        *,
        use_rcm: bool = True,
    ) -> SymbolicSparseFactor:
        n_leaves = len(self.leaf_node_ids)
        g_blk = math.gcd(*self.leaf_block_sizes)
        mults = tuple(d // g_blk for d in self.leaf_block_sizes)
        v_counts = tuple(int(dim_values[s]) for s in self.leaf_vertex_dims)
        sub_offs: list[int] = []
        cur_sub = 0
        for vc, ml in zip(v_counts, mults):
            sub_offs.append(cur_sub)
            cur_sub += vc * ml
        v_tot_sub = cur_sub

        t_indices: list[SparseTermIndices] = []
        for term in self.active_terms():
            e_cnt = 1 if term.batch_dim is None else int(dim_values[term.batch_dim])
            cols: list[np.ndarray] = []
            for acc in term.accesses:
                lf = acc.leaf_index
                vc = v_counts[lf]
                ml = mults[lf]
                off_l = sub_offs[lf]
                if acc.kind == "direct":
                    raw_idx = np.arange(vc, dtype=np.int64)[:, None]
                elif acc.kind == "gather" and acc.idx_kind == "input":
                    assert acc.idx_input_pos is not None
                    arr = np.asarray(extra_args[acc.idx_input_pos - n_leaves], dtype=np.int64)
                    raw_idx = arr.reshape(e_cnt, acc.num_blocks)
                elif acc.kind == "gather":
                    use_abs = acc.idx_kind == "const" and acc.const_index >= 0
                    val = acc.const_index if use_abs else vc + acc.const_index
                    raw_idx = np.full((e_cnt, 1), val, dtype=np.int64)
                else:
                    assert acc.idx_input_pos is not None
                    base = np.asarray(
                        extra_args[acc.idx_input_pos - n_leaves], dtype=np.int64
                    ).reshape(e_cnt, 1)
                    offs = np.arange(acc.offset, acc.offset + acc.width, dtype=np.int64)[None, :]
                    raw_idx = base + offs
                if raw_idx.size > 0 and (int(raw_idx.min()) < 0 or int(raw_idx.max()) >= vc):
                    raise PDGCBoundsError(f"Block index out of range [0, {vc})")
                if ml == 1:
                    cols.append(raw_idx + off_l)
                else:
                    sub_offs_arr = np.arange(ml, dtype=np.int64)[None, None, :]
                    sub_arr = (off_l + raw_idx[:, :, None] * ml + sub_offs_arr).reshape(
                        e_cnt, acc.num_blocks * ml
                    )
                    cols.append(sub_arr)
            bi = (
                np.concatenate(cols, axis=1)
                if e_cnt > 0
                else np.empty((0, term.local_dim // g_blk), dtype=np.int64)
            )
            t_indices.append(SparseTermIndices(bi, term.batch_dim is None, term.self_loop_pairs))
        return analyze_sparse_pattern(v_tot_sub, g_blk, t_indices, use_rcm=use_rcm)


def match_index_expr(
    nodes: list[TensorNode],
    idx_id: int,
    vertex_dim: SymDim,
    term_batch: SymDim | None,
) -> tuple[str, int | None, str | None, tuple[int, ...], int, int] | None:
    node = nodes[idx_id]
    if not is_int_dtype(node.dtype):
        return None
    if node.op == TensorOp.INPUT:
        assert isinstance(node.payload, InputPayload)
        if term_batch is None:
            if not node.shape.is_static:
                return None
        elif node.shape.batch_dims != (term_batch,):
            return None
        p = node.payload
        return ("input", p.index, p.name, node.shape.inner_shape, 0, node.shape.inner_size)
    if node.op == TensorOp.CONST and node.shape == HybridShape(()):
        assert isinstance(node.payload, ConstPayload)
        raw = node.payload.fill if node.payload.fill is not None else node.payload.value
        return None if raw is None else ("const", None, None, (), int(np.asarray(raw).item()), 1)
    if (
        node.op == TensorOp.ELEMENTWISE
        and node.shape == HybridShape(())
        and isinstance(node.payload, ElementwisePayload)
        and node.payload.scalar_op in (ScalarOp.ADD, ScalarOp.SUB)
        and len(node.args) == 2
    ):
        a0, a1 = nodes[node.args[0]], nodes[node.args[1]]
        if a0.op == TensorOp.DIM_SIZE and a1.op == TensorOp.CONST:
            assert isinstance(a0.payload, DimSizePayload) and isinstance(a1.payload, ConstPayload)
            raw = a1.payload.fill if a1.payload.fill is not None else a1.payload.value
            if a0.payload.sym == vertex_dim and raw is not None:
                c = int(np.asarray(raw).item())
                off = c if node.payload.scalar_op == ScalarOp.ADD else -c
                return ("from_end", None, None, (), off, 1)
    return None


def analyze_sparse_pattern(
    num_blocks: int,
    block_size: int,
    terms: Sequence[SparseTermIndices],
    *,
    use_rcm: bool = True,
) -> SymbolicSparseFactor:
    v_cnt, d_x = int(num_blocks), int(block_size)
    n = v_cnt * d_x
    uses_sink = any(len(t.self_loop_pairs) > 0 for t in terms)

    if n == 0:
        e64, ap0 = np.empty(0, dtype=np.int64), np.zeros(1, dtype=np.int64)
        smaps = tuple(
            np.empty(
                (t.block_indices.shape[1] * d_x * (t.block_indices.shape[1] * d_x + 1) // 2
                 + len(t.self_loop_pairs),)
                if t.is_static_term
                else (
                    0,
                    t.block_indices.shape[1] * d_x * (t.block_indices.shape[1] * d_x + 1) // 2
                    + len(t.self_loop_pairs),
                ),
                dtype=np.int32,
            )
            for t in terms
        )
        empty_bf = BlockSymbolicFactor(
            0, d_x, 0, 0, e64, e64, ap0.copy(), e64, e64, e64, e64, ap0.copy(), e64
        )
        return SymbolicSparseFactor(
            0, 0, 0, 1 if uses_sink else 0, e64, e64, ap0, e64, e64, e64, e64, ap0.copy(), e64,
            smaps, empty_bf,
        )

    row_parts: list[np.ndarray] = [np.arange(v_cnt, dtype=np.int64)]
    col_parts: list[np.ndarray] = [np.arange(v_cnt, dtype=np.int64)]
    checked_bi: list[np.ndarray] = []
    for term in terms:
        bi = np.asarray(term.block_indices, dtype=np.int64)
        if bi.size > 0 and (int(bi.min()) < 0 or int(bi.max()) >= v_cnt):
            raise PDGCBoundsError(f"Block index out of range [0, {v_cnt})")
        checked_bi.append(bi)
        k_cnt = bi.shape[1]
        if bi.shape[0] > 0 and k_cnt > 1:
            for a in range(k_cnt):
                for b in range(a + 1, k_cnt):
                    row_parts.extend((bi[:, a], bi[:, b]))
                    col_parts.extend((bi[:, b], bi[:, a]))

    all_r, all_c = np.concatenate(row_parts), np.concatenate(col_parts)
    v_adj = sp_sparse.csc_matrix(
        (np.ones(all_r.size, dtype=np.int8), (all_r, all_c)), shape=(v_cnt, v_cnt)
    )
    v_adj.sum_duplicates()
    v_perm = (
        compute_fill_reducing_perm(v_adj)
        if (use_rcm and v_cnt > 1)
        else np.arange(v_cnt, dtype=np.int64)
    )
    v_inv = np.empty(v_cnt, dtype=np.int64)
    v_inv[v_perm] = np.arange(v_cnt, dtype=np.int64)
    offsets = np.arange(d_x, dtype=np.int64)
    perm = (v_perm[:, None] * d_x + offsets[None, :]).reshape(n)
    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n, dtype=np.int64)

    upper_csc = sp_sparse.csc_matrix(sp_sparse.triu(v_adj[v_perm, :][:, v_perm], format="csc"))
    upper_csc.sum_duplicates()
    upper_csc.sort_indices()
    bap = upper_csc.indptr.astype(np.int64)
    bai = upper_csc.indices.astype(np.int64)
    bdiag_pos = bap[1:] - 1
    betree, blnz, blp, bli = qdldl_symbolic(v_cnt, bap, bai)
    blk_fac = BlockSymbolicFactor(
        v_cnt, d_x, int(bai.size), int(blp[v_cnt]), v_perm, v_inv, bap, bai, bdiag_pos,
        betree, blnz, blp, bli,
    )

    upper_coo = upper_csc.tocoo()
    rb, cb = upper_coo.row.astype(np.int64), upper_coo.col.astype(np.int64)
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

    keys = np.unique(np.concatenate(key_parts))
    nnz, ai = int(keys.size), (keys % n).astype(np.int64)
    ap = np.empty(n + 1, dtype=np.int64)
    ap[0] = 0
    np.cumsum(np.bincount(keys // n, minlength=n), out=ap[1:])
    diag_pos = ap[1:] - 1
    etree, lnz, lp, li = expand_block_symbolic_to_scalar(
        np.full(v_cnt, d_x, dtype=np.int64), betree, blp, bli, build_li=False
    )
    h_buf_size = nnz + 1 if uses_sink else nnz

    out_smaps: list[np.ndarray] = []
    for term, bi in zip(terms, checked_bi):
        e_cnt, k_cnt = bi.shape
        d_loc = k_cnt * d_x
        blk_nnz = d_loc * (d_loc + 1) // 2 + len(term.self_loop_pairs)
        if e_cnt == 0:
            out_smaps.append(np.empty((0, blk_nnz), dtype=np.int32))
            continue
        p_idx = (v_inv[bi][:, :, None] * d_x + offsets[None, None, :]).reshape(e_cnt, d_loc)
        uu, vv = np.triu_indices(d_loc)
        pu, pv = p_idx[:, uu], p_idx[:, vv]
        smap = np.searchsorted(keys, np.maximum(pu, pv) * n + np.minimum(pu, pv)).astype(np.int32)
        if term.self_loop_pairs:
            su = np.array([pair[0] for pair in term.self_loop_pairs], dtype=np.int64)
            sv = np.array([pair[1] for pair in term.self_loop_pairs], dtype=np.int64)
            pu_s, pv_s = p_idx[:, su], p_idx[:, sv]
            smap_x = np.where(pu_s == pv_s, diag_pos[pu_s], nnz).astype(np.int32)
            smap = np.concatenate([smap, smap_x], axis=1)
        smap_c = np.ascontiguousarray(smap[0] if term.is_static_term else smap, dtype=np.int32)
        out_smaps.append(smap_c)

    return SymbolicSparseFactor(
        n, nnz, int(lp[n]), h_buf_size, perm, inv_perm, ap, ai, diag_pos, etree, lnz, lp, li,
        tuple(out_smaps), blk_fac,
    )


def analyze_csc_matrix(
    mat: sp_sparse.csc_matrix, *, use_rcm: bool = True
) -> tuple[SymbolicSparseFactor, np.ndarray]:
    csc = mat.tocsc()
    assert csc.shape is not None
    n = int(csc.shape[0])
    if csc.shape != (n, n):
        raise ValueError(f"Expected square matrix, got {csc.shape}")
    if n == 0:
        e64, ap0 = np.empty(0, dtype=np.int64), np.zeros(1, dtype=np.int64)
        fac0 = SymbolicSparseFactor(
            0, 0, 0, 0, e64, e64, ap0, e64, e64, e64, e64, ap0.copy(), e64, ()
        )
        return fac0, np.empty(0, dtype=csc.dtype)
    sym_pat = (csc + csc.T).tocsc()
    sym_pat.sum_duplicates()
    perm = (
        compute_fill_reducing_perm(sym_pat)
        if (use_rcm and n > 1)
        else np.arange(n, dtype=np.int64)
    )
    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n, dtype=np.int64)
    pu, d_idx = sp_sparse.triu(csc[perm, :][:, perm], format="coo"), np.arange(n, dtype=np.int64)
    u_csc = sp_sparse.csc_matrix(
        (
            np.concatenate([pu.data, np.zeros(n, dtype=csc.dtype)]),
            (np.concatenate([pu.row.astype(np.int64), d_idx]),
             np.concatenate([pu.col.astype(np.int64), d_idx])),
        ),
        shape=(n, n),
    )
    u_csc.sum_duplicates()
    u_csc.sort_indices()
    ap, ai = u_csc.indptr.astype(np.int64), u_csc.indices.astype(np.int64)
    etree, lnz, lp, li = qdldl_symbolic(n, ap, ai)
    fac = SymbolicSparseFactor(
        n, int(ai.size), int(lp[n]), int(ai.size), perm, inv_perm, ap, ai, ap[1:] - 1,
        etree, lnz, lp, li, (),
    )
    return fac, np.ascontiguousarray(u_csc.data)


__all__ = [
    "BlockSymbolicFactor",
    "SparseTermIndices",
    "SymbolicSparseFactor",
    "SparseVarAccess",
    "SparseResidualTerm",
    "SparseGNPlan",
    "match_index_expr",
    "qdldl_symbolic",
    "detect_banded_half_bandwidth",
    "analyze_block_sparse_pattern",
    "analyze_sparse_pattern",
    "analyze_csc_matrix",
]
