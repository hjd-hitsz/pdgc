from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...typing.shapes import DimExpr, HybridShape, SymDim
from ..ir import kernel_ir as kir
from ._sparse_symbolic import SparseVarAccess


@dataclass(frozen=True)
class QPChannelSpec:
    name: str
    is_eq: bool
    shape: HybridShape
    rows_expr: DimExpr
    a_is_const: bool
    const_a_ir: kir.KernelIR | None
    a_out_idx: int | None
    b_out_idx: int
    l_out_idx: int | None
    u_out_idx: int | None


@dataclass(frozen=True)
class QPDensePlan:
    structure_kind: str
    n: int
    dtype: np.dtype
    eval_ir: kir.KernelIR
    const_p_ir: kir.KernelIR | None
    p_is_const: bool
    a_is_const: bool
    p_out_idx: int | None
    q_out_idx: int
    c0_out_idx: int
    channels: tuple[QPChannelSpec, ...]
    eq_count_expr: DimExpr
    in_count_expr: DimExpr
    lx_out_idx: int | None
    ux_out_idx: int | None
    has_dyn_ineq_l: bool
    has_dyn_ineq_u: bool
    sym_dims: tuple[SymDim, ...]
    n_theta: int

    def kkt_dim(self, dim_values: dict[SymDim, int]) -> int:
        return self.n + self.eq_count_expr.eval(dim_values)


@dataclass(frozen=True)
class QPObjTerm:
    term_index: int
    body_id: int
    batch_dim: SymDim | None
    accesses: tuple[SparseVarAccess, ...]
    local_dim: int
    self_loop_pairs: tuple[tuple[int, int], ...]
    block_nnz: int
    scatter_map_name: str
    rel_offsets: tuple[int, ...] | None


@dataclass(frozen=True)
class QPLocalConTerm:
    term_index: int
    orig_leaf_idx: int
    is_eq: bool
    is_saddle: bool
    is_global: bool
    output_id: int
    l_id: int | None
    u_id: int | None
    batch_dim: SymDim | None
    res_dim: int
    rows_expr: DimExpr
    accesses: tuple[SparseVarAccess, ...]
    local_dim: int
    self_loop_pairs: tuple[tuple[int, int], ...]
    block_nnz: int
    scatter_map_name: str
    rel_offsets: tuple[int, ...] | None
    base_theta_pos: int | None
    base_idx_dtype: np.dtype | None
    acc_theta_info: tuple[tuple[int | None, np.dtype | None], ...] = ()


@dataclass(frozen=True)
class QPBandedPlan:
    structure_kind: str
    vertex_dim: SymDim
    block_size: int
    half_bandwidth: int
    dtype: np.dtype
    base_eval_ir: kir.KernelIR
    local_terms: tuple[QPLocalConTerm, ...]
    local_eval_irs: tuple[kir.KernelIR, ...]
    bounds_eval_ir: kir.KernelIR | None
    has_dyn_lx: bool
    has_dyn_ux: bool
    p_is_const: bool
    a_is_const: bool
    sym_dims: tuple[SymDim, ...]
    n_theta: int

    def kkt_dim(self, dim_values: dict[SymDim, int]) -> int:
        return int(dim_values[self.vertex_dim]) * self.block_size


@dataclass(frozen=True)
class QPSparsePlan:
    structure_kind: str
    vertex_dim: SymDim
    block_size: int
    dtype: np.dtype
    base_eval_ir: kir.KernelIR
    base_terms: tuple[QPObjTerm, ...]
    local_terms: tuple[QPLocalConTerm, ...]
    local_eval_irs: tuple[kir.KernelIR, ...]
    saddle_terms: tuple[QPLocalConTerm, ...]
    saddle_eval_irs: tuple[kir.KernelIR, ...]
    bounds_eval_ir: kir.KernelIR | None
    has_dyn_lx: bool
    has_dyn_ux: bool
    p_is_const: bool
    a_is_const: bool
    h_len_sym: SymDim
    a_nnz_sym: SymDim
    uses_base_sink: bool
    sym_dims: tuple[SymDim, ...]
    n_theta: int

    def kkt_dim(self, dim_values: dict[SymDim, int]) -> int:
        n_v = int(dim_values[self.vertex_dim]) * self.block_size
        m_sad = sum(t.rows_expr.eval(dim_values) for t in self.saddle_terms)
        return n_v + m_sad


@dataclass(frozen=True)
class QPChainConChannel:
    orig_leaf_idx: int
    kind: str
    rows_per_item: int
    rows_expr: DimExpr
    has_l: bool
    has_u: bool


@dataclass(frozen=True)
class QPChainPlan:
    structure_kind: str
    t_dim: SymDim
    tp1_dim: SymDim
    d_z: int
    d_w: int
    z_leaf_idx: int
    w_leaf_idx: int
    fix_z0: bool
    sign_dyn: int
    sign_init: int
    dyn_leaf_first: bool
    idx_theta_pos: int | None
    idx_dtype: np.dtype | None
    dtype: np.dtype
    eval_ir: kir.KernelIR
    stage_m: int
    term_m: int
    init_m: int
    ineq_channels: tuple[QPChainConChannel, ...]
    has_dyn_lx: bool
    has_dyn_ux: bool
    p_is_const: bool
    a_is_const: bool
    sym_dims: tuple[SymDim, ...]
    n_theta: int

    def kkt_dim(self, dim_values: dict[SymDim, int]) -> int:
        t_v = int(dim_values[self.t_dim])
        tp1_v = int(dim_values[self.tp1_dim])
        n_primal = tp1_v * self.d_z + t_v * self.d_w
        n_eq = (tp1_v if self.fix_z0 else t_v) * self.d_z
        return n_primal + n_eq


__all__ = [
    "QPChannelSpec",
    "QPDensePlan",
    "QPObjTerm",
    "QPLocalConTerm",
    "QPBandedPlan",
    "QPSparsePlan",
    "QPChainConChannel",
    "QPChainPlan",
]
