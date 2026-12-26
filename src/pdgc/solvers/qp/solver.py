from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse as sp_sparse

from ...compiler.passes._sparse_symbolic import BlockSymbolicFactor
from ...compiler.runtime.llvm._solver_qp_sparse import SparseKKTSymbolic
from ._native_qp_runner import _NativeQPRegistry, run_dense_qp, run_sparse_qp
from ._structured_eq import (
    _resolve_float_dtype,
    solve_banded_eq_native,
    solve_block_sparse_eq_native,
    solve_chain_eq_native,
)
from .types import QPOptions, QPProblem, QPResult, QPWarmStart


def _canonical_sparse_pair(
    P: Any, A: Any, n: int, m: int, dtype: np.dtype
) -> tuple[sp_sparse.csc_matrix, sp_sparse.csc_matrix]:
    p_u = sp_sparse.csc_matrix(sp_sparse.triu(sp_sparse.csc_matrix(P, dtype=dtype)))
    p_u.sum_duplicates()
    p_u.sort_indices()
    if p_u.shape != (n, n):
        raise ValueError(f"Expected P shape ({n}, {n}), got {p_u.shape}")
    if m == 0:
        a_c = sp_sparse.csc_matrix((0, n), dtype=dtype)
    else:
        a_c = sp_sparse.csc_matrix(A, dtype=dtype)
        a_c.sum_duplicates()
        a_c.sort_indices()
    if a_c.shape != (m, n):
        raise ValueError(f"Expected A shape ({m}, {n}), got {a_c.shape}")
    return p_u, a_c


def _build_qp_options(
    options: QPOptions | None,
    *,
    max_outer: int | None,
    max_inner: int | None,
    eps_abs: float | None,
    eps_rel: float | None,
    sigma_init: float | None,
    rho_init: float | None,
    delta_init: float | None,
    ruiz_iters: int | None,
    solve_mode: str | None,
    linear_solver: str | None,
    backend: str | None,
) -> QPOptions:
    individual = (
        max_outer, max_inner, eps_abs, eps_rel, sigma_init, rho_init,
        delta_init, ruiz_iters, solve_mode, linear_solver, backend,
    )
    if options is not None and any(v is not None for v in individual):
        raise ValueError("Cannot pass both 'options' and individual option kwargs")
    if options is not None:
        opts = options
    else:
        d = QPOptions()
        opts = QPOptions(
            max_outer=d.max_outer if max_outer is None else int(max_outer),
            max_inner=d.max_inner if max_inner is None else int(max_inner),
            eps_abs=d.eps_abs if eps_abs is None else float(eps_abs),
            eps_rel=d.eps_rel if eps_rel is None else float(eps_rel),
            sigma_init=d.sigma_init if sigma_init is None else float(sigma_init),
            rho_init=d.rho_init if rho_init is None else float(rho_init),
            delta_init=d.delta_init if delta_init is None else float(delta_init),
            ruiz_iters=d.ruiz_iters if ruiz_iters is None else int(ruiz_iters),
            solve_mode=d.solve_mode if solve_mode is None else solve_mode,
            linear_solver=d.linear_solver if linear_solver is None else linear_solver,
            backend=d.backend if backend is None else backend,
        )
    if opts.backend not in ("llvm", "cuda"):
        raise ValueError(f"Unsupported QP backend: {opts.backend!r}")
    if opts.solve_mode not in ("ssn", "admm_polish"):
        raise ValueError(f"Unsupported QP solve_mode: {opts.solve_mode!r}")
    if opts.linear_solver not in (
        "auto", "dense", "qdldl", "block_ldl", "banded", "chain", "pcg"
    ):
        raise ValueError(f"Unsupported QP linear_solver: {opts.linear_solver!r}")
    return opts


class QP:
    def __init__(
        self,
        P: Any = None,
        q: Any = None,
        A: Any = None,
        l: Any = None,
        u: Any = None,
        lx: Any = None,
        ux: Any = None,
        *,
        problem: QPProblem | None = None,
        options: QPOptions | None = None,
        max_outer: int | None = None,
        max_inner: int | None = None,
        eps_abs: float | None = None,
        eps_rel: float | None = None,
        sigma_init: float | None = None,
        rho_init: float | None = None,
        delta_init: float | None = None,
        ruiz_iters: int | None = None,
        solve_mode: str | None = None,
        linear_solver: str | None = None,
        backend: str | None = None,
    ) -> None:
        if isinstance(P, QPProblem):
            if any(v is not None for v in (q, A, l, u, lx, ux, problem)):
                raise ValueError("Cannot mix QPProblem with separate matrix arguments")
            prob = P
        elif problem is not None:
            if any(v is not None for v in (P, q, A, l, u, lx, ux)):
                raise ValueError("Cannot pass both 'problem' and matrix arguments")
            prob = problem
        else:
            if P is None or q is None:
                raise ValueError("Both 'P' and 'q' must be provided")
            prob = QPProblem(P=P, q=q, A=A, l=l, u=u, lx=lx, ux=ux)

        self.options = _build_qp_options(
            options,
            max_outer=max_outer, max_inner=max_inner,
            eps_abs=eps_abs, eps_rel=eps_rel,
            sigma_init=sigma_init, rho_init=rho_init, delta_init=delta_init,
            ruiz_iters=ruiz_iters, solve_mode=solve_mode,
            linear_solver=linear_solver, backend=backend,
        )
        p_raw, a_raw = prob.P, prob.A
        q_arr = np.asarray(prob.q)
        if q_arr.ndim != 1:
            raise ValueError(f"Expected 1D q, got shape {q_arr.shape}")
        n = int(q_arr.shape[0])
        is_sparse = sp_sparse.issparse(p_raw) or (a_raw is not None and sp_sparse.issparse(a_raw))
        dt = _resolve_float_dtype(
            np.dtype(p_raw.dtype), np.dtype(q_arr.dtype),
            *([] if a_raw is None else [np.dtype(a_raw.dtype)]),
        )
        if a_raw is None:
            if prob.l is not None or prob.u is not None:
                raise ValueError("Cannot specify l/u when A is None")
            m = 0
        else:
            if prob.l is None or prob.u is None:
                raise ValueError("Both l and u must be provided when A is given")
            m = int(a_raw.shape[0])

        self._n, self._m, self._dtype = n, m, dt
        self._q = np.ascontiguousarray(q_arr, dtype=dt)
        self._l = (
            np.empty(0, dtype=dt)
            if m == 0
            else np.ascontiguousarray(np.asarray(prob.l, dtype=dt).reshape(m), dtype=dt)
        )
        self._u = (
            np.empty(0, dtype=dt)
            if m == 0
            else np.ascontiguousarray(np.asarray(prob.u, dtype=dt).reshape(m), dtype=dt)
        )
        self._lx = (
            np.full(n, -np.inf, dtype=dt)
            if prob.lx is None
            else np.ascontiguousarray(np.asarray(prob.lx, dtype=dt).reshape(n), dtype=dt)
        )
        self._ux = (
            np.full(n, np.inf, dtype=dt)
            if prob.ux is None
            else np.ascontiguousarray(np.asarray(prob.ux, dtype=dt).reshape(n), dtype=dt)
        )

        ls = self.options.linear_solver
        if ls == "auto":
            use_sparse = is_sparse or (self.options.solve_mode == "admm_polish")
        elif ls == "dense":
            if self.options.solve_mode == "admm_polish":
                raise ValueError("linear_solver='dense' does not support solve_mode='admm_polish'")
            use_sparse = False
        elif ls == "qdldl":
            use_sparse = True
        else:
            raise ValueError(
                f"Unsupported linear_solver for QP.solve(): {ls!r}; "
                "use solve_banded_eq/solve_block_sparse_eq/solve_chain_eq"
            )
        self._use_sparse = use_sparse
        self._p_dense: np.ndarray | None = None
        self._a_dense: np.ndarray | None = None
        self._p_csc: sp_sparse.csc_matrix | None = None
        self._a_csc: sp_sparse.csc_matrix | None = None
        self._sym_kkt: SparseKKTSymbolic | None = None
        self._sym_key: tuple[Any, ...] | None = None
        self._lx_cache: np.ndarray | None = None
        self._dinv_cache: np.ndarray | None = None
        self._factor_valid = 0
        self._compiled_keys: set[tuple[Any, ...]] = set()

        if use_sparse:
            a_src = sp_sparse.csc_matrix((0, n), dtype=dt) if a_raw is None else a_raw
            self._p_csc, self._a_csc = _canonical_sparse_pair(p_raw, a_src, n, m, dt)
        else:
            p_d = np.ascontiguousarray(
                p_raw.toarray() if sp_sparse.issparse(p_raw) else np.asarray(p_raw), dtype=dt
            )
            if p_d.shape != (n, n):
                raise ValueError(f"Expected P shape ({n}, {n}), got {p_d.shape}")
            a_d = (
                np.empty((0, n), dtype=dt)
                if a_raw is None
                else np.ascontiguousarray(
                    a_raw.toarray() if sp_sparse.issparse(a_raw) else np.asarray(a_raw), dtype=dt
                )
            )
            if a_d.shape != (m, n):
                raise ValueError(f"Expected A shape ({m}, {n}), got {a_d.shape}")
            self._p_dense, self._a_dense = p_d, a_d

    def _ensure_sparse_symbolic(self) -> SparseKKTSymbolic:
        assert self._p_csc is not None and self._a_csc is not None
        if self._sym_kkt is None:
            sym, key = _NativeQPRegistry.get_sparse_sym(
                self._n, self._m, self._p_csc, self._a_csc
            )
            self._sym_kkt, self._sym_key = sym, key
            self._lx_cache = np.zeros(max(sym.kkt_lnnz, 1), dtype=self._dtype)
            self._dinv_cache = np.zeros(max(self._n + self._m, 1), dtype=self._dtype)
            self._factor_valid = 0
        return self._sym_kkt

    def update(
        self,
        *,
        q: Any = None,
        l: Any = None,
        u: Any = None,
        lx: Any = None,
        ux: Any = None,
        P_data: Any = None,
        A_data: Any = None,
        P: Any = None,
        A: Any = None,
    ) -> None:
        dt, n, m = self._dtype, self._n, self._m
        if P is not None and P_data is not None:
            raise ValueError("Cannot pass both 'P' and 'P_data'")
        if A is not None and A_data is not None:
            raise ValueError("Cannot pass both 'A' and 'A_data'")
        for name, raw, exp_len, attr in (
            ("q", q, n, "_q"), ("l", l, m, "_l"), ("u", u, m, "_u"),
            ("lx", lx, n, "_lx"), ("ux", ux, n, "_ux"),
        ):
            if raw is not None:
                arr = np.asarray(raw, dtype=dt)
                if arr.shape != (exp_len,):
                    raise ValueError(f"Expected {name} shape ({exp_len},), got {arr.shape}")
                setattr(self, attr, np.ascontiguousarray(arr, dtype=dt))

        if P_data is not None:
            if not self._use_sparse or self._p_csc is None:
                raise ValueError("P_data update requires sparse QP mode")
            pd_arr = np.asarray(P_data, dtype=dt)
            if pd_arr.shape != self._p_csc.data.shape:
                raise ValueError(
                    f"Expected P_data shape {self._p_csc.data.shape}, got {pd_arr.shape}"
                )
            self._p_csc.data = np.ascontiguousarray(pd_arr, dtype=dt)
            self._factor_valid = 0
        if A_data is not None:
            if not self._use_sparse or self._a_csc is None:
                raise ValueError("A_data update requires sparse QP mode")
            ad_arr = np.asarray(A_data, dtype=dt)
            if ad_arr.shape != self._a_csc.data.shape:
                raise ValueError(
                    f"Expected A_data shape {self._a_csc.data.shape}, got {ad_arr.shape}"
                )
            self._a_csc.data = np.ascontiguousarray(ad_arr, dtype=dt)
            self._factor_valid = 0

        if P is not None or A is not None:
            if self._use_sparse:
                assert self._p_csc is not None and self._a_csc is not None
                p_c, a_c = _canonical_sparse_pair(
                    self._p_csc if P is None else P, self._a_csc if A is None else A, n, m, dt
                )
                self._p_csc, self._a_csc = p_c, a_c
                old_key = self._sym_key
                sym, new_key = _NativeQPRegistry.get_sparse_sym(n, m, p_c, a_c)
                if new_key != old_key:
                    self._sym_kkt, self._sym_key = sym, new_key
                    self._lx_cache = np.zeros(max(sym.kkt_lnnz, 1), dtype=dt)
                    self._dinv_cache = np.zeros(max(n + m, 1), dtype=dt)
                self._factor_valid = 0
            else:
                if P is not None:
                    p_d = np.ascontiguousarray(
                        P.toarray() if sp_sparse.issparse(P) else np.asarray(P), dtype=dt
                    )
                    if p_d.shape != (n, n):
                        raise ValueError(f"Expected P shape ({n}, {n}), got {p_d.shape}")
                    self._p_dense = p_d
                if A is not None:
                    a_d = np.ascontiguousarray(
                        A.toarray() if sp_sparse.issparse(A) else np.asarray(A), dtype=dt
                    )
                    if a_d.shape != (m, n):
                        raise ValueError(f"Expected A shape ({m}, {n}), got {a_d.shape}")
                    self._a_dense = a_d

    def solve(
        self, warm_start: QPWarmStart | None = None, *, retain_kkt: bool = False
    ) -> QPResult:
        if self._use_sparse:
            assert self._p_csc is not None and self._a_csc is not None
            sym = self._ensure_sparse_symbolic()
            if self._n > 0:
                self._compiled_keys.add(("sparse", self._dtype.name))
            res, new_valid = run_sparse_qp(
                self._p_csc, self._q, self._a_csc, self._l, self._u, self._lx, self._ux,
                self.options, sym, warm_start=warm_start,
                lx_cache=self._lx_cache, dinv_cache=self._dinv_cache,
                factor_valid=self._factor_valid, retain_kkt=retain_kkt,
                compile_count=len(self._compiled_keys),
            )
            self._factor_valid = new_valid
            return res
        assert self._p_dense is not None and self._a_dense is not None
        if self._n > 0:
            self._compiled_keys.add(("dense", self._dtype.name))
        return run_dense_qp(
            self._p_dense, self._q, self._a_dense, self._l, self._u, self._lx, self._ux,
            self.options, warm_start=warm_start, retain_kkt=retain_kkt,
            compile_count=len(self._compiled_keys),
        )

    @staticmethod
    def solve_banded_eq(
        band_blocks: np.ndarray,
        rhs: np.ndarray,
        *,
        shift: np.ndarray | None = None,
        signs: np.ndarray | None = None,
        reg_eps: float = 0.0,
        reg_delta: float = 0.0,
    ) -> QPResult:
        return solve_banded_eq_native(
            band_blocks, rhs, shift=shift, signs=signs, reg_eps=reg_eps, reg_delta=reg_delta
        )

    @staticmethod
    def solve_block_sparse_eq(
        fac: BlockSymbolicFactor,
        block_values: np.ndarray,
        rhs: np.ndarray,
        *,
        shift: np.ndarray | None = None,
        signs: np.ndarray | None = None,
        reg_eps: float = 0.0,
        reg_delta: float = 0.0,
    ) -> QPResult:
        return solve_block_sparse_eq_native(
            fac, block_values, rhs, shift=shift, signs=signs, reg_eps=reg_eps, reg_delta=reg_delta
        )

    @staticmethod
    def solve_chain_eq(
        Q: np.ndarray,
        S: np.ndarray,
        R: np.ndarray,
        q: np.ndarray,
        r: np.ndarray,
        F: np.ndarray,
        G: np.ndarray,
        c: np.ndarray,
        *,
        z_init: np.ndarray | None = None,
        nu_bar: np.ndarray | None = None,
        fix_z0: bool = True,
        sigma: float = 0.0,
        delta: float = 0.0,
    ) -> QPResult:
        return solve_chain_eq_native(
            Q, S, R, q, r, F, G, c,
            z_init=z_init, nu_bar=nu_bar, fix_z0=fix_z0, sigma=sigma, delta=delta,
        )


__all__ = ["QP"]
