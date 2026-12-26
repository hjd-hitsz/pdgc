from __future__ import annotations

from typing import Any

import numpy as np
from scipy import optimize as sp_opt

import pdgc as pg
from pdgc.compiler.passes._block_symbolic import (
    expand_block_symbolic_to_scalar,
    qdldl_symbolic,
)
from pdgc.compiler.passes._sparse_symbolic import (
    SparseTermIndices,
    analyze_sparse_pattern,
)


def test_bipartite_ordering_and_block_symbolic_expansion_exactness() -> None:
    n_hubs, n_leaves = 8, 120
    rng = np.random.default_rng(17)
    hub_idx = rng.integers(0, n_hubs, size=480, dtype=np.int64)
    leaf_idx = n_hubs + np.repeat(np.arange(n_leaves, dtype=np.int64), 4)
    term = SparseTermIndices(np.stack([hub_idx, leaf_idx], axis=1), False, ())
    fac = analyze_sparse_pattern(n_hubs + n_leaves, 3, (term,), use_rcm=True)
    assert fac.block_factor is not None
    bf = fac.block_factor
    assert bf.bperm[:n_leaves].min() >= n_hubs
    assert fac.lnnz <= fac.nnz + 3 * n_hubs * 3 * n_hubs

    et_ref, lnz_ref, lp_ref, li_ref = qdldl_symbolic(fac.n, fac.Ap, fac.Ai)
    et_exp, lnz_exp, lp_exp, li_exp = expand_block_symbolic_to_scalar(
        np.full(bf.num_blocks, 3, dtype=np.int64), bf.Betree, bf.BLp, bf.BLi, build_li=True
    )
    assert np.array_equal(et_exp, et_ref)
    assert np.array_equal(lnz_exp, lnz_ref)
    assert np.array_equal(lp_exp, lp_ref)
    assert np.array_equal(li_exp, li_ref)


def test_diagonal_damping_multiscale_sparse_lm() -> None:
    def multiscale_res(x: Any, ei: Any, ej: Any, anc_t: Any, edge_t: Any) -> tuple[Any, Any]:
        anc = 1e4 * (x[0] - anc_t)
        edge = (x[ej] - x[ei]) - edge_t
        return (anc, edge)

    dyn = {0: {0: "V"}, 1: {0: "E"}, 2: {0: "E"}, 4: {0: "E"}}
    opts = pg.SolverOptions(
        max_iter=30, tol=1e-9, gtol=1e-9, xtol=1e-10, ftol=1e-12, backend="llvm"
    )
    lm = pg.LevenbergMarquardt(
        multiscale_res, linear_solver="sparse", damping="diagonal", tau=1e-3,
        dynamic_axes=dyn, options=opts,
    )
    v_cnt = 40
    rng = np.random.default_rng(42)
    target = rng.standard_normal((v_cnt, 3))
    x0 = target + 0.3 * rng.standard_normal((v_cnt, 3))
    ei = np.arange(v_cnt - 1, dtype=np.int32)
    ej = np.arange(1, v_cnt, dtype=np.int32)
    res = lm.run(x0, ei, ej, target[0], target[ej] - target[ei])
    assert res.converged
    assert res.execution_mode == "native_fused"
    assert res.python_callbacks == 0
    assert res.num_iters <= 8
    assert np.allclose(res.params, target, atol=1e-7)


def test_retract_fn_on_manifold_unit_circle_graph() -> None:
    def s1_retract(states: Any, delta: Any) -> Any:
        c, s = states[:, 0], states[:, 1]
        d = delta[:, 0]
        cd, sd = np.cos(d), np.sin(d)
        return np.stack([c * cd - s * sd, s * cd + c * sd], axis=1)

    def s1_res(states: Any, ei: Any, ej: Any, meas_cs: Any, anchor: Any) -> tuple[Any, Any]:
        r_anc = 10.0 * (states[0] - anchor)
        si, sj = states[ei], states[ej]
        rel_c = si[:, 0] * sj[:, 0] + si[:, 1] * sj[:, 1]
        rel_s = si[:, 0] * sj[:, 1] - si[:, 1] * sj[:, 0]
        err = np.stack([rel_c - meas_cs[:, 0], rel_s - meas_cs[:, 1]], axis=1)
        return (r_anc, err)

    dyn = {0: {0: "V"}, 1: {0: "E"}, 2: {0: "E"}, 3: {0: "E"}}
    opts = pg.SolverOptions(
        max_iter=40, tol=1e-9, gtol=1e-9, xtol=1e-10, ftol=1e-12, backend="llvm"
    )
    lm = pg.LevenbergMarquardt(
        s1_res,
        linear_solver="sparse",
        damping="diagonal",
        retract_fn=s1_retract,
        tangent_dim=1,
        dynamic_axes=dyn,
        options=opts,
    )
    gn = pg.GaussNewton(
        s1_res,
        linear_solver="sparse",
        retract_fn=s1_retract,
        tangent_dim=1,
        dynamic_axes=dyn,
        options=opts,
    )

    for v_cnt in (12, 30):
        th_true = np.linspace(0.0, 2.5, v_cnt)
        truth = np.stack([np.cos(th_true), np.sin(th_true)], axis=1)
        rng = np.random.default_rng(100 + v_cnt)
        th_init = th_true + rng.normal(scale=0.25, size=v_cnt)
        th_init[0] = th_true[0]
        init = np.stack([np.cos(th_init), np.sin(th_init)], axis=1)
        ei = np.concatenate([np.arange(v_cnt - 1), np.array([v_cnt - 1])]).astype(np.int32)
        ej = np.concatenate([np.arange(1, v_cnt), np.array([0])]).astype(np.int32)
        dth = th_true[ej] - th_true[ei]
        meas = np.stack([np.cos(dth), np.sin(dth)], axis=1)
        for solver in (lm, gn):
            res = solver.run(init, ei, ej, meas, truth[0])
            assert res.converged
            assert res.execution_mode == "native_fused"
            assert res.python_callbacks == 0
            assert res.compile_count == 1
            norms = np.linalg.norm(res.params, axis=1)
            assert np.allclose(norms, 1.0, atol=1e-12)
            assert np.allclose(res.params, truth, atol=1e-7)


def test_multileaf_heterogeneous_factor_graph_block_and_scalar() -> None:
    def bi_res(params: Any, ai: Any, bi: Any, obs: Any, a0_ref: Any) -> tuple[Any, Any]:
        a_arr, b_arr = params
        anc = 5.0 * (a_arr[0] - a0_ref)
        a_sel = a_arr[ai]
        b_sel = b_arr[bi]
        pred = a_sel[:, :3] + 0.25 * a_sel[:, -3:] * b_sel + b_sel
        return (anc, pred - obs)

    for d_a in (6, 5):
        dyn = {"0": {0: "Na"}, "1": {0: "Nb"}, 1: {0: "M"}, 2: {0: "M"}, 3: {0: "M"}}
        opts = pg.SolverOptions(
            max_iter=50, tol=1e-8, gtol=1e-8, xtol=1e-10, ftol=1e-12, backend="llvm"
        )
        lm = pg.LevenbergMarquardt(
            bi_res, linear_solver="sparse", damping="diagonal", dynamic_axes=dyn, options=opts
        )
        for na, nb in ((4, 15), (6, 25)):
            rng = np.random.default_rng(200 + d_a * 10 + na)
            a_true = rng.standard_normal((na, d_a))
            b_true = rng.standard_normal((nb, 3))
            ai = np.repeat(np.arange(na, dtype=np.int32), nb)
            bi = np.tile(np.arange(nb, dtype=np.int32), na)
            obs = a_true[ai, :3] + 0.25 * a_true[ai, -3:] * b_true[bi] + b_true[bi]
            a_init = a_true + 0.15 * rng.standard_normal((na, d_a))
            b_init = b_true + 0.15 * rng.standard_normal((nb, 3))
            res = lm.run((a_init, b_init), ai, bi, obs, a_true[0])
            assert res.converged
            assert res.execution_mode == "native_fused"
            assert res.python_callbacks == 0
            assert res.compile_count == 1
            assert res.value < 1e-14

            def _scipy_res(z: np.ndarray) -> np.ndarray:
                aa = z[: na * d_a].reshape(na, d_a)
                bb = z[na * d_a :].reshape(nb, 3)
                r0, r1 = bi_res((aa, bb), ai, bi, obs, a_true[0])
                return np.concatenate([np.asarray(r0).ravel(), np.asarray(r1).ravel()])

            ref = sp_opt.least_squares(
                _scipy_res, np.concatenate([a_init.ravel(), b_init.ravel()])
            )
            assert abs(res.value - ref.cost) < 1e-10
