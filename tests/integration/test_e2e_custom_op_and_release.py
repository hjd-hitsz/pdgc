from __future__ import annotations

import ctypes
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

import vectro as vt
from vectro.compiler.autodiff._graph_ops import GraphEmitter
from vectro.compiler.ir.tensor_ir import ScalarOp, TensorGraph
from vectro.testing import check_grad, check_numpy124_source_hygiene


def _solve_catenary_scalar(dx: float, dz: float, length: float) -> tuple[float, float]:
    rhs = float(np.sqrt(length * length - dz * dz)) / dx
    a = float(np.sqrt(max(6.0 * (rhs - 1.0), 1e-8)))
    for _ in range(30):
        sh = float(np.sinh(a))
        ch = float(np.cosh(a))
        res = sh / a - rhs
        if abs(res) < 1e-14:
            break
        d_res = (a * ch - sh) / (a * a)
        a = max(1e-8, a - res / d_res)
    c = dx / (2.0 * a)
    return a, c


def test_e2e_multi_output_custom_op_catenary_implicit_diff_and_solver() -> None:
    b_sym = vt.SymDim("B")
    f64 = np.dtype(np.float64)

    @ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))
    def catenary_c_fwd(
        ins: ctypes.Array[ctypes.c_void_p], outs: ctypes.Array[ctypes.c_void_p]
    ) -> None:
        p = ctypes.cast(ins[0], ctypes.POINTER(ctypes.c_double))
        o0 = ctypes.cast(outs[0], ctypes.POINTER(ctypes.c_double))
        o1 = ctypes.cast(outs[1], ctypes.POINTER(ctypes.c_double))
        a_val, c_val = _solve_catenary_scalar(float(p[0]), float(p[1]), float(p[2]))
        o0[0] = a_val
        o1[0] = c_val

    def make_catenary_op(name: str, c_addr: int) -> Any:
        @vt.custom_op(
            name=name,
            in_shapes=[(b_sym, 3)],
            in_dtypes=[f64],
            out_shapes=[(b_sym,), (b_sym,)],
            out_dtypes=[f64, f64],
            c_fwd_addr=c_addr,
        )
        def catenary_solve(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if params.ndim == 1:
                a_v, c_v = _solve_catenary_scalar(
                    float(params[0]), float(params[1]), float(params[2])
                )
                return np.array(a_v, dtype=f64), np.array(c_v, dtype=f64)
            n = params.shape[0]
            a_out = np.empty(n, dtype=f64)
            c_out = np.empty(n, dtype=f64)
            for i in range(n):
                a_out[i], c_out[i] = _solve_catenary_scalar(
                    float(params[i, 0]), float(params[i, 1]), float(params[i, 2])
                )
            return a_out, c_out

        @catenary_solve.vjp
        def catenary_vjp(
            graph: TensorGraph,
            in_ids: tuple[int, ...],
            out_ids: tuple[int, ...],
            cot_ids: tuple[int, ...],
        ) -> tuple[int]:
            em = GraphEmitter(graph)
            p_id = in_ids[0]
            a_id, _c_id = out_ids
            da_in, dc_in = cot_ids
            p_sh = em.node(p_id).shape
            b_sh = em.node(a_id).shape

            dx = em.slice_inner(p_id, (0,), ())
            dz = em.slice_inner(p_id, (1,), ())
            length = em.slice_inner(p_id, (2,), ())
            c_two = em.const_fill(2.0, b_sh, f64)
            a_sq = em.elem(ScalarOp.MUL, (a_id, a_id))
            sh_a = em.elem(ScalarOp.SINH, (a_id,))
            ch_a = em.elem(ScalarOp.COSH, (a_id,))
            d_g_da = em.elem(
                ScalarOp.DIV,
                (em.elem(ScalarOp.SUB, (em.elem(ScalarOp.MUL, (a_id, ch_a)), sh_a)), a_sq),
            )
            r_sq = em.elem(
                ScalarOp.SUB,
                (em.elem(ScalarOp.MUL, (length, length)), em.elem(ScalarOp.MUL, (dz, dz))),
            )
            r_val = em.elem(ScalarOp.SQRT, (r_sq,))
            dx_sq = em.elem(ScalarOp.MUL, (dx, dx))

            dc_ddx = em.elem(
                ScalarOp.DIV,
                (em.const_fill(1.0, b_sh, f64), em.elem(ScalarOp.MUL, (c_two, a_id))),
            )
            dc_da = em.elem(
                ScalarOp.NEG,
                (em.elem(ScalarOp.DIV, (dx, em.elem(ScalarOp.MUL, (c_two, a_sq)))),),
            )
            da_tot = em.elem(ScalarOp.ADD, (da_in, em.elem(ScalarOp.MUL, (dc_in, dc_da))))

            d_rhs_ddx = em.elem(ScalarOp.NEG, (em.elem(ScalarOp.DIV, (r_val, dx_sq)),))
            d_rhs_ddz = em.elem(
                ScalarOp.NEG,
                (em.elem(ScalarOp.DIV, (dz, em.elem(ScalarOp.MUL, (dx, r_val)))),),
            )
            d_rhs_dl = em.elem(ScalarOp.DIV, (length, em.elem(ScalarOp.MUL, (dx, r_val))))

            da_ddx = em.elem(ScalarOp.DIV, (d_rhs_ddx, d_g_da))
            da_ddz = em.elem(ScalarOp.DIV, (d_rhs_ddz, d_g_da))
            da_dl = em.elem(ScalarOp.DIV, (d_rhs_dl, d_g_da))

            g_dx = em.elem(
                ScalarOp.ADD,
                (em.elem(ScalarOp.MUL, (da_tot, da_ddx)), em.elem(ScalarOp.MUL, (dc_in, dc_ddx))),
            )
            g_dz = em.elem(ScalarOp.MUL, (da_tot, da_ddz))
            g_l = em.elem(ScalarOp.MUL, (da_tot, da_dl))
            grad_p = em.concat_inner(
                (g_dx, g_dz, g_l), axis=len(b_sh.dims), stack=True, out_shape=p_sh
            )
            return (grad_p,)

        return catenary_solve

    cat_py = make_catenary_op("catenary_py", 0)
    cat_c = make_catenary_op(
        "catenary_c", int(ctypes.cast(catenary_c_fwd, ctypes.c_void_p).value or 0)
    )

    def catenary_loss_py(params: np.ndarray) -> np.ndarray:
        a, c = cat_py(params)
        sag = c * (np.cosh(a) - 1.0)
        return np.sum(0.5 * (sag - 1.5) ** 2 + 0.1 * a * a + 0.1 * params[:, 1] ** 2)

    def catenary_loss_c(params: np.ndarray) -> np.ndarray:
        a, c = cat_c(params)
        sag = c * (np.cosh(a) - 1.0)
        return np.sum(0.5 * (sag - 1.5) ** 2 + 0.1 * a * a + 0.1 * params[:, 1] ** 2)

    sample = np.array(
        [[4.0, 0.5, 5.2], [6.0, -1.0, 7.5], [3.5, 0.2, 4.4]], dtype=np.float64
    )
    g_py = vt.grad(catenary_loss_py, backend="llvm")
    g_c = vt.grad(catenary_loss_c, backend="llvm")
    grad_py = g_py(sample)
    grad_c = g_c(sample)
    np.testing.assert_allclose(grad_py, grad_c, rtol=1e-12, atol=1e-12)
    check_grad(catenary_loss_py, g_py, sample, eps=1e-6, rtol=1e-7, atol=1e-7)
    check_grad(catenary_loss_c, g_c, sample, eps=1e-6, rtol=1e-7, atol=1e-7)

    cat_bounds = (
        np.broadcast_to(np.array([1.0, -2.0, 4.0]), sample.shape).copy(),
        np.broadcast_to(np.array([8.0, 2.0, 12.0]), sample.shape).copy(),
    )
    lbfgs_py = vt.LBFGS(
        catenary_loss_py,
        bounds=cat_bounds,
        options=vt.SolverOptions(max_iter=80, tol=1e-7, gtol=1e-7, backend="llvm"),
    )
    res_py_solver = lbfgs_py.run(sample)
    assert res_py_solver.converged
    assert res_py_solver.value < float(catenary_loss_py(sample))
    assert all(p.native_runner is None for p in lbfgs_py.cache.values())

    lbfgs_c = vt.LBFGS(
        catenary_loss_c,
        bounds=cat_bounds,
        options=vt.SolverOptions(max_iter=80, tol=1e-7, gtol=1e-7, backend="llvm"),
    )
    res_c_solver = lbfgs_c.run(sample)
    assert res_c_solver.converged
    assert res_c_solver.python_callbacks == 0
    assert all(p.native_runner is not None for p in lbfgs_c.cache.values())
    assert abs(res_c_solver.value - res_py_solver.value) < 1e-8
    np.testing.assert_allclose(res_c_solver.params, res_py_solver.params, rtol=1e-4, atol=1e-4)


def test_release_exports_numpy124_hygiene_and_pure_wheel(tmp_path: Path) -> None:
    required_exports = {
        "get_version",
        "VectroError",
        "VectroUnsupportedOpError",
        "VectroTypeError",
        "VectroShapeError",
        "VectroScopeError",
        "VectroCompileError",
        "VectroBoundsError",
        "SymDim",
        "HybridShape",
        "DimExpr",
        "FlatLayout",
        "PyTreeDef",
        "tree_flatten",
        "tree_unflatten",
        "tree_map",
        "jit",
        "grad",
        "value_and_grad",
        "vjp",
        "jvp",
        "hvp",
        "jacrev",
        "jacfwd",
        "cond",
        "scatter_add",
        "scatter_add_2d",
        "custom_op",
        "trsm",
        "logsumexp",
        "SolverOptions",
        "SolverResult",
        "SolverState",
        "SolverStatus",
        "LBFGS",
        "LBFGSB",
        "BFGS",
        "BatchedBFGS",
        "DenseNewton",
        "BatchedNewton",
        "NewtonCG",
        "TrustRegionNewtonCG",
        "GaussNewton",
        "LevenbergMarquardt",
        "AugmentedLagrangian",
        "SQP",
    }
    missing = required_exports - set(vt.__all__)
    assert not missing, f"Missing top-level exports: {sorted(missing)}"
    for name in required_exports:
        assert hasattr(vt, name)

    repo_root = Path(__file__).resolve().parents[2]
    check_numpy124_source_hygiene(repo_root / "src" / "vectro")

    out_dir = tmp_path / "wheelhouse"
    out_dir.mkdir()
    proc = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(out_dir)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"uv build failed:\n{proc.stdout}\n{proc.stderr}"
    wheels = list(out_dir.glob("*.whl"))
    assert len(wheels) == 1
    wheel_path = wheels[0]
    assert wheel_path.name.endswith("-py3-none-any.whl"), f"Unexpected wheel tag: {wheel_path.name}"
    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = zf.namelist()
    assert "vectro/__init__.py" in names
    assert "vectro/py.typed" in names
    assert not any(n.endswith((".so", ".pyd", ".dylib")) for n in names)
    assert sys.version_info >= (3, 10)
