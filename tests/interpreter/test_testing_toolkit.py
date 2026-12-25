from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vectro.exceptions import VectroShapeError, VectroTypeError
from vectro.testing import (
    assert_allclose_tree,
    check_grad,
    check_hvp,
    check_jacobian,
    check_jvp,
    check_numpy124_source_hygiene,
    check_vjp,
    check_zero_batch_safety,
)


def test_check_grad_pytree_and_errors() -> None:
    def f(tree: dict[str, Any]) -> np.ndarray:
        a = np.asarray(tree["a"], dtype=np.float64)
        b0, b1 = tree["b"]
        b0_arr = np.asarray(b0, dtype=np.float64)
        b1_arr = np.asarray(b1, dtype=np.float64)
        return np.sum(np.sin(a) * a) + np.sum(b0_arr**3) + b1_arr**2 * 2.5

    def g(tree: dict[str, Any]) -> dict[str, Any]:
        a = np.asarray(tree["a"], dtype=np.float64)
        b0, b1 = tree["b"]
        b0_arr = np.asarray(b0, dtype=np.float64)
        b1_arr = np.asarray(b1, dtype=np.float64)
        return {
            "a": np.sin(a) + a * np.cos(a),
            "b": (3.0 * b0_arr**2, 5.0 * b1_arr),
        }

    x = {
        "a": np.array([[0.3, -0.7], [1.1, 0.5]], dtype=np.float64),
        "b": (np.array([0.4, -0.9, 1.2], dtype=np.float64), np.array(0.8, dtype=np.float64)),
    }
    check_grad(f, g, x)

    def bad_g(tree: dict[str, object]) -> dict[str, object]:
        out = g(tree)
        out["a"] = np.asarray(out["a"]) + 0.1
        return out

    with pytest.raises(AssertionError):
        check_grad(f, bad_g, x)

    with pytest.raises(VectroShapeError):
        check_grad(lambda z: z, lambda z: z, np.array([1.0, 2.0]))

    with pytest.raises(VectroTypeError):
        check_grad(lambda z: np.sum(z), lambda z: z, np.array([1, 2], dtype=np.int32))


def test_check_jvp_and_vjp_pytree() -> None:
    def f(x: tuple[np.ndarray, np.ndarray]) -> dict[str, np.ndarray]:
        a, b = x
        return {"p": a * b + np.sin(a), "q": np.asarray(np.sum(a**2 + 2.0 * b))}

    def jvp_fn(
        x: tuple[np.ndarray, np.ndarray], v: tuple[np.ndarray, np.ndarray]
    ) -> dict[str, np.ndarray]:
        a, b = x
        da, db = v
        return {
            "p": (b + np.cos(a)) * da + a * db,
            "q": np.asarray(np.sum(2.0 * a * da + 2.0 * db)),
        }

    def vjp_fn(
        x: tuple[np.ndarray, np.ndarray], cot: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        a, b = x
        cp, cq = cot["p"], cot["q"]
        return (cp * (b + np.cos(a)) + 2.0 * cq * a, cp * a + 2.0 * cq * np.ones_like(b))

    x = (np.array([0.4, -0.6, 1.2]), np.array([1.5, 0.2, -0.8]))
    v = (np.array([0.3, -0.5, 0.7]), np.array([-0.2, 0.9, 0.1]))
    cot = {"p": np.array([1.1, -0.4, 0.8]), "q": np.array(0.6)}

    check_jvp(f, jvp_fn, x, v)
    check_vjp(f, vjp_fn, x, cot)

    with pytest.raises(AssertionError):
        check_jvp(f, lambda z, t: {"p": jvp_fn(z, t)["p"] + 0.05, "q": jvp_fn(z, t)["q"]}, x, v)
    with pytest.raises(AssertionError):
        check_vjp(f, lambda z, c: (vjp_fn(z, c)[0] + 0.05, vjp_fn(z, c)[1]), x, cot)


def test_check_hvp_and_jacobian() -> None:
    def scalar_f(x: dict[str, np.ndarray]) -> np.ndarray:
        u, w = x["u"], x["w"]
        return np.sum(u**3) + np.sum(np.cos(w)) + np.sum(u * w**2)

    def hvp_fn(x: dict[str, np.ndarray], v: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        u, w = x["u"], x["w"]
        vu, vw = v["u"], v["w"]
        hu = 6.0 * u * vu + 2.0 * w * vw
        hw = 2.0 * w * vu + (-np.cos(w) + 2.0 * u) * vw
        return {"u": hu, "w": hw}

    x = {"u": np.array([0.5, -0.8, 1.1]), "w": np.array([0.3, 0.9, -0.4])}
    v = {"u": np.array([-0.2, 0.6, 0.4]), "w": np.array([0.7, -0.3, 0.5])}
    check_hvp(scalar_f, hvp_fn, x, v)

    with pytest.raises(AssertionError):
        check_hvp(
            scalar_f,
            lambda z, t: {"u": hvp_fn(z, t)["u"] + 0.2, "w": hvp_fn(z, t)["w"]},
            x,
            v,
        )

    w_mat = np.array([[1.2, -0.5, 0.7], [0.3, 1.4, -0.2]], dtype=np.float64)

    def vec_f(z: np.ndarray) -> np.ndarray:
        return w_mat @ np.sin(z) + np.array([z[0] * z[1], z[2] ** 2])

    def vec_jac(z: np.ndarray) -> np.ndarray:
        j = w_mat * np.cos(z)[None, :]
        j[0, 0] += z[1]
        j[0, 1] += z[0]
        j[1, 2] += 2.0 * z[2]
        return j

    z0 = np.array([0.4, -0.9, 0.7], dtype=np.float64)
    check_jacobian(vec_f, vec_jac, z0)
    check_jacobian(
        lambda a: np.sin(a),
        lambda a: np.diag(np.cos(a.reshape(-1))).reshape(2, 2, 2, 2),
        np.array([[0.2, 0.5], [-0.3, 0.7]]),
    )
    with pytest.raises(VectroShapeError):
        check_jacobian(vec_f, lambda _: np.zeros((3, 3)), z0)


def test_parity_helpers_and_numpy124_hygiene(tmp_path: Path) -> None:
    tree_a = {
        "x": np.array([1.0, 2.0]),
        "m": np.array([True, False]),
        "i": np.array([3, 4], dtype=np.int32),
    }
    tree_b = {
        "x": np.array([1.0, 2.0 + 1e-9]),
        "m": np.array([True, False]),
        "i": np.array([3, 4], dtype=np.int32),
    }
    assert_allclose_tree(tree_a, tree_b, rtol=1e-6)

    with pytest.raises(AssertionError):
        assert_allclose_tree(
            {"x": np.array([1.0], dtype=np.float32)},
            {"x": np.array([1.0], dtype=np.float64)},
            check_dtype=True,
        )

    out = check_zero_batch_safety(
        lambda a: (a * 2.0, np.sum(a, axis=0, dtype=a.dtype)),
        np.empty((0, 3), dtype=np.float32),
        expected_shapes=[(0, 3), (3,)],
        expected_dtypes=[np.float32, np.float32],
    )
    assert out[0].shape == (0, 3)

    with pytest.raises(RuntimeWarning):
        check_zero_batch_safety(lambda: np.array([1.0]) / np.array([0.0]))

    repo_src = Path(__file__).resolve().parents[2] / "src" / "vectro"
    check_numpy124_source_hygiene(repo_src)

    bad_snippets = [
        "import numpy.lib.array_utils\n",
        "from numpy.lib import array_utils\n",
        "import numpy as np\nx = np.lib.array_utils.normalize_axis_tuple(0, 2)\n",
        "import numpy as np\nx = np.matrix_transpose(a)\n",
        "import numpy as np\nx = np.astype(a, np.float32)\n",
        "import numpy as np\nx = np.clip(a, min=0.0, max=1.0)\n",
    ]
    for idx, snippet in enumerate(bad_snippets):
        f = tmp_path / f"bad_{idx}.py"
        f.write_text(snippet, encoding="utf-8")
        with pytest.raises(AssertionError):
            check_numpy124_source_hygiene(f)

    guarded = tmp_path / "guarded.py"
    guarded.write_text(
        "import numpy as np\n"
        "try:\n"
        "    from numpy.lib.array_utils import normalize_axis_tuple\n"
        "except ImportError:\n"
        "    pass\n"
        "if hasattr(np, 'matrix_transpose'):\n"
        "    fn = np.matrix_transpose\n",
        encoding="utf-8",
    )
    check_numpy124_source_hygiene(guarded)
