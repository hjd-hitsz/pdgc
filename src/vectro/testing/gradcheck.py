from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..exceptions import VectroShapeError, VectroTypeError
from ..typing.dtypes import is_float_dtype
from ..typing.pytree import PyTreeDef, tree_flatten, tree_unflatten


class _TreeVectorSpace:
    def __init__(self, template: Any) -> None:
        leaves, treedef = tree_flatten(template)
        self.treedef: PyTreeDef = treedef
        shapes: list[tuple[int, ...]] = []
        dtypes: list[np.dtype] = []
        offsets: list[tuple[int, int]] = []
        cursor = 0
        for idx, leaf in enumerate(leaves):
            arr = np.asarray(leaf)
            if not is_float_dtype(arr.dtype):
                raise VectroTypeError(
                    f"Finite-difference check requires float leaves, got {arr.dtype} at leaf {idx}"
                )
            shapes.append(arr.shape)
            dtypes.append(arr.dtype)
            offsets.append((cursor, cursor + arr.size))
            cursor += arr.size
        self.shapes: tuple[tuple[int, ...], ...] = tuple(shapes)
        self.dtypes: tuple[np.dtype, ...] = tuple(dtypes)
        self.offsets: tuple[tuple[int, int], ...] = tuple(offsets)
        self.size: int = cursor

    def pack(self, tree: Any) -> np.ndarray:
        leaves, treedef = tree_flatten(tree)
        if treedef != self.treedef:
            raise VectroShapeError("PyTree structure mismatch in gradcheck")
        flat = np.empty(self.size, dtype=np.float64)
        for idx, (leaf, shape, (start, end)) in enumerate(
            zip(leaves, self.shapes, self.offsets)
        ):
            arr = np.asarray(leaf, dtype=np.float64)
            if arr.shape != shape:
                raise VectroShapeError(
                    f"Leaf {idx} shape mismatch in gradcheck: {arr.shape} vs {shape}"
                )
            if end > start:
                flat[start:end] = arr.reshape(-1)
        return flat

    def unpack(self, flat: np.ndarray) -> Any:
        leaves: list[np.ndarray] = []
        for shape, dt, (start, end) in zip(self.shapes, self.dtypes, self.offsets):
            leaves.append(flat[start:end].astype(dt, copy=False).reshape(shape))
        return tree_unflatten(self.treedef, leaves)


def check_grad(
    f: Callable[[Any], Any],
    grad_fn: Callable[[Any], Any],
    x: Any,
    *,
    eps: float = 1e-6,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> None:
    x_space = _TreeVectorSpace(x)
    x_flat = x_space.pack(x)
    y0 = np.asarray(f(x))
    if y0.size != 1:
        raise VectroShapeError(f"check_grad requires scalar output, got shape {y0.shape}")
    analytic = x_space.pack(grad_fn(x))
    fd = np.empty(x_space.size, dtype=np.float64)
    for i in range(x_space.size):
        xp = x_flat.copy()
        xm = x_flat.copy()
        xp[i] += eps
        xm[i] -= eps
        fp = float(np.asarray(f(x_space.unpack(xp)), dtype=np.float64).reshape(()))
        fm = float(np.asarray(f(x_space.unpack(xm)), dtype=np.float64).reshape(()))
        fd[i] = (fp - fm) / (2.0 * eps)
    np.testing.assert_allclose(analytic, fd, rtol=rtol, atol=atol)


def check_jvp(
    f: Callable[[Any], Any],
    jvp_fn: Callable[[Any, Any], Any],
    x: Any,
    v: Any,
    *,
    eps: float = 1e-6,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> None:
    x_space = _TreeVectorSpace(x)
    x_flat = x_space.pack(x)
    v_flat = x_space.pack(v)
    y_space = _TreeVectorSpace(f(x))
    analytic = y_space.pack(jvp_fn(x, v))
    yp = y_space.pack(f(x_space.unpack(x_flat + eps * v_flat)))
    ym = y_space.pack(f(x_space.unpack(x_flat - eps * v_flat)))
    fd = (yp - ym) / (2.0 * eps)
    np.testing.assert_allclose(analytic, fd, rtol=rtol, atol=atol)


def check_vjp(
    f: Callable[[Any], Any],
    vjp_fn: Callable[[Any, Any], Any],
    x: Any,
    cotangent: Any,
    *,
    eps: float = 1e-6,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> None:
    x_space = _TreeVectorSpace(x)
    x_flat = x_space.pack(x)
    y_space = _TreeVectorSpace(f(x))
    cot_flat = y_space.pack(cotangent)
    analytic = x_space.pack(vjp_fn(x, cotangent))
    fd = np.empty(x_space.size, dtype=np.float64)
    for i in range(x_space.size):
        xp = x_flat.copy()
        xm = x_flat.copy()
        xp[i] += eps
        xm[i] -= eps
        yp = y_space.pack(f(x_space.unpack(xp)))
        ym = y_space.pack(f(x_space.unpack(xm)))
        fd[i] = float(np.dot(cot_flat, yp - ym)) / (2.0 * eps)
    np.testing.assert_allclose(analytic, fd, rtol=rtol, atol=atol)


def check_hvp(
    f: Callable[[Any], Any],
    hvp_fn: Callable[[Any, Any], Any],
    x: Any,
    v: Any,
    *,
    eps: float = 1e-4,
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> None:
    x_space = _TreeVectorSpace(x)
    x_flat = x_space.pack(x)
    v_flat = x_space.pack(v)
    y0 = np.asarray(f(x))
    if y0.size != 1:
        raise VectroShapeError(f"check_hvp requires scalar output, got shape {y0.shape}")
    analytic = x_space.pack(hvp_fn(x, v))
    fd = np.empty(x_space.size, dtype=np.float64)
    step_v = eps * v_flat
    for i in range(x_space.size):
        x_pp = x_flat + step_v
        x_pm = x_flat - step_v
        x_mp = x_flat + step_v
        x_mm = x_flat - step_v
        x_pp[i] += eps
        x_pm[i] += eps
        x_mp[i] -= eps
        x_mm[i] -= eps
        f_pp = float(np.asarray(f(x_space.unpack(x_pp)), dtype=np.float64).reshape(()))
        f_pm = float(np.asarray(f(x_space.unpack(x_pm)), dtype=np.float64).reshape(()))
        f_mp = float(np.asarray(f(x_space.unpack(x_mp)), dtype=np.float64).reshape(()))
        f_mm = float(np.asarray(f(x_space.unpack(x_mm)), dtype=np.float64).reshape(()))
        fd[i] = (f_pp - f_pm - f_mp + f_mm) / (4.0 * eps * eps)
    np.testing.assert_allclose(analytic, fd, rtol=rtol, atol=atol)


def check_jacobian(
    f: Callable[[Any], Any],
    jac_fn: Callable[[Any], Any],
    x: Any,
    *,
    eps: float = 1e-6,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> None:
    x_space = _TreeVectorSpace(x)
    x_flat = x_space.pack(x)
    y_space = _TreeVectorSpace(f(x))
    raw_jac = np.asarray(jac_fn(x), dtype=np.float64)
    expected_2d = (y_space.size, x_space.size)
    if raw_jac.shape == expected_2d:
        analytic = raw_jac
    elif (
        len(x_space.shapes) == 1
        and len(y_space.shapes) == 1
        and raw_jac.shape == (*y_space.shapes[0], *x_space.shapes[0])
    ):
        analytic = raw_jac.reshape(expected_2d)
    else:
        raise VectroShapeError(
            f"Jacobian shape mismatch: got {raw_jac.shape}, expected {expected_2d}"
        )
    fd = np.empty(expected_2d, dtype=np.float64)
    for i in range(x_space.size):
        xp = x_flat.copy()
        xm = x_flat.copy()
        xp[i] += eps
        xm[i] -= eps
        yp = y_space.pack(f(x_space.unpack(xp)))
        ym = y_space.pack(f(x_space.unpack(xm)))
        fd[:, i] = (yp - ym) / (2.0 * eps)
    np.testing.assert_allclose(analytic, fd, rtol=rtol, atol=atol)


__all__ = [
    "check_grad",
    "check_jvp",
    "check_vjp",
    "check_hvp",
    "check_jacobian",
]
