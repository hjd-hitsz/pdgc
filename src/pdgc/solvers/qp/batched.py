from __future__ import annotations

from typing import Any

import numpy as np

from ...compiler.runtime.cuda.device_array import (
    DeviceArray,
    has_cuda_array_interface,
    is_device_array,
)
from ._native_qp_runner import run_batched_qp
from .solver import _build_qp_options
from .types import BatchedQPResult, QPOptions, QPWarmStart


class BatchedQP:
    def __init__(
        self,
        n: int,
        m: int,
        *,
        dtype: Any = np.float64,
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
        ni, mi = int(n), int(m)
        if ni < 0 or mi < 0:
            raise ValueError(f"BatchedQP dimensions must be non-negative, got n={ni}, m={mi}")
        dt = np.dtype(dtype)
        if dt not in (np.dtype(np.float64), np.dtype(np.float32)):
            raise ValueError(f"BatchedQP dtype must be float64 or float32, got {dt}")
        opts = _build_qp_options(
            options,
            max_outer=max_outer, max_inner=max_inner,
            eps_abs=eps_abs, eps_rel=eps_rel,
            sigma_init=sigma_init, rho_init=rho_init, delta_init=delta_init,
            ruiz_iters=ruiz_iters, solve_mode=solve_mode,
            linear_solver=linear_solver, backend=backend,
        )
        if opts.solve_mode != "ssn":
            raise ValueError(f"BatchedQP supports solve_mode='ssn', got {opts.solve_mode!r}")
        if opts.linear_solver not in ("auto", "dense"):
            raise ValueError(
                f"BatchedQP supports linear_solver 'auto' or 'dense', got {opts.linear_solver!r}"
            )
        self.n = ni
        self.m = mi
        self.dtype = dt
        self.options = opts
        self._compile_count = 0

    def solve(
        self,
        P: Any,
        q: Any,
        A: Any = None,
        l: Any = None,
        u: Any = None,
        lx: Any = None,
        ux: Any = None,
        *,
        warm_start: QPWarmStart | None = None,
    ) -> BatchedQPResult:
        n, m, dt = self.n, self.m, self.dtype
        is_cuda = self.options.backend == "cuda"
        if is_cuda and is_device_array(q):
            q_arr: Any = q
            if q_arr.dtype != dt:
                raise ValueError(f"Expected q dtype {dt}, got {q_arr.dtype}")
        elif is_cuda and has_cuda_array_interface(q):
            q_arr = DeviceArray.from_cuda_array_interface(q)
            if q_arr.dtype != dt:
                raise ValueError(f"Expected q dtype {dt}, got {q_arr.dtype}")
        else:
            q_arr = np.ascontiguousarray(q, dtype=dt)
        if q_arr.ndim != 2 or q_arr.shape[1] != n:
            raise ValueError(f"Expected q shape (B, {n}), got {q_arr.shape}")
        batch_size = int(q_arr.shape[0])

        if m > 0 and (A is None or l is None or u is None):
            raise ValueError("A, l, and u are required when m > 0")
        raw_map: dict[str, Any] = {
            "P": P,
            "A": np.empty((batch_size, 0, n), dtype=dt) if (m == 0 and A is None) else A,
            "l": np.empty((batch_size, 0), dtype=dt) if (m == 0 and l is None) else l,
            "u": np.empty((batch_size, 0), dtype=dt) if (m == 0 and u is None) else u,
            "lx": np.full((batch_size, n), -np.inf, dtype=dt) if lx is None else lx,
            "ux": np.full((batch_size, n), np.inf, dtype=dt) if ux is None else ux,
        }
        arrs: dict[str, Any] = {}
        for name, raw in raw_map.items():
            if is_cuda and is_device_array(raw):
                if raw.dtype != dt:
                    raise ValueError(f"Expected {name} dtype {dt}, got {raw.dtype}")
                arrs[name] = raw
            elif is_cuda and has_cuda_array_interface(raw):
                dev_arr = DeviceArray.from_cuda_array_interface(raw)
                if dev_arr.dtype != dt:
                    raise ValueError(f"Expected {name} dtype {dt}, got {dev_arr.dtype}")
                arrs[name] = dev_arr
            else:
                arrs[name] = np.ascontiguousarray(raw, dtype=dt)
        p_arr = arrs["P"]
        a_arr = arrs["A"]
        l_arr = arrs["l"]
        u_arr = arrs["u"]
        lx_arr = arrs["lx"]
        ux_arr = arrs["ux"]
        if p_arr.shape != (batch_size, n, n):
            raise ValueError(f"Expected P shape ({batch_size}, {n}, {n}), got {p_arr.shape}")
        if a_arr.shape != (batch_size, m, n):
            raise ValueError(f"Expected A shape ({batch_size}, {m}, {n}), got {a_arr.shape}")
        if l_arr.shape != (batch_size, m) or u_arr.shape != (batch_size, m):
            raise ValueError(f"Expected l/u shape ({batch_size}, {m})")
        if lx_arr.shape != (batch_size, n) or ux_arr.shape != (batch_size, n):
            raise ValueError(f"Expected lx/ux shape ({batch_size}, {n})")

        res, compiled = run_batched_qp(
            n, m, p_arr, q_arr, a_arr, l_arr, u_arr, lx_arr, ux_arr,
            self.options, warm_start=warm_start, compile_count=max(self._compile_count, 1),
        )
        if compiled:
            self._compile_count = 1
        return res


__all__ = ["BatchedQP"]
