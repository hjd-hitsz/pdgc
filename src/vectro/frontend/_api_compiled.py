from __future__ import annotations

import functools
import inspect
import threading
import types
import weakref
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from ..compiler.runtime.cache import CacheStats, ShapePolyCache, freeze_static_value
from ..exceptions import VectroCompileError, VectroShapeError
from ..typing.pytree import PyTreeDef, tree_flatten, tree_unflatten
from ..typing.shapes import SymDim
from ._api_compile import (
    CompiledEntry,
    compile_entry_for_mode,
    match_specs_and_dims,
    split_call_inputs,
    unflatten_wrt_outputs,
    validate_tangent_trees,
)
from ._api_render import render_single_kernel_output
from .traced_array import TracedArray


def _contains_traced(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    leaves_a, _ = tree_flatten(args)
    if any(isinstance(leaf, TracedArray) for leaf in leaves_a):
        return True
    if kwargs:
        leaves_k, _ = tree_flatten(kwargs)
        if any(isinstance(leaf, TracedArray) for leaf in leaves_k):
            return True
    return False


class _FnToken:
    pass


class _BucketedEntryCache:
    def __init__(self) -> None:
        self.cache: ShapePolyCache[CompiledEntry] = ShapePolyCache()
        self._lock = threading.RLock()
        self._buckets: dict[tuple[Any, ...], list[tuple[Any, CompiledEntry]]] = {}
        self._last_evictions = 0

    def resolve(
        self,
        coarse_key: tuple[Any, ...],
        all_inputs: list[np.ndarray],
        compile_fn: Callable[[], tuple[Any, CompiledEntry]],
    ) -> tuple[CompiledEntry, dict[SymDim, int]]:
        with self._lock:
            if len(self.cache) == 0:
                self._buckets.clear()
                self._last_evictions = 0

            for entry_key, candidate in self._buckets.get(coarse_key, ()):
                specs = candidate.program.inputs + candidate.tangent_specs
                dims = match_specs_and_dims(all_inputs, specs)
                if dims is not None:
                    hit = self.cache.get(entry_key)
                    if hit is not None:
                        return hit, dims

            entry_key, entry = compile_fn()
            existing = self.cache.get(entry_key)
            if existing is not None:
                specs = existing.program.inputs + existing.tangent_specs
                dims = match_specs_and_dims(all_inputs, specs)
                assert dims is not None
                return existing, dims

            self.cache.put(entry_key, entry)
            self._buckets.setdefault(coarse_key, []).append((entry_key, entry))
            if self.cache.stats.evictions != self._last_evictions:
                live = {id(val) for val in self.cache.values()}
                pruned: dict[tuple[Any, ...], list[tuple[Any, CompiledEntry]]] = {}
                for b_key, items in self._buckets.items():
                    kept = [(k, e) for k, e in items if id(e) in live]
                    if kept:
                        pruned[b_key] = kept
                self._buckets = pruned
                self._last_evictions = self.cache.stats.evictions

            specs = entry.program.inputs + entry.tangent_specs
            dims = match_specs_and_dims(all_inputs, specs)
            assert dims is not None
            return entry, dims

    def clear(self) -> None:
        with self._lock:
            self.cache.clear()
            self._buckets.clear()
            self._last_evictions = 0


class TransformCache:
    _store = _BucketedEntryCache()
    _owners: weakref.WeakKeyDictionary[Any, tuple[_FnToken, Any]] = weakref.WeakKeyDictionary()

    @classmethod
    def cache(cls) -> ShapePolyCache[CompiledEntry]:
        return cls._store.cache

    @classmethod
    def stats(cls) -> CacheStats:
        return cls._store.cache.stats

    @classmethod
    def compile_count(cls) -> int:
        return cls._store.cache.stats.compiles

    @classmethod
    def clear(cls) -> None:
        with cls._store._lock:
            cls._store.clear()
            cls._owners.clear()

    @classmethod
    def _drop_token(cls, token: _FnToken) -> None:
        with cls._store._lock:
            stale = [k for k in cls._store._buckets if k[1] is token]
            for k in stale:
                del cls._store._buckets[k]

    @classmethod
    def resolve(
        cls,
        mode: str,
        base_fn: Callable[..., Any],
        dynamic_axes: Mapping[Any, Any] | None,
        static_argnums: tuple[int, ...],
        static_argnames: tuple[str, ...],
        backend: str,
        diff_pos: tuple[int, ...],
        primal_args: tuple[Any, ...],
        all_inputs: list[np.ndarray],
        call_coarse_key: tuple[Any, ...],
    ) -> tuple[CompiledEntry, dict[SymDim, int]]:
        if inspect.ismethod(base_fn):
            owner: Any = base_fn.__self__
            func_id: Any = base_fn.__func__
        else:
            owner = base_fn
            func_id = None

        dyn_key = None if dynamic_axes is None else freeze_static_value(dict(dynamic_axes))
        with cls._store._lock:
            try:
                owner_entry = cls._owners.get(owner)
                if owner_entry is None:
                    token = _FnToken()
                    finalizer = weakref.finalize(owner, cls._drop_token, token)
                    cls._owners[owner] = (token, finalizer)
                else:
                    token = owner_entry[0]
            except TypeError:
                entry = compile_entry_for_mode(
                    base_fn,
                    mode,
                    primal_args,
                    {},
                    argnums=diff_pos,
                    argnums_is_int=False,
                    dynamic_axes=dynamic_axes,
                    static_argnums=static_argnums,
                    static_argnames=static_argnames,
                    backend=backend,
                )
                dims = match_specs_and_dims(
                    all_inputs, entry.program.inputs + entry.tangent_specs
                )
                assert dims is not None
                return entry, dims

            coarse_key: tuple[Any, ...] = (
                mode,
                token,
                func_id,
                dyn_key,
                static_argnums,
                static_argnames,
                backend,
                diff_pos,
                call_coarse_key,
            )

            def _compile() -> tuple[Any, CompiledEntry]:
                compiled = compile_entry_for_mode(
                    base_fn,
                    mode,
                    primal_args,
                    {},
                    argnums=diff_pos,
                    argnums_is_int=False,
                    dynamic_axes=dynamic_axes,
                    static_argnums=static_argnums,
                    static_argnames=static_argnames,
                    backend=backend,
                )
                entry_key: tuple[Any, ...] = (
                    mode,
                    token,
                    func_id,
                    dyn_key,
                    static_argnums,
                    static_argnames,
                    compiled.cache_key,
                )
                return entry_key, compiled

            return cls._store.resolve(coarse_key, all_inputs, _compile)


class CompiledFunction:
    __name__: str
    __qualname__: str
    __doc__: str | None
    __wrapped__: Callable[..., Any]

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        mode: str,
        argnums: tuple[int, ...] = (),
        argnums_is_int: bool = True,
        dynamic_axes: Mapping[Any, Any] | None = None,
        static_argnums: tuple[int, ...] = (),
        static_argnames: tuple[str, ...] = (),
        backend: str = "llvm",
        has_aux: bool = False,
    ) -> None:
        if backend not in ("llvm", "interpreter"):
            raise ValueError(f"Unsupported backend: {backend!r}")
        if has_aux and mode not in ("grad", "value_and_grad"):
            raise ValueError("has_aux=True is only supported for grad and value_and_grad")
        self.fn = fn
        self.mode = mode
        self.argnums = argnums
        self.argnums_is_int = argnums_is_int
        self.dynamic_axes = None if dynamic_axes is None else dict(dynamic_axes)
        self.static_argnums = static_argnums
        self.static_argnames = static_argnames
        self.backend = backend
        self.has_aux = bool(has_aux)
        self._store = _BucketedEntryCache()
        self.cache: ShapePolyCache[CompiledEntry] = self._store.cache
        self._sig = inspect.signature(fn)
        functools.update_wrapper(self, fn, updated=())

    def __get__(self, obj: Any, objtype: Any = None) -> Any:
        if obj is None:
            return self
        return types.MethodType(self, obj)

    @property
    def compile_count(self) -> int:
        return self.cache.stats.compiles

    def _split_hvp_args(
        self, args: tuple[Any, ...]
    ) -> tuple[tuple[Any, ...], list[np.ndarray], tuple[PyTreeDef, ...]]:
        if self.argnums_is_int:
            ap = self.argnums[0]
            if len(args) < ap + 2:
                raise VectroShapeError(
                    f"hvp with argnums={ap} expects tangent argument at position {ap + 1}"
                )
            primal_args = args[: ap + 1] + args[ap + 2 :]
            tangent_trees: tuple[Any, ...] = (args[ap + 1],)
        else:
            if len(args) < 2:
                raise VectroShapeError("hvp expects (*primals, tangents)")
            raw_tans = args[-1]
            if not isinstance(raw_tans, (tuple, list)) or len(raw_tans) != len(self.argnums):
                raise VectroShapeError(
                    f"hvp tangents must be a sequence of length {len(self.argnums)}"
                )
            primal_args = args[:-1]
            tangent_trees = tuple(raw_tans)
        tan_arrays, tan_defs = validate_tangent_trees(
            primal_args, self.argnums, tangent_trees, "hvp"
        )
        return primal_args, tan_arrays, tan_defs

    def _resolve_and_prepare(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[CompiledEntry, list[np.ndarray], dict[SymDim, int]]:
        if self.mode == "hvp":
            primal_args, tan_arrays, _ = self._split_hvp_args(args)
        else:
            primal_args = args
            tan_arrays = []

        flat_arrays, _, _, coarse_key = split_call_inputs(
            self._sig,
            primal_args,
            kwargs,
            self.static_argnums,
            self.static_argnames,
        )
        all_inputs = flat_arrays + tan_arrays

        def _compile() -> tuple[Any, CompiledEntry]:
            entry = compile_entry_for_mode(
                self.fn,
                self.mode,
                primal_args,
                kwargs,
                argnums=self.argnums,
                argnums_is_int=self.argnums_is_int,
                dynamic_axes=self.dynamic_axes,
                static_argnums=self.static_argnums,
                static_argnames=self.static_argnames,
                backend=self.backend,
                has_aux=self.has_aux,
            )
            return entry.cache_key, entry

        entry, dims = self._store.resolve(coarse_key, all_inputs, _compile)
        return entry, all_inputs, dims

    def compile(self, *example_args: Any, **example_kwargs: Any) -> CompiledEntry:
        entry, _, _ = self._resolve_and_prepare(example_args, example_kwargs)
        return entry

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if _contains_traced(args, kwargs):
            if self.mode == "jit":
                return self.fn(*args, **kwargs)
            raise VectroCompileError(
                f"Cannot trace through compiled {self.mode} wrapper inside another trace"
            )

        entry, all_inputs, dims = self._resolve_and_prepare(args, kwargs)
        if entry.mode in ("jacrev", "jacfwd"):
            per_out = [
                unflatten_wrt_outputs(
                    kern.call(all_inputs, dims), entry.wrt_arg_trees, entry.argnums_is_int
                )
                for kern in entry.kernels
            ]
            return tree_unflatten(entry.program.out_treedef, per_out)
        outs = entry.kernels[0].call(all_inputs, dims)
        return render_single_kernel_output(entry, outs)


__all__ = ["CompiledFunction", "TransformCache"]
