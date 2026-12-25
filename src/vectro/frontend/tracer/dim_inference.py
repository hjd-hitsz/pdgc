from __future__ import annotations

from collections.abc import Iterable

from ...exceptions import VectroShapeError
from ...typing.shapes import HybridShape, SymDim


class DimInference:
    def __init__(self) -> None:
        self._parent: dict[SymDim, SymDim] = {}
        self._concrete: dict[SymDim, int] = {}
        self._demoted: dict[SymDim, int] = {}
        self._locked: set[SymDim] = set()
        self._explicit: set[SymDim] = set()
        self._provisional: set[SymDim] = set()
        self._reserved_names: set[str] = set()
        self._counter: int = 0

    def clone(self) -> DimInference:
        copy = DimInference()
        copy.copy_from(self)
        return copy

    def copy_from(self, other: DimInference) -> None:
        self._parent = dict(other._parent)
        self._concrete = dict(other._concrete)
        self._demoted = dict(other._demoted)
        self._locked = set(other._locked)
        self._explicit = set(other._explicit)
        self._provisional = set(other._provisional)
        self._reserved_names = set(other._reserved_names)
        self._counter = other._counter

    def reserve_name(self, name: str) -> None:
        self._reserved_names.add(name)

    def register(
        self,
        sym: SymDim,
        concrete_len: int,
        *,
        locked: bool = True,
        provisional: bool = False,
        explicit: bool = False,
    ) -> SymDim:
        length = int(concrete_len)
        if length < 0:
            raise VectroShapeError(f"Negative concrete length for {sym.name}: {length}")
        if sym in self._parent:
            root = self.find(sym)
            existing = self._demoted[root] if root in self._demoted else self._concrete[root]
            if existing != length:
                raise VectroShapeError(
                    f"Inconsistent concrete length for {sym.name}: {existing} vs {length}"
                )
            if locked:
                if root in self._demoted:
                    raise VectroShapeError(f"Cannot lock already-demoted dim {root.name}")
                self._locked.add(root)
                self._provisional.discard(root)
            if explicit:
                self._explicit.add(root)
            return root
        self._parent[sym] = sym
        self._concrete[sym] = length
        self._reserved_names.add(sym.name)
        if locked:
            self._locked.add(sym)
        elif provisional:
            self._provisional.add(sym)
        if explicit:
            self._explicit.add(sym)
        return sym

    def new_provisional(self, concrete_len: int) -> SymDim:
        while True:
            candidate = f"__vdim_{self._counter}"
            self._counter += 1
            if candidate not in self._reserved_names:
                break
        sym = SymDim(candidate)
        return self.register(sym, concrete_len, locked=False, provisional=True, explicit=False)

    def find(self, sym: SymDim) -> SymDim:
        if sym not in self._parent:
            raise VectroShapeError(f"Unregistered SymDim: {sym.name}")
        cur = sym
        while self._parent[cur] != cur:
            cur = self._parent[cur]
        node = sym
        while self._parent[node] != cur:
            nxt = self._parent[node]
            self._parent[node] = cur
            node = nxt
        return cur

    def resolve_dim(self, dim: int | SymDim) -> int | SymDim:
        if isinstance(dim, int):
            return dim
        root = self.find(dim)
        if root in self._demoted:
            return self._demoted[root]
        return root

    def resolve_shape(self, shape: HybridShape) -> HybridShape:
        resolved = tuple(self.resolve_dim(d) for d in shape.dims)
        return HybridShape(resolved)

    def make_hybrid_shape(self, dims: Iterable[int | SymDim]) -> HybridShape:
        resolved = [self.resolve_dim(d) for d in dims]
        seen_static_gt1 = False
        final: list[int | SymDim] = []
        for dim in resolved:
            if isinstance(dim, int):
                if dim != 1:
                    seen_static_gt1 = True
                final.append(dim)
            elif seen_static_gt1:
                final.append(
                    self.demote(dim, "static dimension != 1 cannot precede dynamic dimension")
                )
            else:
                final.append(dim)
        return HybridShape(tuple(final))

    def concrete_length(self, dim: int | SymDim) -> int:
        if isinstance(dim, int):
            return dim
        root = self.find(dim)
        if root in self._demoted:
            return self._demoted[root]
        return self._concrete[root]

    def concrete_shape(self, shape: HybridShape) -> tuple[int, ...]:
        return tuple(self.concrete_length(d) for d in shape.dims)

    def is_locked(self, sym: SymDim) -> bool:
        return self.find(sym) in self._locked

    def is_explicit(self, sym: SymDim) -> bool:
        return self.find(sym) in self._explicit

    def is_provisional(self, sym: SymDim) -> bool:
        return self.find(sym) in self._provisional

    def is_demoted(self, sym: SymDim) -> bool:
        return self.find(sym) in self._demoted

    def lock_dynamic(self, dim: int | SymDim) -> int | SymDim:
        if isinstance(dim, int):
            return dim
        root = self.find(dim)
        if root in self._demoted:
            raise VectroShapeError(f"Cannot lock already-demoted dim {root.name}")
        self._locked.add(root)
        self._provisional.discard(root)
        return root

    def demote(self, dim: int | SymDim, reason: str = "") -> int:
        if isinstance(dim, int):
            return dim
        root = self.find(dim)
        if root in self._demoted:
            return self._demoted[root]
        if root in self._locked:
            msg = f"Cannot demote locked dynamic dim {root.name}"
            if reason:
                msg = f"{msg}: {reason}"
            raise VectroShapeError(msg)
        val = self._concrete[root]
        self._demoted[root] = val
        self._provisional.discard(root)
        return val

    def unify(self, d1: int | SymDim, d2: int | SymDim) -> int | SymDim:
        r1 = self.resolve_dim(d1)
        r2 = self.resolve_dim(d2)
        if r1 == r2:
            return r1
        if isinstance(r1, int) and isinstance(r2, int):
            raise VectroShapeError(f"Cannot unify distinct static dims {r1} and {r2}")
        if isinstance(r1, SymDim) and isinstance(r2, int):
            if self._concrete[r1] != r2:
                raise VectroShapeError(
                    f"Cannot unify dynamic dim {r1.name} (len={self._concrete[r1]}) "
                    f"with static dim {r2}"
                )
            return self.demote(r1, f"unified with static dim {r2}")
        if isinstance(r1, int) and isinstance(r2, SymDim):
            if self._concrete[r2] != r1:
                raise VectroShapeError(
                    f"Cannot unify static dim {r1} with dynamic dim {r2.name} "
                    f"(len={self._concrete[r2]})"
                )
            return self.demote(r2, f"unified with static dim {r1}")
        assert isinstance(r1, SymDim) and isinstance(r2, SymDim)
        if self._concrete[r1] != self._concrete[r2]:
            raise VectroShapeError(
                f"Cannot unify dynamic dims {r1.name} (len={self._concrete[r1]}) "
                f"and {r2.name} (len={self._concrete[r2]})"
            )
        r1_exp = r1 in self._explicit
        r2_exp = r2 in self._explicit
        if r1_exp and r2_exp:
            raise VectroShapeError(
                f"Cannot unify distinct explicit dynamic dims {r1.name} and {r2.name}"
            )
        r1_lock = r1 in self._locked
        r2_lock = r2 in self._locked
        if r2_exp or (r2_lock and not r1_lock):
            keep, drop = r2, r1
        else:
            keep, drop = r1, r2
        self._parent[drop] = keep
        if drop in self._locked:
            self._locked.add(keep)
            self._locked.discard(drop)
        if drop in self._explicit:
            self._explicit.add(keep)
            self._explicit.discard(drop)
        self._provisional.discard(drop)
        if keep in self._locked:
            self._provisional.discard(keep)
        return keep

    def broadcast_dim(self, d1: int | SymDim, d2: int | SymDim) -> int | SymDim:
        r1 = self.resolve_dim(d1)
        r2 = self.resolve_dim(d2)
        if r1 == r2:
            return r1
        if r1 == 1:
            return r2
        if r2 == 1:
            return r1
        if isinstance(r1, int) and isinstance(r2, int):
            raise VectroShapeError(f"Cannot broadcast static dims {r1} and {r2}")
        c1 = self.concrete_length(r1)
        c2 = self.concrete_length(r2)
        if c1 == c2:
            return self.unify(r1, r2)
        if isinstance(r1, SymDim) and r1 in self._provisional and c1 == 1:
            self.demote(r1, "broadcast length-1 provisional dim")
            return r2
        if isinstance(r2, SymDim) and r2 in self._provisional and c2 == 1:
            self.demote(r2, "broadcast length-1 provisional dim")
            return r1
        raise VectroShapeError(
            f"Cannot broadcast dims {r1} (len={c1}) and {r2} (len={c2})"
        )

    def broadcast_shapes(self, s1: HybridShape, s2: HybridShape) -> HybridShape:
        a = list(self.resolve_shape(s1).dims)
        b = list(self.resolve_shape(s2).dims)
        n = max(len(a), len(b))
        p1: list[int | SymDim] = [1] * (n - len(a)) + a
        p2: list[int | SymDim] = [1] * (n - len(b)) + b
        out = [self.broadcast_dim(d1, d2) for d1, d2 in zip(p1, p2)]
        return self.make_hybrid_shape(out)

    def registered_symbols(self) -> tuple[SymDim, ...]:
        return tuple(self._parent.keys())

    def merge_branch_pair(self, true_dims: DimInference, false_dims: DimInference) -> None:
        outer_syms = list(self._parent.keys())
        for sym in outer_syms:
            t_dem = true_dims.is_demoted(sym)
            f_dem = false_dims.is_demoted(sym)
            t_lock = true_dims.is_locked(sym)
            f_lock = false_dims.is_locked(sym)
            if (t_dem and f_lock) or (f_dem and t_lock):
                raise VectroShapeError(
                    f"Conflicting lock and demote on dynamic dim {sym.name} across cond branches"
                )
            if (t_dem or f_dem) and self.is_locked(sym):
                raise VectroShapeError(
                    f"Cannot demote outer locked dynamic dim {sym.name} inside cond branch"
                )
        for sym in outer_syms:
            if true_dims.is_demoted(sym) or false_dims.is_demoted(sym):
                self.demote(sym)
            elif true_dims.is_locked(sym) or false_dims.is_locked(sym):
                self.lock_dynamic(sym)
        for branch_dims in (true_dims, false_dims):
            for i, s1 in enumerate(outer_syms):
                if self.is_demoted(s1):
                    continue
                r_b1 = branch_dims.find(s1)
                for s2 in outer_syms[i + 1 :]:
                    if self.is_demoted(s2):
                        continue
                    if branch_dims.find(s2) == r_b1 and self.find(s1) != self.find(s2):
                        self.unify(s1, s2)


__all__ = ["DimInference"]
