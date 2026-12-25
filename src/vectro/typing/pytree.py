from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..exceptions import VectroShapeError, VectroTypeError
from .dtypes import is_float_dtype, validate_dtype
from .shapes import DimExpr, HybridShape, SymDim


@dataclass(frozen=True)
class PyTreeDef:
    kind: str
    keys: tuple[Any, ...] = ()
    children: tuple[PyTreeDef, ...] = ()

    @property
    def num_leaves(self) -> int:
        if self.kind == "leaf":
            return 1
        return sum(child.num_leaves for child in self.children)


def tree_flatten(tree: Any) -> tuple[list[Any], PyTreeDef]:
    if tree is None:
        return [], PyTreeDef("none")
    if isinstance(tree, tuple):
        leaves: list[Any] = []
        child_defs: list[PyTreeDef] = []
        for item in tree:
            sub_leaves, sub_def = tree_flatten(item)
            leaves.extend(sub_leaves)
            child_defs.append(sub_def)
        return leaves, PyTreeDef("tuple", children=tuple(child_defs))
    if isinstance(tree, list):
        leaves = []
        child_defs = []
        for item in tree:
            sub_leaves, sub_def = tree_flatten(item)
            leaves.extend(sub_leaves)
            child_defs.append(sub_def)
        return leaves, PyTreeDef("list", children=tuple(child_defs))
    if isinstance(tree, dict):
        keys = tuple(sorted(tree.keys()))
        leaves = []
        child_defs = []
        for k in keys:
            sub_leaves, sub_def = tree_flatten(tree[k])
            leaves.extend(sub_leaves)
            child_defs.append(sub_def)
        return leaves, PyTreeDef("dict", keys=keys, children=tuple(child_defs))
    return [tree], PyTreeDef("leaf")


def tree_unflatten(treedef: PyTreeDef, leaves: Sequence[Any]) -> Any:
    if len(leaves) != treedef.num_leaves:
        raise VectroShapeError(
            f"Expected {treedef.num_leaves} leaves, got {len(leaves)}"
        )

    def build(node: PyTreeDef, cursor: int) -> tuple[Any, int]:
        if node.kind == "leaf":
            return leaves[cursor], cursor + 1
        if node.kind == "none":
            return None, cursor
        items: list[Any] = []
        for child in node.children:
            val, cursor = build(child, cursor)
            items.append(val)
        if node.kind == "tuple":
            return tuple(items), cursor
        if node.kind == "list":
            return items, cursor
        if node.kind == "dict":
            return dict(zip(node.keys, items)), cursor
        raise VectroTypeError(f"Unknown PyTreeDef kind: {node.kind}")

    result, _ = build(treedef, 0)
    return result


def tree_map(fn: Callable[..., Any], tree: Any, *rest: Any) -> Any:
    leaves0, treedef = tree_flatten(tree)
    all_leaves = [leaves0]
    for other in rest:
        other_leaves, other_def = tree_flatten(other)
        if other_def != treedef:
            raise VectroShapeError("PyTree structure mismatch in tree_map")
        all_leaves.append(other_leaves)
    mapped = [fn(*items) for items in zip(*all_leaves)]
    return tree_unflatten(treedef, mapped)


@dataclass(frozen=True)
class FlatBlock:
    index: int
    shape: HybridShape
    dtype: np.dtype
    offset_expr: DimExpr
    size_expr: DimExpr


@dataclass(frozen=True)
class FlatLayout:
    treedef: PyTreeDef
    blocks: tuple[FlatBlock, ...]
    dtype: np.dtype
    total_size: DimExpr

    @classmethod
    def from_specs(
        cls,
        treedef: PyTreeDef,
        shapes: Sequence[HybridShape],
        dtypes: Sequence[np.dtype],
    ) -> FlatLayout:
        if len(shapes) != treedef.num_leaves or len(dtypes) != treedef.num_leaves:
            raise VectroShapeError("Leaf count mismatch in FlatLayout.from_specs")
        if not shapes:
            return cls(treedef, (), np.dtype(np.float64), DimExpr.const(0))
        common_dtype = validate_dtype(dtypes[0])
        if not is_float_dtype(common_dtype):
            raise VectroTypeError(
                f"Decision variables in FlatLayout must be float, got {common_dtype}"
            )
        offset = DimExpr.const(0)
        blocks: list[FlatBlock] = []
        for idx, (shape, dt) in enumerate(zip(shapes, dtypes)):
            canonical = validate_dtype(dt)
            if canonical != common_dtype:
                raise VectroTypeError(
                    f"Decision variable dtype mismatch in FlatLayout: {canonical} vs {common_dtype}"
                )
            size = shape.total_size_expr()
            blocks.append(FlatBlock(idx, shape, canonical, offset, size))
            offset = offset + size
        return cls(treedef, tuple(blocks), common_dtype, offset)

    def total_elems(self, dim_values: dict[SymDim, int]) -> int:
        return self.total_size.eval(dim_values)

    def slice_offsets(self, dim_values: dict[SymDim, int]) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        for block in self.blocks:
            start = block.offset_expr.eval(dim_values)
            length = block.size_expr.eval(dim_values)
            spans.append((start, start + length))
        return spans

    def pack(self, tree: Any, dim_values: dict[SymDim, int]) -> np.ndarray:
        leaves, treedef = tree_flatten(tree)
        if treedef != self.treedef:
            raise VectroShapeError("PyTree structure mismatch in FlatLayout.pack")
        total = self.total_elems(dim_values)
        out = np.empty(total, dtype=self.dtype)
        for block, leaf in zip(self.blocks, leaves):
            arr = np.asarray(leaf)
            if arr.ndim > 0 and not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            if arr.dtype != block.dtype:
                raise VectroTypeError(
                    f"Leaf {block.index} dtype mismatch: {arr.dtype} vs {block.dtype}"
                )
            expected = block.shape.concrete(dim_values)
            if arr.shape != expected:
                raise VectroShapeError(
                    f"Leaf {block.index} shape mismatch: {arr.shape} vs {expected}"
                )
            start = block.offset_expr.eval(dim_values)
            length = block.size_expr.eval(dim_values)
            if length > 0:
                out[start : start + length] = arr.reshape(-1)
        return out

    def unpack(self, flat: np.ndarray, dim_values: dict[SymDim, int]) -> Any:
        vec = np.ascontiguousarray(flat)
        if vec.ndim != 1:
            raise VectroShapeError(f"Expected 1D flat vector, got ndim={vec.ndim}")
        if vec.dtype != self.dtype:
            raise VectroTypeError(f"Flat vector dtype mismatch: {vec.dtype} vs {self.dtype}")
        expected_total = self.total_elems(dim_values)
        if vec.size != expected_total:
            raise VectroShapeError(
                f"Flat vector length mismatch: {vec.size} vs {expected_total}"
            )
        leaves: list[np.ndarray] = []
        for block in self.blocks:
            start = block.offset_expr.eval(dim_values)
            length = block.size_expr.eval(dim_values)
            shape = block.shape.concrete(dim_values)
            leaves.append(vec[start : start + length].reshape(shape))
        return tree_unflatten(self.treedef, leaves)


__all__ = [
    "PyTreeDef",
    "tree_flatten",
    "tree_unflatten",
    "tree_map",
    "FlatBlock",
    "FlatLayout",
]
