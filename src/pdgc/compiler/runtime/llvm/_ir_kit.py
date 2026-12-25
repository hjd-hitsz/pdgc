from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import prod
from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....typing.shapes import DimExpr, HybridShape, SymDim
from .scalar_emit import dtype_to_mem_llvm


def align64(nbytes: int) -> int:
    return (int(nbytes) + 63) & ~63


def emit_align64(builder: Any, val: Any) -> Any:
    i64 = ir.IntType(64)
    return builder.and_(builder.add(val, ir.Constant(i64, 63)), ir.Constant(i64, ~63))


def emit_dim_expr(builder: Any, expr: DimExpr, sym_vals: dict[SymDim, Any]) -> Any:
    i64 = ir.IntType(64)
    total: Any = ir.Constant(i64, 0)
    for term in expr.terms:
        prod_v: Any = ir.Constant(i64, term.coeff)
        for dim in term.dims:
            prod_v = builder.mul(prod_v, sym_vals[dim])
        total = builder.add(total, prod_v)
    return total


def _emit_align(builder: Any, val: Any, align_bytes: int) -> Any:
    i64 = ir.IntType(64)
    mask = align_bytes - 1
    return builder.and_(builder.add(val, ir.Constant(i64, mask)), ir.Constant(i64, ~mask))


def _align_int(nbytes: int, align_bytes: int) -> int:
    mask = align_bytes - 1
    return (int(nbytes) + mask) & ~mask


def _slice_mem_llvm(dtype: np.dtype) -> ir.Type:
    if dtype == np.dtype(np.uint8):
        return ir.IntType(8)
    return dtype_to_mem_llvm(dtype)


@dataclass(frozen=True)
class WorkspaceSliceSpec:
    name: str
    count: Any
    dtype: np.dtype
    zero_init: bool = False


class WorkspaceLayoutBuilder:
    def __init__(self, align_bytes: int = 64) -> None:
        align = int(align_bytes)
        if align <= 0 or (align & (align - 1)) != 0:
            raise ValueError(f"align_bytes must be a positive power of two, got {align}")
        self.align_bytes = align
        self._entries: list[WorkspaceSliceSpec] = []

    @property
    def entries(self) -> tuple[WorkspaceSliceSpec, ...]:
        return tuple(self._entries)

    def add(
        self,
        name: str,
        count: Any,
        dtype: np.dtype | type[Any],
        *,
        zero_init: bool = False,
    ) -> WorkspaceLayoutBuilder:
        self._entries.append(WorkspaceSliceSpec(name, count, np.dtype(dtype), zero_init))
        return self

    def total_bytes(
        self,
        dim_values: dict[SymDim, int] | None = None,
        *,
        extra_tail_bytes: int = 0,
    ) -> int:
        dims = dim_values if dim_values is not None else {}
        cursor = 0
        for entry in self._entries:
            cursor = _align_int(cursor, self.align_bytes)
            if isinstance(entry.count, int):
                elems = entry.count
            elif isinstance(entry.count, SymDim):
                elems = int(dims[entry.count])
            elif isinstance(entry.count, DimExpr):
                elems = entry.count.eval(dims)
            elif isinstance(entry.count, HybridShape):
                elems = prod(entry.count.concrete(dims))
            else:
                raise TypeError(
                    f"Unsupported count type for Python workspace sizing: {type(entry.count)}"
                )
            cursor += elems * entry.dtype.itemsize
        cursor = _align_int(cursor, self.align_bytes)
        if extra_tail_bytes > 0:
            cursor = _align_int(cursor + int(extra_tail_bytes), self.align_bytes)
        return cursor

    def emit_slices(
        self,
        builder: Any,
        ws_arg: Any,
        sym_vals: dict[SymDim, Any] | None = None,
        *,
        start_cursor: Any | None = None,
    ) -> tuple[dict[str, Any], Any]:
        i64 = ir.IntType(64)
        syms = sym_vals if sym_vals is not None else {}
        cursor: Any = ir.Constant(i64, 0) if start_cursor is None else start_cursor
        ptrs: dict[str, Any] = {}
        for entry in self._entries:
            cursor = _emit_align(builder, cursor, self.align_bytes)
            if isinstance(entry.count, int):
                cnt_v: Any = ir.Constant(i64, entry.count)
            elif isinstance(entry.count, SymDim):
                cnt_v = syms[entry.count]
            elif isinstance(entry.count, DimExpr):
                cnt_v = emit_dim_expr(builder, entry.count, syms)
            elif isinstance(entry.count, HybridShape):
                cnt_v = emit_dim_expr(builder, entry.count.total_size_expr(), syms)
            else:
                cnt_v = entry.count
            ptr_i8 = builder.gep(ws_arg, [cursor])
            ptrs[entry.name] = builder.bitcast(ptr_i8, _slice_mem_llvm(entry.dtype).as_pointer())
            nbytes = builder.mul(cnt_v, ir.Constant(i64, entry.dtype.itemsize))
            cursor = builder.add(cursor, nbytes)
        total = _emit_align(builder, cursor, self.align_bytes)
        return ptrs, total


@contextmanager
def emit_counted_loop(
    builder: Any,
    start: Any,
    end: Any,
    step: int | Any,
    tag: str,
) -> Iterator[Any]:
    i64 = ir.IntType(64)
    start_v = ir.Constant(i64, start) if isinstance(start, int) else start
    end_v = ir.Constant(i64, end) if isinstance(end, int) else end
    step_v = ir.Constant(i64, step) if isinstance(step, int) else step
    descending = isinstance(step, int) and step < 0
    fn = builder.function
    pre_bb = builder.block
    cond_bb = fn.append_basic_block(f"{tag}_cond")
    body_bb = fn.append_basic_block(f"{tag}_body")
    inc_bb = fn.append_basic_block(f"{tag}_inc")
    done_bb = fn.append_basic_block(f"{tag}_done")
    builder.branch(cond_bb)
    builder.position_at_end(cond_bb)
    iv = builder.phi(i64)
    iv.add_incoming(start_v, pre_bb)
    cmp_op = ">" if descending else "<"
    builder.cbranch(builder.icmp_signed(cmp_op, iv, end_v), body_bb, done_bb)
    builder.position_at_end(inc_bb)
    iv.add_incoming(builder.add(iv, step_v), inc_bb)
    builder.branch(cond_bb)
    builder.position_at_end(body_bb)
    yield iv
    if builder.block.terminator is None:
        builder.branch(inc_bb)
    builder.position_at_end(done_bb)


def emit_reduction_loop(
    builder: Any,
    start: Any,
    end: Any,
    step: int | Any,
    init_val: Any,
    tag: str,
    step_fn: Callable[[Any, Any], Any],
) -> Any:
    i64 = ir.IntType(64)
    start_v = ir.Constant(i64, start) if isinstance(start, int) else start
    end_v = ir.Constant(i64, end) if isinstance(end, int) else end
    step_v = ir.Constant(i64, step) if isinstance(step, int) else step
    fn = builder.function
    pre_bb = builder.block
    cond_bb = fn.append_basic_block(f"{tag}_cond")
    body_bb = fn.append_basic_block(f"{tag}_body")
    done_bb = fn.append_basic_block(f"{tag}_done")
    builder.branch(cond_bb)
    builder.position_at_end(cond_bb)
    iv = builder.phi(i64)
    iv.add_incoming(start_v, pre_bb)
    acc = builder.phi(init_val.type)
    acc.add_incoming(init_val, pre_bb)
    builder.cbranch(builder.icmp_signed("<", iv, end_v), body_bb, done_bb)
    builder.position_at_end(body_bb)
    next_acc = step_fn(iv, acc)
    latch_bb = builder.block
    iv.add_incoming(builder.add(iv, step_v), latch_bb)
    acc.add_incoming(next_acc, latch_bb)
    builder.branch(cond_bb)
    builder.position_at_end(done_bb)
    return acc


__all__ = [
    "align64",
    "emit_align64",
    "emit_dim_expr",
    "WorkspaceSliceSpec",
    "WorkspaceLayoutBuilder",
    "emit_counted_loop",
    "emit_reduction_loop",
]
