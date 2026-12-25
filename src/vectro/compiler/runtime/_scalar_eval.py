from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ...exceptions import (
    VectroBoundsError,
    VectroCompileError,
    VectroScopeError,
    VectroShapeError,
    VectroTypeError,
)
from ...typing.dtypes import cast_array, is_bool_dtype, is_float_dtype, is_int_dtype
from ...typing.shapes import HybridShape, SymDim
from ..ir.kernel_ir import ReduceOpKind, ScalarCondRegion, ScalarGraph
from ..ir.op_registry import ScalarOpSpec, scalar_op_specs
from ..ir.tensor_ir import CustomOp, ScalarOp


def bind_array_input(
    raw: Any,
    expected_shape: HybridShape,
    expected_dtype: np.dtype,
    dim_values: dict[SymDim, int],
    label: str,
) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.dtype != expected_dtype:
        raise VectroTypeError(f"Input {label} dtype mismatch: {arr.dtype} vs {expected_dtype}")
    if arr.ndim != expected_shape.ndim:
        raise VectroShapeError(
            f"Input {label} ndim mismatch: {arr.ndim} vs {expected_shape.ndim}"
        )
    for axis, dim in enumerate(expected_shape.dims):
        length = int(arr.shape[axis])
        if isinstance(dim, SymDim):
            if dim in dim_values and dim_values[dim] != length:
                raise VectroShapeError(
                    f"Inconsistent length for dynamic dim {dim.name}: "
                    f"{dim_values[dim]} vs {length}"
                )
            dim_values[dim] = length
        elif length != dim:
            raise VectroShapeError(
                f"Input {label} static dim mismatch on axis {axis}: {length} vs {dim}"
            )
    return arr


def reduce_identity(kind: ReduceOpKind, dtype: np.dtype) -> np.ndarray:
    if kind is ReduceOpKind.SUM:
        return np.array(0, dtype=dtype)
    if kind is ReduceOpKind.MAX:
        if is_float_dtype(dtype):
            return np.array(-np.inf, dtype=dtype)
        if is_int_dtype(dtype):
            return np.array(np.iinfo(dtype).min, dtype=dtype)
        return np.array(False, dtype=dtype)
    if is_float_dtype(dtype):
        return np.array(np.inf, dtype=dtype)
    if is_int_dtype(dtype):
        return np.array(np.iinfo(dtype).max, dtype=dtype)
    return np.array(True, dtype=dtype)


class _ScalarOpDispatch:
    _table: dict[ScalarOp, tuple[ScalarOpSpec, Callable[..., Any]]] | None = None

    @classmethod
    def lookup(cls, op: ScalarOp) -> tuple[ScalarOpSpec, Callable[..., Any]] | None:
        if cls._table is None:
            cls._table = {
                spec.op: (spec, getattr(np, spec.np_name))
                for spec in scalar_op_specs().values()
                if spec.np_name is not None
            }
        return cls._table.get(op)


def apply_elementwise_op(
    op: ScalarOp,
    args: Sequence[np.ndarray],
    out_dtype: np.dtype,
) -> np.ndarray:
    if op is ScalarOp.CAST:
        if len(args) != 1:
            raise VectroCompileError(f"CAST expects 1 arg, got {len(args)}")
        return np.asarray(cast_array(args[0], out_dtype))

    if op is ScalarOp.SELECT:
        if len(args) != 3:
            raise VectroCompileError(f"SELECT expects 3 args, got {len(args)}")
        cond, a, b = args
        if not is_bool_dtype(cond.dtype):
            raise VectroTypeError(f"SELECT condition must be bool, got {cond.dtype}")
        if a.dtype != out_dtype or b.dtype != out_dtype:
            raise VectroTypeError(
                f"SELECT branch dtype mismatch: {a.dtype}, {b.dtype} vs {out_dtype}"
            )
        return np.asarray(np.where(cond, a, b))

    entry = _ScalarOpDispatch.lookup(op)
    if entry is None:
        raise VectroCompileError(f"Unsupported elementwise scalar op: {op}")
    spec, ufunc = entry
    if len(args) != spec.arity:
        raise VectroCompileError(f"{op.value} expects {spec.arity} arg, got {len(args)}")

    if spec.num_kind == "bool":
        if any(not is_bool_dtype(a.dtype) for a in args) or not is_bool_dtype(out_dtype):
            raise VectroTypeError(f"{op.value} requires bool dtypes")
        return np.asarray(ufunc(*args))

    if spec.num_kind == "cmp":
        if args[0].dtype != args[1].dtype:
            raise VectroTypeError(
                f"{op.value} operand dtype mismatch: {args[0].dtype} vs {args[1].dtype}"
            )
        if not is_bool_dtype(out_dtype):
            raise VectroTypeError(f"{op.value} output must be bool, got {out_dtype}")
        return np.asarray(ufunc(args[0], args[1]))

    if any(a.dtype != out_dtype for a in args):
        raise VectroTypeError(
            f"{op.value} operand dtype mismatch: "
            f"{', '.join(str(a.dtype) for a in args)} vs {out_dtype}"
        )
    if op is ScalarOp.DIV and is_int_dtype(out_dtype):
        a, b = args
        q = np.floor_divide(np.abs(a), np.abs(b))
        res = np.asarray(np.where(np.logical_xor(a < 0, b < 0), -q, q))
    else:
        res = np.asarray(ufunc(*args))
    if res.dtype != out_dtype:
        raise VectroTypeError(f"{op.value} output dtype mismatch: {res.dtype} vs {out_dtype}")
    return res


def validate_opaque_outputs(
    custom: CustomOp,
    raw_out: Any,
    expected_shapes: Sequence[tuple[int, ...]],
) -> tuple[np.ndarray, ...]:
    n_outs = len(custom.out_shapes)
    if n_outs == 1:
        items: tuple[Any, ...] = (
            raw_out if isinstance(raw_out, tuple) and len(raw_out) == 1 else (raw_out,)
        )
    else:
        if not isinstance(raw_out, tuple) or len(raw_out) != n_outs:
            raise VectroShapeError(f"CustomOp {custom.name!r} expected {n_outs}-tuple output")
        items = raw_out
    validated: list[np.ndarray] = []
    for slot, (item, exp_shape, exp_dtype) in enumerate(
        zip(items, expected_shapes, custom.out_dtypes)
    ):
        arr = np.asarray(item)
        if arr.dtype != exp_dtype:
            raise VectroTypeError(
                f"CustomOp {custom.name!r} output {slot} dtype mismatch: "
                f"{arr.dtype} vs {exp_dtype}"
            )
        if arr.shape != exp_shape:
            raise VectroShapeError(
                f"CustomOp {custom.name!r} output {slot} shape mismatch: "
                f"{arr.shape} vs {exp_shape}"
            )
        validated.append(arr)
    return tuple(validated)


def eval_scalar_graph(
    graph: ScalarGraph,
    init_values: dict[int, np.ndarray],
    env_vals: tuple[np.ndarray, ...] | None,
    dim_values: dict[SymDim, int],
    custom_ops: dict[str, CustomOp],
) -> dict[int, np.ndarray]:
    values: dict[int, np.ndarray] = dict(init_values)
    regions_by_id: dict[int, ScalarCondRegion] = {r.id: r for r in graph.regions}
    cond_cache: dict[int, tuple[np.ndarray, ...]] = {}
    opaque_cache: dict[int, tuple[np.ndarray, ...]] = {}

    for node in graph.nodes:
        op = node.op
        if op is ScalarOp.LOAD:
            if node.id not in values:
                raise VectroCompileError(f"Unpopulated ScalarOp.LOAD node {node.id}")
            if values[node.id].dtype != node.dtype:
                raise VectroTypeError(
                    f"ScalarOp.LOAD node {node.id} dtype mismatch: "
                    f"{values[node.id].dtype} vs {node.dtype}"
                )
        elif op is ScalarOp.CONST:
            values[node.id] = np.array(node.args[0], dtype=node.dtype)
        elif op is ScalarOp.ENV_ARG:
            if env_vals is None:
                raise VectroScopeError("ScalarOp.ENV_ARG outside ScalarCondRegion")
            slot = int(node.args[0])
            if slot < 0 or slot >= len(env_vals):
                raise VectroScopeError(f"ScalarOp.ENV_ARG slot {slot} out of range")
            val = env_vals[slot]
            if val.dtype != node.dtype:
                raise VectroTypeError(
                    f"ScalarOp.ENV_ARG slot {slot} dtype mismatch: {val.dtype} vs {node.dtype}"
                )
            values[node.id] = val
        elif op is ScalarOp.DIM_SIZE:
            sym = node.args[0]
            if not isinstance(sym, SymDim) or sym not in dim_values:
                raise VectroShapeError(f"Missing concrete length for dynamic dim {sym!r}")
            values[node.id] = np.array(dim_values[sym], dtype=node.dtype)
        elif op is ScalarOp.COND_OUT:
            region_id, slot = int(node.args[0]), int(node.args[1])
            if region_id not in cond_cache:
                region = regions_by_id[region_id]
                pred = values[region.pred_id]
                if not is_bool_dtype(pred.dtype) or pred.ndim != 0:
                    raise VectroTypeError(
                        f"ScalarCondRegion pred must be 0-d bool, got {pred.dtype} {pred.shape}"
                    )
                sub_env = tuple(values[eid] for eid in region.env_ids)
                if bool(pred.item()):
                    sub_vals = eval_scalar_graph(
                        region.true_graph, {}, sub_env, dim_values, custom_ops
                    )
                    cond_cache[region_id] = tuple(sub_vals[oid] for oid in region.true_outs)
                else:
                    sub_vals = eval_scalar_graph(
                        region.false_graph, {}, sub_env, dim_values, custom_ops
                    )
                    cond_cache[region_id] = tuple(sub_vals[oid] for oid in region.false_outs)
            val = cond_cache[region_id][slot]
            if val.dtype != node.dtype:
                raise VectroTypeError(
                    f"ScalarOp.COND_OUT dtype mismatch: {val.dtype} vs {node.dtype}"
                )
            values[node.id] = val
        elif op is ScalarOp.OPAQUE_CALL:
            op_name, call_id, out_slot, elem_idx, in_groups = node.args
            if op_name not in custom_ops:
                raise VectroCompileError(f"Unknown CustomOp {op_name!r} in ScalarGraph")
            custom = custom_ops[op_name]
            cid = int(call_id)
            if cid not in opaque_cache:
                if len(in_groups) != len(custom.in_shapes):
                    raise VectroShapeError(
                        f"CustomOp {op_name!r} expects {len(custom.in_shapes)} inputs, "
                        f"got {len(in_groups)}"
                    )
                in_arrays: list[np.ndarray] = []
                for k, (group_ids, in_shape, in_dt) in enumerate(
                    zip(in_groups, custom.in_shapes, custom.in_dtypes)
                ):
                    if len(group_ids) != in_shape.inner_size:
                        raise VectroShapeError(
                            f"CustomOp {op_name!r} input {k} expects {in_shape.inner_size} "
                            f"scalars, got {len(group_ids)}"
                        )
                    elems: list[np.ndarray] = []
                    for nid in group_ids:
                        s_val = values[nid]
                        if s_val.dtype != in_dt:
                            raise VectroTypeError(
                                f"CustomOp {op_name!r} input {k} dtype mismatch: "
                                f"{s_val.dtype} vs {in_dt}"
                            )
                        elems.append(s_val)
                    if in_shape.inner_shape == ():
                        in_arrays.append(elems[0])
                    else:
                        in_arrays.append(
                            np.asarray(elems, dtype=in_dt).reshape(in_shape.inner_shape)
                        )
                raw_out = custom.py_fwd(*in_arrays)
                opaque_cache[cid] = validate_opaque_outputs(
                    custom, raw_out, [s.inner_shape for s in custom.out_shapes]
                )
            out_arr = opaque_cache[cid][int(out_slot)]
            e_idx = int(elem_idx)
            if e_idx < 0 or e_idx >= out_arr.size:
                raise VectroBoundsError(
                    f"CustomOp {op_name!r} elem_idx {e_idx} out of bounds for size {out_arr.size}"
                )
            if out_arr.dtype != node.dtype:
                raise VectroTypeError(
                    f"ScalarOp.OPAQUE_CALL dtype mismatch: {out_arr.dtype} vs {node.dtype}"
                )
            values[node.id] = np.array(out_arr.reshape(-1)[e_idx], dtype=node.dtype)
        else:
            arg_vals = [values[int(aid)] for aid in node.args]
            values[node.id] = apply_elementwise_op(op, arg_vals, node.dtype)

    return values


__all__ = [
    "bind_array_input",
    "reduce_identity",
    "apply_elementwise_op",
    "validate_opaque_outputs",
    "eval_scalar_graph",
]
