from __future__ import annotations

from collections.abc import Sequence
from math import prod

import numpy as np
from scipy.linalg import solve_triangular

from pdgc.compiler.ir.tensor_ir import (
    AffineScatterAddPayload,
    AffineSlicePayload,
    BatchPermutePayload,
    ConcatInnerPayload,
    CondOutPayload,
    ConstPayload,
    CustomADOutPayload,
    DimSizePayload,
    ElementwisePayload,
    EnvArgPayload,
    GatherWindowPayload,
    MatmulPayload,
    OpaqueCallPayload,
    ReducePayload,
    ScalarOp,
    ScanOutPayload,
    ScatterAddWindowPayload,
    SliceInnerPayload,
    TensorGraph,
    TensorOp,
    TrsmPayload,
)
from pdgc.typing.shapes import SymDim


def _eval_scalar_op(op: ScalarOp, vals: list[np.ndarray], out_dtype: np.dtype) -> np.ndarray:
    unary_map = {
        ScalarOp.CAST: lambda x: x,
        ScalarOp.NEG: np.negative,
        ScalarOp.ABS: np.abs,
        ScalarOp.SIGN: np.sign,
        ScalarOp.FLOOR: np.floor,
        ScalarOp.CEIL: np.ceil,
        ScalarOp.SQRT: np.sqrt,
        ScalarOp.EXP: np.exp,
        ScalarOp.EXPM1: np.expm1,
        ScalarOp.LOG: np.log,
        ScalarOp.LOG1P: np.log1p,
        ScalarOp.SIN: np.sin,
        ScalarOp.COS: np.cos,
        ScalarOp.TAN: np.tan,
        ScalarOp.ARCSIN: np.arcsin,
        ScalarOp.ARCCOS: np.arccos,
        ScalarOp.ARCTAN: np.arctan,
        ScalarOp.TANH: np.tanh,
        ScalarOp.SINH: np.sinh,
        ScalarOp.COSH: np.cosh,
        ScalarOp.ASINH: np.arcsinh,
        ScalarOp.ACOSH: np.arccosh,
        ScalarOp.ATANH: np.arctanh,
        ScalarOp.NOT: np.logical_not,
    }
    if op in unary_map:
        return np.asarray(unary_map[op](vals[0]), dtype=out_dtype)
    binary_map = {
        ScalarOp.ADD: np.add,
        ScalarOp.SUB: np.subtract,
        ScalarOp.MUL: np.multiply,
        ScalarOp.DIV: np.divide,
        ScalarOp.POW: np.power,
        ScalarOp.FMOD: np.fmod,
        ScalarOp.MAX: np.maximum,
        ScalarOp.MIN: np.minimum,
        ScalarOp.HYPOT: np.hypot,
        ScalarOp.ATAN2: np.arctan2,
        ScalarOp.LT: np.less,
        ScalarOp.LE: np.less_equal,
        ScalarOp.GT: np.greater,
        ScalarOp.GE: np.greater_equal,
        ScalarOp.EQ: np.equal,
        ScalarOp.NE: np.not_equal,
        ScalarOp.AND: np.logical_and,
        ScalarOp.OR: np.logical_or,
    }
    if op in binary_map:
        return np.asarray(binary_map[op](vals[0], vals[1]), dtype=out_dtype)
    if op == ScalarOp.SELECT:
        return np.asarray(np.where(vals[0], vals[1], vals[2]), dtype=out_dtype)
    raise NotImplementedError(f"Unsupported scalar op in test evaluator: {op}")


def _eval_matmul(
    a: np.ndarray,
    b: np.ndarray,
    out_shape: tuple[int, ...],
    dtype: np.dtype,
) -> np.ndarray:
    if (
        a.ndim >= 2
        and b.ndim >= 2
        and len(out_shape) >= 2
        and out_shape[-2:] == (a.shape[-2], b.shape[-1])
    ):
        return np.asarray(np.matmul(a, b), dtype=dtype)
    if (
        a.ndim >= 2
        and b.ndim >= 1
        and len(out_shape) >= 1
        and out_shape[-1] == a.shape[-2]
        and a.shape[-1] == b.shape[-1]
    ):
        return np.asarray(np.matmul(a, b[..., None])[..., 0], dtype=dtype)
    if (
        a.ndim >= 1
        and b.ndim >= 2
        and len(out_shape) >= 1
        and out_shape[-1] == b.shape[-1]
        and a.shape[-1] == b.shape[-2]
    ):
        return np.asarray(np.matmul(a[..., None, :], b)[..., 0, :], dtype=dtype)
    return np.asarray(np.sum(a * b, axis=-1), dtype=dtype)


def _eval_trsm(
    a: np.ndarray,
    b: np.ndarray,
    lower: bool,
    trans: bool,
    out_shape: tuple[int, ...],
    dtype: np.dtype,
) -> np.ndarray:
    n = a.shape[-1]
    rhs_2d = (
        b.ndim >= 2
        and len(out_shape) >= 2
        and b.shape[-2] == n
        and out_shape[-2] == n
        and len(out_shape) == max(a.ndim, b.ndim)
    )
    bc = out_shape[:-2] if rhs_2d else out_shape[:-1]
    a_b = np.broadcast_to(a, (*bc, n, n))
    b_b = np.broadcast_to(b, out_shape)
    out = np.empty(out_shape, dtype=dtype)
    trans_arg = 1 if trans else 0
    if not bc:
        return np.asarray(
            solve_triangular(a_b, b_b, lower=lower, trans=trans_arg, check_finite=False),
            dtype=dtype,
        )
    for idx in np.ndindex(bc):
        out[idx] = solve_triangular(
            a_b[idx], b_b[idx], lower=lower, trans=trans_arg, check_finite=False
        )
    return out


def _eval_lu_solve(
    a: np.ndarray,
    b: np.ndarray,
    out_shape: tuple[int, ...],
    dtype: np.dtype,
) -> np.ndarray:
    n = a.shape[-1]
    rhs_2d = (
        b.ndim >= 2
        and len(out_shape) >= 2
        and b.shape[-2] == n
        and out_shape[-2] == n
        and len(out_shape) == max(a.ndim, b.ndim)
    )
    bc = out_shape[:-2] if rhs_2d else out_shape[:-1]
    a_b = np.broadcast_to(a, (*bc, n, n))
    b_b = np.broadcast_to(b, out_shape)
    if rhs_2d:
        return np.asarray(np.linalg.solve(a_b, b_b), dtype=dtype)
    return np.asarray(np.linalg.solve(a_b, b_b[..., None])[..., 0], dtype=dtype)


def _eval_cond_region(
    graph: TensorGraph,
    rid: int,
    vals: list[np.ndarray],
    dim_values: dict[SymDim, int],
) -> tuple[np.ndarray, ...]:
    region = graph.regions[rid]
    pred = vals[region.pred_id]
    r_env = [vals[eid] for eid in region.env_ids]
    if pred.ndim == 0:
        if bool(pred):
            return eval_tensor_graph(region.true_graph, {}, dim_values, region.true_outs, r_env)
        return eval_tensor_graph(region.false_graph, {}, dim_values, region.false_outs, r_env)
    pred_node = graph.nodes[region.pred_id]
    pred_sym = pred_node.shape.dims[0]
    assert isinstance(pred_sym, SymDim) and pred.ndim == 1
    t_idx = np.nonzero(pred)[0]
    f_idx = np.nonzero(np.logical_not(pred))[0]
    num_outs = len(region.true_outs)
    merged = [
        np.empty(
            region.true_graph.nodes[region.true_outs[s]].shape.concrete(dim_values),
            dtype=region.true_graph.nodes[region.true_outs[s]].dtype,
        )
        for s in range(num_outs)
    ]
    for lane_idx, b_graph, b_outs in (
        (t_idx, region.true_graph, region.true_outs),
        (f_idx, region.false_graph, region.false_outs),
    ):
        if lane_idx.size == 0:
            continue
        sub_dims = dict(dim_values)
        sub_dims[pred_sym] = int(lane_idx.size)
        sub_env = [
            arr[lane_idx]
            if graph.nodes[eid].shape.ndim > 0 and graph.nodes[eid].shape.dims[0] == pred_sym
            else arr
            for eid, arr in zip(region.env_ids, r_env)
        ]
        res = eval_tensor_graph(b_graph, {}, sub_dims, b_outs, sub_env)
        for s in range(num_outs):
            merged[s][lane_idx] = res[s]
    return tuple(merged)


def eval_tensor_graph(
    graph: TensorGraph,
    inputs: dict[int, np.ndarray],
    dim_values: dict[SymDim, int],
    output_ids: Sequence[int],
    env_values: Sequence[np.ndarray] = (),
) -> tuple[np.ndarray, ...]:
    vals: list[np.ndarray] = []
    region_cache: dict[int, tuple[np.ndarray, ...]] = {}
    opaque_cache: dict[int, tuple[np.ndarray, ...]] = {}
    custom_cache: dict[int, tuple[np.ndarray, ...]] = {}
    scan_cache: dict[int, tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]] = {}

    for node in graph.nodes:
        op = node.op
        out_shape = node.shape.concrete(dim_values)
        dtype = node.dtype

        if op == TensorOp.INPUT:
            arr = np.asarray(inputs[node.id], dtype=dtype)
            assert arr.shape == out_shape, f"Input {node.id} shape {arr.shape} != {out_shape}"
            vals.append(arr)
        elif op == TensorOp.CONST:
            payload = node.payload
            assert isinstance(payload, ConstPayload)
            if payload.fill is not None:
                vals.append(np.full(out_shape, payload.fill, dtype=dtype))
            else:
                vals.append(np.asarray(payload.value, dtype=dtype).reshape(out_shape))
        elif op == TensorOp.ENV_ARG:
            payload = node.payload
            assert isinstance(payload, EnvArgPayload)
            vals.append(np.asarray(env_values[payload.slot], dtype=dtype))
        elif op == TensorOp.DIM_SIZE:
            payload = node.payload
            assert isinstance(payload, DimSizePayload)
            vals.append(np.asarray(dim_values[payload.sym], dtype=dtype))
        elif op == TensorOp.ELEMENTWISE:
            payload = node.payload
            assert isinstance(payload, ElementwisePayload)
            vals.append(_eval_scalar_op(payload.scalar_op, [vals[aid] for aid in node.args], dtype))
        elif op == TensorOp.BROADCAST:
            vals.append(np.array(np.broadcast_to(vals[node.args[0]], out_shape), dtype=dtype))
        elif op == TensorOp.SLICE_INNER:
            payload = node.payload
            assert isinstance(payload, SliceInnerPayload)
            src = vals[node.args[0]]
            batch_shape = out_shape[: node.shape.batch_ndim]
            flat_in = src.reshape((*batch_shape, -1))
            if len(payload.index_map) == 0:
                vals.append(np.empty(out_shape, dtype=dtype))
            else:
                idx_arr = np.asarray(payload.index_map, dtype=np.int64)
                vals.append(np.asarray(flat_in[..., idx_arr].reshape(out_shape), dtype=dtype))
        elif op == TensorOp.AFFINE_SLICE:
            payload = node.payload
            assert isinstance(payload, AffineSlicePayload)
            src = vals[node.args[0]]
            batch_shape = out_shape[: node.shape.batch_ndim]
            if prod(payload.out_inner) == 0:
                vals.append(np.empty(out_shape, dtype=dtype))
            else:
                idx_grid = np.full(payload.out_inner, payload.offset, dtype=np.int64)
                for ax, (dim_len, st) in enumerate(zip(payload.out_inner, payload.strides)):
                    if st != 0:
                        sh = [1] * len(payload.out_inner)
                        sh[ax] = dim_len
                        idx_grid = (
                            idx_grid + np.arange(dim_len, dtype=np.int64).reshape(sh) * st
                        )
                flat_in = src.reshape((*batch_shape, -1))
                vals.append(
                    np.asarray(flat_in[..., idx_grid.reshape(-1)].reshape(out_shape), dtype=dtype)
                )
        elif op == TensorOp.AFFINE_SCATTER_ADD:
            payload = node.payload
            assert isinstance(payload, AffineScatterAddPayload)
            src = vals[node.args[0]]
            batch_shape = out_shape[: node.shape.batch_ndim]
            target_size = node.shape.inner_size
            out_flat = np.zeros((*batch_shape, target_size), dtype=dtype)
            val_inner = graph.nodes[node.args[0]].shape.inner_shape
            if prod(val_inner) > 0 and prod(batch_shape) > 0:
                idx_grid = np.full(val_inner, payload.offset, dtype=np.int64)
                for ax, (dim_len, st) in enumerate(zip(val_inner, payload.strides)):
                    if st != 0:
                        sh = [1] * len(val_inner)
                        sh[ax] = dim_len
                        idx_grid = (
                            idx_grid + np.arange(dim_len, dtype=np.int64).reshape(sh) * st
                        )
                flat_idx = idx_grid.reshape(-1)
                val_flat = src.reshape((*batch_shape, prod(val_inner)))
                for bi in np.ndindex(batch_shape):
                    np.add.at(out_flat[bi], flat_idx, val_flat[bi])
            vals.append(out_flat.reshape(out_shape))
        elif op == TensorOp.CONCAT_INNER:
            payload = node.payload
            assert isinstance(payload, ConcatInnerPayload)
            arg_vals = [vals[aid] for aid in node.args]
            if payload.stack:
                vals.append(np.asarray(np.stack(arg_vals, axis=payload.axis), dtype=dtype))
            else:
                vals.append(np.asarray(np.concatenate(arg_vals, axis=payload.axis), dtype=dtype))
        elif op == TensorOp.RESHAPE_INNER:
            vals.append(np.asarray(vals[node.args[0]].reshape(out_shape), dtype=dtype))
        elif op == TensorOp.BATCH_PERMUTE:
            payload = node.payload
            assert isinstance(payload, BatchPermutePayload)
            src = vals[node.args[0]]
            full_perm = payload.perm + tuple(range(len(payload.perm), src.ndim))
            vals.append(np.asarray(np.transpose(src, full_perm), dtype=dtype))
        elif op in (TensorOp.INNER_REDUCE_SUM, TensorOp.BATCH_REDUCE_SUM):
            payload = node.payload
            assert isinstance(payload, ReducePayload)
            res = np.sum(vals[node.args[0]], axis=payload.axes, keepdims=payload.keepdims)
            vals.append(np.asarray(res, dtype=dtype))
        elif op in (TensorOp.INNER_REDUCE_MAX, TensorOp.BATCH_REDUCE_MAX):
            payload = node.payload
            assert isinstance(payload, ReducePayload)
            res = np.max(vals[node.args[0]], axis=payload.axes, keepdims=payload.keepdims)
            vals.append(np.asarray(res, dtype=dtype))
        elif op in (TensorOp.INNER_REDUCE_MIN, TensorOp.BATCH_REDUCE_MIN):
            payload = node.payload
            assert isinstance(payload, ReducePayload)
            res = np.min(vals[node.args[0]], axis=payload.axes, keepdims=payload.keepdims)
            vals.append(np.asarray(res, dtype=dtype))
        elif op == TensorOp.INNER_LOGSUMEXP:
            payload = node.payload
            assert isinstance(payload, ReducePayload)
            x = vals[node.args[0]]
            m = np.max(x, axis=payload.axes, keepdims=True)
            lse = m + np.log(np.sum(np.exp(x - m), axis=payload.axes, keepdims=True))
            if not payload.keepdims:
                lse = np.squeeze(lse, axis=payload.axes)
            vals.append(np.asarray(lse, dtype=dtype))
        elif op == TensorOp.MATMUL:
            payload = node.payload
            assert isinstance(payload, MatmulPayload)
            a_v = np.swapaxes(vals[node.args[0]], -1, -2) if payload.trans_a else vals[node.args[0]]
            b_v = np.swapaxes(vals[node.args[1]], -1, -2) if payload.trans_b else vals[node.args[1]]
            vals.append(_eval_matmul(a_v, b_v, out_shape, dtype))
        elif op == TensorOp.CHOLESKY:
            vals.append(np.asarray(np.linalg.cholesky(vals[node.args[0]]), dtype=dtype))
        elif op == TensorOp.TRSM:
            payload = node.payload
            assert isinstance(payload, TrsmPayload)
            vals.append(
                _eval_trsm(
                    vals[node.args[0]],
                    vals[node.args[1]],
                    payload.lower,
                    payload.trans,
                    out_shape,
                    dtype,
                )
            )
        elif op == TensorOp.LU_SOLVE:
            vals.append(_eval_lu_solve(vals[node.args[0]], vals[node.args[1]], out_shape, dtype))
        elif op == TensorOp.GATHER:
            vals.append(np.asarray(vals[node.args[0]][vals[node.args[1]]], dtype=dtype))
        elif op == TensorOp.GATHER_WINDOW:
            payload = node.payload
            assert isinstance(payload, GatherWindowPayload)
            table = vals[node.args[0]]
            base = vals[node.args[1]]
            win_idx = base[..., None] + payload.offset + np.arange(payload.width, dtype=base.dtype)
            vals.append(np.asarray(table[win_idx], dtype=dtype))
        elif op == TensorOp.SCATTER_ADD:
            out = np.array(vals[node.args[0]], dtype=dtype, copy=True)
            np.add.at(out, vals[node.args[1]], vals[node.args[2]])
            vals.append(out)
        elif op == TensorOp.SCATTER_ADD_WINDOW:
            payload = node.payload
            assert isinstance(payload, ScatterAddWindowPayload)
            out = np.array(vals[node.args[0]], dtype=dtype, copy=True)
            base = vals[node.args[1]]
            win_idx = base[..., None] + payload.offset + np.arange(payload.width, dtype=base.dtype)
            np.add.at(out, win_idx, vals[node.args[2]])
            vals.append(out)
        elif op == TensorOp.SCATTER_ADD_2D:
            out = np.array(vals[node.args[0]], dtype=dtype, copy=True)
            np.add.at(out, (vals[node.args[1]], vals[node.args[2]]), vals[node.args[3]])
            vals.append(out)
        elif op == TensorOp.STOP_GRADIENT:
            vals.append(np.asarray(vals[node.args[0]], dtype=dtype))
        elif op == TensorOp.CUSTOM_AD_OUT:
            payload = node.payload
            assert isinstance(payload, CustomADOutPayload)
            rid = payload.region_id
            if rid not in custom_cache:
                region = next(r for r in graph.custom_ad_regions if r.id == rid)
                env_vals = [vals[iid] for iid in region.input_ids]
                custom_cache[rid] = eval_tensor_graph(
                    region.primal_graph, {}, dim_values, region.primal_outs, env_vals
                )
            vals.append(np.asarray(custom_cache[rid][payload.slot], dtype=dtype))
        elif op == TensorOp.COND_OUT:
            payload = node.payload
            assert isinstance(payload, CondOutPayload)
            rid = payload.region_id
            if rid not in region_cache:
                region_cache[rid] = _eval_cond_region(graph, rid, vals, dim_values)
            vals.append(region_cache[rid][payload.slot])
        elif op == TensorOp.SCAN_OUT:
            payload = node.payload
            assert isinstance(payload, ScanOutPayload)
            rid = payload.region_id
            if rid not in scan_cache:
                sreg = next(r for r in graph.scan_regions if r.id == rid)
                t_len = (
                    dim_values[sreg.length_dim]
                    if isinstance(sreg.length_dim, SymDim)
                    else int(sreg.length_dim)
                )
                carries = [vals[iid].copy() for iid in sreg.init_ids]
                xs_arrs = [vals[xid] for xid in sreg.xs_ids]
                env_arrs = [vals[eid] for eid in sreg.env_ids]
                y_bufs = [
                    np.empty(
                        (t_len, *sreg.body_graph.nodes[yid].shape.concrete(dim_values)),
                        dtype=sreg.body_graph.nodes[yid].dtype,
                    )
                    for yid in sreg.body_y_outs
                ]
                all_b_outs = (*sreg.body_carry_outs, *sreg.body_y_outs)
                n_c = len(sreg.body_carry_outs)
                for step in range(t_len):
                    idx = (t_len - 1 - step) if sreg.reverse else step
                    step_xs = [np.asarray(x[idx]) for x in xs_arrs]
                    res = eval_tensor_graph(
                        sreg.body_graph, {}, dim_values, all_b_outs, [*carries, *step_xs, *env_arrs]
                    )
                    carries = [res[k].copy() for k in range(n_c)]
                    for j in range(len(sreg.body_y_outs)):
                        y_bufs[j][idx] = res[n_c + j]
                scan_cache[rid] = (tuple(carries), tuple(y_bufs))
            c_outs, y_outs = scan_cache[rid]
            raw_out = c_outs[payload.slot] if payload.is_carry else y_outs[payload.slot]
            vals.append(np.asarray(raw_out, dtype=dtype))
        elif op == TensorOp.OPAQUE_CALL:
            payload = node.payload
            assert isinstance(payload, OpaqueCallPayload)
            cid = payload.call_id
            if cid not in opaque_cache:
                raw = payload.custom_op.py_fwd(*(vals[aid] for aid in node.args))
                if isinstance(raw, tuple):
                    opaque_cache[cid] = tuple(
                        np.asarray(r, dtype=dt)
                        for r, dt in zip(raw, payload.custom_op.out_dtypes)
                    )
                else:
                    opaque_cache[cid] = (np.asarray(raw, dtype=payload.custom_op.out_dtypes[0]),)
            vals.append(opaque_cache[cid][payload.out_slot])
        else:
            raise NotImplementedError(f"Unsupported TensorOp in test evaluator: {op}")

    return tuple(vals[oid] for oid in output_ids)
