from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

import vectro.frontend.graph_builder

from ...compiler.ir.tensor_ir import CustomOp, OpaqueCallPayload, TensorOp
from ...exceptions import VectroScopeError, VectroShapeError, VectroTypeError
from ...typing.dtypes import validate_dtype
from ...typing.shapes import HybridShape, SymDim

if TYPE_CHECKING:
    from ..graph_builder import GraphBuilder, TracedArray


def _to_hybrid_shape(spec: HybridShape | Sequence[int | SymDim]) -> HybridShape:
    if isinstance(spec, HybridShape):
        return spec
    return HybridShape(tuple(spec))


class CustomOpHandle:
    def __init__(self, spec: CustomOp) -> None:
        self.spec: CustomOp = spec

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def in_shapes(self) -> tuple[HybridShape, ...]:
        return self.spec.in_shapes

    @property
    def in_dtypes(self) -> tuple[np.dtype, ...]:
        return self.spec.in_dtypes

    @property
    def out_shapes(self) -> tuple[HybridShape, ...]:
        return self.spec.out_shapes

    @property
    def out_dtypes(self) -> tuple[np.dtype, ...]:
        return self.spec.out_dtypes

    @property
    def py_fwd(self) -> Callable[..., Any]:
        return self.spec.py_fwd

    @property
    def vjp_rule(self) -> Callable[..., Any] | None:
        return self.spec.vjp_rule

    @property
    def jvp_rule(self) -> Callable[..., Any] | None:
        return self.spec.jvp_rule

    @property
    def c_fwd_addr(self) -> int:
        return self.spec.c_fwd_addr

    def vjp(self, fn: Callable[..., Any] | CustomOp | CustomOpHandle) -> Any:
        rule: Any = fn.spec if isinstance(fn, CustomOpHandle) else fn
        self.spec = CustomOp(
            name=self.spec.name,
            in_shapes=self.spec.in_shapes,
            in_dtypes=self.spec.in_dtypes,
            out_shapes=self.spec.out_shapes,
            out_dtypes=self.spec.out_dtypes,
            py_fwd=self.spec.py_fwd,
            vjp_rule=rule,
            jvp_rule=self.spec.jvp_rule,
            c_fwd_addr=self.spec.c_fwd_addr,
        )
        return fn

    def jvp(self, fn: Callable[..., Any] | CustomOp | CustomOpHandle) -> Any:
        rule: Any = fn.spec if isinstance(fn, CustomOpHandle) else fn
        self.spec = CustomOp(
            name=self.spec.name,
            in_shapes=self.spec.in_shapes,
            in_dtypes=self.spec.in_dtypes,
            out_shapes=self.spec.out_shapes,
            out_dtypes=self.spec.out_dtypes,
            py_fwd=self.spec.py_fwd,
            vjp_rule=self.spec.vjp_rule,
            jvp_rule=rule,
            c_fwd_addr=self.spec.c_fwd_addr,
        )
        return fn

    def _call_eager(self, args: tuple[Any, ...]) -> Any:
        sym_vals: dict[SymDim, int] = {}
        concrete_args: list[np.ndarray] = []
        for idx, (arg, spec_shape, spec_dtype) in enumerate(
            zip(args, self.spec.in_shapes, self.spec.in_dtypes)
        ):
            arr = np.asarray(arg)
            if arr.dtype != spec_dtype:
                raise VectroTypeError(
                    f"CustomOp {self.spec.name!r} arg {idx} dtype mismatch: "
                    f"{arr.dtype} vs {spec_dtype}"
                )
            if arr.ndim != spec_shape.ndim:
                raise VectroShapeError(
                    f"CustomOp {self.spec.name!r} arg {idx} ndim mismatch: "
                    f"{arr.ndim} vs {spec_shape.ndim}"
                )
            for ax, dim in enumerate(spec_shape.dims):
                length = int(arr.shape[ax])
                if isinstance(dim, SymDim):
                    if dim in sym_vals and sym_vals[dim] != length:
                        raise VectroShapeError(
                            f"CustomOp {self.spec.name!r} inconsistent dim {dim.name}: "
                            f"{sym_vals[dim]} vs {length}"
                        )
                    sym_vals[dim] = length
                elif length != dim:
                    raise VectroShapeError(
                        f"CustomOp {self.spec.name!r} arg {idx} axis {ax} mismatch: "
                        f"{length} vs {dim}"
                    )
            concrete_args.append(arr)
        result = self.spec.py_fwd(*concrete_args)
        n_out = len(self.spec.out_shapes)
        if n_out == 1:
            out_arr = np.asarray(result)
            expected = self.spec.out_shapes[0].concrete(sym_vals)
            if out_arr.shape != expected:
                raise VectroShapeError(
                    f"CustomOp {self.spec.name!r} output shape mismatch: "
                    f"{out_arr.shape} vs {expected}"
                )
            if out_arr.dtype != self.spec.out_dtypes[0]:
                raise VectroTypeError(
                    f"CustomOp {self.spec.name!r} output dtype mismatch: "
                    f"{out_arr.dtype} vs {self.spec.out_dtypes[0]}"
                )
            return out_arr
        if not isinstance(result, tuple) or len(result) != n_out:
            raise VectroShapeError(
                f"CustomOp {self.spec.name!r} expected tuple of {n_out} outputs"
            )
        checked: list[np.ndarray] = []
        for slot, (item, oshape, odtype) in enumerate(
            zip(result, self.spec.out_shapes, self.spec.out_dtypes)
        ):
            out_arr = np.asarray(item)
            expected = oshape.concrete(sym_vals)
            if out_arr.shape != expected:
                raise VectroShapeError(
                    f"CustomOp {self.spec.name!r} output {slot} shape mismatch: "
                    f"{out_arr.shape} vs {expected}"
                )
            if out_arr.dtype != odtype:
                raise VectroTypeError(
                    f"CustomOp {self.spec.name!r} output {slot} dtype mismatch: "
                    f"{out_arr.dtype} vs {odtype}"
                )
            checked.append(out_arr)
        return tuple(checked)

    def _call_traced(self, builder: GraphBuilder, args: tuple[Any, ...]) -> Any:
        lifted = [
            builder.lift(arg, hint_dtype=in_dt)
            for arg, in_dt in zip(args, self.spec.in_dtypes)
        ]
        sym_map: dict[SymDim, int | SymDim] = {}
        for idx, (arg, spec_shape) in enumerate(zip(lifted, self.spec.in_shapes)):
            ashape = builder.dims.resolve_shape(arg.hybrid_shape)
            if ashape.ndim != spec_shape.ndim:
                raise VectroShapeError(
                    f"CustomOp {self.spec.name!r} arg {idx} ndim mismatch: "
                    f"{ashape.ndim} vs {spec_shape.ndim}"
                )
            for adim, sdim in zip(ashape.dims, spec_shape.dims):
                if isinstance(sdim, SymDim):
                    if sdim not in sym_map:
                        sym_map[sdim] = adim
                    else:
                        sym_map[sdim] = builder.dims.unify(sym_map[sdim], adim)
                else:
                    builder.dims.unify(adim, sdim)
        inst_out_shapes: list[HybridShape] = []
        for oshape in self.spec.out_shapes:
            mapped: list[int | SymDim] = []
            for d in oshape.dims:
                if isinstance(d, SymDim):
                    if d not in sym_map:
                        raise VectroShapeError(
                            f"CustomOp {self.spec.name!r} output SymDim {d.name} is unbound"
                        )
                    mapped.append(builder.dims.resolve_dim(sym_map[d]))
                else:
                    mapped.append(d)
            inst_out_shapes.append(builder.dims.make_hybrid_shape(mapped))
        call_id = builder.next_call_id()
        in_ids = tuple(a.node_id for a in lifted)
        outs: list[TracedArray] = []
        for slot, (oshape, odtype) in enumerate(zip(inst_out_shapes, self.spec.out_dtypes)):
            nid = builder.emit(
                TensorOp.OPAQUE_CALL,
                in_ids,
                oshape,
                odtype,
                OpaqueCallPayload(custom_op=self.spec, call_id=call_id, out_slot=slot),
            )
            outs.append(builder.wrap(nid))
        return outs[0] if len(outs) == 1 else tuple(outs)

    def __call__(self, *args: Any) -> Any:
        if len(args) != len(self.spec.in_shapes):
            raise VectroShapeError(
                f"CustomOp {self.spec.name!r} expects {len(self.spec.in_shapes)} args, "
                f"got {len(args)}"
            )
        traced_cls = vectro.frontend.graph_builder.TracedArray
        builder: GraphBuilder | None = None
        for arg in args:
            if isinstance(arg, traced_cls):
                if builder is None:
                    builder = arg.builder
                elif arg.builder is not builder:
                    raise VectroScopeError("CustomOp arguments belong to different GraphBuilders")
        if builder is None:
            return self._call_eager(args)
        return self._call_traced(builder, args)


def custom_op(
    *,
    in_shapes: Sequence[HybridShape | Sequence[int | SymDim]],
    in_dtypes: Sequence[Any],
    out_shapes: Sequence[HybridShape | Sequence[int | SymDim]],
    out_dtypes: Sequence[Any],
    name: str | None = None,
    py_fwd: Callable[..., Any] | None = None,
    vjp_rule: Callable[..., Any] | None = None,
    jvp_rule: Callable[..., Any] | None = None,
    c_fwd_addr: int = 0,
) -> Any:
    norm_in_shapes = tuple(_to_hybrid_shape(s) for s in in_shapes)
    norm_in_dtypes = tuple(validate_dtype(d) for d in in_dtypes)
    norm_out_shapes = tuple(_to_hybrid_shape(s) for s in out_shapes)
    norm_out_dtypes = tuple(validate_dtype(d) for d in out_dtypes)
    if len(norm_in_shapes) != len(norm_in_dtypes):
        raise VectroShapeError("in_shapes and in_dtypes must have matching lengths")
    if len(norm_out_shapes) != len(norm_out_dtypes) or not norm_out_shapes:
        raise VectroShapeError("out_shapes and out_dtypes must be non-empty with matching lengths")

    def build(fn: Callable[..., Any]) -> CustomOpHandle:
        op_name = fn.__name__ if name is None else name
        spec = CustomOp(
            name=op_name,
            in_shapes=norm_in_shapes,
            in_dtypes=norm_in_dtypes,
            out_shapes=norm_out_shapes,
            out_dtypes=norm_out_dtypes,
            py_fwd=fn,
            vjp_rule=vjp_rule,
            jvp_rule=jvp_rule,
            c_fwd_addr=int(c_fwd_addr),
        )
        return CustomOpHandle(spec)

    if py_fwd is not None:
        return build(py_fwd)
    return build


__all__ = ["CustomOpHandle", "custom_op"]
