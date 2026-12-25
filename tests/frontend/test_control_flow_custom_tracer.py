from __future__ import annotations

import numpy as np
import pytest

from vectro.compiler.ir.tensor_ir import (
    CondOutPayload,
    OpaqueCallPayload,
    TensorOp,
)
from vectro.exceptions import VectroScopeError, VectroShapeError, VectroTypeError
from vectro.frontend import (
    DimInference,
    GraphBuilder,
    cond,
    custom_op,
    trace_function,
)
from vectro.typing.pytree import PyTreeDef, tree_unflatten
from vectro.typing.shapes import HybridShape, SymDim


def test_cond_eager_short_circuit_2d_mask_and_no_dim0_guessing() -> None:
    called = {"false": False}

    def boom(x: np.ndarray) -> np.ndarray:
        called["false"] = True
        raise AssertionError("false branch should not execute")

    x_batch = np.ones((4, 3))
    out_scalar = cond(True, lambda a: a * 2.0, boom, x_batch)
    assert not called["false"]
    assert np.allclose(out_scalar, 2.0)

    mask_2d = np.array([[True, False, True], [False, True, False]])
    data_3d = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)
    res_2d = cond(mask_2d, lambda a: a + 10.0, lambda a: -a, data_3d)
    assert res_2d.shape == (2, 3, 4)
    expected = np.where(mask_2d[..., None], data_3d + 10.0, -data_3d)
    assert np.allclose(res_2d, expected)

    x_safe = np.array([[1.0, -2.0], [-3.0, 4.0]])
    res_log = cond(x_safe > 0.0, lambda a: np.log(a), lambda a: np.zeros_like(a), x_safe)
    assert np.allclose(res_log, np.array([[0.0, 0.0], [0.0, np.log(4.0)]]))

    pred_3 = np.array([True, False, True])
    vecs = np.arange(9, dtype=np.float64).reshape(3, 3)
    rot = 2.0 * np.eye(3)
    res_mat = cond(pred_3, lambda a, r: a @ r, lambda a, r: a, vecs, rot)
    assert res_mat.shape == (3, 3)
    assert np.allclose(res_mat[0], vecs[0] @ rot)
    assert np.allclose(res_mat[1], vecs[1])
    assert np.allclose(res_mat[2], vecs[2] @ rot)


def test_cond_traced_scope_dims_and_strict_typing() -> None:
    def f_traced(pred: np.ndarray, x: np.ndarray) -> np.ndarray:
        return cond(pred, lambda a: a * 2.0, lambda a: a + 1.0, x)

    prog = trace_function(
        f_traced,
        (np.array([True, False, True]), np.ones((3, 4))),
        dynamic_axes={0: {0: "B"}, 1: {0: "B"}},
    )
    out_node = prog.graph.nodes[prog.output_ids[0]]
    assert out_node.op == TensorOp.COND_OUT
    assert out_node.args == ()
    assert out_node.payload == CondOutPayload(region_id=0, slot=0)
    reg = prog.graph.regions[0]
    env_node = reg.true_graph.nodes[0]
    assert env_node.op == TensorOp.ENV_ARG
    assert env_node.shape == HybridShape((SymDim("B"), 4))

    gb = GraphBuilder()
    b = SymDim("B")
    gb.dims.register(b, 5, locked=True, explicit=True)
    flag = gb.input("flag", HybridShape(()), np.bool_, 0)
    x = gb.input("x", HybridShape((b, 3)), np.float64, 1)
    outer_z = gb.input("z", HybridShape((b, 3)), np.float64, 2)

    with pytest.raises(VectroScopeError):
        cond(flag, lambda a: outer_z, lambda a: a, x)

    nodes_before = len(gb.graph.nodes)
    with pytest.raises(VectroScopeError):
        cond(flag, lambda a: (outer_z + 1.0, a)[1], lambda a: a, x)
    assert len(gb.graph.nodes) == nodes_before

    with pytest.raises(VectroShapeError):
        cond(flag, lambda a: a[0:2], lambda a: a, x)
    assert not gb.dims.is_demoted(b)

    p0 = gb.dims.new_provisional(5)
    xp = gb.input("xp", HybridShape((p0, 3)), np.float64, 3)
    with pytest.raises(VectroShapeError):
        cond(flag, lambda a: a[0:2], lambda a: a, xp)
    assert not gb.dims.is_demoted(p0)

    xi = gb.input("xi", HybridShape((b,)), np.int32, 4)
    with pytest.raises(VectroTypeError):
        cond(flag, lambda a: a, lambda a: 0.5, xi)
    with pytest.raises(VectroTypeError):
        cond(flag, lambda a: 1.5, lambda a: a, xi)

    xf32 = gb.input("xf32", HybridShape((b,)), np.float32, 5)
    r32 = cond(flag, lambda a: a, lambda a: 0.5, xf32)
    assert r32.dtype == np.dtype(np.float32)


def test_custom_op_symdim_multi_output_vjp_jvp_and_eager() -> None:
    b_sym = SymDim("B")

    @custom_op(
        in_shapes=[(b_sym, 3)],
        in_dtypes=[np.float64],
        out_shapes=[(b_sym, 2), (b_sym,)],
        out_dtypes=[np.float64, np.float64],
    )
    def dual_feat(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return x[:, :2] * 2.0, np.sum(x, axis=-1)

    @dual_feat.vjp
    def dual_vjp(
        graph: object, in_ids: tuple[int, ...], out_ids: tuple[int, ...], cot: object
    ) -> object:
        return (graph, in_ids, out_ids, cot)

    @dual_feat.jvp
    def dual_jvp(
        graph: object, in_ids: tuple[int, ...], out_ids: tuple[int, ...], tan: object
    ) -> object:
        return (graph, in_ids, out_ids, tan)

    assert dual_feat.vjp_rule is dual_vjp
    assert dual_feat.jvp_rule is dual_jvp

    x_val = np.arange(12, dtype=np.float64).reshape(4, 3)
    e0, e1 = dual_feat(x_val)
    assert np.allclose(e0, x_val[:, :2] * 2.0)
    assert np.allclose(e1, np.sum(x_val, axis=-1))

    prog = trace_function(lambda x: dual_feat(x), (x_val,), dynamic_axes={0: {0: "N"}})
    n0 = prog.graph.nodes[prog.output_ids[0]]
    n1 = prog.graph.nodes[prog.output_ids[1]]
    assert n0.op == TensorOp.OPAQUE_CALL and n1.op == TensorOp.OPAQUE_CALL
    assert isinstance(n0.payload, OpaqueCallPayload) and isinstance(n1.payload, OpaqueCallPayload)
    assert n0.payload.call_id == n1.payload.call_id
    assert (n0.payload.out_slot, n1.payload.out_slot) == (0, 1)
    assert n0.shape == HybridShape((SymDim("N"), 2))
    assert n1.shape == HybridShape((SymDim("N"),))


def test_dim_inference_isolation_provisional_cleanup_and_len1_broadcast() -> None:
    dims = DimInference()
    user_v0 = SymDim("_v0")
    dims.register(user_v0, 5, locked=True, explicit=True)
    prov = dims.new_provisional(4)
    assert prov.name != "_v0"
    assert dims.is_provisional(prov)

    dims.lock_dynamic(prov)
    assert dims.is_locked(prov) and not dims.is_provisional(prov)

    prov2 = dims.new_provisional(3)
    assert dims.demote(prov2) == 3
    assert dims.is_demoted(prov2) and not dims.is_provisional(prov2)

    p_big = dims.new_provisional(7)
    p_one = dims.new_provisional(1)
    out = dims.broadcast_shapes(HybridShape((p_big, 3)), HybridShape((p_one, 3)))
    assert out == HybridShape((p_big, 3))
    assert dims.resolve_dim(p_one) == 1
    assert dims.is_demoted(p_one)

    def f_user_v0(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sum(x) + np.sum(y)

    p_no_clash = trace_function(
        f_user_v0,
        (np.ones((5, 3)), np.ones((4, 2))),
        dynamic_axes={0: {0: "_v0"}},
    )
    assert SymDim("_v0") in p_no_clash.sym_dims
    assert len(p_no_clash.sym_dims) == 2
    assert p_no_clash.sym_dims[0] != p_no_clash.sym_dims[1]


def test_trace_function_pass2_populated_pytrees_1tuple_signature_and_cache_key() -> None:
    def f_pass2(x: np.ndarray, bias: np.ndarray) -> np.ndarray:
        y = x + bias
        return cond(y[..., 0] > 0.0, lambda a: a.mean(axis=-1), lambda a: a.sum(axis=-1), y)

    p_b5 = trace_function(f_pass2, (np.ones((5, 3)), np.ones((1, 3))))
    p_b19 = trace_function(f_pass2, (np.ones((19, 3)), np.ones((1, 3))))
    p_b0 = trace_function(f_pass2, (np.ones((0, 3)), np.ones((1, 3))))
    assert p_b5.inputs[0].shape == HybridShape((SymDim("_v0"), 3))
    assert p_b5.inputs[1].shape == HybridShape((1, 3))
    assert p_b5.signature_key == p_b19.signature_key == p_b0.signature_key

    def f_pytree(state: dict[str, object]) -> tuple[np.ndarray]:
        p = state["p"]
        u_tuple = state["u"]
        assert isinstance(u_tuple, tuple)
        return (p + u_tuple[0],)

    sample = {"p": np.ones((4, 2)), "u": (np.ones((4, 2)),)}
    p_tree = trace_function(f_pytree, (sample,), argnums=0)
    assert p_tree.out_treedef == PyTreeDef("tuple", children=(PyTreeDef("leaf"),))
    assert len(p_tree.output_ids) == 1
    assert tree_unflatten(p_tree.out_treedef, ["only"]) == ("only",)
    assert all(spec.is_diff for spec in p_tree.inputs)

    def f_varargs(*args: np.ndarray, scale: float = 2.0) -> np.ndarray:
        return (args[0] + args[1]) * scale

    p_var = trace_function(
        f_varargs,
        (np.ones((4, 2)), np.ones((4, 2))),
        argnums=(0,),
        static_argnames=("scale",),
    )
    assert p_var.static_values == {"scale": 2.0}
    assert p_var.inputs[0].is_diff and not p_var.inputs[1].is_diff

    def f_static_arr(x: np.ndarray, table: np.ndarray) -> np.ndarray:
        return x + float(table[500])

    t_a = np.zeros(2000, dtype=np.float64)
    t_b = np.zeros(2000, dtype=np.float64)
    t_b[500] = 1.0
    pa = trace_function(f_static_arr, (np.ones((5, 2)), t_a), static_argnums=(1,))
    pb = trace_function(f_static_arr, (np.ones((5, 2)), t_b), static_argnums=(1,))
    assert pa.signature_key != pb.signature_key
