from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import solve_triangular

from vectro.compiler.ir.tensor_ir import TensorOp, TrsmPayload
from vectro.exceptions import VectroShapeError, VectroUnsupportedOpError
from vectro.frontend import DimInference, GraphBuilder, trace_function, trsm
from vectro.typing.shapes import HybridShape, SymDim


def test_matmul_preserves_dynamic_batch_and_large_matrices() -> None:
    def f_xw(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return x @ w

    prog = trace_function(f_xw, (np.ones((8, 4)), np.ones((4, 3))))
    assert len(prog.sym_dims) == 1
    assert prog.inputs[0].shape == HybridShape((prog.sym_dims[0], 4))
    assert prog.inputs[1].shape == HybridShape((4, 3))
    mm_nodes = [nd for nd in prog.graph.nodes if nd.op == TensorOp.MATMUL]
    assert len(mm_nodes) == 1
    assert prog.graph.nodes[prog.output_ids[0]].shape == HybridShape((prog.sym_dims[0], 3))

    def f_large(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a @ b

    p_large = trace_function(f_large, (np.ones((5, 12, 12)), np.ones((5, 12, 12))))
    assert len(p_large.sym_dims) == 1
    assert len([nd for nd in p_large.graph.nodes if nd.op == TensorOp.MATMUL]) == 1
    assert len(p_large.graph.nodes) <= 5


def test_cholesky_lu_solve_and_trsm_arbitrary_sizes() -> None:
    for n in (1, 4, 6, 12):
        p_chol = trace_function(
            lambda a: np.linalg.cholesky(a),
            (np.broadcast_to(np.eye(n), (5, n, n)).copy(),),
        )
        assert len(p_chol.sym_dims) == 1
        assert any(nd.op == TensorOp.CHOLESKY for nd in p_chol.graph.nodes)

        p_solve1 = trace_function(
            lambda a, b: np.linalg.solve(a, b),
            (np.broadcast_to(np.eye(n), (5, n, n)).copy(), np.ones(n)),
            dynamic_axes={0: {0: "B"}, 1: {}},
        )
        out1 = p_solve1.graph.nodes[p_solve1.output_ids[0]]
        assert out1.op == TensorOp.LU_SOLVE
        assert out1.shape == HybridShape((SymDim("B"), n))

        p_solve2 = trace_function(
            lambda a, b: np.linalg.solve(a, b),
            (np.broadcast_to(np.eye(n), (5, n, n)).copy(), np.ones((5, n, 2))),
            dynamic_axes={0: {0: "B"}, 1: {0: "B"}},
        )
        out2 = p_solve2.graph.nodes[p_solve2.output_ids[0]]
        assert out2.op == TensorOp.LU_SOLVE
        assert out2.shape == HybridShape((SymDim("B"), n, 2))

    with pytest.raises(VectroShapeError):
        trace_function(
            lambda a, b: np.linalg.solve(a, b),
            (np.ones((5, 4, 4)), np.ones((5, 4))),
            dynamic_axes={0: {0: "B"}, 1: {0: "B"}},
        )

    p_trsm = trace_function(
        lambda l_mat, rhs: trsm(l_mat, rhs, lower=True, trans=True),
        (np.broadcast_to(np.eye(6), (4, 6, 6)).copy(), np.ones((4, 6, 2))),
        dynamic_axes={0: {0: "B"}, 1: {0: "B"}},
    )
    t_node = p_trsm.graph.nodes[p_trsm.output_ids[0]]
    assert t_node.op == TensorOp.TRSM
    assert t_node.payload == TrsmPayload(lower=True, trans=True)
    assert t_node.shape == HybridShape((SymDim("B"), 6, 2))

    l_eager = np.array([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.5, -1.0, 4.0]])
    b_eager = np.array([1.0, 2.0, 3.0])
    assert np.allclose(trsm(l_eager, b_eager), solve_triangular(l_eager, b_eager, lower=True))
    l_batch = np.stack([l_eager, 2.0 * l_eager])
    b_batch = np.ones((2, 3, 2))
    out_batch = trsm(l_batch, b_batch, lower=True, trans=True)
    assert out_batch.shape == (2, 3, 2)
    assert np.allclose(out_batch[0], solve_triangular(l_eager, b_batch[0], lower=True, trans=1))
    ref1 = solve_triangular(2.0 * l_eager, b_batch[1], lower=True, trans=1)
    assert np.allclose(out_batch[1], ref1)


def test_det_and_inv_closed_form_and_lu_solve_large() -> None:
    for n in (1, 2, 3):
        mat = np.broadcast_to(np.eye(n), (4, n, n)).copy()
        p_inv = trace_function(lambda a: np.linalg.inv(a), (mat,))
        assert not any(nd.op == TensorOp.LU_SOLVE for nd in p_inv.graph.nodes)
        p_det = trace_function(lambda a: np.linalg.det(a), (mat,))
        assert not any(nd.op == TensorOp.LU_SOLVE for nd in p_det.graph.nodes)

    for n in (4, 6, 12):
        mat = np.broadcast_to(np.eye(n), (4, n, n)).copy()
        p_inv = trace_function(lambda a: np.linalg.inv(a), (mat,))
        assert any(nd.op == TensorOp.LU_SOLVE for nd in p_inv.graph.nodes)
        inv_shape = p_inv.graph.nodes[p_inv.output_ids[0]].shape
        assert inv_shape == HybridShape((p_inv.sym_dims[0], n, n))

        p_det = trace_function(lambda a: np.linalg.det(a), (mat,))
        assert any(nd.op == TensorOp.LU_SOLVE for nd in p_det.graph.nodes)
        assert p_det.graph.nodes[p_det.output_ids[0]].shape == HybridShape((p_det.sym_dims[0],))


def test_norm_preserves_dynamic_axes_and_rejects_2d_spectral() -> None:
    p1 = trace_function(lambda x: np.linalg.norm(x), (np.ones((6, 3)),))
    assert len(p1.sym_dims) == 1

    p2 = trace_function(lambda x: np.linalg.norm(x, axis=-1), (np.ones((6, 3)),))
    assert len(p2.sym_dims) == 1

    p3 = trace_function(lambda x: np.linalg.norm(x, axis=0), (np.ones((6, 3)),))
    assert len(p3.sym_dims) == 1

    p4 = trace_function(lambda x: np.linalg.norm(x, ord="fro"), (np.ones((6, 3)),))
    assert len(p4.sym_dims) == 1

    p5 = trace_function(lambda x: np.linalg.norm(x, ord=2, axis=-1), (np.ones((6, 3)),))
    assert len(p5.sym_dims) == 1

    with pytest.raises(VectroUnsupportedOpError):
        trace_function(lambda x: np.linalg.norm(x, ord=2), (np.ones((4, 4)),), dynamic_axes={0: {}})

    with pytest.raises(VectroUnsupportedOpError):
        trace_function(
            lambda x: np.linalg.norm(x, ord=2, axis=(-2, -1)),
            (np.ones((5, 3, 3)),),
        )

    with pytest.raises(VectroUnsupportedOpError):
        trace_function(
            lambda x: np.linalg.norm(x, ord="nuc"), (np.ones((4, 4)),), dynamic_axes={0: {}}
        )


def test_trace_cross_dot_outer_validation() -> None:
    dims = DimInference()
    b = SymDim("B")
    dims.register(b, 5, locked=True, explicit=True)
    gb = GraphBuilder(dims=dims)
    mat = gb.input("m", HybridShape((b, 4, 4)), np.float64, 0)

    tr = np.trace(mat, axis1=-2, axis2=-1)
    assert tr.shape == (b,)

    with pytest.raises(VectroUnsupportedOpError):
        np.trace(mat, offset=1, axis1=-2, axis2=-1)
    with pytest.raises(VectroUnsupportedOpError):
        np.trace(mat, axis1=-2, axis2=-1, out=np.zeros(5))
    with pytest.raises(ValueError):
        np.trace(mat, axis1=1, axis2=1)
    with pytest.raises(VectroShapeError):
        np.trace(mat)

    u = gb.input("u", HybridShape((b, 3)), np.float64, 1)
    v = gb.input("v", HybridShape((b, 3)), np.float64, 2)
    assert np.cross(u, v).shape == (b, 3)

    u_mid = gb.input("um", HybridShape((b, 3, 2)), np.float64, 3)
    v_mid = gb.input("vm", HybridShape((b, 3, 2)), np.float64, 4)
    assert np.cross(u_mid, v_mid, axis=1).shape == (b, 3, 2)

    u2 = gb.input("u2", HybridShape((b, 2)), np.float64, 5)
    v2 = gb.input("v2", HybridShape((b, 2)), np.float64, 6)
    assert np.cross(u2, v2).shape == (b,)

    bad_u = gb.input("bu", HybridShape((b, 4)), np.float64, 7)
    with pytest.raises(VectroShapeError):
        np.cross(bad_u, bad_u)

    t1 = gb.input("t1", HybridShape((b, 3, 4)), np.float64, 8)
    t2 = gb.input("t2", HybridShape((5, 4, 2)), np.float64, 9)
    assert np.dot(t1, t2).shape == (b, 3, 5, 2)
    with pytest.raises(VectroUnsupportedOpError):
        np.dot(u, v, out=np.zeros((5, 3)))

    s1 = gb.input("s1", HybridShape((b,)), np.float64, 10)
    s2 = gb.input("s2", HybridShape((3,)), np.float64, 11)
    assert np.outer(s1, s2).shape == (b, 3)
    with pytest.raises(VectroUnsupportedOpError):
        np.outer(s1, s2, out=np.zeros((5, 3)))
