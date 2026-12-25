from __future__ import annotations

import numpy as np

from vectro.compiler.autodiff import jvp_graph, vjp_graph
from vectro.compiler.ir.tensor_ir import TensorGraph
from vectro.typing.shapes import SymDim

from ._eval import eval_tensor_graph


def check_vjp_and_jvp(
    graph: TensorGraph,
    output_ids: tuple[int, ...],
    wrt_node_ids: tuple[int, ...],
    inputs: dict[int, np.ndarray],
    dim_values: dict[SymDim, int],
    eps: float = 1e-6,
    atol: float = 1e-7,
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    primals = eval_tensor_graph(graph, inputs, dim_values, output_ids)
    cotangents = [rng.standard_normal(p.shape).astype(p.dtype) for p in primals]
    tangents = [
        rng.standard_normal(inputs[wid].shape).astype(inputs[wid].dtype) for wid in wrt_node_ids
    ]

    vjp_res = vjp_graph(graph, output_ids, wrt_node_ids)
    vjp_inputs = dict(inputs)
    for cid, cval in zip(vjp_res.cotangent_input_ids, cotangents):
        vjp_inputs[cid] = cval
    vjp_out = eval_tensor_graph(
        vjp_res.graph, vjp_inputs, dim_values, (*vjp_res.output_ids, *vjp_res.grad_output_ids)
    )
    vjp_primals = vjp_out[: len(output_ids)]
    vjp_grads = vjp_out[len(output_ids) :]
    for p0, p1 in zip(primals, vjp_primals):
        assert np.allclose(p0, p1, rtol=1e-12, atol=1e-12)

    jvp_res = jvp_graph(graph, output_ids, wrt_node_ids)
    jvp_inputs = dict(inputs)
    for tid, tval in zip(jvp_res.tangent_input_ids, tangents):
        jvp_inputs[tid] = tval
    jvp_out = eval_tensor_graph(
        jvp_res.graph, jvp_inputs, dim_values, (*jvp_res.output_ids, *jvp_res.tangent_output_ids)
    )
    jvp_primals = jvp_out[: len(output_ids)]
    jvp_tans = jvp_out[len(output_ids) :]
    for p0, p1 in zip(primals, jvp_primals):
        assert np.allclose(p0, p1, rtol=1e-12, atol=1e-12)

    lhs = sum(float(np.sum(t * c)) for t, c in zip(jvp_tans, cotangents))
    rhs = sum(float(np.sum(g * t)) for g, t in zip(vjp_grads, tangents))
    assert abs(lhs - rhs) < 1e-10 * (1.0 + abs(lhs) + abs(rhs))

    plus_in = dict(inputs)
    minus_in = dict(inputs)
    for wid, tval in zip(wrt_node_ids, tangents):
        plus_in[wid] = inputs[wid] + eps * tval
        minus_in[wid] = inputs[wid] - eps * tval
    y_plus = eval_tensor_graph(graph, plus_in, dim_values, output_ids)
    y_minus = eval_tensor_graph(graph, minus_in, dim_values, output_ids)
    for t_ad, yp, ym in zip(jvp_tans, y_plus, y_minus):
        t_fd = (yp - ym) / (2.0 * eps)
        err = float(np.max(np.abs(t_ad - t_fd))) if t_ad.size > 0 else 0.0
        assert err < atol, f"JVP max error {err} >= {atol}"

    for wid, g_ad in zip(wrt_node_ids, vjp_grads):
        base = inputs[wid]
        g_fd = np.zeros_like(base)
        for idx in np.ndindex(base.shape):
            p_arr = base.copy()
            m_arr = base.copy()
            p_arr[idx] += eps
            m_arr[idx] -= eps
            p_in = dict(inputs)
            m_in = dict(inputs)
            p_in[wid] = p_arr
            m_in[wid] = m_arr
            yp = eval_tensor_graph(graph, p_in, dim_values, output_ids)
            ym = eval_tensor_graph(graph, m_in, dim_values, output_ids)
            val_p = sum(float(np.sum(c * y)) for c, y in zip(cotangents, yp))
            val_m = sum(float(np.sum(c * y)) for c, y in zip(cotangents, ym))
            g_fd[idx] = (val_p - val_m) / (2.0 * eps)
        err = float(np.max(np.abs(g_ad - g_fd))) if g_ad.size > 0 else 0.0
        assert err < atol, f"VJP max error {err} >= {atol}"
