from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from ...exceptions import PDGCCompileError
from ...typing.shapes import HybridShape, SymDim
from ..ir import kernel_ir as kir
from ..ir import tensor_ir as tir
from ._qp_plan_types import QPObjTerm


def _prefix_stage_bufs(
    stage: kir.KernelStage,
    rename: dict[str, str],
    new_id: int,
) -> kir.KernelStage:
    def rn(name: str) -> str:
        return rename.get(name, name)

    if isinstance(stage, kir.BatchLoop):
        loads = tuple(
            replace(ld, buf_name=rn(ld.buf_name))
            if isinstance(ld, (kir.DirectLoad, kir.ScalarLoad, kir.StridedLoad))
            else (
                replace(ld, table_name=rn(ld.table_name), idx_buf_name=rn(ld.idx_buf_name))
                if isinstance(ld, kir.GatherLoad)
                else replace(
                    ld, table_name=rn(ld.table_name), base_buf_name=rn(ld.base_buf_name)
                )
            )
            for ld in stage.loads
        )
        stores = tuple(replace(st, buf_name=rn(st.buf_name)) for st in stage.stores)
        s_stores = tuple(replace(ss, buf_name=rn(ss.buf_name)) for ss in stage.strided_stores)
        reds = tuple(replace(rd, buf_name=rn(rd.buf_name)) for rd in stage.reductions)
        scats = tuple(
            replace(sc, buf_name=rn(sc.buf_name), idx_buf_name=rn(sc.idx_buf_name))
            if isinstance(sc, kir.ScatterAdd)
            else replace(sc, buf_name=rn(sc.buf_name), base_buf_name=rn(sc.base_buf_name))
            for sc in stage.scatters
        )
        return replace(
            stage,
            id=new_id,
            loads=loads,
            stores=stores,
            reductions=reds,
            scatters=scats,
            strided_stores=s_stores,
        )
    if isinstance(stage, kir.SmallLinalgStage):
        return replace(
            stage,
            id=new_id,
            input_bufs=tuple(rn(b) for b in stage.input_bufs),
            output_buf=rn(stage.output_buf),
            work_buf=rn(stage.work_buf) if stage.work_buf is not None else None,
            ipiv_buf=rn(stage.ipiv_buf) if stage.ipiv_buf is not None else None,
            rhs_work_buf=rn(stage.rhs_work_buf) if stage.rhs_work_buf is not None else None,
        )
    if isinstance(stage, kir.BatchPermuteStage):
        return replace(stage, id=new_id, src_buf=rn(stage.src_buf), dst_buf=rn(stage.dst_buf))
    raise PDGCCompileError(f"Unsupported stage in sparse QP objective: {type(stage).__qualname__}")


def build_base_eval_ir(
    theta_specs: tuple[kir.BufferSpec, ...],
    v_dim: SymDim,
    d_x: int,
    dtype: np.dtype,
    terms: Sequence[QPObjTerm],
    term_irs: Sequence[kir.KernelIR],
    const_c0_ir: kir.KernelIR | None,
    *,
    banded_bw: int | None,
    h_len_sym: SymDim | None,
) -> kir.KernelIR:
    i32 = np.dtype(np.int32)
    inputs: list[kir.BufferSpec] = list(theta_specs)
    syms: list[SymDim] = list(
        dict.fromkeys([v_dim, *(s for sp in theta_specs for s in sp.shape.sym_dims)])
    )
    wss: list[kir.WorkspaceBuf] = []
    stages: list[kir.KernelStage] = []
    cops: dict[str, Any] = {}
    band_stride = (banded_bw + 1) * d_x * d_x if banded_bw is not None else 0

    if const_c0_ir is not None:
        cops.update(const_c0_ir.custom_ops)
        syms.extend(s for s in const_c0_ir.sym_dims if s not in syms)
        rn_c = {w.name: f"__c0_{w.name}" for w in const_c0_ir.workspaces}
        rn_c["out_0"] = "c0"
        for w in const_c0_ir.workspaces:
            wss.append(replace(w, name=rn_c[w.name]))
        for st in const_c0_ir.stages:
            stages.append(_prefix_stage_bufs(st, rn_c, len(stages)))

    if banded_bw is None:
        for term in terms:
            if term.local_dim > 0:
                sh = HybridShape(
                    (term.batch_dim, term.block_nnz) if term.batch_dim else (term.block_nnz,)
                )
                inputs.append(kir.BufferSpec(term.scatter_map_name, sh, i32))

    wrote_c0 = const_c0_ir is not None
    wrote_q = False
    wrote_h = False

    for term, tkir in zip(terms, term_irs):
        cops.update(tkir.custom_ops)
        syms.extend(s for s in tkir.sym_dims if s not in syms)
        b_dims = (term.batch_dim,) if term.batch_dim is not None else ()
        prefix = f"__t{term.term_index}"
        rn = {w.name: f"{prefix}_{w.name}" for w in tkir.workspaces}
        for w in tkir.workspaces:
            wss.append(replace(w, name=rn[w.name]))

        c0_ws, g_ws, h_ws = f"{prefix}_c0", f"{prefix}_g", f"{prefix}_h"
        rn["out_0"] = c0_ws
        rn["out_1"] = g_ws
        rn["out_2"] = h_ws
        wss.append(kir.WorkspaceBuf(c0_ws, tkir.outputs[0].shape, dtype, False))
        if term.local_dim > 0:
            wss.append(kir.WorkspaceBuf(g_ws, tkir.outputs[1].shape, dtype, False))
            wss.append(kir.WorkspaceBuf(h_ws, tkir.outputs[2].shape, dtype, False))
        for st in tkir.stages:
            if term.local_dim == 0 and isinstance(st, kir.BatchLoop):
                st = replace(st, stores=tuple(s for s in st.stores if s.buf_name == "out_0"))
            stages.append(_prefix_stage_bufs(st, rn, len(stages)))

        ibufs: list[str | None] = []
        for a_i, acc in enumerate(term.accesses):
            if acc.kind == "gather" and acc.idx_kind in ("const", "from_end"):
                ws_nm = f"__idx_{term.term_index}_{a_i}"
                wss.append(kir.WorkspaceBuf(ws_nm, HybridShape(()), i32, False))
                inodes = (
                    [kir.ScalarNode(0, tir.ScalarOp.CONST, (acc.const_index,), i32)]
                    if (acc.idx_kind == "const" and acc.const_index >= 0)
                    else [
                        kir.ScalarNode(0, tir.ScalarOp.DIM_SIZE, (v_dim,), i32),
                        kir.ScalarNode(1, tir.ScalarOp.CONST, (acc.const_index,), i32),
                        kir.ScalarNode(2, tir.ScalarOp.ADD, (0, 1), i32),
                    ]
                )
                stages.append(
                    kir.BatchLoop(
                        len(stages),
                        (),
                        stores=(kir.DirectStore(ws_nm, (), (), i32, (len(inodes) - 1,)),),
                        body=kir.ScalarGraph(inodes),
                    )
                )
                ibufs.append(ws_nm)
            else:
                ibufs.append(acc.idx_buf_name)

        sg = kir.ScalarGraph()
        dmap = (0,) if term.batch_dim is not None else ()
        loads: list[Any] = []
        c0_nid = len(sg.nodes)
        sg.nodes.append(kir.ScalarNode(c0_nid, tir.ScalarOp.LOAD, (), dtype))
        loads.append(kir.DirectLoad(c0_ws, dmap, (), dtype, (c0_nid,)))
        stores: list[kir.DirectStore] = []
        reds: list[kir.ReduceStore] = []
        scats: list[kir.ScatterAdd | kir.ScatterAddWindow] = []
        cscs: list[kir.CSCSparseAccum] = []
        if term.batch_dim is None:
            stores.append(kir.DirectStore("c0", (), (), dtype, (c0_nid,), True))
        else:
            reds.append(kir.ReduceStore("c0", (), (), dtype, (c0_nid,), kir.ReduceOpKind.SUM))
        wrote_c0 = True

        if term.local_dim > 0:
            g_start = len(sg.nodes)
            sg.nodes.extend(
                kir.ScalarNode(g_start + k, tir.ScalarOp.LOAD, (), dtype)
                for k in range(term.local_dim)
            )
            g_ids = tuple(range(g_start, g_start + term.local_dim))
            loads.append(kir.DirectLoad(g_ws, dmap, (term.local_dim,), dtype, g_ids))
            h_start = len(sg.nodes)
            h_cnt = term.local_dim * term.local_dim
            sg.nodes.extend(
                kir.ScalarNode(h_start + k, tir.ScalarOp.LOAD, (), dtype) for k in range(h_cnt)
            )
            h_ids = tuple(range(h_start, h_start + h_cnt))
            loads.append(
                kir.DirectLoad(h_ws, dmap, (term.local_dim, term.local_dim), dtype, h_ids)
            )
            cursor = 0
            for a_i, acc in enumerate(term.accesses):
                n_loc = acc.num_blocks * d_x
                g_sl = g_ids[cursor : cursor + n_loc]
                cursor += n_loc
                ib = ibufs[a_i]
                idm = (0,) if (term.batch_dim is not None and acc.idx_kind == "input") else ()
                if acc.kind == "direct":
                    stores.append(kir.DirectStore("q_base", (0,), (d_x,), dtype, g_sl, True))
                elif acc.kind == "gather":
                    assert ib is not None
                    scats.append(
                        kir.ScatterAdd("q_base", ib, idm, acc.idx_inner_shape, (d_x,), dtype, g_sl)
                    )
                else:
                    assert ib is not None
                    scats.append(
                        kir.ScatterAddWindow(
                            "q_base", ib, idm, acc.width, (d_x,), dtype, g_sl, acc.offset
                        )
                    )
            wrote_q = True
            wrote_h = True

            if banded_bw is not None:
                assert term.rel_offsets is not None
                min_o = min(term.rel_offsets)
                max_o = max(term.rel_offsets)
                span = max_o - min_o + 1
                slots: dict[tuple[int, int, int, int], int] = {}
                for b1, o1 in enumerate(term.rel_offsets):
                    for b2, o2 in enumerate(term.rel_offsets):
                        if o1 < o2:
                            continue
                        k_rel = o2 - min_o
                        s_rel = o1 - o2
                        for r in range(d_x):
                            for c in range(d_x):
                                src_id = h_ids[(b1 * d_x + r) * term.local_dim + (b2 * d_x + c)]
                                key = (k_rel, s_rel, r, c)
                                if key in slots:
                                    nid = len(sg.nodes)
                                    sg.nodes.append(
                                        kir.ScalarNode(
                                            nid, tir.ScalarOp.ADD, (slots[key], src_id), dtype
                                        )
                                    )
                                    slots[key] = nid
                                else:
                                    slots[key] = src_id
                flat_band: list[int | None] = [None] * (span * band_stride)
                for (k_rel, s_rel, r, c), nid in slots.items():
                    flat_band[k_rel * band_stride + (s_rel * d_x + r) * d_x + c] = nid
                a0 = term.accesses[0]
                if a0.kind == "direct":
                    stores.append(
                        kir.DirectStore(
                            "band_base", (0,), (band_stride,), dtype, tuple(flat_band), True
                        )
                    )
                elif a0.kind == "gather" and a0.idx_kind in ("const", "from_end"):
                    ws_b0 = f"__bidx_{term.term_index}"
                    wss.append(kir.WorkspaceBuf(ws_b0, HybridShape(()), i32, False))
                    inodes_b = (
                        [kir.ScalarNode(0, tir.ScalarOp.CONST, (min_o,), i32)]
                        if (a0.idx_kind == "const" and min_o >= 0)
                        else [
                            kir.ScalarNode(0, tir.ScalarOp.DIM_SIZE, (v_dim,), i32),
                            kir.ScalarNode(1, tir.ScalarOp.CONST, (min_o,), i32),
                            kir.ScalarNode(2, tir.ScalarOp.ADD, (0, 1), i32),
                        ]
                    )
                    stages.append(
                        kir.BatchLoop(
                            len(stages),
                            (),
                            stores=(kir.DirectStore(ws_b0, (), (), i32, (len(inodes_b) - 1,)),),
                            body=kir.ScalarGraph(inodes_b),
                        )
                    )
                    scats.append(
                        kir.ScatterAddWindow(
                            "band_base", ws_b0, (), span, (band_stride,), dtype, tuple(flat_band), 0
                        )
                    )
                else:
                    ib0 = ibufs[0]
                    assert ib0 is not None
                    idm0 = (0,) if term.batch_dim is not None else ()
                    scats.append(
                        kir.ScatterAddWindow(
                            "band_base",
                            ib0,
                            idm0,
                            span,
                            (band_stride,),
                            dtype,
                            tuple(flat_band),
                            min_o,
                        )
                    )
            else:
                upper_sids = tuple(
                    h_ids[u * term.local_dim + v]
                    for u in range(term.local_dim)
                    for v in range(u, term.local_dim)
                )
                sl_sids = tuple(h_ids[u * term.local_dim + v] for u, v in term.self_loop_pairs)
                cscs.append(
                    kir.CSCSparseAccum(
                        "P_base",
                        term.scatter_map_name,
                        dmap,
                        term.block_nnz,
                        dtype,
                        upper_sids + sl_sids,
                    )
                )

        stages.append(
            kir.BatchLoop(
                len(stages),
                b_dims,
                tuple(loads),
                tuple(stores),
                tuple(reds),
                tuple(scats),
                body=sg,
                csc_accums=tuple(cscs),
                parallelizable=False,
            )
        )

    if not wrote_c0:
        sg0 = kir.ScalarGraph([kir.ScalarNode(0, tir.ScalarOp.CONST, (0.0,), dtype)])
        stages.append(
            kir.BatchLoop(
                len(stages), (), stores=(kir.DirectStore("c0", (), (), dtype, (0,)),), body=sg0
            )
        )
    if not wrote_q:
        sgq = kir.ScalarGraph([kir.ScalarNode(0, tir.ScalarOp.CONST, (0.0,), dtype)])
        stages.append(
            kir.BatchLoop(
                len(stages),
                (v_dim,),
                stores=(kir.DirectStore("q_base", (0,), (d_x,), dtype, (0,) * d_x),),
                body=sgq,
            )
        )
    if banded_bw is not None:
        if not wrote_h:
            sgh = kir.ScalarGraph([kir.ScalarNode(0, tir.ScalarOp.CONST, (0.0,), dtype)])
            stages.append(
                kir.BatchLoop(
                    len(stages),
                    (v_dim,),
                    stores=(
                        kir.DirectStore(
                            "band_base", (0,), (band_stride,), dtype, (0,) * band_stride
                        ),
                    ),
                    body=sgh,
                )
            )
        outs = (
            kir.BufferSpec("c0", HybridShape(()), dtype),
            kir.BufferSpec("q_base", HybridShape((v_dim, d_x)), dtype),
            kir.BufferSpec("band_base", HybridShape((v_dim, band_stride)), dtype),
        )
    else:
        assert h_len_sym is not None
        if h_len_sym not in syms:
            syms.append(h_len_sym)
        if not wrote_h:
            sgh = kir.ScalarGraph([kir.ScalarNode(0, tir.ScalarOp.CONST, (0.0,), dtype)])
            stages.append(
                kir.BatchLoop(
                    len(stages),
                    (h_len_sym,),
                    stores=(kir.DirectStore("P_base", (0,), (), dtype, (0,)),),
                    body=sgh,
                )
            )
        outs = (
            kir.BufferSpec("c0", HybridShape(()), dtype),
            kir.BufferSpec("q_base", HybridShape((v_dim, d_x)), dtype),
            kir.BufferSpec("P_base", HybridShape((h_len_sym,)), dtype),
        )
    return kir.KernelIR(
        "qp_sparse_base_eval", tuple(syms), tuple(inputs), outs, tuple(wss), tuple(stages), cops
    )


__all__ = ["build_base_eval_ir"]
