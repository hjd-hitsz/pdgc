from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import vectro as vt
from vectro.compiler.ir import (
    BatchLoop,
    BufferSpec,
    CSCSparseAccum,
    GatherWindowLoad,
    KernelIR,
    ScalarGraph,
    ScalarNode,
    ScalarOp,
    ScatterAddWindow,
    SparseBlockAccum,
    WorkspaceBuf,
    scalar_op_specs,
)
from vectro.compiler.runtime import (
    ShapePolyCache,
    WorkspacePlan,
    WorkspacePool,
    freeze_static_value,
)
from vectro.solvers.protocol import NativeSolveOutput
from vectro.typing import (
    FlatLayout,
    HybridShape,
    SymDim,
    broadcast_hybrid_shapes,
    normalize_axis_tuple,
    tree_flatten,
    tree_unflatten,
    validate_dtype,
)


def test_dtypes_and_axes_numpy124_safe() -> None:
    for dt in (np.float64, np.float32, np.int64, np.int32, np.bool_):
        assert validate_dtype(dt) == np.dtype(dt)
    with pytest.raises(vt.VectroTypeError):
        validate_dtype(None)
    assert normalize_axis_tuple(-1, 3) == (2,)
    assert normalize_axis_tuple((0, -1), 3) == (0, 2)
    with pytest.raises(ValueError):
        normalize_axis_tuple((1, -2), 3)


def test_hybrid_shape_zero_leading_one_and_large_static() -> None:
    b, t = SymDim("B"), SymDim("T")
    s0 = HybridShape((b, 0))
    assert s0.batch_dims == (b,)
    assert s0.inner_shape == (0,)
    assert s0.concrete({b: 5}) == (5, 0)

    s1 = HybridShape((1, t, 6, 6))
    assert s1.batch_dims == (1, t)
    assert s1.inner_shape == (6, 6)
    assert s1.concrete({t: 4}) == (1, 4, 6, 6)

    large = HybridShape((b, 20, 20))
    assert large.inner_size == 400

    with pytest.raises(vt.VectroShapeError):
        HybridShape((3, b, 2))

    bc = broadcast_hybrid_shapes(HybridShape((1, t, 3)), HybridShape((b, 1, 3)))
    assert bc == HybridShape((b, t, 3))


def test_pytree_and_dynamic_flat_layout() -> None:
    n, m = SymDim("N"), SymDim("M")
    tree_spec = {"x": np.zeros((4, 3)), "u": (np.zeros((2, 2)), np.array(1.0))}
    leaves, treedef = tree_flatten(tree_spec)
    assert len(leaves) == 3
    layout = FlatLayout.from_specs(
        treedef,
        [HybridShape((m, 2)), HybridShape(()), HybridShape((n, 3))],
        [np.dtype(np.float64)] * 3,
    )
    dims = {n: 5, m: 3}
    assert layout.total_elems(dims) == 3 * 2 + 1 + 5 * 3
    sample = {
        "x": np.arange(15, dtype=np.float64).reshape(5, 3),
        "u": (np.arange(6, dtype=np.float64).reshape(3, 2), np.array(7.5)),
    }
    flat = layout.pack(sample, dims)
    restored = layout.unpack(flat, dims)
    assert np.allclose(restored["x"], sample["x"])
    assert np.allclose(restored["u"][0], sample["u"][0])
    assert np.allclose(restored["u"][1], sample["u"][1])


def test_cache_no_repr_collision_and_workspace_alignment() -> None:
    a = np.zeros(2000, dtype=np.float64)
    b = np.zeros(2000, dtype=np.float64)
    b[500] = 1.0
    assert freeze_static_value((a,)) != freeze_static_value((b,))

    cache: ShapePolyCache[str] = ShapePolyCache()
    assert cache.get("k") is None
    cache.put("k", "compiled")
    assert cache.get("k") == "compiled"
    assert cache.stats.compiles == 1 and cache.stats.hits == 1 and cache.stats.misses == 1

    sym_b = SymDim("B")
    plan = WorkspacePlan([WorkspaceBuf("a", HybridShape((sym_b, 3)), np.dtype(np.float64), True)])
    slices, total_bytes = plan.resolve({sym_b: 5})
    assert len(slices) == 1 and slices[0].offset_bytes == 0 and total_bytes % 64 == 0
    pool = WorkspacePool(64)
    buf = pool.acquire(total_bytes)
    assert buf.size == total_bytes
    assert buf.ctypes.data % 64 == 0


def test_kernel_ir_gather_bounds_with_sparse_block() -> None:
    n, e = SymDim("N"), SymDim("E")
    f64 = np.dtype(np.float64)
    i32 = np.dtype(np.int32)
    body = ScalarGraph(nodes=[ScalarNode(i, ScalarOp.LOAD, (), f64) for i in range(4)])
    loop = BatchLoop(
        id=0,
        loop_dims=(e,),
        loads=(GatherWindowLoad("cp", "base", (0,), 2, (2,), f64, (0, 1, 2, 3), offset=1),),
        scatters=(ScatterAddWindow("g", "base", (0,), 2, (2,), f64, (0, 1, 2, 3), offset=0),),
        sparse_accums=(SparseBlockAccum("H", "ri", "ci", (0,), (2, 2), f64, (0, 1, 2, 3)),),
        body=body,
    )
    kir = KernelIR(
        name="bounds_test",
        sym_dims=(n, e),
        inputs=(
            BufferSpec("cp", HybridShape((n, 2)), f64),
            BufferSpec("base", HybridShape((e,)), i32),
            BufferSpec("ri", HybridShape((e,)), i32),
            BufferSpec("ci", HybridShape((e,)), i32),
        ),
        outputs=(
            BufferSpec("g", HybridShape((n, 2)), f64),
            BufferSpec("H", HybridShape((n, n, 2, 2)), f64),
        ),
        stages=(loop,),
    )
    bounds = kir.gather_bounds()
    assert len(bounds) == 4
    by_pair = {(bnd.target_buf, bnd.index_name): bnd for bnd in bounds}
    assert by_pair[("cp", "base")].min_offset == 1
    assert by_pair[("cp", "base")].max_offset_exclusive == 3
    assert by_pair[("g", "base")].min_offset == 0
    assert by_pair[("g", "base")].max_offset_exclusive == 2
    assert by_pair[("H", "ri")].target_dim == n
    assert by_pair[("H", "ci")].target_dim == n


def test_tree_unflatten_roundtrip() -> None:
    orig = (1, [2, {"a": 3, "b": None}], (4,))
    leaves, td = tree_flatten(orig)
    assert leaves == [1, 2, 3, 4]
    assert tree_unflatten(td, leaves) == orig


def test_runtime_config_and_thread_limits() -> None:
    vt.reset_config()
    try:
        base = vt.get_num_threads()
        assert base >= 1
        vt.set_num_threads(4)
        assert vt.get_num_threads() == 4
        assert vt.config.get("num_threads") == 4
        assert vt.RuntimeConfig.effective_threads(16) == 1
        assert vt.RuntimeConfig.effective_threads(512) == 4

        with vt.thread_limits(2) as outer:
            assert outer == 2
            assert vt.get_num_threads() == 2
            with vt.thread_limits(1) as inner:
                assert inner == 1
                assert vt.get_num_threads() == 1
                assert vt.RuntimeConfig.effective_threads(1024) == 1
            assert vt.get_num_threads() == 2
        assert vt.get_num_threads() == 4

        vt.config.update("compilation_cache_dir", "/tmp/vectro_test_cache")
        assert vt.config.get("compilation_cache_dir") == "/tmp/vectro_test_cache"
        vt.config.update("compilation_cache_dir", None)
        assert vt.config.get("compilation_cache_dir") is None
        with pytest.raises(KeyError):
            vt.config.get("no_such_key")
        with pytest.raises(ValueError):
            vt.set_num_threads(0)
    finally:
        vt.reset_config()


def test_scalar_op_registry_covers_all_ops() -> None:
    specs = scalar_op_specs()
    assert set(specs.keys()) == set(ScalarOp)
    assert len(specs) == 49
    for op, spec in specs.items():
        assert spec.op is op
        assert spec.arity in (-1, 0, 1, 2, 3)


def test_lru_cache_eviction_readonly_digest_and_thread_local_workspace() -> None:
    cache: ShapePolyCache[int] = ShapePolyCache(max_entries=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1
    cache.put("c", 3)
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3
    assert cache.stats.evictions == 1

    arr = np.arange(128, dtype=np.float64)
    arr.setflags(write=False)
    k1 = freeze_static_value(arr)
    k2 = freeze_static_value(arr)
    assert k1 == k2

    pool = WorkspacePool(64)
    barrier = threading.Barrier(4)

    def acquire_addr(_idx: int) -> int:
        buf = pool.acquire(1024)
        assert buf.ctypes.data % 64 == 0
        barrier.wait()
        return int(buf.ctypes.data)

    with ThreadPoolExecutor(max_workers=4) as ex:
        addrs = list(ex.map(acquire_addr, range(4)))
    assert all(a % 64 == 0 for a in addrs)
    assert len(set(addrs)) == 4


def test_csc_sparse_accum_and_solver_result_metrics() -> None:
    nnz, e = SymDim("NNZ"), SymDim("E")
    f64 = np.dtype(np.float64)
    i32 = np.dtype(np.int32)
    body = ScalarGraph(nodes=[ScalarNode(i, ScalarOp.LOAD, (), f64) for i in range(3)])
    loop = BatchLoop(
        id=0,
        loop_dims=(e,),
        csc_accums=(CSCSparseAccum("H_data", "smap", (0,), 3, f64, (0, 1, 2)),),
        body=body,
        parallelizable=True,
    )
    kir = KernelIR(
        name="csc_bounds_test",
        sym_dims=(nnz, e),
        inputs=(BufferSpec("smap", HybridShape((e, 3)), i32),),
        outputs=(BufferSpec("H_data", HybridShape((nnz,)), f64),),
        stages=(loop,),
    )
    bounds = kir.gather_bounds()
    assert len(bounds) == 1
    assert bounds[0].target_buf == "H_data"
    assert bounds[0].target_dim == nnz
    assert bounds[0].index_name == "smap"

    out = NativeSolveOutput(
        x_flat=np.zeros(2, dtype=f64),
        value=0.0,
        grad_norm=0.0,
        constraint_violation=0.0,
        num_iters=1,
        num_fev=2,
        status=vt.SolverStatus.CONVERGED,
        converged=True,
    )
    assert out.ffi_calls == 1
    assert out.execution_mode == "native_fused"
    res = vt.SolverResult(
        params=np.zeros(2, dtype=f64),
        value=0.0,
        grad_norm=0.0,
        constraint_violation=0.0,
        num_iters=1,
        num_fev=2,
        status=vt.SolverStatus.CONVERGED,
        converged=True,
        ffi_calls=1,
        execution_mode="native_fused",
    )
    assert res.ffi_calls == 1
    assert res.execution_mode == "native_fused"
