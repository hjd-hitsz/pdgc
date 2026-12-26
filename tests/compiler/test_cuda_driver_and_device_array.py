from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import llvmlite.ir as ir
import numpy as np
import pytest

from pdgc.compiler.runtime.cuda.device_array import (
    DeviceArray,
    has_cuda_array_interface,
    is_device_array,
    to_device,
    to_host,
)
from pdgc.compiler.runtime.cuda.driver import (
    cuda_available,
    cuda_device_info,
    get_cuda_context,
)
from pdgc.compiler.runtime.cuda.engine import (
    CUDAJITEngine,
    find_libdevice_bc,
    select_nvptx_target,
)
from pdgc.config import RuntimeConfig
from pdgc.exceptions import PDGCCompileError, PDGCShapeError, PDGCTypeError


class _ExternalCUDAArray:
    def __init__(self, backing: DeviceArray, strides: tuple[int, ...] | None = None) -> None:
        self._backing = backing
        self._strides = strides

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        return {
            "shape": self._backing.shape,
            "typestr": self._backing.dtype.str,
            "data": (self._backing.ptr, False),
            "version": 3,
            "strides": self._strides,
        }


def test_select_nvptx_target_mapping() -> None:
    assert select_nvptx_target((12, 0)) == ("sm_120", "+ptx87")
    assert select_nvptx_target((12, 1)) == ("sm_120", "+ptx87")
    assert select_nvptx_target((9, 0)) == ("sm_90", "+ptx80")
    assert select_nvptx_target((8, 9)) == ("sm_89", "+ptx80")
    assert select_nvptx_target((8, 6)) == ("sm_80", "+ptx78")
    assert select_nvptx_target((8, 0)) == ("sm_80", "+ptx78")
    assert select_nvptx_target((7, 5)) == ("sm_75", "+ptx70")
    assert select_nvptx_target((7, 0)) == ("sm_80", "+ptx78")


def test_find_libdevice_bc_returns_path_or_none() -> None:
    found = find_libdevice_bc()
    assert found is None or (isinstance(found, Path) and found.is_file())


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
def test_cuda_available_and_device_info() -> None:
    assert cuda_available() is True
    info = cuda_device_info(0)
    assert info["device_id"] == 0
    assert isinstance(info["name"], str) and len(info["name"]) > 0
    cc = info["compute_cap"]
    assert isinstance(cc, tuple) and len(cc) == 2 and cc[0] >= 5
    assert info["multiprocessor_count"] >= 1
    assert info["max_threads_per_block"] >= 256
    assert info["total_mem_bytes"] > 0
    assert info["driver_version"] > 0


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
def test_memory_pool_reuse_and_clear() -> None:
    ctx = get_cuda_context(0)
    ctx.pool.clear()

    buf1 = ctx.pool.acquire(1000)
    assert buf1.ptr != 0
    assert buf1.nbytes == 1000
    assert buf1.capacity == 1024
    assert buf1.ptr % 256 == 0
    first_ptr = buf1.ptr

    ctx.pool.release(buf1)
    assert buf1.ptr == 0

    buf2 = ctx.pool.acquire(900)
    assert buf2.ptr == first_ptr
    assert buf2.capacity == 1024
    buf2.release()

    buf_small = ctx.pool.acquire(16)
    assert buf_small.capacity == 256
    buf_small.release()

    buf_empty = ctx.pool.acquire(0)
    assert buf_empty.ptr == 0
    assert buf_empty.capacity == 0

    arr_a = DeviceArray.empty((256,), dtype=np.float32)
    arr_ptr = arr_a.ptr
    del arr_a
    arr_b = DeviceArray.empty((256,), dtype=np.float32)
    assert arr_b.ptr == arr_ptr
    del arr_b

    ctx.pool.clear()


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (np.float64, np.array([[1.25, -2.5, 3.75], [4.0, 0.0, -9.125]], dtype=np.float64)),
        (np.float32, np.array([1.5, -2.25, 0.0, 42.75], dtype=np.float32)),
        (np.int64, np.array([-10000000000, 0, 1234567890123], dtype=np.int64)),
        (np.int32, np.array([-7, 0, 42, 2147483647], dtype=np.int32)),
        (np.bool_, np.array([[True, False], [False, True]], dtype=np.bool_)),
    ],
)
def test_device_array_roundtrip_all_dtypes(dtype: Any, values: np.ndarray) -> None:
    darr = DeviceArray.from_numpy(values)
    assert is_device_array(darr)
    assert has_cuda_array_interface(darr)
    assert darr.shape == values.shape
    assert darr.dtype == np.dtype(dtype)
    assert darr.ndim == values.ndim
    assert darr.size == values.size
    assert darr.nbytes == values.nbytes
    assert darr.ptr != 0
    assert darr.device_id == 0

    host = darr.to_numpy()
    assert host.dtype == np.dtype(dtype)
    assert host.shape == values.shape
    np.testing.assert_array_equal(host, values)

    copied = darr.copy()
    assert copied.ptr != darr.ptr
    np.testing.assert_array_equal(copied.to_numpy(), values)

    zeros = DeviceArray.zeros(values.shape, dtype=dtype)
    np.testing.assert_array_equal(zeros.to_numpy(), np.zeros(values.shape, dtype=dtype))


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
def test_device_array_zero_size() -> None:
    empty_np = np.empty((0, 4), dtype=np.float64)
    d1 = DeviceArray.from_numpy(empty_np)
    assert d1.shape == (0, 4)
    assert d1.size == 0
    assert d1.nbytes == 0
    assert d1.ptr == 0
    out1 = d1.to_numpy()
    assert out1.shape == (0, 4)
    assert out1.dtype == np.float64

    d2 = DeviceArray.zeros((0, 4), dtype=np.float32)
    assert d2.ptr == 0
    assert d2.nbytes == 0
    assert d2.copy().ptr == 0
    assert d2.__cuda_array_interface__["data"] == (0, False)


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
def test_cuda_array_interface_zero_copy_and_validation() -> None:
    host = np.arange(12, dtype=np.float64).reshape(3, 4)
    base = DeviceArray.from_numpy(host)
    iface = base.__cuda_array_interface__
    assert iface["version"] == 3
    assert iface["shape"] == (3, 4)
    assert iface["typestr"] == np.dtype(np.float64).str
    assert iface["data"] == (base.ptr, False)
    assert iface["strides"] is None

    ext = _ExternalCUDAArray(base, strides=(32, 8))
    assert has_cuda_array_interface(ext)
    wrapped = DeviceArray.from_cuda_array_interface(ext)
    assert wrapped.ptr == base.ptr
    assert wrapped.shape == (3, 4)
    assert wrapped.dtype == np.float64
    np.testing.assert_array_equal(wrapped.to_numpy(), host)

    non_contig = _ExternalCUDAArray(base, strides=(8, 24))
    with pytest.raises(PDGCShapeError):
        DeviceArray.from_cuda_array_interface(non_contig)

    non_contig_host = np.arange(20, dtype=np.float64).reshape(4, 5)[:, ::2]
    assert not non_contig_host.flags.c_contiguous
    d_nc = DeviceArray.from_numpy(non_contig_host)
    np.testing.assert_array_equal(d_nc.to_numpy(), non_contig_host)

    with pytest.raises(PDGCTypeError):
        DeviceArray.from_numpy(np.array([1, 2], dtype=np.uint16))


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
def test_pytree_to_device_and_to_host() -> None:
    tree = {
        "x": np.array([1.0, 2.0, 3.0], dtype=np.float64),
        "meta": (
            np.array([4, 5], dtype=np.int32),
            [np.array([True, False], dtype=np.bool_), None],
        ),
        "empty": np.empty((0, 3), dtype=np.float32),
    }
    dev_tree = to_device(tree)
    assert is_device_array(dev_tree["x"])
    assert is_device_array(dev_tree["meta"][0])
    assert is_device_array(dev_tree["meta"][1][0])
    assert dev_tree["meta"][1][1] is None
    assert is_device_array(dev_tree["empty"])
    assert dev_tree["empty"].ptr == 0

    same_x = to_device(dev_tree["x"])
    assert same_x is dev_tree["x"]

    host_tree = to_host(dev_tree)
    np.testing.assert_array_equal(host_tree["x"], tree["x"])
    np.testing.assert_array_equal(host_tree["meta"][0], tree["meta"][0])
    np.testing.assert_array_equal(host_tree["meta"][1][0], tree["meta"][1][0])
    assert host_tree["meta"][1][1] is None
    assert host_tree["empty"].shape == (0, 3)


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
def test_cuda_jit_engine_vec_add_sqrt_and_timing(tmp_path: Path) -> None:
    ir_text = """
target triple = "nvptx64-nvidia-cuda"

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare double @llvm.sqrt.f64(double)

define ptx_kernel void @vec_add_sqrt(ptr %a, ptr %b, ptr %out, i64 %n) {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bid = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %bdim = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul i32 %bid, %bdim
  %idx32 = add i32 %mul, %tid
  %idx = sext i32 %idx32 to i64
  %cond = icmp slt i64 %idx, %n
  br i1 %cond, label %body, label %exit
body:
  %pa = getelementptr double, ptr %a, i64 %idx
  %pb = getelementptr double, ptr %b, i64 %idx
  %po = getelementptr double, ptr %out, i64 %idx
  %va = load double, ptr %pa, align 8
  %vb = load double, ptr %pb, align 8
  %sum = fadd double %va, %vb
  %res = call double @llvm.sqrt.f64(double %sum)
  store double %res, ptr %po, align 8
  br label %exit
exit:
  ret void
}
"""
    old_dir = RuntimeConfig.get("compilation_cache_dir")
    old_min = RuntimeConfig.get("persistent_cache_min_compile_time_secs")
    RuntimeConfig.update("compilation_cache_dir", str(tmp_path))
    RuntimeConfig.update("persistent_cache_min_compile_time_secs", 0.0)
    try:
        engine = CUDAJITEngine.default()
        funcs, mod, ptx = engine.compile_ir(ir_text, ("vec_add_sqrt",), opt_level=3, device_id=0)
        assert ".visible .entry vec_add_sqrt" in ptx
        fn = funcs["vec_add_sqrt"]
        assert fn.module is mod

        n = 4096
        a_host = np.linspace(1.0, 100.0, n, dtype=np.float64)
        b_host = np.linspace(2.0, 50.0, n, dtype=np.float64)
        a_dev = DeviceArray.from_numpy(a_host)
        b_dev = DeviceArray.from_numpy(b_host)
        out_dev = DeviceArray.empty((n,), dtype=np.float64)

        p_a = ctypes.c_uint64(a_dev.ptr)
        p_b = ctypes.c_uint64(b_dev.ptr)
        p_out = ctypes.c_uint64(out_dev.ptr)
        p_n = ctypes.c_int64(n)
        args = [ctypes.byref(p_a), ctypes.byref(p_b), ctypes.byref(p_out), ctypes.byref(p_n)]

        ctx = get_cuda_context(0)
        block_x = 256
        grid_x = (n + block_x - 1) // block_x
        elapsed_ms = ctx.time_call(lambda: fn.launch(grid_x, block_x, args))
        assert elapsed_ms >= 0.0

        got = out_dev.to_numpy()
        expected = np.sqrt(a_host + b_host)
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)

        funcs2, _mod2, ptx2 = engine.compile_ir(
            ir_text, ("vec_add_sqrt",), opt_level=3, device_id=0
        )
        assert ptx2 == ptx
        assert "vec_add_sqrt" in funcs2
    finally:
        RuntimeConfig.update("compilation_cache_dir", old_dir)
        RuntimeConfig.update("persistent_cache_min_compile_time_secs", old_min)


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
def test_cuda_jit_engine_compile_ir_module_and_ptx_error() -> None:
    mod_ir = ir.Module(name="scale_mod")
    mod_ir.triple = "nvptx64-nvidia-cuda"
    f64 = ir.DoubleType()
    i64 = ir.IntType(64)
    i32 = ir.IntType(32)
    f64_ptr = f64.as_pointer()
    tid_fn = ir.Function(mod_ir, ir.FunctionType(i32, ()), name="llvm.nvvm.read.ptx.sreg.tid.x")
    kfn = ir.Function(mod_ir, ir.FunctionType(ir.VoidType(), (f64_ptr, f64, i64)), name="scale_k")
    kfn.calling_convention = "ptx_kernel"
    bb_entry = kfn.append_basic_block("entry")
    bb_body = kfn.append_basic_block("body")
    bb_exit = kfn.append_basic_block("exit")
    b = ir.IRBuilder(bb_entry)
    idx = b.sext(b.call(tid_fn, ()), i64)
    b.cbranch(b.icmp_signed("<", idx, kfn.args[2]), bb_body, bb_exit)
    b.position_at_end(bb_body)
    slot = b.gep(kfn.args[0], [idx])
    b.store(b.fmul(b.load(slot), kfn.args[1]), slot)
    b.branch(bb_exit)
    b.position_at_end(bb_exit)
    b.ret_void()

    funcs, _mod, _ptx = CUDAJITEngine.default().compile_module(mod_ir, ("scale_k",), opt_level=2)
    host = np.arange(32, dtype=np.float64)
    dev = DeviceArray.from_numpy(host)
    p_dev = ctypes.c_uint64(dev.ptr)
    p_alpha = ctypes.c_double(3.5)
    p_n = ctypes.c_int64(32)
    c_args = (ctypes.c_void_p * 3)(
        ctypes.addressof(p_dev), ctypes.addressof(p_alpha), ctypes.addressof(p_n)
    )
    funcs["scale_k"].launch(1, 32, c_args)
    np.testing.assert_allclose(dev.to_numpy(), host * 3.5)

    ctx = get_cuda_context(0)
    ctx.push_current()
    assert ctx.pop_current() != 0
    bad_ptx = (
        ".version 8.7\n.target sm_120\n.address_size 64\n"
        ".visible .entry broken() { invalid_opcode; }\n"
    )
    with pytest.raises(PDGCCompileError) as exc_info:
        ctx.load_ptx(bad_ptx, ("broken",))
    err_msg = str(exc_info.value)
    assert "CUDA PTX JIT load failed" in err_msg
    assert "invalid_opcode" in err_msg or "syntax" in err_msg.lower() or "ptx" in err_msg.lower()
