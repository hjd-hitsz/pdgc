# 第 7 章：零工具链 CUDA（NVPTX64）GPU 后端与单核融合求解器

> [目录](README.md) · 上一章：[第 6 章：CPU 运行时 —— C ABI、64B 工作区、LLJIT、SIMD、无 GIL 并行与分层线代](06_cpu_llvm_runtime_and_linalg.md) · 下一章：[第 8 章：稀疏模式自动发现与四层原生 LLVM 结构化线代引擎](08_sparse_and_structured_linalg.md)

**本章涉及源码**（约 3,700 行）：

- `src/pdgc/compiler/runtime/cuda/` 全部 10 个文件：`driver.py`、`device_array.py`、`engine.py`、`_math_core.py`、`math_emit.py`、`kernel_emit.py`、`_kernel_ops.py`、`kernel.py`、`solver_emit.py`、`__init__.py`
- 跨端钩子与 GPU 求解器运行器：`llvm/scalar_emit.py`、`llvm/_simd_emit.py`、`solvers/_cuda_runners.py`、`solvers/qp/_cuda_qp_runner.py`

**本章目标**：彻底理解 `PDGC` 最具特色的设计之一——如何在**不安装 `nvcc`、不依赖 CUDA Toolkit、不引入 CuPy/PyTorch** 的前提下，仅靠 `llvmlite` 与系统显卡驱动 `libcuda.so.1`/`nvcuda.dll`，从 `KernelIR` 直出 PTX 机器码、实现 20 个纯 IR IEEE-754 超越函数、融合批式 `pg.scan`，并把 `BatchedQP`、`BatchedBFGS`、`BatchedNewton` 整个优化循环编译成单核 GPU 融合求解器。

---

## 7.1 零工具链架构：为什么不需要 `nvcc` 和 CUDA Toolkit？

传统 Python GPU 框架要么依赖几 GB 的 PyTorch/JAX CUDA wheel，要么要求用户本地安装对应版本的 `nvcc` 编译器。`PDGC` 抓住了一个底层事实：

> **1. `llvmlite`（LLVM）本身就内置了完整的 `nvptx64-nvidia-cuda` 后端，可以直接在内存里把 LLVM IR 编译成 NVIDIA PTX 汇编文本；**
> **2. 任何装了 NVIDIA 显卡驱动的机器上都自带用户态驱动动态库（Linux `libcuda.so.1` / Windows `nvcuda.dll`），它的 `cuModuleLoadDataEx` 原生内置了 PTX → SASS 的 JIT 编译器！**

把两者拼在一起，整条 GPU 编译与执行链路零外部工具链、跨 Linux/Windows 即开即用：

```mermaid
flowchart LR
    KIR["Tier-2 IR: KernelIR\n(或 Batched 求解器 IR)"] --> Emit["cuda/kernel_emit.py\n或 cuda/solver_emit.py\n(calling_convention = ptx_kernel)"]
    Emit --> Math["scalar_emit.py 自动挂钩\ncuda/math_emit.py\n(20 个纯 IR 超越函数，零 libdevice)"]
    Math --> LLVM["CUDAJITEngine (llvmlite)\ntriple = nvptx64-nvidia-cuda\nNew PM (opt=3) -> PTX 文本"]
    LLVM --> Cache["复用 DiskObjectCache\n缓存 PTX 文本"]
    LLVM --> Drv["ctypes -> libcuda.so.1 / nvcuda.dll\ncuModuleLoadDataEx (PTX -> SASS)"]
    Drv --> Exec["cuLaunchKernel (非阻塞流)\nDeviceArray 零拷贝 / DeviceMemoryPool"]
```

而且最妙的是**高度复用 CPU 代码生成器**：通过 `_simd_emit.py` 里的 `is_nvptx_module(module)`（检查 `str(module.triple).startswith("nvptx")`），所有既有 LLVM 发射器在面对 NVPTX 模块时自动关闭 host SIMD 宽度（返回 `1`）、关闭 `cython_blas`/`cython_lapack` 调用、并将超越函数重定向到纯 IR 数学库——使得 `BatchedQP`、`BatchedBFGS`、`BatchedNewton` 直接复用 CPU 端已经验证过的求解器核心发射函数！

---

## 7.2 纯 `ctypes` 驱动封装、2 次幂显存池与 `DeviceArray`

源码位置：`src/pdgc/compiler/runtime/cuda/driver.py`、`device_array.py`

### 1. `_CUDADriver` 与 `CUDAContext`（`driver.py`）

- 线程安全单例 `_CUDADriver` 通过 `ctypes.CDLL` 加载驱动库并精确绑定 **31 个 CUDA Driver API 入口**（覆盖初始化与设备属性查询、Primary Context 保持与栈切换、`cuModuleLoadDataEx`/`cuLaunchKernel`、全部异步 `_v2` 内存申请与拷贝、`cuStream*`、`cuEvent*` 以及 `cuGetErrorName`/`cuGetErrorString`）。
- 对外探测函数：`pg.cuda_available()`（任何异常均安全返回 `False`）与 `pg.cuda_device_info(device_id=0)`（查询设备名、计算能力 `MAJOR`/`MINOR`、SM 数、每块最大线程数、总显存、驱动版本）。
- 每个 `device_id` 缓存一个 `CUDAContext`，持有 Primary Context、一条**非阻塞流**（`CU_STREAM_NON_BLOCKING`，flags=`1`）、以及线程安全的 **`DeviceMemoryPool`**。
- **`DeviceMemoryPool` 与 `DeviceBuffer`**：
    - 按 **2 次幂分桶**复用显存（最小桶 `256` 字节：`capacity = max(256, 1 << (size - 1).bit_length())`），避免高频 `cuMemAlloc_v2`/`cuMemFree_v2` 阻塞驱动；
    - `size == 0` 直接返回空指针 `DeviceBuffer(0, 0, 0, None)`，零显存分配；
    - `DeviceBuffer.__del__`（守卫 `not sys.is_finalizing()`）自动归还显存到对应桶。
- 拷贝语义：`htod`/`dtod`/`memset_zero` 在流上异步入队（`nbytes == 0` 跳过；`htod` 强制 C 连续）；`dtoh` 入队后**立刻同步流**（`self.synchronize()`），保证返回主机数组立即可读。`load_ptx` 附带 16 KiB `CU_JIT_ERROR_LOG_BUFFER`，PTX 装载失败时抛出详尽的 `PDGCCompileError`。

### 2. `DeviceArray` 与 `__cuda_array_interface__` v3（`device_array.py`）

- `DeviceArray` 封装了 `(shape, dtype, ndim, size, nbytes, ptr, device_id)`，零大小（`B == 0`）直接设置 `_buffer = None, _ptr = 0`。
- 提供 `DeviceArray.from_numpy`、`empty`、`zeros`、`.to_numpy()`、`.copy()`，以及对任意 PyTree 递归搬运的 `pg.to_device(tree, device_id=0)` / `pg.to_host(tree)`。
- **与外部 GPU 生态零拷贝互操作**：支持 `DeviceArray.from_cuda_array_interface(obj)`（拒绝 masked 和非 C 连续步幅，保留 `_owner` 防提前释放）并向外暴露标准 `__cuda_array_interface__` v3 协议，可直接与 PyTorch CUDA Tensor / CuPy / Numba 零拷贝交换数据。

---

## 7.3 `CUDAJITEngine` 与纯 LLVM IR IEEE-754 数学库

源码位置：`src/pdgc/compiler/runtime/cuda/engine.py`、`_math_core.py`、`math_emit.py`

### 1. 目标架构映射与 PTX 编译（`engine.py`）

- 模块仅设置 `module.triple = "nvptx64-nvidia-cuda"`（不手动覆盖 `data_layout`，交由 LLVM NVPTX `TargetMachine` 采用默认布局）。
- `select_nvptx_target(compute_cap)` 将显卡计算能力映射到 `(sm_XX, +ptxYY)`：
    - `>= (12, 0)` → `("sm_120", "+ptx87")`；`>= (9, 0)` → `("sm_90", "+ptx80")`；`>= (8, 9)` → `("sm_89", "+ptx80")`；`>= (8, 0)` → `("sm_80", "+ptx78")`；`>= (7, 5)` → `("sm_75", "+ptx70")`；其余兜底 `("sm_80", "+ptx78")`。
- 编译流水线复用 `DiskObjectCache`（缓存 **PTX 文本**而非 `.o`），未命中时经 `llvm.create_pass_builder`（`opt=3`、`pto.loop_vectorization = False`）优化并 `tm.emit_assembly(llmod)` 输出 PTX，再由 `ctx.load_ptx` 交给驱动编成 SASS。
- **关于 `cuda_use_libdevice`（默认 `False`）的真实状态**：当设为 `True` 时，`CUDAJITEngine` 确实会搜索并链接 `libdevice.10.bc`，但当前 `scalar_emit.py` 并未发射 `__nv_*` 调用——所有 NVPTX 模块的超越函数统一走下面这套零依赖纯 IR 数学库。

### 2. 零 `libdevice` 纯 IR IEEE-754 数学库（`_math_core.py`、`math_emit.py`）

因为不依赖 CUDA Toolkit，机器上可能根本没有 `libdevice.10.bc`。`PDGC` 直接用标准 LLVM 浮点/位转换指令（`llvm.fma`、`llvm.floor`、`llvm.fabs`、`llvm.sqrt`、`llvm.copysign`、`llvm.maxnum`、`llvm.minnum`、`bitcast`）在模块内按需发射 `internal` 函数 `__pdgc_nvptx_<op>_<f32|f64>`，完整覆盖 `op_registry.py` 的全部 **20 个 `libm` 算子**：

| 算子组 | 纯 IR 数值算法核心（`_math_core.py` / `math_emit.py`） |
| --- | --- |
| `EXP`、`EXPM1` | 高低分裂常数 `ln2_hi`/`ln2_lo` 的 Cody-Waite 范围归约（`fma`）+ Taylor Horner 多项式（`f64` 12 阶 / `f32` 7 阶）+ 整数位移拼指数 $2^{k_1+k_2}$；`expm1` 在 $\|x\| < 0.35$ 走直接多项式防大数吃小数 |
| `LOG`、`LOG1P` | 非规格化数归一化 → 提取 IEEE 指数 → 尾数折入 $[\sqrt{2}/2, \sqrt{2}]$ → $s = (m-1)/(m+1)$ 奇次幂级数（`f64` 到 19 次 / `f32` 到 9 次）+ `fma` 还原；`log1p` 含 Dekker/Sterbenz 舍入校正 |
| `SIN`、`COS`、`TAN` | 共享返回 `{ty, ty}` 结构体的 `sincos`：3 项 Cody-Waite $\pi/2$ 归约 + Horner（`f64` 8 阶 / `f32` 4 阶）+ $k \bmod 4$ 象限交换与变号 |
| `ARCTAN`、`ATAN2`、`ARCSIN`、`ARCCOS` | `atan` 三区间归约（$> 2.4142$、$> 0.4142$、其余）+ 奇次极小极大逼近多项式（`f64` 12 项 / `f32` 6 项）；`asin`/`acos` 归约为 `atan2` |
| `SINH`、`COSH`、`TANH`、`ASINH`、`ACOSH`、`ATANH` | 基于 `exp`/`expm1`/`log1p`，大参数（如 `|x| > 709` f64 / `88` f32）用半角 $0.5 \exp(|x|/2)^2$ 或 $\log|x| + \ln 2$ 防止中间溢出 |
| `HYPOT`、`FMOD`、`POW` | `hypot` 用最大分量缩放防溢出；`fmod` 指数分块 `fma` 循环归约；`pow` 在 `f32` 下升 `f64` 计算再截回，在 `f64` 下用 Dekker 乘积分裂 `(p_hi, p_lo)` 配完整 IEEE 特例表（`y==0`、`x==1`、`NaN`、负底数奇偶整数幂） |

这套数学库通过 `scalar_emit.py` 自动触发——只要模块 `triple` 以 `"nvptx"` 开头且 `needs_nvptx_math(op)` 为真，无需任何手动配置！

---

## 7.4 `KernelIR` 到 NVPTX 降级：1 线程/样本、原子归约与融合批式扫描

源码位置：`src/pdgc/compiler/runtime/cuda/kernel_emit.py`、`_kernel_ops.py`、`kernel.py`

### 1. 核函数标记与线程映射

- **标记方式**：直接设置 **`fn.calling_convention = "ptx_kernel"`**（不需要手工拼 `!nvvm.annotations` 元数据）。
- **扁平 1D 网格**：每个逻辑批迭代映射 **1 个 CUDA 线程**（`tid = zext(ctaid.x * ntid.x + tid.x, i64)`，守卫 `tid < total`），多维 `loop_dims` 经 `decode_flat_index` 用 `srem`/`sdiv` 反解。默认线程块大小 `cuda_block_size = 128`（`bx = min(block_size, total)`、`gx = (total + bx - 1) // bx`）。
- **错误码回传**：每次 `CUDAKernel.call` 分配 4 字节设备态 `status_buf`（清零），核内越界（`Gather*`/`Scatter*`）或线代数值错误通过 **`atomicrmw max`** 写入 `KernelStatus`，执行完毕由宿主机同步 `dtoh` 读回并抛出对应 `PDGCBoundsError`/`PDGCError`。

### 2. 原子归约与不支持算子拦截

- `BatchLoop` 的 `ReduceStore` 与 `ScatterAdd*` 在独立核模式下启用 `atomic_accum=True`：
    - `SUM`：直接发射 `atomicrmw fadd`（浮点）/ `add`（整数）/ `or`（布尔）；
    - `MAX` / `MIN`：整数用 `atomicrmw max/min`，`float32`/`float64` 发射标准的 **CAS（`cmpxchg`）自旋重试循环**（配合 `llvm.maximum`/`llvm.minimum`），并由前置填充核 `__pdgc_fill_<kind>_<dtype>` 初始化为 $\mp\infty$。
- **明确拒绝不支持的原语**：`validate_batch_loop` 在遇到 `SparseBlockAccum`、`CSCSparseAccum` 或 `ScalarOp.OPAQUE_CALL` 时立刻抛出 `PDGCCompileError`。

### 3. 核心亮点：融合批式扫描（`detect_fused_batched_scan`）

当用户写了 `pg.vmap(rollout_with_scan)`（例如并行对 $B = 16384$ 条轨迹跑 $T = 20$ 步 RK4 积分及其反向 BPTT）：

- 如果按朴素方式每拍启动一次 GPU Kernel，20 步要发 20 次核启动 + 40 次全局显存 carry 搬运，延迟极高！
- `_kernel_ops.py:detect_fused_batched_scan` 自动识别“循环体所有子阶段（`BatchLoop`/`SmallLinalgStage`）共享同一动态批首维 `batch_dim` 且无散射冲突”的 `ScanStage`，直接生成**单个融合核 `_fscan<id>`**：
    - 每个 GPU 线程独占 1 条样本 `b`，在线程内部顺序执行 `t = 0 .. T-1` 整个时域循环（期间所有规约关闭原子锁 `atomic_accum=False`）；
    - **寄存器/本地内存提升**：只要某条静态 carry 的尾部元素数 `prod(tail_dims) <= 256`，直接用线程私有 **`alloca`** 驻留在寄存器/本地内存中，**整个 $T$ 步循环对 carry 零全局显存读写**！
- 若扫描体不满足批融合条件（例如非批式纯串行扫描），自动退回到宿主机循环编排 `CUDAScanOp`（每步发射子核并用 `ctx.dtod` 搬运 carry）。

### 4. 主机模式 vs 设备常驻模式（`CUDAKernel.call`）

- 严格检测全部输入是否同为主机数组或同为设备数组（`DeviceArray` / `__cuda_array_interface__`），**严禁混用**（混用立刻抛 `PDGCTypeError`）。
- **主机模式**：自动申请池化显存并异步 `htod`、执行、同步 `dtoh` 拷回 NumPy、在 `finally` 归还临时显存。
- **设备常驻模式**：输入零拷贝直传设备指针，输出直接分配并返回 `DeviceArray`，全程数据不落主机内存（仅回读 4 字节 `status_buf` 校验错误码）。

---

## 7.5 单核融合 GPU 批式求解器（`solver_emit.py`）

源码位置：`src/pdgc/compiler/runtime/cuda/solver_emit.py`、`solvers/_cuda_runners.py`、`solvers/qp/_cuda_qp_runner.py`

在机器人实时控制中，经常需要一次并行求解几千个独立小规模优化问题（例如 4-DOF 批量逆运动学、批量 CBF-QP 安全滤波器）。`PDGC` 为 **3 个批式求解器**实现了**单核融合 GPU 执行（`execution_mode = "cuda_fused"`，`ffi_calls = 1`，`python_callbacks = 0`）**：

| GPU 批式求解器 | 内联核心函数（同 NVPTX 模块） | 线程映射与工作区策略 | 设备常驻支持 |
| --- | --- | --- | --- |
| **`BatchedQP(backend="cuda")`** | `emit_qp_dense_core_fn(..., internal=True)`（自动跳过 LAPACK，走内联 SQD-$LDL^\top$） | 1 线程解 1 个 `(n, m)` 稠密 QP；全局工作区步幅 `align64(qp_dense_workspace_bytes)`，每线程切片 `ws_base + tid * ws_stride` | **完整设备常驻**：当 `q` 为 `DeviceArray`（或 `__cuda_array_interface__`）时，输出 `(x, y, z)` 保持在显存返回 `DeviceArray` |
| **`BatchedBFGS(backend="cuda")`** | Oracle `fg_ir`（`internal=True`）+ `emit_bfgs_fn(..., has_bounds=False, use_strong_wolfe=False, internal=True)` | 1 线程解 1 条样本，内部设置 `lsym[b_idx] = 1` 并按 `tid` 切片批额外参数；每线程全局工作区步幅 `ws_stride` | `extra_args` 支持设备数组零拷贝；`x0`/`x_out` 自动 H2D/D2H |
| **`BatchedNewton(backend="cuda")`** | `(f, g, H)` Oracle（`internal=True`）+ `emit_batched_newton_one_fn(..., internal=True)` | 1 线程解 1 条样本（单样本内联 Cholesky + 正则化 + Armijo 线搜索，彻底消除 CPU 锁步批等待！） | 同上 |

- **约束边界**：当前 `backend="cuda"` 仅支持这 3 个批式求解器，且 `BatchedBFGS`/`BatchedNewton` 拒绝 `bounds` 与 Python `custom_op`；对其他求解器传 `backend="cuda"` 会立刻抛出 `PDGCCompileError`。
- **空批短路**：`batch == 0` 或 `local_dim == 0` / `n == 0` 时零核启动直接返回 `CONVERGED`（`ffi_calls = 0`）。

---

## 7.6 本章源码精读清单 & 思考题

建议按顺序精读以下 5 个文件：

1. `src/pdgc/compiler/runtime/cuda/driver.py` 与 `device_array.py`
2. `src/pdgc/compiler/runtime/cuda/engine.py`
3. `src/pdgc/compiler/runtime/cuda/_math_core.py`（重点看 `exp`/`log`/`sincos` 的纯 IR 构造）
4. `src/pdgc/compiler/runtime/cuda/_kernel_ops.py`（重点看 `emit_combine_store` 与 `detect_fused_batched_scan`）
5. `src/pdgc/compiler/runtime/cuda/solver_emit.py`

**思考题**：

1. **CPU 端 `BatchedNewton`（第 9 章）在 `emit_batched_newton_module` 中采用的是锁步批评估（所有样本同步调一次 `oracle_fn`），为什么 CUDA 端 `emit_cuda_batched_newton_module` 反而改成了每线程独立调用 `emit_batched_newton_one_fn`？**
    - *提示*：在 GPU 上 1 个线程负责 1 个独立优化实例，所有线程都在同一个 `ptx_kernel` 里并行执行；把 Oracle 以 `internal=True` 内联进单样本求解器后，每条样本的迭代次数、线搜索回溯和局部寄存器完全独立，无需跨整个 grid 做全局屏障同步！
2. **为什么 `DeviceMemoryPool` 的桶大小要按 2 次幂向上取整（最小 256B），而不是按精确字节数做哈希表缓存？**
    - *提示*：动态批大小 `B` 每次调用都可能微调（如 `B = 1000, 1020, 1024`）；按 2 次幂分桶后，邻近规模命中同一只桶，避免显存碎片化和反复触发同步的 `cuMemAlloc_v2`。
3. **如果一个用户函数在 `BatchLoop` 里包含 `np.max(x, axis=0)`（跨批维浮点求最大），CUDA 后端是怎么在没有原生浮点 `atomicMax` 指令的情况下做到线程安全的？**
    - *提示*：查看 `_kernel_ops.py:emit_combine_store`——它把浮点指针位转换成 `i32`/`i64`，在一个循环里用 `cmpxchg`（CAS）不断比较旧值与 `llvm.maximum(old, val)` 直到原子交换成功。

---

下一章：[第 8 章：稀疏模式自动发现与四层原生 LLVM 结构化线代引擎](08_sparse_and_structured_linalg.md)
