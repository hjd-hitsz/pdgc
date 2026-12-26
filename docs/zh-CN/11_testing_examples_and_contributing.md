# 第 11 章：验证工程、机器人学实战案例、基准框架与二次开发指南

> [目录](README.md) · 上一章：[第 10 章：二次规划（QP）求解器家族与四路声明式结构融合](10_qp_family_and_structured_fusion.md)

**本章涉及源码与工程资产**：

- Layer 4 验证工具：`src/pdgc/testing/gradcheck.py`（215 行）、`src/pdgc/testing/parity.py`（222 行）
- 分层测试套件：`tests/`（按层镜像的 40+ 测试文件）
- 机器人学实战案例：`examples/`（全部 8 个脚本）
- 统计基准框架：`benchmarks/`（`_stats.py`、`run_benchmarks.py`、`bench_solvers.py`、`bench_sparse_and_scaling.py`、`bench_cpp_ref.py`、`bench_qp.py`、`bench_cuda.py`）

**本章目标**：掌握如何像核心维护者一样验证、基准评测、调试与扩展 `PDGC`——包括 Layer 4 的全部 8 个测试校验工具、8 个真实机器人学案例的内部映射、抗死代码消除（Anti-DCE）基准方法、新增算子/求解器的标准检查清单，以及高频疑难排错手册。

---

## 11.1 Layer 4 验证工具库（`src/pdgc/testing/`）

`src/pdgc/testing/` 位于 5 层架构最顶层，可以依赖下层所有模块，提供两套零外部依赖的验证武器：

### 1. 中心有限差分微分验证（`gradcheck.py`）

底层用 `_TreeVectorSpace` 在任意嵌套 PyTree 上以内部 `float64` 精度构造基向量并做中心差分（遇到非浮点叶子立刻抛 `PDGCTypeError`）。共提供 **5 个公开函数**（注：无 `check_hessian`，二阶校验用 `check_hvp` 或对梯度套 `check_jacobian`）：

| 函数 | 验证对象 | 差分公式与默认精度 |
| --- | --- | --- |
| `check_grad(f, grad_fn, x)` | 标量梯度 `grad` | 逐坐标 $\frac{f(x+\varepsilon e_i)-f(x-\varepsilon e_i)}{2\varepsilon}$（`eps=1e-6, rtol=1e-5, atol=1e-6`） |
| `check_jvp(f, jvp_fn, x, v)` | 前向方向导 `jvp` | 方向中心差分 $\frac{f(x+\varepsilon v)-f(x-\varepsilon v)}{2\varepsilon}$（`eps=1e-6, rtol=1e-5, atol=1e-6`） |
| `check_vjp(f, vjp_fn, x, cotangent)` | 反向余切积 `vjp` | 逐坐标验证 $\langle \text{cot}, \frac{f(x+\varepsilon e_i)-f(x-\varepsilon e_i)}{2\varepsilon} \rangle$（`eps=1e-6`） |
| `check_hvp(f, hvp_fn, x, v)` | 二阶 `hvp` | 四点混合中心差分 $\frac{f(x+\varepsilon e_i+\varepsilon v) - f(x+\varepsilon e_i-\varepsilon v) - f(x-\varepsilon e_i+\varepsilon v) + f(x-\varepsilon e_i-\varepsilon v)}{4\varepsilon^2}$（`eps=1e-4, rtol=1e-4, atol=1e-5`） |
| `check_jacobian(f, jac_fn, x)` | `jacrev` / `jacfwd` | 逐列中心差分比对展平 `(y_size, x_size)` 或单叶 `(y_shape..., x_shape...)`（`eps=1e-6`） |

### 2. 对拍、零批与 NumPy 1.24 卫生守护（`parity.py`）

注意：`parity.py` 不负责编排解释器/LLVM/CUDA 的执行，而是提供 **3 个纯粹的断言与静态守护工具**：

1. **`assert_allclose_tree(actual, expected, *, rtol=1e-7, atol=0.0, check_dtype=True)`**：递归校验 PyTree 结构与 dtype（`bool`/`int` 叶子要求逐位精确相等，浮点叶子走 `np.testing.assert_allclose`）。
2. **`check_zero_batch_safety(fn, *args, expected_shapes=None, expected_dtypes=None)`**：在 `warnings.catch_warnings()` + `warnings.simplefilter("error", RuntimeWarning)` 下执行 `B == 0` 调用，一旦发生除零/无效浮点警告立刻爆红，并校验输出形状与 dtype。
3. **`check_numpy124_source_hygiene(root_dir)`**：基于 Python `ast` 扫描整棵源码树，严厉拦截未加兼容性守卫（`try/except` 或 `if hasattr(...)`）的 NumPy 2.0 专属 API（`numpy.lib.array_utils`、`np.matrix_transpose`、`np.astype`、`np.clip(..., min=/max=)`），保证核心代码严格兼容 `numpy>=1.24`。

---

## 11.2 分层测试矩阵与 CI 质量闸门

`tests/` 目录严格镜像 `src/pdgc/` 五层结构，外加全局契约与性质模糊测试：

| 测试子目录 / 文件 | 守护的核心契约 |
| --- | --- |
| `tests/test_smoke.py`、`tests/test_wave0_contracts.py` | 5 层单向导入规则、领域无关性、`op_registry.py` 49/49 完整性、NumPy 1.24 卫生 |
| `tests/frontend/` | `GraphBuilder` 弱/强类型、NEP-18、`cond`/`scan`/`vmap`、`custom_ad`、`has_aux`/`hessian`、缓存命中 |
| `tests/interpreter/` | 双级参考解释器、`cond`/黑盒算子与 Layer 4 测试工具自检 |
| `tests/autodiff/` | 全算子 VJP/JVP/HVP/Hessian、`cond`/`opaque`、`linalg`/`gather`、隐式 KKT 可微 QP（`test_qp_implicit_diff.py`） |
| `tests/compiler/` | 优化 Pass、自适应静态轴切分、BLAS/LAPACK、`AFFINE_SLICE`、SIMD/多线程、QDLDL/SQD-QDLDL/块/带状 LDL、稠密/批式/稀疏 QP IR、以及完整 CUDA 驱动/数学对拍/核函数测试 |
| `tests/solvers/` | 线搜索/线性求解器、12 个通用求解器（含原生 SQP 融合与直接选项 kwargs）、矩阵/参数化/批式 QP、CUDA 批式求解器 |
| `tests/integration/` | 端到端多态、全融合稀疏、自定义算子、CUDA 端到端 AD 与批式求解器 |
| `tests/property/test_shape_polymorphism_fuzz.py` | 随机形状/零批多态属性模糊测试（验证一次编译跨 `B = 0, 1, ...` 结果恒等） |
| `tests/benchmarks/` | 机器人学案例、QP 案例、可扩展性与消融正确性回归 |

日常开发三条必跑命令（配置于 `pyproject.toml`，pytest 全局强制 `-W error::RuntimeWarning`）：
```bash
uv run ruff check src/ tests/
uv run basedpyright src/ tests/
uv run pytest -v
```

---

## 11.3 8 个机器人学实战案例地图（`examples/`）

核心库严格零领域词，全部机器人学数学建模都在 `examples/` 下，建议把它们当作活体教材对照前 10 章阅读：

| 案例文件 | 解决的机器人学问题 | 重点演练的 `PDGC` 核心机制 |
| --- | --- | --- |
| `examples/batched_local_ik.py` | 4-DOF 平面机械臂批量逆运动学（动态 `B`） | `BatchedNewton` / `BatchedBFGS`、CPU 无 GIL `*_range` 与 CUDA 单核 `cuda_fused` |
| `examples/quintic_bspline_avoidance.py` | 五次 B 样条平滑 + 旋转矩形有向距离场（SDF）避障（动态 `B`） | `GATHER_WINDOW` 滑窗、`pg.cond` 短路分支、`AugmentedLagrangian(lbfgsb)` / `LBFGSB` |
| `examples/rk4_nonlinear_mpc.py` | 运动学自行车模型 RK4 非线性 MPC（动态 `T`/`Tm1`） | Dict PyTree 决策变量 `{"X", "U"}`、`pg.scatter_add` 缺陷组装、盒约束 `AugmentedLagrangian` |
| `examples/se2_factor_graph.py` | 带 Huber 鲁棒核的 2D SE(2) 位姿图优化（动态 `V`/`E`） | `pg.cond` 鲁棒核、`static_argnames=("huber_delta",)`、`LevenbergMarquardt`/`LBFGS`/`NewtonCG` |
| `examples/large_scale_se2_slam.py` | 大规模多回环 SE(2) SLAM（$V = 25 \to 1000$，仅编译 1 次） | `discover_sparse_gn_structure`、`CSCSparseAccum`、原生稀疏 QDLDL vs CSC Jacobi-PCG |
| `examples/qp_bspline_corridor.py` | 安全走廊内的五次 B 样条轨迹规划（动态 `V`/`K`/`M`） | `ParametricQP`（`banded_fused` / `sparse_fused`）+ 非线性 SDF 避障 `SQP` 变体 |
| `examples/qp_chain_mpc.py` | 线性化自行车时序 MPC（动态 `T`/`Tp1`） | `ParametricQP`（`chain_fused` 零符号广义 Riccati SSN）+ 非线性 `SQP` MPC |
| `examples/qp_batched_filter.py` | 批量控制障碍函数（CBF-QP）安全滤波器（动态 `B`, `n=4, m=6`） | `BatchedQP`（CPU 多线程 vs CUDA 设备常驻 `DeviceArray`） |

---

## 11.4 抗 DCE 基准评测框架（`benchmarks/`）

性能基准最怕编译器把无用输出优化掉（Dead Code Elimination）或用单次极值夸大加速比。`benchmarks/_stats.py` 建立了严格的统计口径：

- **`checksum_tree` 抗 DCE 校验和**：对每次热运行输出 PyTree 累加 $\sum |x|$，确保计算真实发生且多后端/与 C++17 数值完全对齐；
- **`measure_callable(warmup=2, repeats=7)`**：统计 `median_ms`、`p25_ms`、`p75_ms`、`iqr_ms`、`cold_compile_ms`、`disk_cache_load_ms`，并自动提取 `SolverResult` 的 `execution_mode`、`ffi_calls`、`python_callbacks`、`compile_count`。
- **CLI 套件入口**：
    - `uv run python benchmarks/run_benchmarks.py --suite all --repeats 7`（涵盖 `solvers`、`scaling`、`adaptive_linalg`、`cpp` 四大套件，其中 `bench_cpp_ref.py` 现场调用 `g++ -O3 -march=native -std=c++17` 编译手写 C++17 基准对标）；
    - `uv run python benchmarks/bench_qp.py`（矩阵 `QP`、`ParametricQP` 走廊/链式、`BatchedQP`、以及 `SQP` vs `ALM` vs SciPy `SLSQP`）；
    - `uv run python benchmarks/bench_cuda.py`（`float32`/`float64` 下 `CPU1T`/`CPU8T`/`CUDA_h2d`/`CUDA_res` 随 $B = 16 \dots 65536$ 扫频，含 RK4 `scan` BPTT、`BatchedNewton`/`BatchedBFGS` IK 与 `BatchedQP` CBF）。

---

## 11.5 二次开发实战检查清单

### 1. 如何新增一个标量数学算子（`ScalarOp`）

严格遵循自底向上 5 步，绝不遗漏任何一层：

1. **Layer 1 IR**：在 `compiler/ir/_tensor_payloads.py` 的 `ScalarOp` 添加枚举成员，并在 `compiler/ir/op_registry.py` 的 `scalar_op_specs()` 填齐 `ScalarOpSpec`（`arity`、`num_kind`、`np_name`、`llvm_intrinsic`、`libm_f64`/`f32`、`simd_vectorizable`）。
2. **Layer 1 AD**：在 `compiler/autodiff/_scalar_vjp.py` 和 `_scalar_jvp.py` 添加正/反向导数（必要时用 `SELECT` 做 0/0 奇点保护）。
3. **Layer 1 运行时（CPU + GPU + 解释器）**：
    - 解释器：`compiler/runtime/_scalar_eval.py`；
    - CPU LLVM：`compiler/runtime/llvm/scalar_emit.py`（若 `simd_vectorizable=True`，同步补齐 `_batch_loop_simd.py`）；
    - CUDA NVPTX：若属超越/库函数，同步在 `compiler/runtime/cuda/math_emit.py`（及 `_math_core.py`）补齐纯 IR 实现并加入 `needs_nvptx_math`；
    - 常量折叠（可选）：若支持编译期折叠，补齐 `compiler/passes/_const_fold.py`。
4. **Layer 2 前端**：若 `op_registry.py` 已设 `np_name`，`frontend/ops/elementwise.py` 会自动路由；特殊名字或复合签名在 `dispatch_ufunc` / `dispatch_array_function` 登记。
5. **Layer 4 验证**：先跑 `tests/test_wave0_contracts.py`（自动检验注册表全覆盖），再用 `check_grad`/`check_jvp`/`check_vjp` 与 `assert_allclose_tree` 做三端（解释器 / LLVM / CUDA）对拍。

### 2. 如何新增一个结构化 `TensorOp`

需要同步穿过 7 个检查点：`tensor_ir.py` & `_tensor_payloads.py` → `autodiff/vjp.py` & `jvp.py` & `_shape_ops.py:compute_active_nodes` → `passes/simplify.py` & `cse_dce.py` & `_dce.py` & `vmap_lift.py` → `passes/_axis_plan.py` & `cluster.py` & `lower.py` → `runtime/_tensor_eval.py`（Tier-1 解释器）→ 如引入新 `KernelIR` 访存/阶段，同步补齐 `_kernel_eval.py`、`llvm/kernel_emit.py` 与 `cuda/kernel_emit.py` → `frontend/ops/` 入口与测试。

### 3. 如何新增一个单模块融合求解器

1. 在 `src/pdgc/solvers/` 对应子类目录下继承 `Solver` 实现 Python 参考版（用于 `compiled_oracle`/`python_fallback` 与对拍基准）；
2. 在 `compiler/runtime/llvm/` 编写 `emit_<name>_module`（用 `emit_kernel_into_module(..., internal=True)` 内联 Oracle，通过 `_solver_common.py` 切分 64B 工作区与 SIMD 向量原语，在 `llvm/solver_emit.py` 导出）；
3. 在 `solvers/_native_*_runner.py` 编写薄 ctypes 运行器（处理空问题短路、多态维度解析、状态码解码与 `NativeSolveOutput` 填充）；
4. 在 `solvers/_compiler_bridge.py` 接入 `DefaultOracleCompiler`，并在 `src/pdgc/solvers/__init__.py` 与 `src/pdgc/__init__.py` 导出；
5. 在 `tests/solvers/` 验证 `execution_mode == "native_fused"`、`ffi_calls == 1`、`python_callbacks == 0`、`compile_count == 1` 及与 Python 参考版数值一致。

---

## 11.6 高频排错诊断速查表

| 现象 / 异常 | 最常见根因 | 排查定位入口 |
| --- | --- | --- |
| 改变动态长度后 `compile_count` 持续增加 | 某算子触发了 `Provisional` 降级（如 `len(x)`、`x[0]`、静态维度排在动态前、或 `static_argnums` 传了变动数组） | 显式标注 `dynamic_axes`，让 `DimInference` 立刻在触发降级处抛 `PDGCShapeError` 定位罪魁祸首行！ |
| `PDGCShapeError: static dimension != 1 cannot precede dynamic dimension` | 违反 `HybridShape` 铁律（如 `(3, B)` 或 `vmap` 后维度顺序颠倒） | 把静态维挪到最右侧变为 `(B, 3)` |
| `PDGCScopeError` | 在 `pg.cond` 分支里直接引用了外层 `TracedArray`，或混用了两个不同 `cond` 分支的数组 | 将外部数组通过 `pg.cond(pred, t_fn, f_fn, *operands)` 显式传入 |
| `PDGCTypeError` | 混算 `float32` 与 `float64` 数组、把浮点传给整数字段、或混用主机 NumPy 与 `DeviceArray` | 用 `.astype(...)` 显式统一精度；CUDA 核函数要求全部输入同在主机或同在设备 |
| `PDGCBoundsError` | 动态维 `< 0` 或 `gather`/`scatter`/`CSC` 索引越界（由前置 `gather_bounds()` 捕获） | 检查索引数组最小/最大值加滑窗偏移是否落在 `[0, table_dim)` 内 |
| `res.execution_mode != "native_fused"` | 触发了第 9 章第 9.3 节某条自动回退规则（如无原生投影的 `bounds`、`c_fwd_addr==0` 的 `custom_op`、自定义 `grad_fun` 或多叶子动态约束） | 对照 [第 9 章第 9.3 节](09_fused_nonlinear_solvers.md#93-自动回退判定速查表) 逐条核对 |
| `backend="cuda"` 报 `PDGCCompileError` | 对非批式求解器传了 `cuda`，或在核函数中使用了 `SparseBlockAccum`/`CSCSparseAccum`/`OPAQUE_CALL` | GPU 求解器目前仅支持 `BatchedQP`、`BatchedBFGS`、`BatchedNewton` |

---

恭喜你读完全部 11 章！此时你已经从 Layer 0 的 48 行 `dtypes.py` 一路贯通到 6.3 万行代码的最深处——无论是阅读源码、定位性能瓶颈，还是向 `PDGC` 贡献新特性，回到 [总览目录](README.md) 即可随时定位任意模块。
