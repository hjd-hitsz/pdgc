# IR & Layering Invariants (`v0.1.0`)

`PDGC` compiles NumPy-style numerical programs with partially dynamic graphs—dynamic outer batch/topology dimensions and static inner physical/local dimensions—into native LLVM kernels while preserving strict domain agnosticism and fail-fast semantics.

## 1. Five-Layer Unidirectional Architecture

Dependencies strictly flow downward (`testing -> solvers -> frontend -> compiler -> typing`). Root contains only `__init__.py`, `config.py`, and `exceptions.py`.

```mermaid
flowchart TD
    L4["Layer 4: testing<br/>(gradcheck.py, parity.py)"]
    L3["Layer 3: solvers<br/>(base.py, protocol.py, linear/, line_search/, unconstrained/, least_squares/, constrained/)"]
    L2["Layer 2: frontend<br/>(api.py, graph_builder.py, ops/, tracer/)"]
    L1["Layer 1: compiler<br/>(ir/, autodiff/, passes/, runtime/)"]
    L0["Layer 0: typing<br/>(dtypes.py, shapes.py, pytree.py)"]

    L4 --> L3
    L4 --> L2
    L4 --> L1
    L4 --> L0
    L3 --> L2
    L3 --> L1
    L3 --> L0
    L2 --> L1
    L2 --> L0
    L1 --> L0
```

- **Zero domain concepts in `src/pdgc/`**: no Lie groups, splines, URDFs, or task-specific physics in core.
- **Cross-platform runtime deps only**: Python 3.10+, `numpy>=1.24`, `scipy>=1.11`, `llvmlite>=0.42`.
- **Fail-fast typing**: `validate_dtype` enforces the 5-dtype whitelist `{float64, float32, int64, int32, bool_}` and rejects `None` or unsupported dtypes with `PDGCTypeError`.

## 2. `HybridShape` Invariant

Defined in `src/pdgc/typing/shapes.py`:

- A `HybridShape` partitions dimensions into two contiguous zones at `last_sym_index`:
  - **Batch prefix (`batch_dims`)**: leading dynamic `SymDim` symbols and broadcast-`1` static integers (`dims[:last_sym_index + 1]`).
  - **Static inner suffix (`inner_shape`)**: trailing non-negative static `int` dims (`dims[last_sym_index + 1:]`), unrolled/specialized inside kernels.
- **Forbidden layout**: any static integer `d != 1` appearing before a `SymDim` raises `PDGCShapeError` (e.g., `(3, B, 2)` is rejected; `(1, T, 6, 6)` is valid).
- **Zero-batch contract (`B == 0`)**: every `SymDim` permits concrete length `0` (`length < 0` raises `PDGCShapeError`). Compiled kernels must execute `B == 0` without `RuntimeWarning`, division-by-zero, or out-of-bounds memory access.
- **Symbolic size expressions**: `DimTerm` and canonicalized `DimExpr` express flat buffer offsets and byte sizes as sums of products over `SymDim` (e.g., `FlatLayout` packing/unpacking and solver workspace sizing).

## 3. Two-Tier IR (`TensorGraph` -> `KernelIR`)

### Tier 1: `TensorGraph` (`src/pdgc/compiler/ir/tensor_ir.py`)

Immutable typed `TensorNode` DAG with structured `TensorCondRegion` subgraphs (isolated `env_ids`, `true_graph`, `false_graph`). Produced by `trace_function` as a `TracedProgram`, transformed by AD passes (`vjp.py`, `jvp.py`, `transforms.py`, `implicit.py`), and optimized by `optimize_graph` (`src/pdgc/compiler/passes/pipeline.py`):

1. `eliminate_cse_dce`
2. Up to 4 fixed-point iterations of `simplify_graph` + `eliminate_cse_dce`
3. `fuse_cond_regions`
4. Final `eliminate_cse_dce`

### Tier 2: `KernelIR` (`src/pdgc/compiler/ir/kernel_ir.py`)

Lowered by `lower_to_kernel_ir` into explicit buffer specs (`BufferSpec`, `WorkspaceBuf`) and an ordered tuple of `KernelStage` nodes:

- `BatchLoop`: dynamic `loop_dims: tuple[SymDim, ...]` with a fused `ScalarGraph` body and explicit memory descriptors:
  - Loads: `DirectLoad`, `ScalarLoad`, `GatherLoad`, `GatherWindowLoad`
  - Stores / reductions: `DirectStore`, `ReduceStore` (`SUM`/`MAX`/`MIN`)
  - Indirect / sparse writes: `ScatterAdd`, `ScatterAddWindow`, `SparseBlockAccum`, `CSCSparseAccum`
  - `parallelizable: bool`: true only when loop iterations are write-disjoint (`_batch_lower.py` requires non-empty `loop_dims`, no `OPAQUE_CALL`, no `scatters`, no `sparse_accums`, no `reductions`, non-empty `stores` with `not st.accumulate` and `0 in st.dim_map`).
- `SmallLinalgStage`: batched/unbatched static small-dimension linear algebra (`MATMUL`, `CHOLESKY`, `TRSM`, `LU_SOLVE`).
- `BatchPermuteStage`: dynamic batch-axis permutation.

`KernelIR.gather_bounds()` consolidates minimum/maximum exclusive offsets for every `(target_buf, index_name)` pair across `GatherLoad`, `GatherWindowLoad`, `ScatterAdd`, `ScatterAddWindow`, `SparseBlockAccum`, and `CSCSparseAccum` (mapping `scatter_map_buf` bounds against the 1D output buffer dimension).

## 4. Single-Source-of-Truth `ScalarOpSpec`

`src/pdgc/compiler/ir/op_registry.py` maps all 49 `ScalarOp` enum members to frozen `ScalarOpSpec` entries:

```python
@dataclass(frozen=True)
class ScalarOpSpec:
    op: ScalarOp
    arity: int
    num_kind: str
    np_name: str | None = None
    llvm_intrinsic: str | None = None
    libm_f64: str | None = None
    libm_f32: str | None = None
    simd_vectorizable: bool = False
```

### Adding a New Scalar Operator

1. **Layer 1 IR**: add the enum member to `ScalarOp` in `compiler/ir/tensor_ir.py` and its exact `ScalarOpSpec` entry to `scalar_op_specs()` in `compiler/ir/op_registry.py`.
2. **Layer 1 Autodiff**: add VJP/JVP rules in `compiler/autodiff/_scalar_vjp.py` and `_scalar_jvp.py`.
3. **Layer 1 Runtimes**: handle evaluation in `compiler/runtime/_scalar_eval.py` (interpreter), scalar lowering in `compiler/runtime/llvm/scalar_emit.py` (LLVM intrinsic or libm symbol), and vector lowering in `compiler/runtime/llvm/_batch_loop_simd.py` when `simd_vectorizable=True`.
4. **Layer 2 Frontend**: expose/route the NumPy ufunc or helper in `frontend/ops/elementwise.py` (never return `NotImplemented`; unsupported ops must raise `PDGCUnsupportedOpError`).
5. **Layer 4 / Tests**: extend `tests/test_wave0_contracts.py` (registry completeness), `tests/interpreter/`, `tests/autodiff/`, and `tests/compiler/test_llvm_kernel.py` to assert interpreter/LLVM parity and `check_grad` / `check_jvp` / `check_vjp`.

## 5. Two-Pass Tracing & `DimInference` State Machine

`trace_function` (`src/pdgc/frontend/tracer/trace.py`) traces every call twice to keep dynamic dimensions maximally polymorphic without breaking static shape invariants:

1. **Pass 1 (discovery)**: explicit `dynamic_axes` symbols are registered with `locked=True, explicit=True`; unlabeled leading axes (`ndim >= 1`) get provisional symbols (`__vdim_k`) with `locked=False, provisional=True`. All ops run through `GraphBuilder` + `DimInference`.
2. **Canonicalization**: surviving `SymDim` symbols after Pass 1 are renamed (preserving explicit names; renaming surviving inferred symbols to `_v0`, `_v1`, ...).
3. **Pass 2 (clean graph)**: a fresh `DimInference` locks every surviving symbol (`locked=True, explicit=True`) and re-traces the function to emit a canonical `TracedProgram` and `signature_key`.

```mermaid
stateDiagram-v2
    [*] --> Provisional: "new_provisional(len)"
    [*] --> Locked: "register(..., locked=True, explicit=True)"
    Provisional --> Locked: "lock_dynamic() (e.g. gather/scatter axis 0)"
    Provisional --> Demoted: "demote() (static slice, unify with int, static > 1 prefix)"
    Provisional --> Provisional: "unify() with provisional (union-find)"
    Provisional --> Locked: "unify() with locked/explicit (root kept)"
    Locked --> [*]: "PDGCShapeError if demote() attempted"
    Demoted --> [*]: "PDGCShapeError if lock_dynamic() attempted"
```

- **Union-find `unify`**: distinct explicit `SymDim`s or mismatched concrete lengths raise `PDGCShapeError`.
- **`cond` branch reconciliation (`merge_branch_pair`)**: clones outer `DimInference` for each branch, rejects lock-vs-demote conflicts across branches, forbids demoting outer locked symbols, and propagates surviving unifications back to the outer scope.
