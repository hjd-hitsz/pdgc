from __future__ import annotations

from ._kernel_eval import InterpreterKernel, eval_kernel_ir
from ._tensor_eval import eval_tensor_graph

__all__ = [
    "eval_tensor_graph",
    "eval_kernel_ir",
    "InterpreterKernel",
]
