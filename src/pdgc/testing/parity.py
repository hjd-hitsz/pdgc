from __future__ import annotations

import ast
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..typing.dtypes import is_bool_dtype, is_int_dtype, validate_dtype
from ..typing.pytree import tree_flatten


def assert_allclose_tree(
    actual: Any,
    expected: Any,
    *,
    rtol: float = 1e-7,
    atol: float = 0.0,
    check_dtype: bool = True,
) -> None:
    actual_leaves, actual_def = tree_flatten(actual)
    expected_leaves, expected_def = tree_flatten(expected)
    if actual_def != expected_def:
        raise AssertionError(f"PyTree structure mismatch: {actual_def} != {expected_def}")
    for idx, (a_raw, e_raw) in enumerate(zip(actual_leaves, expected_leaves)):
        a = np.asarray(a_raw)
        e = np.asarray(e_raw)
        if a.shape != e.shape:
            raise AssertionError(f"Leaf {idx} shape mismatch: {a.shape} != {e.shape}")
        if check_dtype and a.dtype != e.dtype:
            raise AssertionError(f"Leaf {idx} dtype mismatch: {a.dtype} != {e.dtype}")
        if is_bool_dtype(a.dtype) or is_int_dtype(a.dtype):
            np.testing.assert_array_equal(a, e, err_msg=f"Leaf {idx} value mismatch")
        else:
            np.testing.assert_allclose(
                a, e, rtol=rtol, atol=atol, err_msg=f"Leaf {idx} value mismatch"
            )


def check_zero_batch_safety(
    fn: Callable[..., Any],
    *args: Any,
    expected_shapes: Sequence[tuple[int, ...]] | None = None,
    expected_dtypes: Sequence[Any] | None = None,
) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = fn(*args)
    leaves, _ = tree_flatten(result)
    if expected_shapes is not None:
        if len(leaves) != len(expected_shapes):
            raise AssertionError(
                f"Zero-batch output leaf count mismatch: {len(leaves)} != {len(expected_shapes)}"
            )
        for idx, (leaf, exp_shape) in enumerate(zip(leaves, expected_shapes)):
            arr = np.asarray(leaf)
            if arr.shape != tuple(exp_shape):
                raise AssertionError(
                    f"Zero-batch leaf {idx} shape mismatch: {arr.shape} != {tuple(exp_shape)}"
                )
    if expected_dtypes is not None:
        if len(leaves) != len(expected_dtypes):
            raise AssertionError(
                f"Zero-batch output dtype count mismatch: {len(leaves)} != {len(expected_dtypes)}"
            )
        for idx, (leaf, exp_dt) in enumerate(zip(leaves, expected_dtypes)):
            arr = np.asarray(leaf)
            target = validate_dtype(exp_dt)
            if arr.dtype != target:
                raise AssertionError(
                    f"Zero-batch leaf {idx} dtype mismatch: {arr.dtype} != {target}"
                )
    return result


class _Numpy124HygieneVisitor(ast.NodeVisitor):
    def __init__(self, rel_path: str) -> None:
        self.rel_path = rel_path
        self.np_aliases: set[str] = {"np", "numpy"}
        self.np_lib_aliases: set[str] = set()
        self.guarded_depth = 0
        self.violations: list[str] = []

    def _record(self, node: ast.AST, msg: str) -> None:
        if self.guarded_depth == 0:
            lineno = getattr(node, "lineno", 0)
            self.violations.append(f"{self.rel_path}:{lineno}: {msg}")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name == "numpy":
                self.np_aliases.add(alias.asname or alias.name)
            elif alias.name == "numpy.lib":
                self.np_lib_aliases.add(alias.asname or alias.name)
            elif alias.name == "numpy.lib.array_utils" or alias.name.startswith(
                "numpy.lib.array_utils."
            ):
                self._record(node, f"unguarded import of {alias.name}")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        if mod == "numpy.lib.array_utils" or mod.startswith("numpy.lib.array_utils."):
            self._record(node, f"unguarded import from {mod}")
            return
        if mod == "numpy.lib":
            for alias in node.names:
                if alias.name == "array_utils":
                    self._record(node, "unguarded import of numpy.lib.array_utils")
        elif mod == "numpy":
            for alias in node.names:
                if alias.name in ("matrix_transpose", "astype"):
                    self._record(node, f"unguarded import of numpy.{alias.name}")
                elif alias.name == "lib":
                    self.np_lib_aliases.add(alias.asname or alias.name)

    def visit_Try(self, node: ast.Try) -> None:
        catches_compat = False
        for handler in node.handlers:
            if handler.type is None:
                catches_compat = True
            elif isinstance(handler.type, ast.Name) and handler.type.id in (
                "ImportError",
                "ModuleNotFoundError",
                "AttributeError",
                "Exception",
            ):
                catches_compat = True
            elif isinstance(handler.type, ast.Tuple):
                for elt in handler.type.elts:
                    if isinstance(elt, ast.Name) and elt.id in (
                        "ImportError",
                        "ModuleNotFoundError",
                        "AttributeError",
                        "Exception",
                    ):
                        catches_compat = True
        if catches_compat:
            self.guarded_depth += 1
            for stmt in node.body:
                self.visit(stmt)
            self.guarded_depth -= 1
        else:
            for stmt in node.body:
                self.visit(stmt)
        for handler in node.handlers:
            self.visit(handler)
        for stmt in node.orelse:
            self.visit(stmt)
        for stmt in node.finalbody:
            self.visit(stmt)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        is_hasattr_guard = (
            isinstance(node.test, ast.Call)
            and isinstance(node.test.func, ast.Name)
            and node.test.func.id == "hasattr"
        )
        if is_hasattr_guard:
            self.guarded_depth += 1
            for stmt in node.body:
                self.visit(stmt)
            self.guarded_depth -= 1
        else:
            for stmt in node.body:
                self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in ("matrix_transpose", "astype"):
            if isinstance(node.value, ast.Name) and node.value.id in self.np_aliases:
                self._record(node, f"unguarded {node.value.id}.{node.attr}")
        elif node.attr == "array_utils":
            if (
                isinstance(node.value, ast.Attribute)
                and node.value.attr == "lib"
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id in self.np_aliases
            ):
                self._record(node, f"unguarded {node.value.value.id}.lib.array_utils")
            elif isinstance(node.value, ast.Name) and node.value.id in self.np_lib_aliases:
                self._record(node, f"unguarded {node.value.id}.array_utils")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "clip"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.np_aliases
        ):
            kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
            if "min" in kw_names or "max" in kw_names:
                self._record(node, f"unguarded {node.func.value.id}.clip(..., min=/max=)")
        self.generic_visit(node)


def check_numpy124_source_hygiene(root_dir: str | Path) -> None:
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Source directory does not exist: {root}")
    py_files = [root] if root.is_file() else sorted(root.rglob("*.py"))
    violations: list[str] = []
    for path in py_files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = str(path.relative_to(root)) if root.is_dir() else path.name
        visitor = _Numpy124HygieneVisitor(rel)
        visitor.visit(tree)
        violations.extend(visitor.violations)
    if violations:
        raise AssertionError("NumPy 1.24 hygiene violations:\n" + "\n".join(violations))


__all__ = [
    "assert_allclose_tree",
    "check_zero_batch_safety",
    "check_numpy124_source_hygiene",
]
