"""Safe slice, percentile, and conditional expression parsers."""

from __future__ import annotations

import ast
import math
from collections.abc import Callable
from typing import Any

import numpy as np


def parse_percentiles(spec: str) -> list[float]:
    vals: list[float] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        p = float(part)
        if not (0.0 <= p <= 100.0):
            raise ValueError(f"Percentile must be between 0 and 100, got {p}")
        vals.append(p)
    if not vals:
        raise ValueError("Empty percentiles list")
    return vals


def _eval_slice_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        if node.value is Ellipsis:
            return Ellipsis
        if node.value is None:
            return None
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"Unsupported constant in slice: {node.value!r}")
    if isinstance(node, ast.Name):
        if node.id in ("None", "newaxis"):
            return None
        raise ValueError(f"Unsupported name in slice: {node.id}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _eval_slice_node(node.operand)
        if isinstance(val, int) and not isinstance(val, bool):
            return -val if isinstance(node.op, ast.USub) else val
        raise ValueError("Unary operator only allowed on integers in slice")
    if isinstance(node, ast.Slice):
        start = _eval_slice_node(node.lower) if node.lower is not None else None
        stop = _eval_slice_node(node.upper) if node.upper is not None else None
        step = _eval_slice_node(node.step) if node.step is not None else None
        return slice(start, stop, step)
    if isinstance(node, ast.List):
        items = [_eval_slice_node(e) for e in node.elts]
        if not all(isinstance(i, int) and not isinstance(i, bool) for i in items):
            raise ValueError("Fancy index list must contain only integers")
        return items
    raise ValueError(f"Unsupported expression in slice: {ast.dump(node)}")


def parse_slice_spec(spec: str) -> tuple[Any, ...]:
    s = spec.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    if not s:
        return (slice(None),)
    tree = ast.parse(f"a[{s}]", mode="eval")
    if not isinstance(tree.body, ast.Subscript):
        raise ValueError(f"Invalid slice specification: {spec!r}")
    sl = tree.body.slice
    if isinstance(sl, ast.Tuple):
        return tuple(_eval_slice_node(e) for e in sl.elts)
    return (_eval_slice_node(sl),)


def eval_where_expr(arr: Any, expr: str) -> Any:
    """Safely evaluate a boolean condition expression over array ``x``."""
    tree = ast.parse(expr, mode="eval")

    safe_funcs: dict[str, Callable[..., Any]] = {
        "abs": np.abs,
        "isnan": np.isnan,
        "isinf": np.isinf,
        "isfinite": np.isfinite,
        "sign": np.sign,
        "log": np.log,
        "log10": np.log10,
        "sqrt": np.sqrt,
        "sin": np.sin,
        "cos": np.cos,
        "real": np.real,
        "imag": np.imag,
    }

    bin_ops: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
        ast.Add: lambda a, b: a + b,
        ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b,
        ast.FloorDiv: lambda a, b: a // b,
        ast.Mod: lambda a, b: a % b,
        ast.Pow: lambda a, b: a**b,
        ast.BitAnd: lambda a, b: a & b,
        ast.BitOr: lambda a, b: a | b,
        ast.BitXor: lambda a, b: a ^ b,
    }

    cmp_ops: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
        ast.Eq: lambda a, b: a == b,
        ast.NotEq: lambda a, b: a != b,
        ast.Lt: lambda a, b: a < b,
        ast.LtE: lambda a, b: a <= b,
        ast.Gt: lambda a, b: a > b,
        ast.GtE: lambda a, b: a >= b,
    }

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, complex, bool, str)):
                return node.value
            raise ValueError(f"Unsupported constant: {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id == "x":
                return arr
            if node.id == "nan":
                return float("nan")
            if node.id == "inf":
                return float("inf")
            if node.id == "pi":
                return math.pi
            if node.id == "e":
                return math.e
            raise ValueError(f"Unknown identifier {node.id!r} in --where expression (use 'x')")
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +val
            if isinstance(node.op, ast.USub):
                return -val
            if isinstance(node.op, (ast.Invert, ast.Not)):
                return np.logical_not(val)
            raise ValueError(f"Unsupported unary operator: {ast.dump(node.op)}")
        if isinstance(node, ast.BinOp):
            fn = bin_ops.get(type(node.op))
            if fn is None:
                raise ValueError(f"Unsupported binary operator: {ast.dump(node.op)}")
            return fn(_eval(node.left), _eval(node.right))
        if isinstance(node, ast.BoolOp):
            res = np.asarray(_eval(node.values[0]), dtype=bool)
            for v in node.values[1:]:
                rhs = np.asarray(_eval(v), dtype=bool)
                if isinstance(node.op, ast.And):
                    res = res & rhs
                elif isinstance(node.op, ast.Or):
                    res = res | rhs
                else:
                    raise ValueError(f"Unsupported bool operator: {ast.dump(node.op)}")
            return res
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            acc = None
            for op, comp in zip(node.ops, node.comparators, strict=True):
                fn = cmp_ops.get(type(op))
                if fn is None:
                    raise ValueError(f"Unsupported comparison: {ast.dump(op)}")
                right = _eval(comp)
                cur = fn(left, right)
                acc = cur if acc is None else (np.asarray(acc, dtype=bool) & np.asarray(cur, dtype=bool))
                left = right
            return acc
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in safe_funcs:
                raise ValueError(f"Unsupported function in --where. Allowed: {', '.join(sorted(safe_funcs))}")
            if node.keywords:
                raise ValueError("Keyword arguments not supported in --where calls")
            args = [_eval(a) for a in node.args]
            return safe_funcs[node.func.id](*args)
        raise ValueError(f"Unsupported syntax in --where: {ast.dump(node)}")

    with np.errstate(all="ignore"):
        mask = _eval(tree)
    mask_arr = np.asarray(mask, dtype=bool)
    if mask_arr.shape != arr.shape:
        mask_arr = np.broadcast_to(mask_arr, arr.shape)
    return mask_arr
