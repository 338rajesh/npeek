"""npeek — Comprehensive CLI inspector for NumPy .npy and .npz files."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "1.0.0"

from .headers import (
    NPY_MAGIC,
    NpyHeaderInfo,
    is_npy_file,
    is_npz_file,
    read_npy_file_header,
    read_npy_header,
    read_npz_headers,
)

if TYPE_CHECKING:
    from .diff import compare_arrays
    from .expr import eval_where_expr, parse_percentiles, parse_slice_spec
    from .stats import (
        compute_array_stats,
        compute_axis_stats,
        compute_quality_checks,
        compute_unique,
    )

__all__ = [
    "__version__",
    "NPY_MAGIC",
    "NpyHeaderInfo",
    "is_npy_file",
    "is_npz_file",
    "read_npy_header",
    "read_npy_file_header",
    "read_npz_headers",
    "parse_percentiles",
    "parse_slice_spec",
    "eval_where_expr",
    "compute_array_stats",
    "compute_unique",
    "compute_quality_checks",
    "compute_axis_stats",
    "compare_arrays",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "parse_percentiles": (".expr", "parse_percentiles"),
    "parse_slice_spec": (".expr", "parse_slice_spec"),
    "eval_where_expr": (".expr", "eval_where_expr"),
    "compute_array_stats": (".stats", "compute_array_stats"),
    "compute_unique": (".stats", "compute_unique"),
    "compute_quality_checks": (".stats", "compute_quality_checks"),
    "compute_axis_stats": (".stats", "compute_axis_stats"),
    "compare_arrays": (".diff", "compare_arrays"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        import importlib

        mod = importlib.import_module(module_name, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
