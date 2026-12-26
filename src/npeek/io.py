"""Data loading, slicing, archive filtering, and CSV/TSV/JSON export helpers."""

from __future__ import annotations

import csv
import fnmatch
import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from .expr import parse_slice_spec
from .headers import NpyHeaderInfo
from .visual import format_scalar

DEFAULT_MMAP_THRESHOLD_BYTES = 64 * 1024 * 1024  # 64 MiB


def apply_view_transforms(
    arr: Any,
    *,
    flat: bool = False,
    slice_spec: str | None = None,
    head: int | None = None,
    tail: int | None = None,
) -> Any:
    view = arr
    if flat:
        view = view.reshape(-1)
    if slice_spec is not None:
        idx = parse_slice_spec(slice_spec)
        view = view[idx]
        if not isinstance(view, np.ndarray):
            view = np.asarray(view)
    if head is not None and view.ndim > 0:
        view = view[: max(0, head)]
    if tail is not None and view.ndim > 0:
        n = max(0, tail)
        view = view[-n:] if n > 0 else view[:0]
    return view


def load_npy(
    path: Path,
    *,
    mmap: bool | None = None,
    mmap_threshold_mb: int = DEFAULT_MMAP_THRESHOLD_BYTES // (1024 * 1024),
    allow_pickle: bool = False,
) -> Any:
    fsize = path.stat().st_size
    use_mmap = None
    if mmap is True or (mmap is None and fsize >= mmap_threshold_mb * 1024 * 1024):
        use_mmap = "r"
    try:
        return np.load(path, mmap_mode=use_mmap, allow_pickle=allow_pickle)
    except ValueError as e:
        if "allow_pickle" in str(e):
            raise ValueError(
                f"{path}: contains pickled Python objects. Re-run with --allow-pickle if you trust this file."
            ) from e
        raise


def filter_npz_headers(
    headers: list[NpyHeaderInfo],
    *,
    keys: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    sort: str | None = None,
    reverse: bool = False,
) -> list[NpyHeaderInfo]:
    selected = list(headers)
    if keys:
        selected = [
            h
            for h in selected
            if any(fnmatch.fnmatchcase(h.key_name or "", pat) or (h.key_name or "") == pat for pat in keys)
        ]
    if exclude:
        selected = [h for h in selected if not any(fnmatch.fnmatchcase(h.key_name or "", pat) for pat in exclude)]

    if sort:
        key_fn_map: dict[str, Callable[[NpyHeaderInfo], Any]] = {
            "name": lambda h: (h.key_name or "").lower(),
            "size": lambda h: h.file_size or 0,
            "compressed": lambda h: h.compressed_size or 0,
            "shape": lambda h: h.shape,
            "ndim": lambda h: h.ndim,
            "dtype": lambda h: h.dtype_str,
        }
        selected.sort(key=key_fn_map[sort], reverse=reverse)
    elif reverse:
        selected.reverse()
    return selected


def emit_csv_tsv(
    arr: Any,
    delimiter: str,
    precision: int,
    sci: bool,
    stream: TextIO | None = None,
) -> None:
    out = sys.stdout if stream is None else stream
    if arr.ndim == 0:
        out.write(format_scalar(arr.item(), precision, sci) + "\n")
        return
    if arr.ndim == 1:
        view = arr.reshape(-1, 1)
    elif arr.ndim == 2:
        view = arr
    else:
        view = arr.reshape(arr.shape[0], -1)

    writer = csv.writer(out, delimiter=delimiter)
    for row in view:
        writer.writerow([format_scalar(v, precision, sci) for v in row])


def json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.complexfloating):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (bytes, bytearray)):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return str(obj)
