"""Sampling, summary statistics, unique counts, quality checks, and axis stats."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from .style import fmt_float, fmt_int, fmt_pct, truncate_str

DEFAULT_PERCENTILES = (1.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0)
DEFAULT_SAMPLE_THRESHOLD = 5_000_000
DEFAULT_SAMPLE_SIZE = 500_000


def sample_flat(arr: Any, threshold: int, sample_size: int, exact: bool) -> tuple[Any, bool]:
    """Return ``(1D array, was_sampled)``. Uses evenly-spaced deterministic strides."""
    n = int(arr.size)
    if exact or n <= threshold or sample_size <= 0 or n <= sample_size:
        return arr.reshape(-1), False
    idx = np.linspace(0, n - 1, num=sample_size, dtype=np.int64)
    return arr.reshape(-1)[idx], True


def array_kind(arr: Any) -> str:
    dt_obj = arr.dtype
    if dt_obj.names is not None:
        return "structured"
    kind = dt_obj.kind
    if kind == "b":
        return "bool"
    if kind in ("i", "u"):
        return "int"
    if kind == "f":
        return "float"
    if kind == "c":
        return "complex"
    if kind in ("U", "S"):
        return "string"
    if kind == "M":
        return "datetime"
    if kind == "m":
        return "timedelta"
    return "object"


def _compute_numeric_stats(
    flat: Any,
    dtype: Any,
    percentiles: Sequence[float],
    *,
    full_stats: bool = True,
) -> dict[str, Any]:
    """Compute comprehensive stats on a 1D numeric (float/int) array."""
    total = int(flat.size)
    out: dict[str, Any] = {"count": total}
    if total == 0:
        return out

    is_float = dtype.kind == "f"
    if is_float:
        nan_mask = np.isnan(flat)
        posinf_mask = np.isposinf(flat)
        neginf_mask = np.isneginf(flat)
        nan_count = int(np.count_nonzero(nan_mask))
        posinf_count = int(np.count_nonzero(posinf_mask))
        neginf_count = int(np.count_nonzero(neginf_mask))
        inf_count = posinf_count + neginf_count
        finite_mask = ~(nan_mask | posinf_mask | neginf_mask)
        finite = flat[finite_mask]
        finite_count = int(finite.size)
        out.update(
            {
                "nan": nan_count,
                "inf": inf_count,
                "pos_inf": posinf_count,
                "neg_inf": neginf_count,
                "finite": finite_count,
            }
        )
        tiny = np.finfo(dtype).tiny
        if finite_count > 0:
            subnormals = int(np.count_nonzero((finite != 0) & (np.abs(finite) < tiny)))
            out["subnormal"] = subnormals
        else:
            out["subnormal"] = 0
    else:
        finite = flat
        finite_count = total
        out.update({"nan": 0, "inf": 0, "pos_inf": 0, "neg_inf": 0, "finite": finite_count})

    zero_count = int(np.count_nonzero(finite == 0))
    neg_count = int(np.count_nonzero(finite < 0))
    pos_count = int(np.count_nonzero(finite > 0))
    out.update(
        {
            "zeros": zero_count,
            "nonzero": finite_count - zero_count,
            "sparsity": (zero_count / finite_count) if finite_count > 0 else 0.0,
            "positive": pos_count,
            "negative": neg_count,
        }
    )

    if finite_count == 0:
        return out

    # Upcast float16 (or narrow ints) to float64 to avoid overflow/precision loss
    work = finite.astype(np.float64, copy=False) if (dtype.itemsize <= 4 or is_float) else finite.astype(np.float64)

    vmin = float(np.min(finite)) if dtype.kind in ("i", "u") and dtype.itemsize == 8 else float(np.min(work))
    vmax = float(np.max(finite)) if dtype.kind in ("i", "u") and dtype.itemsize == 8 else float(np.max(work))
    out["min"] = vmin
    out["max"] = vmax
    out["range"] = (float(np.max(finite)) - float(np.min(finite))) if finite_count else 0.0

    if dtype.kind in ("i", "u") and dtype.itemsize >= 8:
        out["min_exact"] = int(np.min(finite))
        out["max_exact"] = int(np.max(finite))

    with np.errstate(over="ignore", invalid="ignore"):
        mean = float(np.mean(work))
        std = float(np.std(work))
        var = float(np.var(work))
        l1 = float(np.sum(np.abs(work)))
        l2 = float(np.linalg.norm(work))
        linf = float(np.max(np.abs(work)))
        total_sum = float(np.sum(work))

    out.update(
        {
            "sum": total_sum,
            "mean": mean,
            "std": std,
            "var": var,
            "l1_norm": l1,
            "l2_norm": l2,
            "linf_norm": linf,
        }
    )

    if is_float:
        with np.errstate(invalid="ignore"):
            all_int_like = bool(np.all(np.floor(work) == work))
        out["all_int_valued"] = all_int_like

    if full_stats:
        pct_vals = np.percentile(work, percentiles)
        out["percentiles"] = {f"p{p:g}": float(v) for p, v in zip(percentiles, pct_vals, strict=True)}
        median = float(np.median(work))
        mad = float(np.median(np.abs(work - median)))
        out["median"] = median
        out["mad"] = mad
        q25, q75 = np.percentile(work, [25.0, 75.0])
        out["iqr"] = float(q75 - q25)

        if std > 0 and math.isfinite(std) and finite_count >= 3:
            centered = work - mean
            z = centered / std
            with np.errstate(over="ignore", invalid="ignore"):
                skew = float(np.mean(z**3))
                kurt = float(np.mean(z**4) - 3.0)
            out["skewness"] = skew if math.isfinite(skew) else None
            out["kurtosis_excess"] = kurt if math.isfinite(kurt) else None
        else:
            out["skewness"] = None
            out["kurtosis_excess"] = None

        if dtype.kind in ("i", "u"):
            info = np.iinfo(dtype)
            out["dtype_min"] = int(info.min)
            out["dtype_max"] = int(info.max)

    return out


def compute_array_stats(
    arr: Any,
    *,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
    sample_threshold: int = DEFAULT_SAMPLE_THRESHOLD,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    exact: bool = False,
    full_stats: bool = True,
) -> dict[str, Any]:
    kind = array_kind(arr)
    flat, sampled = sample_flat(arr, sample_threshold, sample_size, exact)
    result: dict[str, Any] = {
        "kind": kind,
        "sampled": sampled,
        "total_elements": int(arr.size),
        "analyzed_elements": int(flat.size),
    }

    if arr.size == 0:
        return result

    if kind in ("float", "int"):
        result.update(_compute_numeric_stats(flat, arr.dtype, percentiles, full_stats=full_stats))
    elif kind == "bool":
        n = int(flat.size)
        n_true = int(np.count_nonzero(flat))
        n_false = n - n_true
        result.update(
            {
                "true": n_true,
                "false": n_false,
                "true_ratio": n_true / n if n else 0.0,
                "sparsity": n_false / n if n else 0.0,
            }
        )
    elif kind == "complex":
        mag = np.abs(flat)
        re_part = flat.real
        im_part = flat.imag
        nan_mask = np.isnan(re_part) | np.isnan(im_part)
        inf_mask = np.isinf(re_part) | np.isinf(im_part)
        result.update(
            {
                "nan": int(np.count_nonzero(nan_mask)),
                "inf": int(np.count_nonzero(inf_mask)),
                "zeros": int(np.count_nonzero(flat == 0)),
                "magnitude": _compute_numeric_stats(mag, mag.dtype, percentiles, full_stats=full_stats),
                "real": _compute_numeric_stats(re_part, re_part.dtype, (25.0, 50.0, 75.0), full_stats=full_stats),
                "imag": _compute_numeric_stats(im_part, im_part.dtype, (25.0, 50.0, 75.0), full_stats=full_stats),
            }
        )
    elif kind == "string":
        is_bytes = arr.dtype.kind == "S"
        lengths = np.fromiter((len(x) for x in flat), dtype=np.int64, count=flat.size)
        empty = int(np.count_nonzero(lengths == 0))
        samples = []
        for v in flat[:5]:
            s = v.decode("utf-8", errors="replace") if is_bytes and isinstance(v, (bytes, np.bytes_)) else str(v)
            samples.append(truncate_str(s, 40))
        result.update(
            {
                "empty": empty,
                "min_len": int(np.min(lengths)),
                "max_len": int(np.max(lengths)),
                "mean_len": float(np.mean(lengths)),
                "samples": samples,
            }
        )
    elif kind in ("datetime", "timedelta"):
        nat_mask = np.isnat(flat)
        nat_count = int(np.count_nonzero(nat_mask))
        valid = flat[~nat_mask]
        result["nat"] = nat_count
        result["valid"] = int(valid.size)
        if valid.size > 0:
            vmin = np.min(valid)
            vmax = np.max(valid)
            result["min"] = str(vmin)
            result["max"] = str(vmax)
            result["span"] = str(vmax - vmin)
            result["unit"] = np.datetime_data(arr.dtype)[0]
    elif kind == "structured":
        fields: dict[str, Any] = {}
        for name in arr.dtype.names or ():
            col = arr[name]
            fields[name] = compute_array_stats(
                col,
                percentiles=(25.0, 50.0, 75.0),
                sample_threshold=sample_threshold,
                sample_size=sample_size,
                exact=exact,
                full_stats=full_stats,
            )
        result["fields"] = fields
    else:  # object
        type_counts: dict[str, int] = {}
        none_count = 0
        samples = []
        for i, item in enumerate(flat):
            if item is None:
                none_count += 1
            tname = type(item).__name__
            type_counts[tname] = type_counts.get(tname, 0) + 1
            if i < 5:
                samples.append(truncate_str(repr(item), 50))
        result.update(
            {
                "none_count": none_count,
                "types": dict(sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
                "samples": samples,
            }
        )

    return result


def compute_unique(
    arr: Any,
    top_n: int = 20,
    *,
    sample_threshold: int = DEFAULT_SAMPLE_THRESHOLD,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    exact: bool = False,
) -> dict[str, Any]:
    kind = array_kind(arr)
    flat, sampled = sample_flat(arr, sample_threshold, sample_size, exact)
    n = int(flat.size)
    if n == 0:
        return {"total_unique": 0, "sampled": sampled, "analyzed": 0, "items": []}

    if kind == "object":
        counts_map: dict[str, int] = {}
        for item in flat:
            key = repr(item)
            counts_map[key] = counts_map.get(key, 0) + 1
        sorted_items = sorted(counts_map.items(), key=lambda kv: (-kv[1], kv[0]))
        return {
            "total_unique": len(sorted_items),
            "sampled": sampled,
            "analyzed": n,
            "items": [
                {"value": truncate_str(k, 48), "count": int(c), "pct": 100.0 * c / n} for k, c in sorted_items[:top_n]
            ],
        }

    try:
        vals, counts = np.unique(flat, return_counts=True)
    except TypeError:
        counts_map = {}
        for item in flat:
            key = repr(item)
            counts_map[key] = counts_map.get(key, 0) + 1
        sorted_items = sorted(counts_map.items(), key=lambda kv: (-kv[1], kv[0]))
        return {
            "total_unique": len(sorted_items),
            "sampled": sampled,
            "analyzed": n,
            "items": [
                {"value": truncate_str(k, 48), "count": int(c), "pct": 100.0 * c / n} for k, c in sorted_items[:top_n]
            ],
        }

    order = np.argsort(-counts, kind="mergesort")
    total_unique = int(vals.size)
    items = []
    for idx in order[:top_n]:
        v = vals[idx]
        c = int(counts[idx])
        vs = v.decode("utf-8", errors="replace") if isinstance(v, (bytes, np.bytes_)) else str(v)
        items.append({"value": truncate_str(vs, 48), "count": c, "pct": 100.0 * c / n})
    return {
        "total_unique": total_unique,
        "sampled": sampled,
        "analyzed": n,
        "items": items,
    }


def compute_quality_checks(
    arr: Any,
    *,
    sample_threshold: int = DEFAULT_SAMPLE_THRESHOLD,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    exact: bool = False,
) -> list[dict[str, str]]:
    """Run practical data-quality diagnostics on an array."""
    findings: list[dict[str, str]] = []
    kind = array_kind(arr)

    def add(level: str, code: str, message: str) -> None:
        findings.append({"level": level, "code": code, "message": message})

    if arr.size == 0:
        add("warn", "empty", "Array has 0 elements.")
        return findings

    if kind == "structured":
        for name in arr.dtype.names or ():
            sub = compute_quality_checks(
                arr[name],
                sample_threshold=sample_threshold,
                sample_size=sample_size,
                exact=exact,
            )
            for f in sub:
                add(f["level"], f"{name}.{f['code']}", f"[{name}] {f['message']}")
        return findings

    flat, sampled = sample_flat(arr, sample_threshold, sample_size, exact)
    sample_note = " (sampled)" if sampled else ""

    if kind in ("float", "complex"):
        if kind == "complex":
            nan_c = int(np.count_nonzero(np.isnan(flat.real) | np.isnan(flat.imag)))
            inf_c = int(np.count_nonzero(np.isinf(flat.real) | np.isinf(flat.imag)))
        else:
            nan_c = int(np.count_nonzero(np.isnan(flat)))
            inf_c = int(np.count_nonzero(np.isinf(flat)))
        if nan_c > 0:
            add("error", "nan", f"Contains {fmt_int(nan_c)} NaN values ({fmt_pct(nan_c, flat.size)}){sample_note}.")
        if inf_c > 0:
            add("error", "inf", f"Contains {fmt_int(inf_c)} Inf values ({fmt_pct(inf_c, flat.size)}){sample_note}.")

    if kind in ("float", "int"):
        finite = flat[np.isfinite(flat)] if kind == "float" else flat
        if finite.size == 0:
            add("error", "no_finite", "All values are NaN or Inf.")
            return findings

        zeros = int(np.count_nonzero(finite == 0))
        if zeros == finite.size:
            add("warn", "all_zero", "All finite values are exactly 0.")
        elif zeros / finite.size >= 0.9:
            add("info", "very_sparse", f"Array is highly sparse ({fmt_pct(zeros, finite.size)} zeros){sample_note}.")

        vmin = float(np.min(finite))
        vmax = float(np.max(finite))
        if vmin == vmax and zeros != finite.size:
            add("warn", "constant", f"Constant array (all finite values equal {fmt_float(vmin)}){sample_note}.")

        work = (
            finite.astype(np.float64, copy=False)
            if (finite.dtype.itemsize <= 4 or kind == "float")
            else finite.astype(np.float64)
        )
        mean = float(np.mean(work))
        std = float(np.std(work))

        if kind == "float":
            tiny = np.finfo(arr.dtype).tiny
            subn = int(np.count_nonzero((finite != 0) & (np.abs(finite) < tiny)))
            if subn > 0:
                add(
                    "info",
                    "subnormal",
                    f"Contains {fmt_int(subn)} subnormal floats ({fmt_pct(subn, finite.size)}){sample_note}.",
                )
            if arr.dtype == np.float16 and np.max(np.abs(work)) > 1e4:
                add(
                    "warn",
                    "fp16_near_overflow",
                    f"float16 values approach overflow limit (max |x|={fmt_float(float(np.max(np.abs(work))))}).",
                )
            with np.errstate(invalid="ignore"):
                if np.all(np.floor(work) == work) and vmin != vmax:
                    add("info", "int_valued_float", "All finite float values are exact integers.")

        if std > 0 and math.isfinite(std) and finite.size >= 10:
            z_out = int(np.count_nonzero(np.abs(work - mean) > 5.0 * std))
            if z_out > 0:
                add(
                    "warn",
                    "outliers_z5",
                    f"{fmt_int(z_out)} values exceed 5 std from mean ({fmt_pct(z_out, finite.size)}){sample_note}.",
                )

        if kind in ("float", "int") and vmin < 0:
            neg = int(np.count_nonzero(finite < 0))
            if neg == finite.size:
                add("info", "all_negative", "All finite values are strictly negative.")
        elif vmin > 0 and vmax <= 1.0 and kind == "float":
            add("info", "unit_interval", "All finite values lie in (0, 1].")

        # Check dead rows/columns and duplicate rows on moderately sized 2D arrays
        if arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 2:
            if arr.nbytes <= 50 * 1024 * 1024 or exact:
                wf = arr.astype(np.float64, copy=False)
                wf_nan = np.where(np.isfinite(wf), wf, np.nan)
                with np.errstate(invalid="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    col_std = np.nanstd(wf_nan, axis=0)
                    row_std = np.nanstd(wf_nan, axis=1)
                dead_cols = int(np.count_nonzero((col_std == 0) | np.isnan(col_std)))
                dead_rows = int(np.count_nonzero((row_std == 0) | np.isnan(row_std)))
                if dead_cols > 0:
                    add(
                        "warn",
                        "dead_cols",
                        f"{fmt_int(dead_cols)}/{fmt_int(arr.shape[1])} columns are constant or all-NaN.",
                    )
                if dead_rows > 0:
                    add(
                        "warn",
                        "dead_rows",
                        f"{fmt_int(dead_rows)}/{fmt_int(arr.shape[0])} rows are constant or all-NaN.",
                    )
            if arr.shape[0] <= 20_000 and (arr.nbytes <= 50 * 1024 * 1024 or exact):
                try:
                    uniq_rows = np.unique(arr, axis=0)
                    dup_rows = arr.shape[0] - uniq_rows.shape[0]
                    if dup_rows > 0:
                        add("info", "duplicate_rows", f"{fmt_int(dup_rows)} duplicate rows detected along axis 0.")
                except Exception:
                    pass

    elif kind == "bool":
        n_true = int(np.count_nonzero(flat))
        if n_true == 0:
            add("warn", "all_false", "All boolean values are False.")
        elif n_true == flat.size:
            add("warn", "all_true", "All boolean values are True.")

    elif kind in ("datetime", "timedelta"):
        nat = int(np.count_nonzero(np.isnat(flat)))
        if nat > 0:
            add("warn", "nat", f"Contains {fmt_int(nat)} NaT values ({fmt_pct(nat, flat.size)}){sample_note}.")

    elif kind == "string":
        empty = sum(1 for x in flat if len(x) == 0)
        if empty > 0:
            add(
                "info",
                "empty_strings",
                f"Contains {fmt_int(empty)} empty strings ({fmt_pct(empty, flat.size)}){sample_note}.",
            )

    if not arr.flags.c_contiguous and not arr.flags.f_contiguous:
        add("info", "non_contiguous", "Array is non-contiguous in memory.")
    if not arr.flags.aligned:
        add("info", "unaligned", "Array memory buffer is not aligned.")

    if not findings:
        add("ok", "clean", "No anomalies or quality issues detected.")
    return findings


def compute_axis_stats(arr: Any, axis: int) -> dict[str, Any]:
    """Compute min/max/mean/std/zeros/nan reduced over ``axis``."""
    if arr.ndim == 0:
        return {"axis": None, "kind": array_kind(arr), "slices": [], "total_slices": 0, "axis_size": 0}
    if axis < -arr.ndim or axis >= arr.ndim:
        raise ValueError(f"Axis {axis} out of bounds for array of dimension {arr.ndim}")
    axis = axis % arr.ndim
    kind = array_kind(arr)
    if kind not in ("float", "int", "bool"):
        return {
            "axis": axis,
            "kind": kind,
            "slices": [],
            "total_slices": 0,
            "axis_size": int(arr.shape[axis]),
        }

    work = (
        arr.astype(np.float64, copy=False)
        if (arr.dtype.itemsize <= 4 or kind in ("float", "bool"))
        else arr.astype(np.float64)
    )
    with np.errstate(all="ignore"):
        mins = np.nanmin(work, axis=axis)
        maxs = np.nanmax(work, axis=axis)
        means = np.nanmean(work, axis=axis)
        stds = np.nanstd(work, axis=axis)
        nans = np.sum(np.isnan(work), axis=axis)
        zeros = np.sum(work == 0, axis=axis)

    rem_shape = tuple(d for i, d in enumerate(arr.shape) if i != axis)
    total_slices = int(mins.size)
    mins_f = mins.reshape(-1)
    maxs_f = maxs.reshape(-1)
    means_f = means.reshape(-1)
    stds_f = stds.reshape(-1)
    nans_f = nans.reshape(-1)
    zeros_f = zeros.reshape(-1)

    slices: list[dict[str, Any]] = []
    for i in range(total_slices):
        coord = np.unravel_index(i, rem_shape) if rem_shape else ()
        slices.append(
            {
                "index": [int(c) for c in coord],
                "min": None if math.isnan(float(mins_f[i])) else float(mins_f[i]),
                "max": None if math.isnan(float(maxs_f[i])) else float(maxs_f[i]),
                "mean": None if math.isnan(float(means_f[i])) else float(means_f[i]),
                "std": None if math.isnan(float(stds_f[i])) else float(stds_f[i]),
                "zeros": int(zeros_f[i]),
                "nan": int(nans_f[i]),
            }
        )

    return {
        "axis": axis,
        "kind": kind,
        "axis_size": int(arr.shape[axis]),
        "total_slices": total_slices,
        "rem_shape": list(rem_shape),
        "slices": slices,
    }
