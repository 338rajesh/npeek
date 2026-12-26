"""Command-line interface for npeek."""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .diff import compare_arrays
from .expr import eval_where_expr, parse_percentiles
from .headers import NpyHeaderInfo, is_npy_file, is_npz_file, read_npy_file_header, read_npz_headers
from .io import (
    DEFAULT_MMAP_THRESHOLD_BYTES,
    apply_view_transforms,
    emit_csv_tsv,
    filter_npz_headers,
    json_default,
    load_npy,
)
from .render import (
    render_array_meta_block,
    render_axis_stats_block,
    render_check_block,
    render_diff_block,
    render_npy_header_block,
    render_npz_summary_table,
    render_stats_block,
    render_unique_block,
)
from .stats import (
    DEFAULT_PERCENTILES,
    DEFAULT_SAMPLE_SIZE,
    DEFAULT_SAMPLE_THRESHOLD,
    array_kind,
    compute_array_stats,
    compute_axis_stats,
    compute_quality_checks,
    compute_unique,
)
from .style import Style, fmt_float, fmt_int, fmt_pct, fmt_shape, make_style, render_table
from .visual import (
    COLORMAPS,
    format_array_data,
    format_scalar,
    render_array_table,
    render_heatmap,
    render_histogram,
    render_sparkline,
)


def has_explicit_view_flags(args: argparse.Namespace) -> bool:
    return any(
        [
            args.meta,
            args.stats,
            args.data,
            args.full,
            args.table,
            args.unique is not None,
            args.hist is not None,
            args.spark,
            args.heatmap,
            args.check,
            args.axis is not None,
            args.find_nan,
            args.find_inf,
            args.where is not None,
            args.csv,
            args.tsv,
        ]
    )


def inspect_single_array(
    arr: Any,
    header: NpyHeaderInfo | None,
    title: str,
    args: argparse.Namespace,
    style: Style,
    percentiles: list[float],
) -> tuple[dict[str, Any], int]:
    """Inspect one loaded numpy array. Returns ``(json_payload, exit_code)``."""
    exit_code = 0
    explicit = has_explicit_view_flags(args)
    show_meta = args.meta or not explicit or args.verbose
    show_stats = args.stats or (not explicit)
    show_data = args.data or args.full or (
        not explicit and arr.size <= 120 and arr.ndim <= 2 and array_kind(arr) != "structured"
    )
    if (args.head is not None or args.tail is not None or args.slice is not None) and not any(
        [
            args.stats,
            args.unique is not None,
            args.hist is not None,
            args.heatmap,
            args.spark,
            args.check,
            args.table,
            args.csv,
            args.tsv,
            args.find_nan,
            args.find_inf,
            args.where is not None,
            args.axis is not None,
        ]
    ):
        show_data = True

    view = apply_view_transforms(
        arr,
        flat=args.flat,
        slice_spec=args.slice,
        head=args.head,
        tail=args.tail,
    )

    if args.csv or args.tsv:
        delim = "\t" if args.tsv else ","
        emit_csv_tsv(view, delim, args.precision, args.sci)
        return {}, 0

    payload: dict[str, Any] = {
        "name": title,
        "shape": list(view.shape),
        "original_shape": list(arr.shape),
        "ndim": int(view.ndim),
        "size": int(view.size),
        "dtype": str(view.dtype),
        "nbytes": int(view.nbytes),
        "itemsize": int(view.itemsize),
        "c_contiguous": bool(view.flags.c_contiguous),
        "f_contiguous": bool(view.flags.f_contiguous),
        "strides": list(view.strides),
    }
    if header is not None:
        payload["header"] = {
            "version": f"{header.version[0]}.{header.version[1]}",
            "fortran_order": header.fortran_order,
            "file_size": header.file_size,
            "compressed_size": header.compressed_size,
            "compress_type": header.compress_type,
        }

    if not args.json and not args.quiet:
        print(style.section(title))

    if show_meta and not args.json:
        print(render_array_meta_block(view, header, style, bytes_mode=args.bytes, verbose=args.verbose))
        if view.shape != arr.shape:
            print(style.dim(f"  (view transformed from original shape {fmt_shape(arr.shape)})"))

    if show_stats:
        full_st = bool(args.stats)
        st = compute_array_stats(
            view,
            percentiles=percentiles,
            sample_threshold=args.sample_threshold,
            sample_size=args.sample_size,
            exact=args.exact,
            full_stats=full_st,
        )
        payload["stats"] = st
        if not args.json:
            print()
            print(style.dim("  Summary statistics:" if not full_st else "  Detailed statistics:"))
            print(render_stats_block(st, style, precision=args.precision, sci=args.sci, full=full_st))

    if args.axis is not None:
        axis_data = compute_axis_stats(view, args.axis)
        payload["axis_stats"] = {
            "axis": axis_data["axis"],
            "slices": (
                axis_data["slices"]
                if (args.full or axis_data["total_slices"] <= args.limit)
                else axis_data["slices"][: max(1, args.limit // 2)]
                + axis_data["slices"][axis_data["total_slices"] - max(1, args.limit // 2) :]
            ),
        }
        if not args.json:
            print()
            print(style.dim(f"  Per-axis statistics (axis={args.axis}):"))
            print(
                render_axis_stats_block(
                    axis_data,
                    style,
                    precision=args.precision,
                    sci=args.sci,
                    limit=args.limit,
                    full=args.full,
                )
            )

    if args.spark:
        sp_w = max(12, min(60, style.width - 28))
        sp = render_sparkline(view, sp_w, style)
        if not args.json:
            print()
            print(f"  {style.dim('Sparkline:')} {sp}")

    if args.hist is not None:
        bins = args.hist
        htxt, hmeta = render_histogram(
            view,
            bins,
            style,
            log_scale=args.log_hist,
            sample_threshold=args.sample_threshold,
            sample_size=args.sample_size,
            exact=args.exact,
        )
        payload["histogram"] = hmeta
        if not args.json:
            print()
            print(style.dim(f"  Histogram ({bins} bins{', log' if args.log_hist else ''}):"))
            print(htxt)

    if args.heatmap:
        hm = render_heatmap(view, style, cmap=args.cmap, max_width=args.hm_width, max_height=args.hm_height)
        if not args.json:
            print()
            print(style.dim("  Heatmap / visual preview:"))
            print(hm)

    if args.unique is not None:
        uniq = compute_unique(
            view,
            top_n=args.unique,
            sample_threshold=args.sample_threshold,
            sample_size=args.sample_size,
            exact=args.exact,
        )
        payload["unique"] = uniq
        if not args.json:
            print()
            print(style.dim("  Unique values:"))
            print(render_unique_block(uniq, style))

    if args.check:
        findings = compute_quality_checks(
            view,
            sample_threshold=args.sample_threshold,
            sample_size=args.sample_size,
            exact=args.exact,
        )
        payload["checks"] = findings
        if any(f["level"] in ("error", "warn") for f in findings) and args.strict:
            exit_code = 2
        if not args.json:
            print()
            print(style.dim("  Quality checks:"))
            print(render_check_block(findings, style))

    queries: list[tuple[str, Any]] = []
    if args.find_nan:
        k = array_kind(view)
        if k == "float":
            queries.append(("NaN", np.isnan(view)))
        elif k == "complex":
            queries.append(("NaN", np.isnan(view.real) | np.isnan(view.imag)))
        elif k in ("datetime", "timedelta"):
            queries.append(("NaT", np.isnat(view)))
    if args.find_inf:
        k = array_kind(view)
        if k == "float":
            queries.append(("Inf", np.isinf(view)))
        elif k == "complex":
            queries.append(("Inf", np.isinf(view.real) | np.isinf(view.imag)))
    if args.where is not None:
        queries.append((f"where({args.where})", eval_where_expr(view, args.where)))

    if queries:
        payload["matches"] = {}
        for label, mask in queries:
            coords = np.argwhere(mask)
            total_m = int(coords.shape[0])
            shown = coords if args.full else coords[: args.limit]
            entries = []
            for c in shown:
                idx_t = tuple(int(i) for i in c)
                val = view[idx_t]
                entries.append({"index": list(idx_t), "value": format_scalar(val, args.precision, args.sci)})
            payload["matches"][label] = {"count": total_m, "items": entries}
            if not args.json:
                print()
                print(f"  {style.dim(label + ':')} {fmt_int(total_m)} match(es) ({fmt_pct(total_m, int(view.size))})")
                if total_m > 0:
                    rows = [[str(tuple(e["index"])), e["value"]] for e in entries]
                    print(render_table(["index", "value"], rows, style, ["left", "right"]))
                    if total_m > len(entries):
                        print(style.dim(f"  ... {fmt_int(total_m - len(entries))} more (use --limit or --full)"))

    if args.table:
        if args.json:
            payload["data"] = view.tolist() if (args.full or view.size <= 10_000) else None
        else:
            print()
            print(style.dim("  Table:"))
            print(
                render_array_table(
                    view,
                    style,
                    precision=args.precision,
                    sci=args.sci,
                    show_index=not args.no_index,
                    max_rows=args.limit,
                    max_cols=args.max_cols,
                    full=args.full,
                )
            )
    elif show_data:
        if args.json:
            payload["data"] = view.tolist() if (args.full or view.size <= 10_000) else None
        else:
            print()
            print(style.dim("  Data:" if args.full else "  Data preview:"))
            data_str = format_array_data(
                view,
                precision=args.precision,
                linewidth=max(40, style.width - 4),
                edgeitems=args.edgeitems,
                threshold=args.threshold,
                suppress=not args.no_suppress,
                full=args.full,
            )
            for line in data_str.splitlines():
                print("  " + line)

    return payload, exit_code


def process_npy_file(
    path: Path,
    args: argparse.Namespace,
    style: Style,
    percentiles: list[float],
) -> tuple[dict[str, Any], int]:
    header = read_npy_file_header(path)

    if args.meta:
        if args.json:
            return {
                "file": str(path),
                "type": "npy",
                "header": {
                    "version": f"{header.version[0]}.{header.version[1]}",
                    "shape": list(header.shape),
                    "ndim": header.ndim,
                    "elements": header.num_elements,
                    "dtype": header.dtype_str,
                    "descr": header.descr,
                    "fortran_order": header.fortran_order,
                    "file_size": header.file_size,
                    "nbytes": header.nbytes,
                    "header_len": header.header_len,
                    "data_offset": header.data_offset,
                    "timestamp": header.timestamp,
                },
            }, 0
        if not args.quiet:
            print(style.section(str(path)))
        print(render_npy_header_block(header, path, style, bytes_mode=args.bytes, verbose=args.verbose))
        return {}, 0

    arr = load_npy(
        path,
        mmap=args.mmap,
        mmap_threshold_mb=args.mmap_threshold,
        allow_pickle=args.allow_pickle,
    )
    return inspect_single_array(arr, header, str(path), args, style, percentiles)


def process_npz_file(
    path: Path,
    args: argparse.Namespace,
    style: Style,
    percentiles: list[float],
) -> tuple[dict[str, Any], int]:
    all_headers = read_npz_headers(path)
    headers = filter_npz_headers(
        all_headers,
        keys=args.key,
        exclude=args.exclude,
        sort=args.sort,
        reverse=args.reverse,
    )

    if args.keys_only:
        for h in headers:
            print(h.key_name)
        return {"file": str(path), "type": "npz", "keys": [h.key_name for h in headers]}, 0

    if not headers:
        msg = f"No keys matched in {path}"
        if args.key:
            msg += f" for pattern(s): {', '.join(args.key)}"
        raise ValueError(msg)

    explicit_array_flags = any(
        [
            args.stats,
            args.data,
            args.full,
            args.table,
            args.unique is not None,
            args.hist is not None,
            args.spark,
            args.heatmap,
            args.check,
            args.axis is not None,
            args.find_nan,
            args.find_inf,
            args.where is not None,
            args.csv,
            args.tsv,
            args.head is not None,
            args.tail is not None,
            args.slice is not None,
        ]
    )

    if args.meta or (not explicit_array_flags and not args.key and not args.show_all and len(headers) > 1):
        if args.json:
            return {
                "file": str(path),
                "type": "npz",
                "file_size": path.stat().st_size,
                "count": len(headers),
                "members": [
                    {
                        "key": h.key_name,
                        "shape": list(h.shape),
                        "ndim": h.ndim,
                        "elements": h.num_elements,
                        "dtype": h.dtype_str,
                        "fortran_order": h.fortran_order,
                        "size": h.file_size,
                        "compressed_size": h.compressed_size,
                        "compress_type": h.compress_type,
                        "crc32": f"{h.crc32:08x}" if h.crc32 is not None else None,
                    }
                    for h in headers
                ],
            }, 0
        print(render_npz_summary_table(path, headers, style, bytes_mode=args.bytes, quiet=args.quiet))
        if not explicit_array_flags and not args.key and not args.show_all:
            print(style.dim("\n  Tip: use -k <key> to inspect an array, --show-all for all, or --stats / --check."))
        return {}, 0

    exit_code = 0
    results: dict[str, Any] = {}
    hdr_by_key = {h.key_name: h for h in headers}

    if (args.csv or args.tsv) and len(headers) > 1:
        raise ValueError("CSV/TSV export on a .npz requires selecting a single key with -k/--key")

    try:
        with np.load(path, allow_pickle=args.allow_pickle) as zf:
            for idx, h in enumerate(headers):
                k = h.key_name or ""
                if idx > 0 and not args.json and not (args.csv or args.tsv):
                    print()
                try:
                    arr = zf[k]
                except ValueError as e:
                    if "allow_pickle" in str(e):
                        raise ValueError(
                            f"{path}[{k}]: contains pickled Python objects. Re-run with --allow-pickle if trusted."
                        ) from e
                    raise
                payload, code = inspect_single_array(arr, hdr_by_key.get(k), f"{path} :: {k}", args, style, percentiles)
                results[k] = payload
                exit_code = max(exit_code, code)
    except KeyError as e:
        raise ValueError(f"Key not found in {path}: {e}") from e

    return {
        "file": str(path),
        "type": "npz",
        "file_size": path.stat().st_size,
        "arrays": results,
    }, exit_code


def _transform(arr: Any, args: argparse.Namespace) -> Any:
    return apply_view_transforms(
        arr,
        flat=args.flat,
        slice_spec=args.slice,
        head=args.head,
        tail=args.tail,
    )


def run_diff(path_a: Path, path_b: Path, args: argparse.Namespace, style: Style) -> tuple[dict[str, Any], int]:
    a_npz = is_npz_file(path_a)
    b_npz = is_npz_file(path_b)
    has_diff = False

    if not a_npz and not b_npz:
        arr_a = _transform(
            load_npy(path_a, mmap=args.mmap, mmap_threshold_mb=args.mmap_threshold, allow_pickle=args.allow_pickle),
            args,
        )
        arr_b = _transform(
            load_npy(path_b, mmap=args.mmap, mmap_threshold_mb=args.mmap_threshold, allow_pickle=args.allow_pickle),
            args,
        )
        res = compare_arrays(arr_a, arr_b, rtol=args.rtol, atol=args.atol, equal_nan=args.equal_nan, limit=args.limit)
        has_diff = not res["allclose"]
        if not args.json:
            print(style.section(f"Diff: {path_a}  vs  {path_b}"))
            print(render_diff_block(res, style, precision=args.precision, sci=args.sci, rtol=args.rtol, atol=args.atol))
        return {"file_a": str(path_a), "file_b": str(path_b), "diff": res}, (1 if has_diff else 0)

    with (np.load(path_a, allow_pickle=args.allow_pickle) if a_npz else nullcontext(None)) as za, (
        np.load(path_b, allow_pickle=args.allow_pickle) if b_npz else nullcontext(None)
    ) as zb:
        if a_npz and not b_npz:
            if not args.key or len(args.key) != 1:
                raise ValueError("When diffing .npz against .npy, specify exactly one key with -k")
            arr_a = _transform(za[args.key[0]], args)
            arr_b = _transform(
                load_npy(path_b, mmap=args.mmap, mmap_threshold_mb=args.mmap_threshold, allow_pickle=args.allow_pickle),
                args,
            )
            res = compare_arrays(
                arr_a, arr_b, rtol=args.rtol, atol=args.atol, equal_nan=args.equal_nan, limit=args.limit
            )
            has_diff = not res["allclose"]
            if not args.json:
                print(style.section(f"Diff: {path_a}::{args.key[0]}  vs  {path_b}"))
                print(
                    render_diff_block(
                        res, style, precision=args.precision, sci=args.sci, rtol=args.rtol, atol=args.atol
                    )
                )
            return {"file_a": f"{path_a}::{args.key[0]}", "file_b": str(path_b), "diff": res}, (1 if has_diff else 0)

        if not a_npz and b_npz:
            if not args.key or len(args.key) != 1:
                raise ValueError("When diffing .npy against .npz, specify exactly one key with -k")
            arr_a = _transform(
                load_npy(path_a, mmap=args.mmap, mmap_threshold_mb=args.mmap_threshold, allow_pickle=args.allow_pickle),
                args,
            )
            arr_b = _transform(zb[args.key[0]], args)
            res = compare_arrays(
                arr_a, arr_b, rtol=args.rtol, atol=args.atol, equal_nan=args.equal_nan, limit=args.limit
            )
            has_diff = not res["allclose"]
            if not args.json:
                print(style.section(f"Diff: {path_a}  vs  {path_b}::{args.key[0]}"))
                print(
                    render_diff_block(
                        res, style, precision=args.precision, sci=args.sci, rtol=args.rtol, atol=args.atol
                    )
                )
            return {"file_a": str(path_a), "file_b": f"{path_b}::{args.key[0]}", "diff": res}, (1 if has_diff else 0)

        keys_a = set(za.files)
        keys_b = set(zb.files)
        only_a = sorted(keys_a - keys_b)
        only_b = sorted(keys_b - keys_a)
        common = sorted(keys_a & keys_b)
        if args.key:
            common = [k for k in common if any(fnmatch.fnmatchcase(k, pat) for pat in args.key)]
            only_a = [k for k in only_a if any(fnmatch.fnmatchcase(k, pat) for pat in args.key)]
            only_b = [k for k in only_b if any(fnmatch.fnmatchcase(k, pat) for pat in args.key)]

        if only_a or only_b:
            has_diff = True

        diffs: dict[str, Any] = {}
        if not args.json:
            print(style.section(f"Archive Diff: {path_a}  vs  {path_b}"))
            if only_a:
                print(style.warn(f"  Only in A ({len(only_a)}): {', '.join(only_a)}"))
            if only_b:
                print(style.warn(f"  Only in B ({len(only_b)}): {', '.join(only_b)}"))
            if not only_a and not only_b:
                print(style.ok(f"  Key sets match ({len(common)} keys)"))
            print()

        summary_rows = []
        for k in common:
            arr_a = _transform(za[k], args)
            arr_b = _transform(zb[k], args)
            res = compare_arrays(
                arr_a, arr_b, rtol=args.rtol, atol=args.atol, equal_nan=args.equal_nan, limit=args.limit
            )
            diffs[k] = res
            if not res["allclose"]:
                has_diff = True
            status = (
                style.ok("OK") if res["equal"] else (style.cyan("CLOSE") if res["allclose"] else style.err("DIFF"))
            )
            maxd = fmt_float(res.get("max_abs_diff"), 4, args.sci) if "max_abs_diff" in res else "—"
            rmse = fmt_float(res.get("rmse"), 4, args.sci) if "rmse" in res else "—"
            summary_rows.append(
                [
                    style.key(k),
                    status,
                    f"{fmt_shape(res['shape_a'])}",
                    res["dtype_a"] if res["dtype_match"] else f"{res['dtype_a']}→{res['dtype_b']}",
                    maxd,
                    rmse,
                ]
            )
        if not args.json and summary_rows:
            print(
                render_table(
                    ["key", "status", "shape", "dtype", "max|diff|", "RMSE"],
                    summary_rows,
                    style,
                    ["left", "center", "left", "left", "right", "right"],
                )
            )
            if args.verbose:
                for k, res in diffs.items():
                    if not res["allclose"]:
                        print()
                        print(style.dim(f"  Details for {k}:"))
                        print(
                            render_diff_block(
                                res, style, precision=args.precision, sci=args.sci, rtol=args.rtol, atol=args.atol
                            )
                        )

        return {
            "file_a": str(path_a),
            "file_b": str(path_b),
            "only_in_a": only_a,
            "only_in_b": only_b,
            "diffs": diffs,
        }, (1 if has_diff else 0)


def build_parser() -> argparse.ArgumentParser:
    epilog = """\
Examples:
  %(prog)s array.npy                      # Overview: metadata + stats (+ small preview)
  %(prog)s array.npy -m                   # Fast header-only metadata (zero payload load)
  %(prog)s array.npy -s                   # Detailed stats, norms, skew/kurtosis, percentiles
  %(prog)s array.npy -s --percentiles 0,5,50,95,99,100
  %(prog)s archive.npz                    # Compact summary table of all keys & compression
  %(prog)s archive.npz -k "layer*" -s     # Filter keys by glob pattern and show stats
  %(prog)s archive.npz --keys-only        # Print archive key names (one per line)
  %(prog)s matrix.npy --slice "0:8, :4" --table
  %(prog)s data.npy --head 10 --data      # First 10 rows along axis 0
  %(prog)s data.npy --axis 0              # Per-column min/max/mean/std/zeros/nan table
  %(prog)s dist.npy --hist 24 --log-hist  # Log-scale Unicode histogram
  %(prog)s series.npy --spark             # Compact one-line sparkline
  %(prog)s img.npy --heatmap --cmap plasma
  %(prog)s labels.npy --unique 15         # Top 15 unique values & distribution bars
  %(prog)s feats.npy --check --strict     # Data quality diagnostics (exit 2 on issues)
  %(prog)s arr.npy --where "isnan(x) or abs(x) > 5" --limit 20
  %(prog)s a.npy --diff b.npy --rtol 1e-4 # Compare two arrays or .npz archives
  %(prog)s table.npy --csv > out.csv      # Export (optionally sliced) 1D/2D array to CSV
"""
    p = argparse.ArgumentParser(
        prog="npeek",
        description="Comprehensive CLI inspector for NumPy .npy and .npz files.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("files", nargs="+", metavar="FILE", help="One or more .npy or .npz files to inspect")
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")

    # Mode flags
    g_mode = p.add_argument_group("inspection modes")
    g_mode.add_argument("-m", "--meta", action="store_true", help="Metadata / header only (fast, no full array load)")
    g_mode.add_argument(
        "-s", "--stats", action="store_true", help="Detailed statistics (percentiles, MAD, norms, skew, kurtosis)"
    )
    g_mode.add_argument("-d", "--data", action="store_true", help="Print array data preview")
    g_mode.add_argument(
        "--full", action="store_true", help="Disable truncation for data, tables, axis stats, and queries"
    )
    g_mode.add_argument("--table", action="store_true", help="Render 1D/2D array (or 2D slice) as an aligned table")
    g_mode.add_argument(
        "-H", "--hist", nargs="?", const=20, type=int, metavar="BINS", help="Show histogram (default 20 bins)"
    )
    g_mode.add_argument("--log-hist", action="store_true", help="Use log scale for histogram bar widths")
    g_mode.add_argument("--spark", action="store_true", help="Show compact one-line sparkline")
    g_mode.add_argument(
        "--heatmap", action="store_true", help="Render 2D heatmap or truecolor RGB image preview in terminal"
    )
    g_mode.add_argument(
        "-u",
        "--unique",
        nargs="?",
        const=20,
        type=int,
        metavar="N",
        help="Show top N unique values & counts (default 20)",
    )
    g_mode.add_argument(
        "--check",
        action="store_true",
        help="Run data quality checks (NaN/Inf, constant, dead cols, outliers, duplicates)",
    )
    g_mode.add_argument("--strict", action="store_true", help="Exit with code 2 if --check reports errors or warnings")
    g_mode.add_argument(
        "--axis", type=int, default=None, help="Show per-slice min/max/mean/std/zeros/nan along AXIS"
    )
    g_mode.add_argument(
        "--show-all", action="store_true", help="For .npz archives, inspect every array instead of summary table"
    )

    # Archive (.npz) selection
    g_npz = p.add_argument_group(".npz archive options")
    g_npz.add_argument(
        "-k",
        "--key",
        action="append",
        metavar="PATTERN",
        help="Select key(s) by exact name or glob pattern (repeatable)",
    )
    g_npz.add_argument(
        "--exclude", action="append", metavar="PATTERN", help="Exclude key(s) matching glob pattern (repeatable)"
    )
    g_npz.add_argument("-l", "--keys-only", action="store_true", help="Print only .npz key names, one per line")
    g_npz.add_argument(
        "--sort", choices=["name", "size", "compressed", "shape", "ndim", "dtype"], help="Sort .npz entries"
    )
    g_npz.add_argument("--reverse", action="store_true", help="Reverse sort order of .npz entries")

    # Slicing & filtering
    g_slice = p.add_argument_group("slicing & element queries")
    g_slice.add_argument(
        "--slice", metavar="SPEC", help='Slice view, e.g. "0:5, :3" or "0, :, ::2" or "..., -1"'
    )
    g_slice.add_argument("--head", type=int, metavar="N", help="First N elements along axis 0")
    g_slice.add_argument("--tail", type=int, metavar="N", help="Last N elements along axis 0")
    g_slice.add_argument("--flat", action="store_true", help="Flatten array before slicing/viewing/stats")
    g_slice.add_argument("--find-nan", action="store_true", help="List indices of NaN / NaT elements")
    g_slice.add_argument("--find-inf", action="store_true", help="List indices of +/-Inf elements")
    g_slice.add_argument(
        "--where", metavar="EXPR", help='Find elements matching condition on x, e.g. "abs(x) > 3 and x != 0"'
    )
    g_slice.add_argument(
        "--limit",
        type=int,
        default=25,
        help="Max rows/items for queries, axis stats, tables, and diffs (default 25)",
    )
    g_slice.add_argument("--max-cols", type=int, default=12, help="Max columns in --table mode (default 12)")

    # Comparison / diff
    g_diff = p.add_argument_group("comparison (--diff)")
    g_diff.add_argument(
        "--diff", metavar="FILE2", help="Compare input FILE against FILE2 (exit 1 if not allclose)"
    )
    g_diff.add_argument("--rtol", type=float, default=1e-5, help="Relative tolerance for allclose (default 1e-5)")
    g_diff.add_argument("--atol", type=float, default=1e-8, help="Absolute tolerance for allclose (default 1e-8)")
    g_diff.add_argument(
        "--equal-nan", action="store_true", help="Treat NaNs in the same position as equal in --diff"
    )

    # Statistics & loading
    g_stat = p.add_argument_group("statistics & loading")
    g_stat.add_argument(
        "--percentiles",
        metavar="LIST",
        help="Comma-separated percentiles (default 1,5,10,25,50,75,90,95,99)",
    )
    g_stat.add_argument("--exact", action="store_true", help="Disable sampling on large arrays")
    g_stat.add_argument(
        "--sample-threshold",
        type=int,
        default=DEFAULT_SAMPLE_THRESHOLD,
        help=f"Element count above which stats sample (default {DEFAULT_SAMPLE_THRESHOLD:,})",
    )
    g_stat.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help=f"Sample size for huge arrays (default {DEFAULT_SAMPLE_SIZE:,})",
    )
    g_stat.add_argument(
        "--allow-pickle", action="store_true", help="Allow loading pickled object arrays (unsafe on untrusted files)"
    )
    mmap_grp = g_stat.add_mutually_exclusive_group()
    mmap_grp.add_argument("--mmap", dest="mmap", action="store_true", default=None, help="Always memory-map .npy files")
    mmap_grp.add_argument("--no-mmap", dest="mmap", action="store_false", help="Disable automatic memory-mapping")
    g_stat.add_argument(
        "--mmap-threshold",
        type=int,
        default=DEFAULT_MMAP_THRESHOLD_BYTES // (1024 * 1024),
        metavar="MB",
        help="Auto-mmap .npy files >= N MiB (default 64)",
    )

    # Formatting & export
    g_fmt = p.add_argument_group("formatting & export")
    g_fmt.add_argument(
        "-p", "--precision", type=int, default=6, help="Decimal precision for stats/tables/values (default 6)"
    )
    g_fmt.add_argument("--sci", action="store_true", help="Format floats in scientific notation")
    g_fmt.add_argument(
        "--no-suppress", action="store_true", help="Do not suppress small floating values in data preview"
    )
    g_fmt.add_argument(
        "--edgeitems", type=int, default=3, help="Edge items shown per dimension when truncated (default 3)"
    )
    g_fmt.add_argument(
        "--threshold", type=int, default=200, help="Total elements threshold triggering data truncation (default 200)"
    )
    g_fmt.add_argument("--no-index", action="store_true", help="Hide row/column indices in --table")
    g_fmt.add_argument(
        "--cmap", choices=sorted(COLORMAPS.keys()), default="viridis", help="Colormap for --heatmap (default viridis)"
    )
    g_fmt.add_argument("--hm-width", type=int, default=None, help="Max width in characters for --heatmap")
    g_fmt.add_argument("--hm-height", type=int, default=None, help="Max height in terminal rows for --heatmap")
    g_fmt.add_argument(
        "--bytes",
        choices=["auto", "binary", "decimal", "raw"],
        default="auto",
        help="Byte unit formatting (default binary/auto)",
    )
    g_fmt.add_argument("--width", type=int, default=None, help="Override terminal width")
    g_fmt.add_argument(
        "--color", choices=["auto", "always", "never"], default="auto", help="Color output mode (default auto)"
    )
    g_fmt.add_argument(
        "--no-unicode", action="store_true", help="Use pure ASCII characters instead of Unicode box/block glyphs"
    )
    g_fmt.add_argument("-q", "--quiet", action="store_true", help="Suppress decorative file headers")
    g_fmt.add_argument(
        "-v", "--verbose", action="store_true", help="Show extra metadata (strides, flags, CRC32, offsets, timestamps)"
    )
    g_fmt.add_argument("--json", action="store_true", help="Output structured JSON")
    g_fmt.add_argument("--csv", action="store_true", help="Export 1D/2D array view as CSV to stdout")
    g_fmt.add_argument("--tsv", action="store_true", help="Export 1D/2D array view as TSV to stdout")

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    style = make_style(args.color, args.no_unicode, args.width)

    if args.json:
        style.color = False

    try:
        percentiles = parse_percentiles(args.percentiles) if args.percentiles else list(DEFAULT_PERCENTILES)
    except ValueError as e:
        sys.stderr.write(f"error: invalid --percentiles: {e}\n")
        return 1

    if args.diff is not None:
        if len(args.files) != 1:
            sys.stderr.write("error: --diff expects exactly one positional FILE argument\n")
            return 1
        p1 = Path(args.files[0])
        p2 = Path(args.diff)
        for p in (p1, p2):
            if not p.exists():
                sys.stderr.write(f"error: file not found: {p}\n")
                return 1
        try:
            payload, code = run_diff(p1, p2, args, style)
            if args.json:
                print(json.dumps(payload, indent=2, default=json_default))
            return code
        except Exception as e:
            sys.stderr.write(f"error: {e}\n")
            return 1

    overall_exit = 0
    json_outputs: list[dict[str, Any]] = []

    for idx, f_str in enumerate(args.files):
        path = Path(f_str)
        if not path.exists():
            sys.stderr.write(f"error: file not found: {path}\n")
            overall_exit = max(overall_exit, 1)
            continue
        if path.is_dir():
            sys.stderr.write(f"error: {path} is a directory (pass .npy/.npz files)\n")
            overall_exit = max(overall_exit, 1)
            continue

        if idx > 0 and not args.json and not (args.csv or args.tsv or args.keys_only):
            print()

        try:
            if is_npz_file(path):
                payload, code = process_npz_file(path, args, style, percentiles)
            elif is_npy_file(path):
                payload, code = process_npy_file(path, args, style, percentiles)
            else:
                raise ValueError(f"Unrecognized file format (expected .npy or .npz): {path}")
            if payload:
                json_outputs.append(payload)
            overall_exit = max(overall_exit, code)
        except Exception as e:
            sys.stderr.write(f"error: {path}: {e}\n")
            overall_exit = max(overall_exit, 1)

    if args.json:
        out_obj: Any = json_outputs[0] if len(json_outputs) == 1 else json_outputs
        print(json.dumps(out_obj, indent=2, default=json_default))

    return overall_exit
