"""Text renderers for metadata, statistics, axis stats, unique counts, checks, diffs, and archives."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .headers import NpyHeaderInfo
from .style import Style, fmt_bytes, fmt_float, fmt_int, fmt_pct, fmt_shape, format_kv_grid, render_table


def render_npy_header_block(
    header: NpyHeaderInfo,
    path: Path,
    style: Style,
    *,
    bytes_mode: str = "auto",
    verbose: bool = False,
) -> str:
    pairs: list[tuple[str, str]] = [
        ("file", str(path)),
        ("shape", style.bold(fmt_shape(header.shape))),
        ("dtype", style.magenta(header.dtype_str)),
        ("ndim", str(header.ndim)),
        ("elements", fmt_int(header.num_elements)),
    ]
    if header.file_size is not None:
        pairs.append(("file size", fmt_bytes(header.file_size, bytes_mode)))
    if header.nbytes is not None:
        pairs.append(("array bytes", fmt_bytes(header.nbytes, bytes_mode)))
    order = "F (Fortran/column-major)" if header.fortran_order else "C (row-major)"
    pairs.append(("order", order))
    pairs.append(("npy version", f"{header.version[0]}.{header.version[1]}"))
    if header.timestamp and verbose:
        pairs.append(("modified", header.timestamp))
    if verbose:
        pairs.append(("header bytes", f"{header.header_len} (data offset {header.data_offset})"))
        pairs.append(("raw descr", str(header.descr)))
    return format_kv_grid(pairs, style, cols=2)


def render_array_meta_block(
    arr: Any,
    header: NpyHeaderInfo | None,
    style: Style,
    *,
    bytes_mode: str = "auto",
    verbose: bool = False,
) -> str:
    order_str = (
        "C & F"
        if (arr.flags.c_contiguous and arr.flags.f_contiguous)
        else ("C" if arr.flags.c_contiguous else ("F" if arr.flags.f_contiguous else "non-contiguous"))
    )
    byte_order_map = {"<": "little (<)", ">": "big (>)", "=": "native (=)", "|": "n/a (|)"}
    pairs: list[tuple[str, str]] = [
        ("shape", style.bold(fmt_shape(arr.shape))),
        ("dtype", style.magenta(str(arr.dtype))),
        ("ndim", str(arr.ndim)),
        ("elements", fmt_int(int(arr.size))),
        ("nbytes", fmt_bytes(int(arr.nbytes), bytes_mode)),
        ("itemsize", f"{arr.itemsize} B"),
        ("order", order_str),
        ("byte order", byte_order_map.get(arr.dtype.byteorder, arr.dtype.byteorder)),
    ]
    if header is not None:
        if header.version != (0, 0):
            pairs.append(("npy version", f"{header.version[0]}.{header.version[1]}"))
        if header.compressed_size is not None and header.file_size:
            ratio = (header.compressed_size / header.file_size) * 100.0 if header.file_size else 0.0
            pairs.append(
                (
                    "compressed",
                    f"{fmt_bytes(header.compressed_size, bytes_mode)} ({ratio:.1f}%, {header.compress_type})",
                )
            )
    if verbose:
        pairs.append(("strides", str(arr.strides)))
        pairs.append(("writeable", str(bool(arr.flags.writeable))))
        pairs.append(("aligned", str(bool(arr.flags.aligned))))
        pairs.append(("owndata", str(bool(arr.flags.owndata))))
        if header is not None and header.crc32 is not None:
            pairs.append(("crc32", f"{header.crc32:08x}"))
        if header is not None and header.timestamp:
            pairs.append(("modified", header.timestamp))
    lines = [format_kv_grid(pairs, style, cols=2)]

    if arr.dtype.names is not None:
        rows = []
        for name in arr.dtype.names:
            f_dtype, offset = arr.dtype.fields[name][:2]
            rows.append([style.key(name), style.magenta(str(f_dtype)), f"{offset} B", f"{f_dtype.itemsize} B"])
        lines.append("\n" + style.dim("  Structured fields:"))
        lines.append(
            render_table(["field", "dtype", "offset", "itemsize"], rows, style, ["left", "left", "right", "right"])
        )
    return "\n".join(lines)


def _render_numeric_stats_block(
    st: dict[str, Any],
    style: Style,
    *,
    precision: int,
    sci: bool,
    full: bool,
) -> str:
    n = st.get("count", 0)
    if n == 0:
        return style.dim("  (empty array)")
    finite = st.get("finite", n)
    lines: list[str] = []

    if finite == 0:
        lines.append(
            f"  {style.err('all values are non-finite')} — nan: {fmt_int(st.get('nan', 0))}, "
            f"+inf: {fmt_int(st.get('pos_inf', 0))}, -inf: {fmt_int(st.get('neg_inf', 0))}"
        )
        return "\n".join(lines)

    min_s = fmt_int(st["min_exact"]) if "min_exact" in st else fmt_float(st["min"], precision, sci)
    max_s = fmt_int(st["max_exact"]) if "max_exact" in st else fmt_float(st["max"], precision, sci)

    pairs: list[tuple[str, str]] = [
        ("min", min_s),
        ("max", max_s),
        ("mean", fmt_float(st["mean"], precision, sci)),
        ("std", fmt_float(st["std"], precision, sci)),
    ]
    if full:
        pairs.extend(
            [
                ("median", fmt_float(st.get("median"), precision, sci)),
                ("mad", fmt_float(st.get("mad"), precision, sci)),
                ("var", fmt_float(st["var"], precision, sci)),
                ("iqr", fmt_float(st.get("iqr"), precision, sci)),
                ("range", fmt_float(st["range"], precision, sci)),
                ("sum", fmt_float(st["sum"], precision, sci)),
                ("L1 norm", fmt_float(st["l1_norm"], precision, sci)),
                ("L2 norm", fmt_float(st["l2_norm"], precision, sci)),
                ("L∞ norm", fmt_float(st["linf_norm"], precision, sci)),
                ("skewness", fmt_float(st.get("skewness"), precision, sci)),
                ("kurtosis (ex)", fmt_float(st.get("kurtosis_excess"), precision, sci)),
            ]
        )

    lines.append(format_kv_grid(pairs, style, cols=2))

    nan_c = st.get("nan", 0)
    inf_c = st.get("inf", 0)
    zeros = st.get("zeros", 0)
    neg = st.get("negative", 0)
    pos = st.get("positive", 0)
    subn = st.get("subnormal", 0)

    chips = [
        f"zeros: {fmt_int(zeros)} ({fmt_pct(zeros, finite)})",
        f"pos: {fmt_int(pos)}",
        f"neg: {fmt_int(neg)}",
    ]
    if nan_c > 0:
        chips.append(style.err(f"nan: {fmt_int(nan_c)} ({fmt_pct(nan_c, n)})"))
    else:
        chips.append(style.dim("nan: 0"))
    if inf_c > 0:
        chips.append(style.err(f"inf: {fmt_int(inf_c)} (+{st.get('pos_inf', 0)}/-{st.get('neg_inf', 0)})"))
    else:
        chips.append(style.dim("inf: 0"))
    if subn > 0:
        chips.append(style.warn(f"subnormal: {fmt_int(subn)}"))
    lines.append("  " + "  ·  ".join(chips))

    if st.get("all_int_valued") and finite > 0:
        lines.append(style.dim("  note: all finite float values are exact integers"))

    if full and "percentiles" in st and st["percentiles"]:
        pct_headers = list(st["percentiles"].keys())
        pct_vals = [fmt_float(v, precision, sci) for v in st["percentiles"].values()]
        lines.append("\n" + render_table(pct_headers, [pct_vals], style, ["right"] * len(pct_headers)))

    return "\n".join(lines)


def render_stats_block(st: dict[str, Any], style: Style, *, precision: int, sci: bool, full: bool) -> str:
    kind = st["kind"]
    if st.get("total_elements", 0) == 0:
        return style.dim("  (empty array)")
    note = ""
    if st.get("sampled"):
        note = style.dim(
            f"  (stats computed on deterministic sample of {fmt_int(st['analyzed_elements'])} / "
            f"{fmt_int(st['total_elements'])} elements; pass --exact for full scan)\n"
        )

    if kind in ("float", "int"):
        return note + _render_numeric_stats_block(st, style, precision=precision, sci=sci, full=full)
    if kind == "bool":
        n = st["analyzed_elements"]
        return note + format_kv_grid(
            [
                ("True", f"{fmt_int(st['true'])} ({fmt_pct(st['true'], n)})"),
                ("False", f"{fmt_int(st['false'])} ({fmt_pct(st['false'], n)})"),
                ("sparsity", fmt_pct(st["false"], n)),
            ],
            style,
            cols=3,
        )
    if kind == "complex":
        parts = [
            note
            + style.dim(f"  nan: {fmt_int(st['nan'])}  ·  inf: {fmt_int(st['inf'])}  ·  zeros: {fmt_int(st['zeros'])}")
        ]
        parts.append(style.dim("  Magnitude |z|:"))
        parts.append(_render_numeric_stats_block(st["magnitude"], style, precision=precision, sci=sci, full=full))
        if full:
            parts.append(style.dim("  Real Re(z):"))
            parts.append(_render_numeric_stats_block(st["real"], style, precision=precision, sci=sci, full=False))
            parts.append(style.dim("  Imag Im(z):"))
            parts.append(_render_numeric_stats_block(st["imag"], style, precision=precision, sci=sci, full=False))
        return "\n".join(parts)
    if kind == "string":
        pairs = [
            ("empty", f"{fmt_int(st['empty'])} ({fmt_pct(st['empty'], st['analyzed_elements'])})"),
            ("min len", fmt_int(st["min_len"])),
            ("max len", fmt_int(st["max_len"])),
            ("mean len", fmt_float(st["mean_len"], 2)),
        ]
        s = note + format_kv_grid(pairs, style, cols=2)
        if st.get("samples"):
            s += "\n  " + style.dim("samples: ") + ", ".join(repr(x) for x in st["samples"])
        return s
    if kind in ("datetime", "timedelta"):
        pairs = [
            ("unit", str(st.get("unit", "?"))),
            ("NaT", f"{fmt_int(st['nat'])} ({fmt_pct(st['nat'], st['analyzed_elements'])})"),
        ]
        if st.get("valid", 0) > 0:
            pairs.extend([("min", st["min"]), ("max", st["max"]), ("span", st["span"])])
        return note + format_kv_grid(pairs, style, cols=2)
    if kind == "structured":
        parts = [note] if note else []
        for name, sub in st.get("fields", {}).items():
            parts.append(f"  {style.key(name)} ({sub['kind']}):")
            parts.append(render_stats_block(sub, style, precision=precision, sci=sci, full=full))
        return "\n".join(parts)
    t_str = ", ".join(f"{k}: {fmt_int(v)}" for k, v in list(st.get("types", {}).items())[:8])
    lines = [
        note
        + format_kv_grid(
            [
                ("None count", fmt_int(st.get("none_count", 0))),
                ("types", t_str or "—"),
            ],
            style,
            cols=1,
        )
    ]
    if st.get("samples"):
        lines.append("  " + style.dim("samples: ") + " | ".join(st["samples"]))
    return "\n".join(lines)


def render_axis_stats_block(
    axis_data: dict[str, Any],
    style: Style,
    *,
    precision: int = 4,
    sci: bool = False,
    limit: int = 40,
    full: bool = False,
) -> str:
    if axis_data["axis"] is None:
        return style.dim("  (0-D scalar array has no axes)")
    kind = axis_data["kind"]
    if kind not in ("float", "int", "bool"):
        return style.dim(f"  (--axis stats require numeric or bool array, got {kind})")

    slices = axis_data["slices"]
    total_slices = axis_data["total_slices"]
    if full or total_slices <= limit:
        idxs: list[int | None] = list(range(total_slices))
    else:
        half = max(1, limit // 2)
        idxs = list(range(half)) + [None] + list(range(total_slices - half, total_slices))

    headers = ["slice", "min", "max", "mean", "std", "zeros", "nan"]
    aligns = ["right", "right", "right", "right", "right", "right", "right"]
    rows: list[list[str]] = []

    for i in idxs:
        if i is None:
            rows.append(["⋮"] * len(headers))
            continue
        item = slices[i]
        coord = item["index"]
        label = str(coord[0]) if len(coord) == 1 else str(tuple(coord))
        nan_c = item["nan"]
        nan_s = style.err(fmt_int(nan_c)) if nan_c > 0 else style.dim("0")
        rows.append(
            [
                label,
                fmt_float(item["min"], precision, sci),
                fmt_float(item["max"], precision, sci),
                fmt_float(item["mean"], precision, sci),
                fmt_float(item["std"], precision, sci),
                fmt_int(item["zeros"]),
                nan_s,
            ]
        )

    note = style.dim(
        f"  Reducing over axis {axis_data['axis']} (size {axis_data['axis_size']}); {fmt_int(total_slices)} slice(s)\n"
    )
    return note + render_table(headers, rows, style, aligns)


def render_unique_block(uniq: dict[str, Any], style: Style) -> str:
    items = uniq["items"]
    if not items:
        return style.dim("  (empty)")
    note = f"  {fmt_int(uniq['total_unique'])} unique value(s)"
    if uniq["sampled"]:
        note += style.dim(f" (from sample of {fmt_int(uniq['analyzed'])})")
    if uniq["total_unique"] > len(items):
        note += style.dim(f" — showing top {len(items)}")

    max_c = max(it["count"] for it in items)
    bar_w = max(8, min(28, style.width - 52))
    ch = "█" if style.unicode else "#"
    rows = []
    for it in items:
        blen = max(1, int(round(bar_w * it["count"] / max_c))) if max_c > 0 else 0
        rows.append(
            [
                it["value"],
                fmt_int(it["count"]),
                f"{it['pct']:.2f}%",
                style.cyan(ch * blen),
            ]
        )
    return (
        note + "\n" + render_table(["value", "count", "pct", "dist"], rows, style, ["left", "right", "right", "left"])
    )


def render_check_block(findings: list[dict[str, str]], style: Style) -> str:
    lines = []
    for f in findings:
        lvl = f["level"]
        if lvl == "error":
            tag = style.err("ERR ")
        elif lvl == "warn":
            tag = style.warn("WARN")
        elif lvl == "ok":
            tag = style.ok("OK  ")
        else:
            tag = style.cyan("INFO")
        lines.append(f"  [{tag}] {f['message']}")
    return "\n".join(lines)


def render_diff_block(d: dict[str, Any], style: Style, *, precision: int, sci: bool, rtol: float, atol: float) -> str:
    lines: list[str] = []
    shape_ok = style.ok("match") if d["shape_match"] else style.err("MISMATCH")
    dtype_ok = style.ok("match") if d["dtype_match"] else style.warn("DIFFER")
    pairs: list[tuple[str, str]] = [
        ("shape", f"{fmt_shape(d['shape_a'])} vs {fmt_shape(d['shape_b'])} ({shape_ok})"),
        ("dtype", f"{d['dtype_a']} vs {d['dtype_b']} ({dtype_ok})"),
    ]
    if not d["shape_match"]:
        return format_kv_grid(pairs, style, cols=1)

    eq_s = style.ok("YES") if d["equal"] else style.warn("NO")
    ac_s = style.ok("YES") if d["allclose"] else style.err("NO")
    pairs.append(("exact equal", eq_s))
    pairs.append((f"allclose (rtol={rtol:g}, atol={atol:g})", ac_s))

    if "n_diff_exact" in d:
        pairs.append(("differing (exact)", f"{fmt_int(d['n_diff_exact'])} ({d['pct_diff_exact']:.4g}%)"))
        pairs.append(("differing (>tol)", f"{fmt_int(d['n_diff_tol'])} ({d['pct_diff_tol']:.4g}%)"))
    elif "n_diff" in d:
        pairs.append(("differing", f"{fmt_int(d['n_diff'])} ({d.get('pct_diff', 0):.4g}%)"))
    if "nan_mismatch" in d:
        nm = d["nan_mismatch"]
        pairs.append(("NaN mismatch", style.err(fmt_int(nm)) if nm > 0 else "0"))
    if "inf_mismatch" in d and d["inf_mismatch"] > 0:
        pairs.append(("Inf mismatch", style.err(fmt_int(d["inf_mismatch"]))))
    if "max_abs_diff" in d:
        pairs.append(("max |diff|", fmt_float(d["max_abs_diff"], precision, sci)))
        pairs.append(("mean |diff|", fmt_float(d["mean_abs_diff"], precision, sci)))
        pairs.append(("RMSE", fmt_float(d["rmse"], precision, sci)))
        pairs.append(("max rel diff", fmt_float(d["max_rel_diff"], precision, sci)))
    if "cosine_sim" in d:
        pairs.append(("cosine sim", fmt_float(d["cosine_sim"], precision, sci)))
    if "pearson_r" in d:
        pairs.append(("Pearson r", fmt_float(d["pearson_r"], precision, sci)))

    lines.append(format_kv_grid(pairs, style, cols=2))

    if d.get("top_diffs"):
        lines.append("\n" + style.dim("  Largest absolute differences:"))
        rows = [
            [
                str(tuple(td["index"])),
                fmt_float(td["a"], precision, sci) if isinstance(td["a"], float) else str(td["a"]),
                fmt_float(td["b"], precision, sci) if isinstance(td["b"], float) else str(td["b"]),
                fmt_float(td["abs_diff"], precision, sci),
            ]
            for td in d["top_diffs"]
        ]
        lines.append(render_table(["index", "a", "b", "|a - b|"], rows, style, ["left", "right", "right", "right"]))
    return "\n".join(lines)


def render_npz_summary_table(
    path: Path,
    headers: list[NpyHeaderInfo],
    style: Style,
    *,
    bytes_mode: str = "auto",
    quiet: bool = False,
) -> str:
    st = path.stat()
    total_raw = sum(h.file_size or 0 for h in headers)
    total_comp = sum(h.compressed_size or 0 for h in headers)
    ratio = (total_comp / total_raw * 100.0) if total_raw > 0 else 0.0

    lines: list[str] = []
    if not quiet:
        lines.append(style.section(f"{path}  ({len(headers)} array(s), {fmt_bytes(st.st_size, bytes_mode)} on disk)"))
        lines.append(
            style.dim(
                f"  Uncompressed: {fmt_bytes(total_raw, bytes_mode)}  ·  "
                f"Compressed: {fmt_bytes(total_comp, bytes_mode)} ({ratio:.1f}%)"
            )
        )
        lines.append("")

    rows: list[list[str]] = []
    for i, h in enumerate(headers):
        sz_s = fmt_bytes(h.file_size, bytes_mode) if h.file_size is not None else "—"
        comp_s = fmt_bytes(h.compressed_size, bytes_mode) if h.compressed_size is not None else "—"
        pct_s = (
            f"{100.0 * (h.compressed_size or 0) / h.file_size:.0f}%"
            if (h.file_size and h.compressed_size is not None)
            else "—"
        )
        order_s = "F" if h.fortran_order else "C"
        rows.append(
            [
                style.dim(str(i)),
                style.key(h.key_name or ""),
                fmt_shape(h.shape),
                fmt_int(h.num_elements),
                style.magenta(h.dtype_str),
                order_s,
                sz_s,
                comp_s,
                pct_s,
            ]
        )
    lines.append(
        render_table(
            ["#", "key", "shape", "elements", "dtype", "ord", "size", "zip", "ratio"],
            rows,
            style,
            ["right", "left", "left", "right", "left", "center", "right", "right", "right"],
        )
    )
    return "\n".join(lines)
