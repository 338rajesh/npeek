"""Visualizers: histogram, sparkline, heatmap, RGB preview, table, and array formatting."""

from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np

from .stats import DEFAULT_SAMPLE_SIZE, DEFAULT_SAMPLE_THRESHOLD, array_kind, sample_flat
from .style import Style, fmt_float, fmt_int, fmt_pct, fmt_shape, pad_cell, render_table, truncate_str

# Compact 9-stop perceptually pleasant RGB palettes for terminal heatmaps
COLORMAPS: dict[str, list[tuple[int, int, int]]] = {
    "viridis": [
        (68, 1, 84),
        (72, 40, 120),
        (62, 74, 137),
        (49, 104, 142),
        (38, 130, 142),
        (31, 158, 137),
        (53, 183, 121),
        (109, 205, 89),
        (253, 231, 37),
    ],
    "plasma": [
        (13, 8, 135),
        (75, 3, 161),
        (125, 3, 168),
        (168, 34, 150),
        (203, 70, 121),
        (229, 107, 93),
        (248, 148, 65),
        (253, 195, 40),
        (240, 249, 33),
    ],
    "coolwarm": [
        (59, 76, 192),
        (98, 130, 234),
        (141, 176, 254),
        (184, 208, 249),
        (221, 221, 221),
        (245, 196, 173),
        (244, 154, 123),
        (222, 96, 77),
        (180, 4, 38),
    ],
    "gray": [
        (10, 10, 10),
        (40, 40, 40),
        (75, 75, 75),
        (110, 110, 110),
        (145, 145, 145),
        (180, 180, 180),
        (210, 210, 210),
        (235, 235, 235),
        (255, 255, 255),
    ],
}


def _sample_cmap(t: float, cmap_name: str) -> tuple[int, int, int]:
    stops = COLORMAPS.get(cmap_name, COLORMAPS["viridis"])
    t = max(0.0, min(1.0, t))
    pos = t * (len(stops) - 1)
    i0 = int(math.floor(pos))
    i1 = min(len(stops) - 1, i0 + 1)
    frac = pos - i0
    r = int(round(stops[i0][0] * (1 - frac) + stops[i1][0] * frac))
    g = int(round(stops[i0][1] * (1 - frac) + stops[i1][1] * frac))
    b = int(round(stops[i0][2] * (1 - frac) + stops[i1][2] * frac))
    return r, g, b


def _downsample_2d(mat: Any, target_h: int, target_w: int) -> Any:
    h, w = mat.shape[:2]
    ys = np.linspace(0, h - 1, num=min(h, target_h), dtype=np.int64)
    xs = np.linspace(0, w - 1, num=min(w, target_w), dtype=np.int64)
    return mat[np.ix_(ys, xs)]


def format_scalar(v: Any, precision: int, sci: bool) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "True" if v else "False"
    if isinstance(v, (np.floating, float)):
        return fmt_float(float(v), precision=precision, sci=sci)
    if isinstance(v, (np.integer, int)):
        return str(int(v))
    if isinstance(v, (np.complexfloating, complex)):
        return (
            f"{fmt_float(v.real, precision, sci)}{'+' if v.imag >= 0 else '-'}{fmt_float(abs(v.imag), precision, sci)}j"
        )
    if isinstance(v, (bytes, np.bytes_)):
        return truncate_str(v.decode("utf-8", errors="replace"), 24)
    return truncate_str(str(v), 24)


def render_histogram(
    arr: Any,
    bins: int,
    style: Style,
    *,
    log_scale: bool = False,
    sample_threshold: int = DEFAULT_SAMPLE_THRESHOLD,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    exact: bool = False,
) -> tuple[str, dict[str, Any]]:
    flat, sampled = sample_flat(arr, sample_threshold, sample_size, exact)
    kind = array_kind(arr)
    if kind == "complex":
        flat = np.abs(flat)
    elif kind == "bool":
        flat = flat.astype(np.int8)
    elif kind not in ("float", "int"):
        return style.dim("  (histogram requires numeric, bool, or complex array)"), {}

    finite = flat[np.isfinite(flat)] if flat.dtype.kind == "f" else flat
    if finite.size == 0:
        return style.dim("  (no finite values for histogram)"), {}

    work = finite.astype(np.float64, copy=False)
    vmin, vmax = float(np.min(work)), float(np.max(work))
    if vmin == vmax:
        return f"  All {fmt_int(int(finite.size))} finite values equal {fmt_float(vmin)}", {
            "counts": [int(finite.size)],
            "edges": [vmin, vmax],
            "sampled": sampled,
        }

    counts, edges = np.histogram(work, bins=max(1, bins))
    max_c = int(np.max(counts))
    bar_max_w = max(16, min(52, style.width - 42))
    full_ch = "█" if style.unicode else "#"
    partials = ("", "▏", "▎", "▍", "▌", "▋", "▊", "▉") if style.unicode else ("",)

    total = int(finite.size)
    lines = []
    if sampled:
        lines.append(style.dim(f"  (sampled {fmt_int(int(flat.size))} of {fmt_int(int(arr.size))} elements)"))
    denom = (math.log1p(max_c) if log_scale else float(max_c)) if max_c > 0 else 1.0

    label_vals = [fmt_float(float(e), precision=4) for e in edges]
    lw = max(len(x) for x in label_vals)
    cw = max(len(fmt_int(int(c))) for c in counts)

    for i, c in enumerate(counts):
        c_int = int(c)
        metric = math.log1p(c_int) if log_scale else float(c_int)
        frac = (metric / denom) * bar_max_w if denom > 0 else 0.0
        whole = int(frac)
        rem = frac - whole
        bar = full_ch * whole
        if style.unicode and whole < bar_max_w:
            pidx = int(rem * len(partials))
            if pidx > 0:
                bar += partials[pidx]
        lo = pad_cell(label_vals[i], lw, "right")
        hi = pad_cell(label_vals[i + 1], lw, "right")
        bracket = "]" if i == len(counts) - 1 else ")"
        cnt_str = pad_cell(fmt_int(c_int), cw, "right")
        pct_str = pad_cell(fmt_pct(c_int, total), 7, "right")
        bar_col = style.cyan(bar) if c_int > 0 else ""
        lines.append(f"  [{lo}, {hi}{bracket} {style.dim('│')}{bar_col} {cnt_str} {style.dim(pct_str)}")

    meta = {
        "counts": [int(c) for c in counts],
        "edges": [float(e) for e in edges],
        "log_scale": log_scale,
        "sampled": sampled,
    }
    return "\n".join(lines), meta


def render_sparkline(arr: Any, width: int, style: Style) -> str:
    kind = array_kind(arr)
    if kind == "complex":
        data = np.abs(arr.reshape(-1)).astype(np.float64)
    elif kind in ("float", "int", "bool"):
        data = arr.reshape(-1).astype(np.float64)
    else:
        return style.dim("(sparkline requires numeric/bool/complex array)")
    if data.size == 0:
        return style.dim("(empty)")
    finite_mask = np.isfinite(data)
    if not np.any(finite_mask):
        return style.dim("(no finite values)")

    w = max(8, min(width, data.size))
    chunks = np.array_split(data, w)
    vals = np.array([np.nanmean(c) if np.any(np.isfinite(c)) else np.nan for c in chunks], dtype=np.float64)
    vmin = float(np.nanmin(vals))
    vmax = float(np.nanmax(vals))
    chars = "▁▂▃▄▅▆▇█" if style.unicode else " .:-=+*#"
    out = []
    span = vmax - vmin
    for v in vals:
        if math.isnan(v):
            out.append(style.red("?"))
        elif span == 0:
            out.append(style.cyan(chars[len(chars) // 2]))
        else:
            idx = int(round((v - vmin) / span * (len(chars) - 1)))
            idx = max(0, min(len(chars) - 1, idx))
            out.append(style.cyan(chars[idx]))
    return "".join(out) + style.dim(f"  [{fmt_float(vmin, 4)} .. {fmt_float(vmax, 4)}]")


def render_heatmap(
    arr: Any,
    style: Style,
    *,
    cmap: str = "viridis",
    max_width: int | None = None,
    max_height: int | None = None,
) -> str:
    note = ""
    view = arr
    if view.ndim == 0:
        return style.dim("  (heatmap requires at least 1D array)")
    if view.ndim == 1:
        view = view.reshape(1, -1)
        note = "  (1D reshaped to 1×N)"

    is_rgb = view.ndim == 3 and view.shape[-1] in (3, 4) and array_kind(view) in ("int", "float")
    if view.ndim > 2 and not is_rgb:
        lead = (0,) * (view.ndim - 2)
        view = view[lead + (slice(None), slice(None))]
        note = f"  (showing slice [{', '.join('0' for _ in lead)}, :, :])"

    kind = array_kind(view)
    if kind == "complex":
        view = np.abs(view)
        note += " (magnitude)"
    elif kind not in ("int", "float", "bool"):
        return style.dim("  (heatmap requires numeric, bool, or complex array)")

    max_w = max(8, min(max_width or (style.width - 4), 120))
    max_rows = max(4, max_height or 24)
    target_h = max_rows * 2 if (style.color and style.unicode) else max_rows

    sub = _downsample_2d(view, target_h, max_w)
    lines: list[str] = []
    if note:
        lines.append(style.dim(note))
    if sub.shape[:2] != view.shape[:2]:
        lines.append(style.dim(f"  (downsampled {view.shape[0]}×{view.shape[1]} → {sub.shape[0]}×{sub.shape[1]})"))

    if is_rgb and style.color and style.unicode:
        rgb = sub[..., :3].astype(np.float64)
        if view.dtype.kind == "f" and np.nanmax(rgb) <= 1.0 + 1e-6:
            rgb = rgb * 255.0
        rgb = np.clip(np.nan_to_num(rgb, nan=0.0), 0, 255).astype(np.uint8)
        h, w, _ = rgb.shape
        for y in range(0, h, 2):
            row_chars = []
            for x in range(w):
                r1, g1, b1 = (int(rgb[y, x, c]) for c in range(3))
                if y + 1 < h:
                    r2, g2, b2 = (int(rgb[y + 1, x, c]) for c in range(3))
                    row_chars.append(f"\033[38;2;{r1};{g1};{b1};48;2;{r2};{g2};{b2}m▀")
                else:
                    row_chars.append(f"\033[38;2;{r1};{g1};{b1}m▀")
            lines.append("  " + "".join(row_chars) + "\033[0m")
        lines.append(style.dim("  (truecolor RGB preview)"))
        return "\n".join(lines)

    sub = np.mean(sub[..., :3].astype(np.float64), axis=-1) if is_rgb else sub.astype(np.float64)

    finite = sub[np.isfinite(sub)]
    if finite.size == 0:
        return style.dim("  (no finite values for heatmap)")
    vmin, vmax = float(np.min(finite)), float(np.max(finite))
    span = vmax - vmin

    if style.color and style.unicode:
        h, w = sub.shape
        for y in range(0, h, 2):
            row_chars = []
            for x in range(w):
                v1 = float(sub[y, x])
                fg = (
                    (255, 0, 255)
                    if (math.isnan(v1) or math.isinf(v1))
                    else _sample_cmap(0.5 if span == 0 else (v1 - vmin) / span, cmap)
                )
                if y + 1 < h:
                    v2 = float(sub[y + 1, x])
                    bg = (
                        (255, 0, 255)
                        if (math.isnan(v2) or math.isinf(v2))
                        else _sample_cmap(0.5 if span == 0 else (v2 - vmin) / span, cmap)
                    )
                    row_chars.append(f"\033[38;2;{fg[0]};{fg[1]};{fg[2]};48;2;{bg[0]};{bg[1]};{bg[2]}m▀")
                else:
                    row_chars.append(f"\033[38;2;{fg[0]};{fg[1]};{fg[2]}m▀")
            lines.append("  " + "".join(row_chars) + "\033[0m")

        bar_w = min(24, max(10, w))
        cb = []
        for i in range(bar_w):
            r, g, b = _sample_cmap(i / max(1, bar_w - 1), cmap)
            cb.append(f"\033[48;2;{r};{g};{b}m ")
        lines.append(f"  {fmt_float(vmin, 4)} {''.join(cb)}\033[0m {fmt_float(vmax, 4)}  {style.dim(f'({cmap})')}")
    else:
        ramp = " .:-=+*#%@" if not style.unicode else " ░▒▓█"
        for y in range(sub.shape[0]):
            row = []
            for x in range(sub.shape[1]):
                v = float(sub[y, x])
                if math.isnan(v) or math.isinf(v):
                    row.append("?")
                else:
                    t = 0.5 if span == 0 else (v - vmin) / span
                    idx = max(0, min(len(ramp) - 1, int(round(t * (len(ramp) - 1)))))
                    row.append(ramp[idx])
            lines.append("  " + "".join(row))
        lines.append(
            style.dim(f"  legend: [{ramp[0]}]={fmt_float(vmin, 4)}  [{ramp[-1]}]={fmt_float(vmax, 4)}  [?]=nan/inf")
        )

    return "\n".join(lines)


def render_array_table(
    arr: Any,
    style: Style,
    *,
    precision: int = 4,
    sci: bool = False,
    show_index: bool = True,
    max_rows: int = 25,
    max_cols: int = 12,
    full: bool = False,
) -> str:
    if arr.ndim == 0:
        return f"  {format_scalar(arr.item(), precision, sci)}"
    if arr.ndim == 1:
        view = arr.reshape(-1, 1)
        is_1d = True
    elif arr.ndim == 2:
        view = arr
        is_1d = False
    else:
        lead = (0,) * (arr.ndim - 2)
        view = arr[lead + (slice(None), slice(None))]
        is_1d = False

    nrows, ncols = view.shape
    if full or nrows <= max_rows:
        row_idxs: list[int | None] = list(range(nrows))
    else:
        half = max(1, max_rows // 2)
        row_idxs = list(range(half)) + [None] + list(range(nrows - half, nrows))

    if full or ncols <= max_cols:
        col_idxs: list[int | None] = list(range(ncols))
    else:
        half = max(1, max_cols // 2)
        col_idxs = list(range(half)) + [None] + list(range(ncols - half, ncols))

    headers: list[str] = []
    aligns: list[str] = []
    if show_index:
        headers.append("idx" if is_1d else "row\\col")
        aligns.append("right")
    for ci in col_idxs:
        if ci is None:
            headers.append("…")
            aligns.append("center")
        else:
            headers.append("value" if is_1d else str(ci))
            aligns.append("right")

    rows: list[list[str]] = []
    for ri in row_idxs:
        row: list[str] = []
        if ri is None:
            if show_index:
                row.append("⋮")
            row.extend("…" if ci is None else "⋮" for ci in col_idxs)
        else:
            if show_index:
                row.append(style.dim(str(ri)))
            for ci in col_idxs:
                if ci is None:
                    row.append(style.dim("…"))
                else:
                    row.append(format_scalar(view[ri, ci], precision, sci))
        rows.append(row)

    prefix = ""
    if arr.ndim > 2:
        lead = (0,) * (arr.ndim - 2)
        prefix = style.dim(f"  (slice [{', '.join('0' for _ in lead)}, :, :] of shape {fmt_shape(arr.shape)})\n")
    return prefix + render_table(headers, rows, style, aligns)


def format_array_data(
    arr: Any,
    *,
    precision: int = 4,
    linewidth: int = 100,
    edgeitems: int = 3,
    threshold: int = 200,
    suppress: bool = True,
    full: bool = False,
) -> str:
    if full:
        threshold = sys.maxsize
    with np.printoptions(
        precision=precision,
        linewidth=linewidth,
        edgeitems=edgeitems,
        threshold=threshold,
        suppress=suppress,
    ):
        return np.array2string(arr)
