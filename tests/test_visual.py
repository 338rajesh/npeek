"""Tests for visualization and formatting helpers."""

from __future__ import annotations

import numpy as np

from npeek.style import Style, fmt_bytes, fmt_float, fmt_shape, render_table
from npeek.visual import format_array_data, render_array_table, render_heatmap, render_histogram, render_sparkline


def test_style_formatting() -> None:
    assert fmt_bytes(512) == "512 B"
    assert fmt_bytes(2048, "binary") == "2.00 KiB"
    assert fmt_bytes(2000, "decimal") == "2.00 KB"
    assert fmt_bytes(2048, "raw") == "2,048 B"
    assert fmt_float(0.0) == "0"
    assert fmt_float(float("nan")) == "nan"
    assert fmt_float(float("inf")) == "+inf"
    assert fmt_shape(()) == "()"
    assert fmt_shape((5,)) == "(5,)"
    assert fmt_shape((2, 3)) == "(2, 3)"

    style = Style(color=False, unicode=False, width=80)
    tbl = render_table(["a", "b"], [["1", "2"]], style, ["right", "right"])
    assert " | " in tbl
    assert "-+-" in tbl


def test_histogram_and_sparkline() -> None:
    style = Style(color=False, unicode=True, width=80)
    arr = np.linspace(0.0, 10.0, 100)
    txt, meta = render_histogram(arr, 10, style)
    assert len(meta["counts"]) == 10
    assert sum(meta["counts"]) == 100
    assert "│" in txt

    txt_log, meta_log = render_histogram(arr, 5, style, log_scale=True)
    assert meta_log["log_scale"] is True
    assert txt_log

    const_txt, const_meta = render_histogram(np.full(5, 3.0), 5, style)
    assert "3" in const_txt
    assert const_meta["counts"] == [5]

    sp = render_sparkline(arr, 20, style)
    assert "0.202 .. 9.798" in sp


def test_heatmap_ascii_color_and_rgb() -> None:
    mat = np.arange(16, dtype=np.float64).reshape(4, 4)
    ascii_style = Style(color=False, unicode=False, width=80)
    hm_ascii = render_heatmap(mat, ascii_style)
    assert "legend:" in hm_ascii

    color_style = Style(color=True, unicode=True, width=80)
    hm_color = render_heatmap(mat, color_style, cmap="plasma")
    assert "\033[38;2;" in hm_color
    assert "(plasma)" in hm_color

    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[..., 0] = 200
    hm_rgb = render_heatmap(rgb, color_style)
    assert "truecolor RGB preview" in hm_rgb


def test_render_array_table_and_data() -> None:
    style = Style(color=False, unicode=True, width=80)
    mat = np.arange(12).reshape(3, 4)
    tbl = render_array_table(mat, style)
    assert "row\\col" in tbl
    assert "11" in tbl

    data_str = format_array_data(mat, full=True)
    assert "11" in data_str
