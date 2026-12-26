"""Tests for statistics, unique counts, quality checks, and axis breakdowns."""

from __future__ import annotations

import numpy as np
import pytest

from npeek.stats import (
    compute_array_stats,
    compute_axis_stats,
    compute_quality_checks,
    compute_unique,
)


def test_compute_array_stats_numeric_and_specials() -> None:
    arr = np.array([0.0, 1.0, 2.0, 3.0, np.nan, np.inf, -np.inf], dtype=np.float64)
    st = compute_array_stats(arr, full_stats=True)
    assert st["kind"] == "float"
    assert st["nan"] == 1
    assert st["inf"] == 2
    assert st["pos_inf"] == 1
    assert st["neg_inf"] == 1
    assert st["finite"] == 4
    assert st["zeros"] == 1
    assert st["min"] == 0.0
    assert st["max"] == 3.0
    assert st["mean"] == pytest.approx(1.5)
    assert st["median"] == pytest.approx(1.5)
    assert "percentiles" in st
    assert "skewness" in st
    assert "kurtosis_excess" in st


def test_compute_array_stats_ints_and_other_kinds() -> None:
    ints = np.array([-5, 0, 5, 10], dtype=np.int64)
    st_i = compute_array_stats(ints)
    assert st_i["min_exact"] == -5
    assert st_i["max_exact"] == 10
    assert st_i["dtype_min"] == np.iinfo(np.int64).min

    bools = np.array([True, False, True, True])
    st_b = compute_array_stats(bools)
    assert st_b["true"] == 3
    assert st_b["false"] == 1

    cplx = np.array([3 + 4j, 0 + 0j, np.nan + 0j])
    st_c = compute_array_stats(cplx)
    assert st_c["nan"] == 1
    assert st_c["zeros"] == 1
    assert st_c["magnitude"]["max"] == pytest.approx(5.0)

    strs = np.array(["", "hi", "world"])
    st_s = compute_array_stats(strs)
    assert st_s["empty"] == 1
    assert st_s["max_len"] == 5

    dts = np.array(["2026-01-01", "2026-01-10", "NaT"], dtype="datetime64[D]")
    st_d = compute_array_stats(dts)
    assert st_d["nat"] == 1
    assert st_d["valid"] == 2
    assert st_d["span"] == "9 days"

    struct = np.array([(1, 2.5), (2, 3.5)], dtype=[("id", "i4"), ("val", "f4")])
    st_st = compute_array_stats(struct)
    assert set(st_st["fields"]) == {"id", "val"}

    objs = np.array([None, {"a": 1}, "x"], dtype=object)
    st_o = compute_array_stats(objs)
    assert st_o["none_count"] == 1
    assert "dict" in st_o["types"]

    empty = np.array([], dtype=np.float32)
    assert compute_array_stats(empty)["total_elements"] == 0


def test_compute_array_stats_sampling() -> None:
    arr = np.arange(1000, dtype=np.float64)
    st = compute_array_stats(arr, sample_threshold=100, sample_size=50, exact=False)
    assert st["sampled"] is True
    assert st["analyzed_elements"] == 50

    st_exact = compute_array_stats(arr, sample_threshold=100, sample_size=50, exact=True)
    assert st_exact["sampled"] is False
    assert st_exact["analyzed_elements"] == 1000


def test_compute_unique() -> None:
    arr = np.array(["a", "b", "a", "c", "a", "b"])
    u = compute_unique(arr, top_n=2)
    assert u["total_unique"] == 3
    assert len(u["items"]) == 2
    assert u["items"][0]["value"] == "a"
    assert u["items"][0]["count"] == 3

    objs = np.array([{"a": 1}, {"a": 1}, {"b": 2}], dtype=object)
    uo = compute_unique(objs, top_n=5)
    assert uo["total_unique"] == 2


def test_compute_quality_checks() -> None:
    clean = np.arange(12, dtype=np.float64).reshape(3, 4)
    clean_codes = {f["code"] for f in compute_quality_checks(clean)}
    assert "int_valued_float" in clean_codes

    clean_float = np.linspace(0.1, 0.9, 12, dtype=np.float64).reshape(3, 4)
    findings = compute_quality_checks(clean_float)
    assert all(f["level"] not in ("error", "warn") for f in findings)

    dirty = np.array([[1.0, 2.0, 0.0], [1.0, np.inf, 0.0], [1.0, 2.0, 0.0], [1.0, np.nan, 0.0]])
    codes = {f["code"] for f in compute_quality_checks(dirty)}
    assert {"nan", "inf", "dead_cols", "duplicate_rows"} <= codes

    assert compute_quality_checks(np.array([]))[0]["code"] == "empty"
    assert compute_quality_checks(np.array([True, True]))[0]["code"] == "all_true"
    assert compute_quality_checks(np.array([False, False]))[0]["code"] == "all_false"


def test_compute_axis_stats() -> None:
    arr = np.array([[1.0, 2.0, np.nan], [3.0, 0.0, 5.0]])
    ax0 = compute_axis_stats(arr, 0)
    assert ax0["axis"] == 0
    assert ax0["total_slices"] == 3
    assert ax0["slices"][2]["nan"] == 1
    assert ax0["slices"][1]["zeros"] == 1

    with pytest.raises(ValueError, match="out of bounds"):
        compute_axis_stats(arr, 5)
