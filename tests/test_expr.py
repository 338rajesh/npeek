"""Tests for percentile, slice, and --where expression parsers."""

from __future__ import annotations

import numpy as np
import pytest

from npeek.expr import eval_where_expr, parse_percentiles, parse_slice_spec


def test_parse_percentiles() -> None:
    assert parse_percentiles("0, 50, 99.5, 100") == [0.0, 50.0, 99.5, 100.0]
    assert parse_percentiles("25, , 75") == [25.0, 75.0]
    with pytest.raises(ValueError):
        parse_percentiles("-1, 50")
    with pytest.raises(ValueError):
        parse_percentiles("101")
    with pytest.raises(ValueError):
        parse_percentiles("  ,  ")


def test_parse_slice_spec() -> None:
    arr = np.arange(60).reshape(3, 4, 5)
    assert np.array_equal(arr[parse_slice_spec("0:2, :3, ::2")], arr[0:2, :3, ::2])
    assert np.array_equal(arr[parse_slice_spec("[..., -1]")], arr[..., -1])
    assert np.array_equal(arr[parse_slice_spec("")], arr[:])
    assert np.array_equal(arr[parse_slice_spec("[0, 2], :, 1")], arr[[0, 2], :, 1])
    assert parse_slice_spec("None, :") == (None, slice(None))
    with pytest.raises(ValueError):
        parse_slice_spec("foo")
    with pytest.raises(ValueError):
        parse_slice_spec("['a']")


def test_eval_where_expr_valid() -> None:
    arr = np.array([-10.0, -1.0, 0.0, 2.0, np.nan, np.inf])
    assert np.array_equal(
        eval_where_expr(arr, "isnan(x) or isinf(x)"), np.array([False, False, False, False, True, True])
    )
    assert np.array_equal(
        eval_where_expr(arr, "abs(x) > 5 and isfinite(x)"), np.array([True, False, False, False, False, False])
    )
    assert np.array_equal(eval_where_expr(arr, "-1 <= x <= 2"), np.array([False, True, True, True, False, False]))
    assert np.array_equal(eval_where_expr(arr, "not (x == 0)"), ~np.array([False, False, True, False, False, False]))
    assert np.array_equal(eval_where_expr(arr, "x > -pi"), np.array([False, True, True, True, False, True]))


def test_eval_where_expr_rejects_unsafe() -> None:
    arr = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        eval_where_expr(arr, "__import__('os').system('echo hi')")
    with pytest.raises(ValueError):
        eval_where_expr(arr, "unknown_var > 0")
    with pytest.raises(ValueError):
        eval_where_expr(arr, "abs(x, out=x)")
    with pytest.raises(ValueError):
        eval_where_expr(arr, "[i for i in x]")
