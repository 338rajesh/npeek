"""Tests for array comparison and diff engine."""

from __future__ import annotations

import numpy as np
import pytest

from npeek.diff import compare_arrays


def test_compare_equal_and_close() -> None:
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([1.0, 2.0 + 1e-7, 3.0])

    eq = compare_arrays(a, a)
    assert eq["equal"] is True
    assert eq["allclose"] is True
    assert eq["n_diff_exact"] == 0

    cl = compare_arrays(a, b, rtol=1e-5, atol=1e-6)
    assert cl["equal"] is False
    assert cl["allclose"] is True
    assert cl["n_diff_exact"] == 1
    assert cl["n_diff_tol"] == 0
    assert cl["cosine_sim"] == pytest.approx(1.0)
    assert cl["pearson_r"] == pytest.approx(1.0)
    assert len(cl["top_diffs"]) == 1


def test_compare_shape_mismatch_and_empty() -> None:
    res = compare_arrays(np.zeros((2, 3)), np.zeros((3, 2)))
    assert res["shape_match"] is False
    assert res["equal"] is False
    assert res["allclose"] is False

    empty = compare_arrays(np.array([]), np.array([]))
    assert empty["equal"] is True
    assert empty["allclose"] is True


def test_compare_nan_inf_complex_strings() -> None:
    a = np.array([1.0, np.nan, np.inf, -np.inf])
    b = np.array([1.0, np.nan, np.inf, np.inf])

    r1 = compare_arrays(a, b, equal_nan=False)
    assert r1["allclose"] is False
    assert r1["both_nan"] == 1
    assert r1["inf_mismatch"] == 1

    r2 = compare_arrays(np.array([1.0, np.nan]), np.array([1.0, np.nan]), equal_nan=True)
    assert r2["equal"] is True
    assert r2["allclose"] is True

    c = compare_arrays(np.array([1 + 2j, 3 + 4j]), np.array([1 + 2j, 3 + 5j]))
    assert c["allclose"] is False
    assert c["max_abs_diff"] == pytest.approx(1.0)

    s = compare_arrays(np.array(["a", "b"]), np.array(["a", "c"]))
    assert s["allclose"] is False
    assert s["n_diff"] == 1
