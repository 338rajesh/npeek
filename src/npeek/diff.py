"""Array comparison and diff engine."""

from __future__ import annotations

from typing import Any

import numpy as np

from .stats import array_kind


def compare_arrays(
    a: Any,
    b: Any,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-8,
    equal_nan: bool = False,
    limit: int = 10,
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "shape_a": list(a.shape),
        "shape_b": list(b.shape),
        "dtype_a": str(a.dtype),
        "dtype_b": str(b.dtype),
        "shape_match": a.shape == b.shape,
        "dtype_match": a.dtype == b.dtype,
    }
    if a.shape != b.shape:
        res["equal"] = False
        res["allclose"] = False
        return res

    if a.size == 0:
        res["equal"] = True
        res["allclose"] = True
        res["n_diff"] = 0
        return res

    kind_a, kind_b = array_kind(a), array_kind(b)
    numeric = kind_a in ("float", "int", "bool", "complex") and kind_b in ("float", "int", "bool", "complex")

    try:
        exact_eq = (
            bool(np.array_equal(a, b, equal_nan=equal_nan))
            if (kind_a in ("float", "complex") or kind_b in ("float", "complex"))
            else bool(np.array_equal(a, b))
        )
    except Exception:
        exact_eq = False
    res["equal"] = exact_eq

    if not numeric:
        if exact_eq:
            res["allclose"] = True
            res["n_diff"] = 0
        else:
            res["allclose"] = False
            try:
                neq = a != b
                res["n_diff"] = int(np.count_nonzero(neq))
                res["pct_diff"] = 100.0 * res["n_diff"] / a.size
            except Exception:
                pass
        return res

    if kind_a == "complex" or kind_b == "complex":
        af = a.astype(np.complex128, copy=False)
        bf = b.astype(np.complex128, copy=False)
        nan_a = np.isnan(af.real) | np.isnan(af.imag)
        nan_b = np.isnan(bf.real) | np.isnan(bf.imag)
        inf_a = np.isinf(af.real) | np.isinf(af.imag)
        inf_b = np.isinf(bf.real) | np.isinf(bf.imag)
        same_inf = inf_a & inf_b & (af.real == bf.real) & (af.imag == bf.imag)
    else:
        af = a.astype(np.float64, copy=False)
        bf = b.astype(np.float64, copy=False)
        nan_a = np.isnan(af)
        nan_b = np.isnan(bf)
        inf_a = np.isinf(af)
        inf_b = np.isinf(bf)
        same_inf = inf_a & inf_b & (np.sign(af) == np.sign(bf))

    nan_mismatch = int(np.count_nonzero(nan_a != nan_b))
    both_nan = nan_a & nan_b
    inf_mismatch = int(np.count_nonzero((inf_a | inf_b) & ~same_inf & ~(nan_a | nan_b)))
    res["nan_mismatch"] = nan_mismatch
    res["both_nan"] = int(np.count_nonzero(both_nan))
    res["inf_mismatch"] = inf_mismatch

    allclose = bool(np.allclose(af, bf, rtol=rtol, atol=atol, equal_nan=equal_nan))
    res["allclose"] = allclose

    with np.errstate(over="ignore", invalid="ignore"):
        diff_raw = np.abs(af - bf)
        is_diff = diff_raw > (atol + rtol * np.abs(bf))
    if equal_nan:
        is_diff = np.where(both_nan, False, is_diff)
    is_diff = np.where(same_inf, False, is_diff)
    is_diff = np.where((nan_a != nan_b) | ((inf_a | inf_b) & ~same_inf & ~(nan_a | nan_b)), True, is_diff)
    n_diff_exact = int(np.count_nonzero(af != bf)) - (res["both_nan"] if equal_nan else 0)
    res["n_diff_exact"] = max(0, n_diff_exact)
    res["n_diff_tol"] = int(np.count_nonzero(is_diff))
    res["pct_diff_exact"] = 100.0 * res["n_diff_exact"] / a.size
    res["pct_diff_tol"] = 100.0 * res["n_diff_tol"] / a.size

    # Finite pairs avoid inf-inf -> NaN poisoning of diff metrics
    fin_pair = ~(nan_a | nan_b | inf_a | inf_b)
    if np.any(fin_pair):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            abs_diff = np.abs(af[fin_pair] - bf[fin_pair])
            max_abs = float(np.max(abs_diff))
            mean_abs = float(np.mean(abs_diff))
            rmse = float(np.sqrt(np.mean(abs_diff**2)))
            denom_b = np.maximum(np.abs(bf[fin_pair]), 1e-12)
            max_rel = float(np.max(abs_diff / denom_b))

            res["max_abs_diff"] = max_abs
            res["mean_abs_diff"] = mean_abs
            res["rmse"] = rmse
            res["max_rel_diff"] = max_rel

            if kind_a != "complex" and kind_b != "complex":
                av = af[fin_pair].reshape(-1)
                bv = bf[fin_pair].reshape(-1)
                if av.size > 0:
                    na = float(np.linalg.norm(av))
                    nb = float(np.linalg.norm(bv))
                    if na > 0 and nb > 0:
                        res["cosine_sim"] = float(np.dot(av, bv) / (na * nb))
                    sa = float(np.std(av))
                    sb = float(np.std(bv))
                    if sa > 0 and sb > 0 and av.size >= 2:
                        res["pearson_r"] = float(np.corrcoef(av, bv)[0, 1])

        if limit > 0:
            with np.errstate(over="ignore", invalid="ignore"):
                full_abs = np.where(fin_pair, np.abs(af - bf), -1.0)
            inf_diff_mask = (inf_a | inf_b) & ~same_inf & ~(nan_a | nan_b)
            full_abs = np.where(inf_diff_mask, np.inf, full_abs).reshape(-1)
            k = min(limit, int(np.count_nonzero(full_abs > 0)))
            if k > 0:
                if full_abs.size > k:
                    top_idx = np.argpartition(full_abs, -k)[-k:]
                    top_idx = top_idx[np.argsort(-full_abs[top_idx])]
                else:
                    top_idx = np.argsort(-full_abs)[:k]
                top_diffs = []
                for flat_i in top_idx:
                    coord = tuple(int(c) for c in np.unravel_index(int(flat_i), a.shape))
                    va = af[coord]
                    vb = bf[coord]
                    top_diffs.append(
                        {
                            "index": list(coord),
                            "a": str(va) if np.iscomplexobj(af) else float(va),
                            "b": str(vb) if np.iscomplexobj(bf) else float(vb),
                            "abs_diff": float(full_abs[int(flat_i)]),
                        }
                    )
                res["top_diffs"] = top_diffs

    return res
