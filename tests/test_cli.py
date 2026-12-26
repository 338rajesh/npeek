"""End-to-end CLI tests for npeek."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from npeek.cli import main


def test_cli_npy_default_and_meta_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "arr.npy"
    np.save(p, np.arange(12, dtype=np.float32).reshape(3, 4))

    assert main([str(p), "--color", "never"]) == 0
    out = capsys.readouterr().out
    assert "(3, 4)" in out
    assert "float32" in out
    assert "Summary statistics:" in out

    assert main([str(p), "-m", "--json"]) == 0
    meta = json.loads(capsys.readouterr().out)
    assert meta["type"] == "npy"
    assert meta["header"]["shape"] == [3, 4]
    assert meta["header"]["dtype"] == "float32"


def test_cli_stats_visual_and_queries(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "feats.npy"
    arr = np.linspace(-2.0, 2.0, 20, dtype=np.float64).reshape(4, 5)
    arr[1, 2] = np.nan
    np.save(p, arr)

    assert (
        main(
            [
                str(p),
                "-s",
                "--percentiles",
                "0,50,100",
                "--hist",
                "5",
                "--spark",
                "--heatmap",
                "--unique",
                "5",
                "--axis",
                "0",
                "--find-nan",
                "--where",
                "abs(x) > 1.5",
                "--table",
                "--color",
                "never",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Detailed statistics:" in out
    assert "Histogram (5 bins):" in out
    assert "Sparkline:" in out
    assert "Heatmap / visual preview:" in out
    assert "Unique values:" in out
    assert "Per-axis statistics (axis=0):" in out
    assert "NaN:" in out
    assert "where(abs(x) > 1.5):" in out
    assert "Table:" in out


def test_cli_check_strict_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.npy"
    np.save(bad, np.array([1.0, np.nan, 3.0]))

    assert main([str(bad), "--check", "--strict", "--color", "never"]) == 2
    assert "NaN" in capsys.readouterr().out

    good = tmp_path / "good.npy"
    np.save(good, np.linspace(0.1, 0.9, 10))
    assert main([str(good), "--check", "--strict", "--color", "never"]) == 0
    capsys.readouterr()


def test_cli_npz_archive_and_filters(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "bundle.npz"
    np.savez_compressed(
        p,
        layer1=np.arange(6, dtype=np.float32).reshape(2, 3),
        layer2=np.ones((4, 4), dtype=np.float32),
        meta=np.array([1, 2, 3], dtype=np.int32),
    )

    assert main([str(p), "--color", "never"]) == 0
    summary = capsys.readouterr().out
    assert "layer1" in summary and "layer2" in summary and "meta" in summary

    assert main([str(p), "--keys-only", "--sort", "name", "--reverse"]) == 0
    keys = capsys.readouterr().out.strip().splitlines()
    assert keys == ["meta", "layer2", "layer1"]

    assert main([str(p), "-k", "layer*", "--exclude", "layer2", "--csv"]) == 0
    csv_out = capsys.readouterr().out.strip().splitlines()
    assert csv_out == ["0,1,2", "3,4,5"]

    assert main([str(p), "-k", "meta", "--slice", "1:", "--tsv"]) == 0
    assert capsys.readouterr().out.strip().splitlines() == ["2", "3"]


def test_cli_diff_npy_and_npz(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = tmp_path / "a.npy"
    b = tmp_path / "b.npy"
    np.save(a, np.array([1.0, 2.0, 3.0]))
    np.save(b, np.array([1.0, 2.0, 3.0]))
    assert main([str(a), "--diff", str(b), "--color", "never"]) == 0
    capsys.readouterr()

    np.save(b, np.array([1.0, 2.5, 3.0]))
    assert main([str(a), "--diff", str(b), "--json"]) == 1
    diff_json = json.loads(capsys.readouterr().out)
    assert diff_json["diff"]["allclose"] is False

    za = tmp_path / "za.npz"
    zb = tmp_path / "zb.npz"
    np.savez(za, x=np.array([1.0, 2.0]), only_a=np.array([0]))
    np.savez(zb, x=np.array([1.0, 2.0]))
    assert main([str(za), "--diff", str(zb), "--color", "never"]) == 1
    assert "only_a" in capsys.readouterr().out


def test_cli_error_cases(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = tmp_path / "missing.npy"
    assert main([str(missing)]) == 1
    assert "not found" in capsys.readouterr().err

    assert main([str(tmp_path)]) == 1
    assert "directory" in capsys.readouterr().err

    unknown = tmp_path / "foo.txt"
    unknown.write_text("not numpy")
    assert main([str(unknown)]) == 1
    assert "Unrecognized" in capsys.readouterr().err


def test_python_module_entrypoint(tmp_path: Path) -> None:
    res = subprocess.run([sys.executable, "-m", "npeek", "--version"], capture_output=True, text=True, check=True)
    assert "npeek" in res.stdout
