"""Tests for pure-stdlib .npy / .npz header parsing."""

from __future__ import annotations

import io
import struct
from pathlib import Path

import numpy as np
import pytest

from npeek.headers import (
    NPY_MAGIC,
    is_npy_file,
    is_npz_file,
    read_npy_file_header,
    read_npy_header,
    read_npz_headers,
)


def _make_raw_npy_v2_or_v3(major: int, header_dict: str) -> bytes:
    encoding = "utf-8" if major >= 3 else "latin1"
    hdr = header_dict.encode(encoding)
    pad = (64 - (12 + len(hdr) + 1) % 64) % 64
    hdr_padded = hdr + b" " * pad + b"\n"
    return NPY_MAGIC + bytes([major, 0]) + struct.pack("<I", len(hdr_padded)) + hdr_padded


def test_read_npy_file_header_basic(tmp_path: Path) -> None:
    arr = np.arange(24, dtype=np.float32).reshape(4, 6)
    p = tmp_path / "arr.npy"
    np.save(p, arr)

    info = read_npy_file_header(p)
    assert info.shape == (4, 6)
    assert info.ndim == 2
    assert info.num_elements == 24
    assert info.dtype_str == "float32"
    assert info.itemsize == 4
    assert info.nbytes == 96
    assert not info.fortran_order
    assert info.version[0] >= 1
    assert info.file_size == p.stat().st_size
    assert info.timestamp is not None


def test_read_npy_header_fortran_order(tmp_path: Path) -> None:
    arr = np.asfortranarray(np.zeros((3, 5), dtype=np.int16))
    p = tmp_path / "f.npy"
    np.save(p, arr)

    info = read_npy_file_header(p)
    assert info.fortran_order is True
    assert info.shape == (3, 5)
    assert info.dtype_str == "int16"


def test_read_npy_header_v2_and_v3() -> None:
    for major in (2, 3):
        raw = _make_raw_npy_v2_or_v3(major, "{'descr': '<f8', 'fortran_order': False, 'shape': (2, 3), }")
        info = read_npy_header(io.BytesIO(raw))
        assert info.version == (major, 0)
        assert info.shape == (2, 3)
        assert info.nbytes == 48


def test_read_npy_header_invalid() -> None:
    with pytest.raises(ValueError, match="magic"):
        read_npy_header(io.BytesIO(b"NOT_NPY_DATA_123456"))

    bad_ver = NPY_MAGIC + bytes([9, 0]) + b"\x00" * 16
    with pytest.raises(ValueError, match="Unsupported"):
        read_npy_header(io.BytesIO(bad_ver))

    with pytest.raises(ValueError, match="Unexpected EOF"):
        read_npy_header(io.BytesIO(b"\x93NUM"))


def test_read_npz_headers_compressed(tmp_path: Path) -> None:
    p = tmp_path / "bundle.npz"
    np.savez_compressed(p, weights=np.zeros((10, 10), dtype=np.float32), bias=np.ones(10, dtype=np.float64))

    headers = read_npz_headers(p)
    by_key = {h.key_name: h for h in headers}
    assert set(by_key) == {"weights", "bias"}
    assert by_key["weights"].shape == (10, 10)
    assert by_key["weights"].compress_type == "deflated"
    assert by_key["weights"].compressed_size is not None
    assert by_key["weights"].crc32 is not None
    assert by_key["bias"].shape == (10,)


def test_file_type_detection(tmp_path: Path) -> None:
    npy_no_ext = tmp_path / "data_blob"
    np.save(npy_no_ext.with_suffix(".npy"), np.array([1, 2, 3]))
    npy_no_ext.write_bytes(npy_no_ext.with_suffix(".npy").read_bytes())

    npz_no_ext = tmp_path / "zip_blob"
    with npz_no_ext.open("wb") as f:
        np.savez(f, a=np.array([1, 2]))

    other = tmp_path / "notes.txt"
    other.write_text("hello world")

    assert is_npy_file(npy_no_ext)
    assert not is_npz_file(npy_no_ext)
    assert is_npz_file(npz_no_ext)
    assert not is_npy_file(npz_no_ext)
    assert not is_npy_file(other)
    assert not is_npz_file(other)
