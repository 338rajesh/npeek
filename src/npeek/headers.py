"""Pure-stdlib .npy / .npz header inspection (zero payload decompression)."""

from __future__ import annotations

import ast
import contextlib
import datetime as dt
import re
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NPY_MAGIC = b"\x93NUMPY"

_STDLIB_DTYPE_NAMES: dict[str, str] = {
    "b": "bool",
    "i": "int",
    "u": "uint",
    "f": "float",
    "c": "complex",
}


def _try_import_numpy() -> Any | None:
    try:
        import numpy as np

        return np
    except ImportError:
        return None


def _stdlib_dtype_str(descr: Any) -> str:
    if isinstance(descr, str):
        m = re.match(r"^[<>=|]([biufc])([0-9]+)$", descr)
        if m:
            kind, size = m.group(1), int(m.group(2))
            if kind == "b" and size == 1:
                return "bool"
            if kind in _STDLIB_DTYPE_NAMES:
                return f"{_STDLIB_DTYPE_NAMES[kind]}{size * 8}"
        m_str = re.match(r"^[<>=|]U([0-9]+)$", descr)
        if m_str:
            return f"<U{m_str.group(1)}"
        m_bytes = re.match(r"^[<>=|]S([0-9]+)$", descr)
        if m_bytes:
            return f"|S{m_bytes.group(1)}"
    return str(descr)


@dataclass
class NpyHeaderInfo:
    version: tuple[int, int]
    header_len: int
    data_offset: int
    descr: Any
    fortran_order: bool
    shape: tuple[int, ...]
    raw_header: dict[str, Any]
    file_size: int | None = None
    compressed_size: int | None = None
    compress_type: str | None = None
    crc32: int | None = None
    archive_member: str | None = None
    key_name: str | None = None
    timestamp: str | None = None

    @property
    def num_elements(self) -> int:
        total = 1
        for d in self.shape:
            total *= d
        return total

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def is_object(self) -> bool:
        return isinstance(self.descr, str) and ("O" in self.descr)

    @property
    def dtype_str(self) -> str:
        np = _try_import_numpy()
        if np is not None:
            try:
                return str(np.dtype(self.descr))
            except Exception:
                pass
        return _stdlib_dtype_str(self.descr)

    @property
    def itemsize(self) -> int | None:
        np = _try_import_numpy()
        if np is not None:
            try:
                return int(np.dtype(self.descr).itemsize)
            except Exception:
                pass
        if isinstance(self.descr, str):
            m = re.match(r"^[<>=|]([a-zA-Z])([0-9]+)$", self.descr)
            if m:
                kind, n = m.group(1), int(m.group(2))
                return n * 4 if kind == "U" else n
        return None

    @property
    def nbytes(self) -> int | None:
        sz = self.itemsize
        if sz is None or self.is_object:
            return None
        return sz * self.num_elements


def _read_exact(stream: Any, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise ValueError(f"Unexpected EOF while reading .npy header (needed {n} bytes, got {len(buf)})")
        buf.extend(chunk)
    return bytes(buf)


def read_npy_header(stream: Any, *, file_size: int | None = None) -> NpyHeaderInfo:
    magic = _read_exact(stream, 6)
    if magic != NPY_MAGIC:
        raise ValueError("Not a valid .npy file (missing \\x93NUMPY magic bytes)")
    ver_bytes = _read_exact(stream, 2)
    major, minor = ver_bytes[0], ver_bytes[1]
    if major == 1:
        hlen_bytes = _read_exact(stream, 2)
        header_len = struct.unpack("<H", hlen_bytes)[0]
        prefix_len = 10
        header_text = _read_exact(stream, header_len).decode("latin1")
    elif major in (2, 3):
        hlen_bytes = _read_exact(stream, 4)
        header_len = struct.unpack("<I", hlen_bytes)[0]
        prefix_len = 12
        encoding = "utf-8" if major >= 3 else "latin1"
        header_text = _read_exact(stream, header_len).decode(encoding)
    else:
        raise ValueError(f"Unsupported .npy format version {major}.{minor}")

    parsed = ast.literal_eval(header_text.strip())
    if not isinstance(parsed, dict):
        raise ValueError("Invalid .npy header dictionary")
    shape_raw = parsed.get("shape", ())
    shape = tuple(int(x) for x in shape_raw)
    return NpyHeaderInfo(
        version=(major, minor),
        header_len=header_len,
        data_offset=prefix_len + header_len,
        descr=parsed.get("descr"),
        fortran_order=bool(parsed.get("fortran_order", False)),
        shape=shape,
        raw_header=parsed,
        file_size=file_size,
    )


def _zip_compress_name(compress_type: int) -> str:
    return {
        zipfile.ZIP_STORED: "stored",
        zipfile.ZIP_DEFLATED: "deflated",
        zipfile.ZIP_BZIP2: "bzip2",
        zipfile.ZIP_LZMA: "lzma",
    }.get(compress_type, f"method-{compress_type}")


def read_npy_file_header(path: Path) -> NpyHeaderInfo:
    st = path.stat()
    with path.open("rb") as f:
        info = read_npy_header(f, file_size=st.st_size)
    info.timestamp = dt.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    return info


def read_npz_headers(path: Path) -> list[NpyHeaderInfo]:
    items: list[NpyHeaderInfo] = []
    with zipfile.ZipFile(path, "r") as zf:
        for zi in zf.infolist():
            if zi.is_dir():
                continue
            key_name = zi.filename[:-4] if zi.filename.endswith(".npy") else zi.filename
            if zi.filename.endswith(".npy"):
                with zf.open(zi, "r") as member:
                    info = read_npy_header(member, file_size=zi.file_size)
            else:
                info = NpyHeaderInfo(
                    version=(0, 0),
                    header_len=0,
                    data_offset=0,
                    descr="raw",
                    fortran_order=False,
                    shape=(),
                    raw_header={},
                    file_size=zi.file_size,
                )
            info.compressed_size = zi.compress_size
            info.compress_type = _zip_compress_name(zi.compress_type)
            info.crc32 = zi.CRC
            info.archive_member = zi.filename
            info.key_name = key_name
            with contextlib.suppress(Exception):
                info.timestamp = dt.datetime(*zi.date_time).strftime("%Y-%m-%d %H:%M:%S")
            items.append(info)
    return items


def is_npz_file(path: Path) -> bool:
    if path.suffix.lower() == ".npz":
        return True
    try:
        return zipfile.is_zipfile(path)
    except OSError:
        return False


def is_npy_file(path: Path) -> bool:
    if path.suffix.lower() == ".npy":
        return True
    try:
        with path.open("rb") as f:
            return f.read(6) == NPY_MAGIC
    except OSError:
        return False
