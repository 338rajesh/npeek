"""Terminal styling, table layout, and value formatting helpers."""

from __future__ import annotations

import math
import os
import re
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


@dataclass
class Style:
    color: bool = False
    unicode: bool = True
    width: int = 100

    def _wrap(self, code: str, text: str) -> str:
        if not self.color or not text:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def blue(self, text: str) -> str:
        return self._wrap("34", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def magenta(self, text: str) -> str:
        return self._wrap("35", text)

    def header(self, text: str) -> str:
        return self._wrap("1;36", text)

    def key(self, text: str) -> str:
        return self._wrap("1;34", text)

    def ok(self, text: str) -> str:
        return self._wrap("32", text)

    def warn(self, text: str) -> str:
        return self._wrap("33", text)

    def err(self, text: str) -> str:
        return self._wrap("1;31", text)

    def rule(self, char: str | None = None, width: int | None = None) -> str:
        w = min(width or self.width, self.width)
        ch = char or ("─" if self.unicode else "-")
        return self.dim(ch * w)

    def section(self, title: str) -> str:
        prefix = "── " if self.unicode else "-- "
        pad = max(2, min(self.width, 88) - len(prefix) - len(title) - 1)
        ch = "─" if self.unicode else "-"
        return f"{self.dim(prefix)}{self.header(title)} {self.dim(ch * pad)}"


def visible_len(s: str) -> int:
    return len(ANSI_RE.sub("", s))


def pad_cell(s: str, width: int, align: str = "left") -> str:
    extra = max(0, width - visible_len(s))
    if align == "right":
        return " " * extra + s
    if align == "center":
        left = extra // 2
        return " " * left + s + " " * (extra - left)
    return s + " " * extra


def make_style(color_mode: str, no_unicode: bool, width_override: int | None) -> Style:
    if color_mode == "always":
        use_color = True
    elif color_mode == "never":
        use_color = False
    else:
        use_color = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None

    width = width_override if width_override and width_override > 0 else shutil.get_terminal_size((100, 30)).columns
    width = max(40, width)
    return Style(color=use_color, unicode=not no_unicode, width=width)


def fmt_bytes(n: int | float, mode: str = "auto") -> str:
    n_f = float(n)
    if mode == "raw":
        return f"{int(n):,} B"
    if mode == "decimal":
        units = ("B", "KB", "MB", "GB", "TB", "PB")
        step = 1000.0
    else:
        units = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")
        step = 1024.0
    abs_n = abs(n_f)
    for unit in units[:-1]:
        if abs_n < step:
            if unit == "B":
                return f"{int(n):,} B"
            return f"{n_f:.2f} {unit}"
        n_f /= step
        abs_n /= step
    return f"{n_f:.2f} {units[-1]}"


def fmt_int(n: int) -> str:
    return f"{n:,}"


def fmt_float(v: float | int | None, precision: int = 6, sci: bool = False) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return str(v)
    f = float(v)
    if math.isnan(f):
        return "nan"
    if math.isinf(f):
        return "+inf" if f > 0 else "-inf"
    if f == 0.0:
        return "0"
    if sci or (abs(f) >= 1e6 or (0 < abs(f) < 1e-4)):
        return f"{f:.{precision}g}" if not sci else f"{f:.{precision}e}"
    s = f"{f:.{precision}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def fmt_pct(count: int, total: int) -> str:
    if total <= 0:
        return "0%"
    pct = 100.0 * count / total
    if count > 0 and pct < 0.01:
        return "<0.01%"
    return f"{pct:.2f}%"


def fmt_shape(shape: Sequence[int]) -> str:
    if len(shape) == 0:
        return "()"
    if len(shape) == 1:
        return f"({shape[0]},)"
    return "(" + ", ".join(str(d) for d in shape) + ")"


def truncate_str(s: str, max_len: int = 48) -> str:
    s = s.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    if len(s) <= max_len:
        return s
    return s[: max(1, max_len - 1)] + "…"


def render_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    style: Style,
    alignments: Sequence[str] | None = None,
) -> str:
    if not rows:
        return ""
    ncols = len(headers)
    aligns = list(alignments) if alignments else ["left"] * ncols
    widths = [visible_len(h) for h in headers]
    for row in rows:
        for i in range(ncols):
            widths[i] = max(widths[i], visible_len(row[i]))

    if style.unicode:
        hsep = "─"
        vsep = " │ "
        mid = "─┼─"
    else:
        hsep = "-"
        vsep = " | "
        mid = "-+-"

    head_line = vsep.join(style.bold(pad_cell(headers[i], widths[i], aligns[i])) for i in range(ncols))
    sep_line = style.dim(mid.join(hsep * widths[i] for i in range(ncols)))
    body = [vsep.join(pad_cell(row[i], widths[i], aligns[i]) for i in range(ncols)) for row in rows]
    return "\n".join([head_line, sep_line, *body])


def format_kv_grid(pairs: Sequence[tuple[str, str]], style: Style, cols: int = 2) -> str:
    if not pairs:
        return ""
    if style.width < 72:
        cols = 1
    lines: list[str] = []
    col_key_w = [0] * cols
    col_val_w = [0] * cols
    for idx, (k, v) in enumerate(pairs):
        c = idx % cols
        col_key_w[c] = max(col_key_w[c], len(k))
        col_val_w[c] = max(col_val_w[c], visible_len(v))
    for i in range(0, len(pairs), cols):
        chunk = pairs[i : i + cols]
        parts = []
        for c, (k, v) in enumerate(chunk):
            ks = style.dim(pad_cell(k, col_key_w[c], "left"))
            vs = pad_cell(v, col_val_w[c], "left") if c < len(chunk) - 1 else v
            parts.append(f"  {ks} : {vs}")
        lines.append("   ".join(parts))
    return "\n".join(lines)
