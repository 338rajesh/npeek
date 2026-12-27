<!-- markdownlint-disable MD033 MD041 MD051 -->

<p align="center">
  <img src="https://raw.githubusercontent.com/338rajesh/npeek/main/assets/banner.svg" alt="npeek — CLI inspector for NumPy .npy and .npz files" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/338rajesh/npeek/actions/workflows/ci.yml"><img src="https://github.com/338rajesh/npeek/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://pypi.org/project/npeek/"><img src="https://img.shields.io/pypi/v/npeek.svg" alt="PyPI version" /></a>
  <a href="https://pypi.org/project/npeek/"><img src="https://img.shields.io/pypi/pyversions/npeek.svg" alt="Python versions" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License" /></a>
</p>

Comprehensive CLI inspector and Python library for NumPy `.npy` and `.npz` files.

## Features

- **Zero-load header inspection** — reads `.npy` (v1/v2/v3) and `.npz` ZIP metadata using pure stdlib without decompressing payloads.
- **Summary & detailed statistics** — min, max, mean, std, variance, median, MAD, IQR, L1/L2/L∞ norms, skewness, excess kurtosis, sparsity, NaN/Inf/subnormal counts, and custom percentiles.
- **Per-axis breakdowns** — min/max/mean/std/zeros/NaN table along any axis.
- **Terminal visualizations** — Unicode/ASCII histograms (linear & log scale), one-line sparklines, aligned array tables, and truecolor half-block heatmaps / RGB image previews (`viridis`, `plasma`, `coolwarm`, `gray`).
- **Archive management (`.npz`)** — summary table with compression ratios, glob include/exclude filtering, sorting, and `--keys-only` listing.
- **Slicing & safe element queries** — NumPy-style N-D slicing, `--head` / `--tail` / `--flat`, `--find-nan` / `--find-inf`, and safe AST-evaluated `--where` conditions.
- **Data-quality diagnostics** — detects NaN/Inf, empty/constant/all-zero arrays, outliers (>5σ), subnormals, float16 near-overflow, dead rows/columns, duplicate rows, NaT, empty strings, and memory layout issues (`--strict` exits with code `2`).
- **Diffing** — compares `.npy` vs `.npy`, `.npz` vs `.npz`, or `.npz -k <key>` vs `.npy` with `rtol`/`atol`, NaN/Inf mismatch checks, RMSE, cosine similarity, Pearson correlation, and top-K largest diffs.
- **Structured exports** — CSV, TSV, and JSON output for scripting and pipelines.
- **Python API** — reusable functions for header parsing, stats, unique counts, checks, axis stats, slicing, expression evaluation, and diffs.

## Installation

```bash
pip install npeek
```

Or with `uv`:

```bash
uv tool install npeek
```

From a local checkout (with dev tools):

```bash
pip install -e ".[dev]"
```

Requires Python `>=3.10` and `numpy>=1.24`.

## Quick Start

Invoke `npeek` directly or via `python -m npeek`:

```bash
npeek array.npy                        # Overview: metadata + summary stats (+ small preview)
npeek array.npy -m                     # Fast header-only metadata (zero payload load)
npeek array.npy -s                     # Detailed stats, norms, skew/kurtosis, percentiles
npeek archive.npz                      # Compact summary table of all keys & compression
npeek archive.npz -k "layer*" -s       # Filter keys by glob pattern and show stats
npeek matrix.npy --slice "0:8, :4" --table
npeek img.npy --heatmap --cmap plasma  # Terminal heatmap / truecolor RGB preview
npeek dist.npy --hist 24 --log-hist    # Log-scale Unicode histogram
npeek feats.npy --check --strict       # Data quality checks (exit 2 on warnings/errors)
npeek a.npy --diff b.npy --rtol 1e-4   # Compare two arrays or .npz archives
npeek table.npy --csv > out.csv        # Export (optionally sliced) 1D/2D array to CSV
npeek array.npy --json                 # Structured JSON output
```

> **Tip:** Passing multiple files inspects each in sequence (e.g. `npeek a.npy b.npy -m`). `--diff` expects a single positional file plus `--diff FILE2`.

## CLI Reference

### Positional Arguments & General

| Option | Description |
| --- | --- |
| `FILE [FILE ...]` | One or more `.npy` or `.npz` files to inspect (detected by extension or magic/ZIP signature). |
| `-V`, `--version` | Print `npeek` version and exit. |
| `-h`, `--help` | Show CLI help and examples. |

### Inspection Modes

| Option | Default | Description |
| --- | --- | --- |
| `-m`, `--meta` | off | Metadata / header only (fast, zero payload load). |
| `-s`, `--stats` | off | Detailed statistics (percentiles, median, MAD, IQR, var, norms, skew, kurtosis). |
| `-d`, `--data` | off | Print array data preview (shown automatically in default mode for ≤120 elements, ≤2D, non-structured). |
| `--full` | off | Disable truncation for data, tables, axis stats, and element queries. |
| `--table` | off | Render 1D/2D array (or 2D slice) as an aligned table. |
| `-H [BINS]`, `--hist [BINS]` | `20` | Show histogram with `BINS` bins (supports numeric, bool, and complex magnitude). |
| `--log-hist` | off | Use log scale (`log1p`) for histogram bar widths. |
| `--spark` | off | Show compact one-line sparkline (bucket-averaged, with `[min .. max]` range). |
| `--heatmap` | off | Render 2D heatmap or truecolor RGB/RGBA preview (uses half-block chars in color Unicode mode). |
| `-u [N]`, `--unique [N]` | `20` | Show top `N` unique values, counts, percentages, and distribution bars. |
| `--check` | off | Run data-quality diagnostics (see [Quality Checks](#data-quality-checks)). |
| `--strict` | off | Exit with code `2` if `--check` reports any warning or error. |
| `--axis AXIS` | none | Show per-slice min/max/mean/std/zeros/NaN table reduced along `AXIS` (supports negative axis). |
| `--show-all` | off | For multi-key `.npz` archives, inspect every array instead of showing the summary table. |

### `.npz` Archive Options

| Option | Description |
| --- | --- |
| `-k PATTERN`, `--key PATTERN` | Select key(s) by exact name or glob pattern (`fnmatchcase`). Repeatable. |
| `--exclude PATTERN` | Exclude key(s) matching glob pattern. Repeatable. |
| `-l`, `--keys-only` | Print only matching `.npz` key names, one per line. |
| `--sort {name,size,compressed,shape,ndim,dtype}` | Sort `.npz` entries by the chosen field. |
| `--reverse` | Reverse sort order of `.npz` entries. |

*Note: CSV/TSV export on a `.npz` requires selecting a single key with `-k`.*

### Slicing & Element Queries

| Option | Default | Description |
| --- | --- | --- |
| `--slice SPEC` | none | NumPy-style slice view, e.g. `"0:5, :3"`, `"5, :, :"`, `"..., -1"`. See [Slicing Syntax](#slicing-syntax). |
| `--head N` | none | First `N` elements along axis `0`. |
| `--tail N` | none | Last `N` elements along axis `0`. |
| `--flat` | off | Flatten array to 1D before slicing/viewing/stats. |
| `--find-nan` | off | List indices and values of `NaN` (float/complex) or `NaT` (datetime/timedelta) elements. |
| `--find-inf` | off | List indices and values of `+/-Inf` elements (float/complex). |
| `--where EXPR` | none | Find elements matching a boolean expression on `x`. See [`--where` Syntax](#where-expression-syntax). |
| `--limit N` | `25` | Max rows/items for element queries, axis stats, `--table`, and `--diff` top diffs. |
| `--max-cols N` | `12` | Max columns shown in `--table` mode. |

Transforms are applied in order: `--flat` → `--slice` → `--head` → `--tail`.

### Comparison (`--diff`)

| Option | Default | Description |
| --- | --- | --- |
| `--diff FILE2` | none | Compare input `FILE` against `FILE2`. Exits `1` if not `allclose` (or `.npz` key sets differ). |
| `--rtol FLOAT` | `1e-5` | Relative tolerance for `allclose`. |
| `--atol FLOAT` | `1e-8` | Absolute tolerance for `allclose`. |
| `--equal-nan` | off | Treat `NaN`s in the same positions as equal. |

Supported pairs:

- `.npy` vs `.npy`
- `.npz` vs `.npz` (filter keys with `-k`; pass `-v` to print full diff details for differing keys)
- `.npz` vs `.npy` or `.npy` vs `.npz` (requires exactly one `-k` key)

Numeric diffs report shape/dtype match, exact equality, `allclose`, differing counts/percentages (exact and `>tol`), NaN/Inf mismatches, `max |diff|`, `mean |diff|`, RMSE, max relative diff, cosine similarity, Pearson `r`, and top-K largest absolute differences.

### Statistics & Loading

| Option | Default | Description |
| --- | --- | --- |
| `--percentiles LIST` | `1,5,10,25,50,75,90,95,99` | Comma-separated percentiles in `[0, 100]` for `-s` mode. |
| `--exact` | off | Disable sampling on large arrays (and size caps for 2D dead-row/col & duplicate checks). |
| `--sample-threshold N` | `5,000,000` | Element count above which stats/unique/hist/checks sample deterministically. |
| `--sample-size N` | `500,000` | Number of evenly spaced elements sampled when above `--sample-threshold`. |
| `--allow-pickle` | off | Allow loading pickled object arrays (**unsafe on untrusted files**). |
| `--mmap` / `--no-mmap` | auto | Force or disable memory-mapping for standalone `.npy` files (mutually exclusive). |
| `--mmap-threshold MB` | `64` | Auto-mmap standalone `.npy` files at or above `N` MiB. |

### Formatting & Export

| Option | Default | Description |
| --- | --- | --- |
| `-p N`, `--precision N` | `6` | Decimal precision for stats, tables, exports, and values. |
| `--sci` | off | Format floats in scientific notation. |
| `--no-suppress` | off | Do not suppress small floating values in data previews. |
| `--edgeitems N` | `3` | Edge items shown per dimension when data preview is truncated. |
| `--threshold N` | `200` | Total element count triggering data preview truncation. |
| `--no-index` | off | Hide row/column indices in `--table` mode. |
| `--cmap NAME` | `viridis` | Colormap for `--heatmap`: `viridis`, `plasma`, `coolwarm`, or `gray`. |
| `--hm-width N` | terminal width | Max character width for `--heatmap` (clamped to `[8, 120]`). |
| `--hm-height N` | `24` | Max terminal rows for `--heatmap` (packs 2 pixels/row in truecolor Unicode mode). |
| `--bytes MODE` | `auto` | Byte formatting: `auto` / `binary` (KiB/MiB), `decimal` (KB/MB), or `raw` (bytes). |
| `--width N` | auto | Override detected terminal width (min `40`). |
| `--color MODE` | `auto` | ANSI color mode: `auto` (respects TTY and `NO_COLOR`), `always`, or `never`. |
| `--no-unicode` | off | Use pure ASCII instead of Unicode box/block characters. |
| `-q`, `--quiet` | off | Suppress decorative file header banners. |
| `-v`, `--verbose` | off | Show extra metadata (strides, flags, CRC32, header length, data offset, raw descr, timestamps; detailed diffs in `.npz` diff). |
| `--json` | off | Output structured JSON (disables ANSI colors; `NaN`/`Inf` serialize as `null`). |
| `--csv` | off | Export 1D/2D array view as CSV to stdout (higher-D arrays are reshaped to `(shape[0], -1)`). |
| `--tsv` | off | Export 1D/2D array view as TSV to stdout. |

## Slicing Syntax

`--slice` parses NumPy-style indexing expressions safely with Python's `ast` module (no `eval`). Optional outer brackets `[...]` are allowed.

**Supported tokens:** positive/negative integers, slices (`start:stop:step`), ellipsis (`...`), `None` / `newaxis`, and integer fancy-index lists (e.g. `[0, 2]`).

```bash
# 3D array of shape (N, W, H) -> 2D slice
npeek arr.npy --slice "5"              # arr[5]        -> (W, H)
npeek arr.npy --slice "5, :, :"        # arr[5, :, :]  -> (W, H)
npeek arr.npy --slice "-1, :, :"       # last slice    -> (W, H)
npeek arr.npy --slice ":, 10, :"       # cross-section -> (N, H)
npeek arr.npy --slice ":, :, 20"       # cross-section -> (N, W)

# General N-D array -> 2D slice
npeek arr.npy --slice "0, 2, :, :"     # 4D -> (W, H)
npeek arr.npy --slice "0, 2, ..."      # same using ellipsis
npeek arr.npy --slice "5, 0:16, ::2"   # sub-sliced 2D view

# Combined with views or exports
npeek bundle.npz -k frames --slice "5, :, :" --heatmap
npeek arr.npy --slice "5, :, :" --table
npeek arr.npy --slice "5, :, :" --csv > frame5.csv
```

*Note: omitting `--slice` on a 3D+ array with `--heatmap` or `--table` defaults to viewing slice `[0, ..., 0, :, :]`.*

## `--where` Expression Syntax

`--where` evaluates boolean conditions safely via AST walking (no arbitrary Python execution).

- **Variables & constants:** `x` (the array view), `nan`, `inf`, `pi`, `e`
- **Functions:** `abs`, `isnan`, `isinf`, `isfinite`, `sign`, `log`, `log10`, `sqrt`, `sin`, `cos`, `real`, `imag`
- **Operators:** arithmetic (`+`, `-`, `*`, `/`, `//`, `%`, `**`), bitwise (`&`, `|`, `^`, `~`), boolean (`and`, `or`, `not`), comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`, including chained like `-1 <= x <= 2`)

```bash
npeek preds.npy --where "isnan(x) or abs(x) > 10" --limit 25
npeek weights.npy --where "0 < abs(x) < 1e-6"
npeek scores.npy --where "isfinite(x) and log10(abs(x)) > 2"
```

## Supported Array Types

| Kind | Dtypes | Summary / Detailed Stats |
| --- | --- | --- |
| Float | `float16`, `float32`, `float64`, ... | Full numeric stats (computed in `float64`), NaN/`+inf`/`-inf`/subnormal counts, integer-valued float check |
| Integer | `int8`–`int64`, `uint8`–`uint64` | Full numeric stats, exact 64-bit min/max, dtype min/max bounds |
| Boolean | `bool` | `True`/`False` counts, ratios, sparsity |
| Complex | `complex64`, `complex128` | NaN/Inf/zero counts; numeric stats on magnitude `\|z\|` (plus `Re(z)` and `Im(z)` with `-s`) |
| String | `U*`, `S*` | Empty count, min/max/mean length, sample strings |
| Datetime / Timedelta | `M*`, `m*` | Unit, `NaT`/valid counts, min, max, span |
| Structured | record dtypes | Field table (name, dtype, offset, itemsize) and per-field stats |
| Object | `object` (requires `--allow-pickle`) | `None` count, Python type counts, sample `repr`s |

## Data Quality Checks

`--check` emits findings tagged `ERR`, `WARN`, `INFO`, or `OK`:

- **Errors (`ERR`):** `nan`, `inf`, `no_finite` (all values non-finite)
- **Warnings (`WARN`):** `empty`, `all_zero`, `constant`, `fp16_near_overflow`, `outliers_z5` (`|x - mean| > 5 * std`), `dead_cols`, `dead_rows` (constant or all-NaN on 2D arrays), `all_true`, `all_false`, `nat`
- **Info (`INFO`):** `very_sparse` (≥90% zeros), `subnormal`, `int_valued_float`, `all_negative`, `unit_interval` (`(0, 1]`), `duplicate_rows` (2D arrays up to 20,000 rows), `empty_strings`, `non_contiguous`, `unaligned`
- **Clean (`OK`):** `clean` (no anomalies detected)

Structured arrays run checks per field (prefixed with `<field>.`). With `--strict`, any `ERR` or `WARN` returns exit code `2`.

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success (no errors; `--diff` arrays are `allclose`; `--check --strict` had no warnings/errors). |
| `1` | Runtime/input error (missing file, directory, unrecognized format, bad expression/flag, missing key), or `--diff` found differences / mismatched `.npz` key sets. |
| `2` | `--check --strict` reported one or more `WARN` or `ERR` findings. |

## Performance & Large Files

- **Header-only mode (`-m`)** uses pure stdlib parsing with zero payload reads or decompression — instant even on multi-GB `.npy` and `.npz` files.
- **Auto-mmap (`.npy`)** automatically memory-maps standalone `.npy` files ≥ `64 MiB` (configurable via `--mmap-threshold`, `--mmap`, `--no-mmap`).
- **Deterministic sampling** kicks in above `5,000,000` elements (evenly spaced `500,000`-element sample) for stats, unique counts, histograms, and quality checks. Pass `--exact` to scan every element.
- **`.npz` slicing note:** `read_npz_headers` skips payloads and `-k` never decompresses unselected keys, but NumPy's `NpzFile` does **not** support partial reads or mmap inside a zip member — so `npeek archive.npz -k images --slice 0:1` still decompresses/loads the full `images` array before slicing. For frequent random slicing on huge single arrays, prefer uncompressed `.npy` (mmap-friendly).

## Python API

All public symbols are exported from `npeek` (numpy-backed helpers are imported lazily so header inspection stays lightweight):

- **Header inspection (pure stdlib):** `NPY_MAGIC`, `NpyHeaderInfo`, `is_npy_file`, `is_npz_file`, `read_npy_header`, `read_npy_file_header`, `read_npz_headers`
- **Parsing & expressions:** `parse_percentiles`, `parse_slice_spec`, `eval_where_expr`
- **Analysis & diffs:** `compute_array_stats`, `compute_unique`, `compute_quality_checks`, `compute_axis_stats`, `compare_arrays`

```python
from pathlib import Path
import numpy as np
from npeek import (
    read_npy_file_header,
    read_npz_headers,
    compute_array_stats,
    compute_axis_stats,
    compute_unique,
    compute_quality_checks,
    compare_arrays,
    parse_slice_spec,
    eval_where_expr,
)

# Pure-stdlib header inspection (zero payload load)
header = read_npy_file_header(Path("array.npy"))
print(header.shape, header.dtype_str, header.nbytes)

# Statistics, axis breakdowns, quality checks, and diffs
arr = np.load("array.npy")
stats = compute_array_stats(arr, percentiles=(5, 50, 95))
axis_stats = compute_axis_stats(arr, axis=0)
unique = compute_unique(arr, top_n=10)
findings = compute_quality_checks(arr)
diff = compare_arrays(arr, arr + 1e-6, rtol=1e-5)

# Safe slicing and conditional filtering
view = arr[parse_slice_spec("0:5, :3")]
mask = eval_where_expr(arr, "isnan(x) or abs(x) > 5")
```

## Development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
```

## Releasing

1. Bump `__version__` in `src/npeek/__init__.py` and commit to `main`.
2. Tag and push:

```bash
git tag v1.0.1
git push origin v1.0.1
```

GitHub Actions runs `Lint & Format` and `Unit Tests` in parallel, then `Build & Validate` (verifies tag matches `__version__`, builds wheel/sdist, runs `twine check --strict`), publishes to PyPI via Trusted Publishing (OIDC), and creates a GitHub Release with attached artifacts.

## License

[MIT](LICENSE)
