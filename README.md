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

Inspect metadata and headers (zero payload load), compression ratios, summary and detailed statistics, percentiles, per-axis breakdowns, Unicode histograms, sparklines, truecolor terminal heatmaps/RGB previews, unique value distributions, data-quality checks, conditional element lookups, CSV/TSV/JSON exports, and diffs across arrays and archives.

## Installation

```bash
pip install npeek
```

Or with `uv`:

```bash
uv tool install npeek
```

From a local checkout:

```bash
pip install -e ".[dev]"
```

Requires Python `>=3.10` and `numpy>=1.24`.

## Usage

You can invoke `npeek` directly or via `python -m npeek`:

```bash
npeek array.npy                        # Overview: metadata + stats (+ small preview)
npeek array.npy -m                     # Fast header-only metadata (zero payload load)
npeek array.npy -s                     # Detailed stats, norms, skew/kurtosis, percentiles
npeek array.npy -s --percentiles 0,5,50,95,99,100
npeek archive.npz                      # Compact summary table of all keys & compression
npeek archive.npz -k "layer*" -s       # Filter keys by glob pattern and show stats
npeek archive.npz --keys-only          # Print archive key names (one per line)
npeek matrix.npy --slice "0:8, :4" --table
npeek data.npy --head 10 --data        # First 10 rows along axis 0
npeek data.npy --axis 0                # Per-column min/max/mean/std/zeros/nan table
npeek dist.npy --hist 24 --log-hist    # Log-scale Unicode histogram
npeek series.npy --spark               # Compact one-line sparkline
npeek img.npy --heatmap --cmap plasma  # Terminal heatmap / truecolor RGB preview
npeek labels.npy --unique 15           # Top 15 unique values & distribution bars
npeek feats.npy --check --strict       # Data quality diagnostics (exit 2 on issues)
npeek arr.npy --where "isnan(x) or abs(x) > 5" --limit 20
npeek a.npy --diff b.npy --rtol 1e-4   # Compare two arrays or .npz archives
npeek table.npy --csv > out.csv        # Export (optionally sliced) 1D/2D array to CSV
npeek array.npy --json                 # Structured JSON output
```

Run `npeek --help` for the full list of options.

## Python API

```python
from pathlib import Path
import numpy as np
from npeek import (
    read_npy_file_header,
    read_npz_headers,
    compute_array_stats,
    compute_quality_checks,
    compare_arrays,
)

# Pure-stdlib header inspection (no array payload load)
header = read_npy_file_header(Path("array.npy"))
print(header.shape, header.dtype_str)

# Statistics, quality checks, and diffs
arr = np.load("array.npy")
stats = compute_array_stats(arr)
findings = compute_quality_checks(arr)
diff = compare_arrays(arr, arr + 1e-6, rtol=1e-5)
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
git tag v1.0.0
git push origin v1.0.0
```

GitHub Actions verifies the tag matches `__version__`, runs lint/tests/build checks, publishes to PyPI via Trusted Publishing (OIDC), and creates a GitHub Release with attached artifacts.

## License

[MIT](LICENSE)
