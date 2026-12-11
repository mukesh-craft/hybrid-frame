# HybridFrame

<p align="center">
  <img src="https://img.shields.io/badge/version-0.4.0-informational.svg" alt="Version 0.4.0">
  <img src="https://img.shields.io/pypi/pyversions/hybrid-frame.svg" alt="Python versions">
  <img src="https://img.shields.io/pypi/l/hybrid-frame.svg" alt="License">
</p>

<p align="center">
  <strong>One DataFrame API — pandas ergonomics, Rust kernels, DuckDB scale</strong>
</p>

<p align="center">
  HybridFrame wraps pandas-style operations with a cost-based engine selector:
  hot paths run in parallel Rust kernels (<code>hybrid_frame._core</code>),
  large or lazy work runs in DuckDB, and results materialize back to pandas
  (Arrow-backed by default) or PyTorch.ready data. No copies between worlds,
  no configuration — pick the operation, HybridFrame picks the engine.
</p>

---

## Demo Video

A short general overview of what HybridFrame is and how it works:

![HybridFrame overview video](video/hybridframe-demo.mp4)

*If the player above does not render, [download the MP4](video/hybridframe-demo.mp4). Storyboard and re-render instructions: [`video/README.md`](video/README.md).*

## Quick Start

```python
from hybrid_frame import HybridFrame
import pandas as pd

df = pd.DataFrame({
    "name": ["Alice", "Bob", "Charlie", "Diana", "Eve"],
    "age": [25, 30, 35, 28, 32],
    "salary": [50000, 60000, 70000, 55000, 65000],
    "dept": ["Engineering", "Marketing", "Engineering", "Sales", "Marketing"],
})

hf = HybridFrame.from_pandas(df)

# Chained operations — routed to the best engine per step
result = (
    hf.filter("age > 28")
      .sort_values("salary", ascending=False)
      .select(["name", "salary", "dept"])
)

# Materialize for ML
X, y = result.to_ml_ready("salary")

# Or write it out — through the native Rust Parquet writer
result.write_parquet("out.parquet")
```

## Installation

```bash
pip install hybrid-frame
```

Optional extras:

```bash
pip install hybrid-frame[memory-guard]   # OOM protection with psutil
pip install hybrid-frame[ml]             # scikit-learn for ML export
pip install hybrid-frame[all]            # everything
```

Building from source (Rust extension via maturin):

```bash
pip install maturin
maturin build --release   # wheels carry hybrid_frame._core
```

Without the Rust extension, HybridFrame falls back to pure-Python/pandas
paths with identical semantics — slower, but correct.

Requirements: Python ≥ 3.9, `pandas>=2,<3`, `duckdb>=1.3,<2`,
`numpy>=1.22,<3`, `pyarrow>=14,<23`.

## What's new in 0.4.0 (unreleased)

The 0.4.0 line turns HybridFrame from a router into an engine:

- **Native Rust Parquet writer** — `to_parquet` writes through a Rust kernel
  (no pyarrow writer dependency on the hot path) for a broad gated subset:
  codecs (none/snappy/gzip/zstd/brotli/LZ4), dictionary encoding, column
  statistics, Hive `partition_cols`, and `schema=` casts. Types covered
  include booleans, all integer widths (plain, pandas-masked, and Arrow),
  floats incl. float16, strings (plain + dictionary), binary, timestamps
  (s/ms/us/ns, tz-aware), date/timedelta/period, decimals, structs
  (incl. dictionary-encoded string leaves), and lists nested up to five
  levels — all dual-reader verified (pyarrow + fastparquet) against
  pyarrow-written references, with `ARROW:schema` and index preservation
  (named, datetime, timedelta, period, MultiIndex).
- **Wider Rust kernel coverage** — parallel groupby/clip/fillna/cum-scans/
  argsort/rolling/ewm/resample, hash joins (incl. ordered outer), native
  chain fusion (filter → groupby → top-k), and native writers for
  CSV/JSON/HTML/Excel/HDF/Stata(117)/ORC/SQL.
- **Parity fixes** — merge outer/inner matching for masked-int keys, key
  dtype promotion and sorted outer order; `resample()` and
  `resample(level=...)` now return proper DatetimeIndex results like pandas.
- **Anneal formal-verification pipeline (CI)** — Google's Anneal verifier
  runs in CI against the engine-selector `decide` function (capture and
  spec preflight pass; the Lean proof is in progress — see
  [`docs/ANNEAL.md`](docs/ANNEAL.md)). Rust gates: `-D warnings` builds +
  clippy clean, 600+ regression tests.
- **Security hardening** — SQL filter depth guards (no stack overflow on
  adversarial expressions), opt-in `filter(strict=True)` whitelist mode,
  pickle URL guards, validated setters, OOM-risk warning on large
  materializations.

### 0.4.0 notes

- Dependency floors: `duckdb>=1.3`, `pyarrow>=14` (required),
  `pandas>=2` — see the changelog for details.
- `to_pandas()` materializes Arrow-backed dtypes by default
  (`arrow_dtype=False` restores classic numpy/object dtypes).
- `sql()` registers the frame as the literal table name `self`.
- `resample()` aggregations return a DatetimeIndex with freq/tz,
  like pandas.

## Performance

Indicative local medians (Apple Silicon, Dec 2026; reproduce with
`python benchmarks/bench.py`):

| Operation (1M rows) | Pandas | HybridFrame |
|---|---|---|
| `clip` | 7.2 ms | **3.7 ms** |
| `cumsum` | 13.7 ms | **3.1 ms** |
| Parallel groupby section | 30.4 ms | **15.9 ms** |

Routing policy (see [`OPTIMIZATION_PLAN.md`](OPTIMIZATION_PLAN.md) and the
current-state matrix in [`OWN_ENGINE.md`](OWN_ENGINE.md)):

- **Rust kernels** win on pandas-resident bulk work (elementwise, scans,
  groupby, joins, resample) once data is large enough to amortize threading.
- **DuckDB** wins on lazy/out-of-core work (large files, chained SQL-style
  analytics) via its relational engine and spill-to-disk execution.
- **Pandas** stays best for tiny metadata-ish ops (`head`, `select`,
  `rename`), which HybridFrame keeps in-engine below per-op size thresholds.

## Features

### Core operations

```python
hf.filter("age > 25")                       # SQL-style filter expressions
hf.filter(["age > 25", "salary > 60000"])   # (strict=True for a whitelist grammar)
hf.select(["name", "age"])
hf.sort_values(["dept", "salary"], ascending=[True, False])
hf.head(10); hf.tail(10); hf.limit(100)
```

### Aggregations

```python
hf.groupby_agg(["dept"], {"salary": "sum"})
hf.groupby_agg(["dept"], {"salary": ["sum", "mean", "max"]})
# sum, mean, min, max, count, nunique, std, var, median, first, last, ...
```

### Joins & set operations

```python
hf1.join(hf2, on="id")                       # inner (merge-compatible)
hf1.join(hf2, on=["id", "date"], how="left")
hf1.merge(hf2, on="id", how="outer")         # pandas merge semantics
hf1.union(hf2)                               # UNION ALL
hf1.union(hf2, all=False)                    # UNION (distinct)
hf1.intersect(hf2); hf1.except_(hf2)
```

### Cleaning & feature engineering

```python
hf.fillna(0); hf.dropna(subset=["age"])
hf.replace({"old": "new"}); hf.clip(lower=0, upper=100)
hf.assign(salary_k=lambda df: df["salary"] / 1000)
hf.one_hot_encode(["dept"])
hf.cumsum(); hf.cumprod(); hf.diff()
```

### Time series

```python
hf.resample("D").mean()                      # DatetimeIndex result, like pandas
hf.resample("D", level="ts").sum()           # MultiIndex datetime level
hf.resample("ME", on="ts").sum()             # on= a datetime column
hf.time_series_impute("ffill", datetime_col="date")
```

### SQL passthrough

```python
result = hf.sql("""
    SELECT dept, COUNT(*) AS n, AVG(salary) AS avg_salary
    FROM self
    WHERE age > 25
    GROUP BY dept
    HAVING COUNT(*) > 1
""")
```

### File I/O (native Rust writers where gated)

```python
hf = HybridFrame.from_parquet("data.parquet")
hf.write_parquet("out.parquet", compression="zstd")   # Rust writer, Hive partitions supported
hf.write_csv("out.csv", index=False)
hf.to_pickle("out.pkl"); hf.to_json("out.json"); hf.to_excel("out.xlsx")
```

Delegated subsets (e.g. complex columns in Parquet, Stata KMP,
`to_gbq`) fall back to pandas/pyarrow with identical behavior — the
current-state matrix in [`OWN_ENGINE.md`](OWN_ENGINE.md) lists exactly
what runs where.

### Streaming & ML export

```python
for chunk in hf.fetch_chunked(batch_size=10000):
    process(chunk)

dataloader = hf.to_torch_dataloader(target_column="salary", batch_size=32)
X, y = hf.to_ml_ready("salary")
```

## Engine selection

HybridFrame routes per operation and data size — no manual engine choice:

| Workload | Engine | Why |
|---|---|---|
| Bulk columnar ops (clip, cumsum, groupby, join, resample) | Rust kernels | Parallel, GIL-released, fused chains |
| Large / lazy / file-resident analytics | DuckDB | Out-of-core, spill-to-disk, SQL planning |
| Tiny metadata ops (head, select, rename) | Pandas (in-place) | Zero transition cost |
| Materialization to pandas | Arrow | Zero-copy-ish ArrowDtype path |

Pending-plan fusion: chains like filter → groupby → sort → limit on large
pandas-resident frames execute as a single fused Rust pass
(`native_chain_groupby`) instead of step-by-step materializations.

## Memory management

```python
HybridFrame.set_max_memory_gb(4.0)   # validated; data chunking beyond it
hf.to_pandas(force=True)             # bypass the OOM-risk guard
hf.memory_usage(deep=True)           # native accounting incl. Arrow buffers
```

## Thread safety

DuckDB access goes through a bounded connection pool:

```python
import threading

def process_chunk(chunk):
    hf = HybridFrame.from_pandas(chunk)
    return hf.filter("value > 0").to_pandas()

threads = [threading.Thread(target=process_chunk, args=(c,)) for c in chunks]
[t.start() for t in threads]; [t.join() for t in threads]
```

Rust thread count is tunable: `HybridFrame.set_pandas_threads(4)`
(`0` = all cores, `1` = single-threaded).

## Development

```bash
pip install maturin
RUSTFLAGS="-D warnings" maturin build --release --interpreter python3.9
cargo clippy --release -- -D warnings
python -m pytest -q    # 600+ tests incl. dual-reader Parquet parity suite
```

Formal verification of the engine selector runs in CI via Anneal
(`.github/workflows/anneal.yml`, manual/weekly) — see
[`docs/ANNEAL.md`](docs/ANNEAL.md) for status and scope limits.

## License

Apache License 2.0 — see [LICENSE](LICENSE).

## Author

**mukesh** — [GitHub](https://github.com/mukesh-craft)