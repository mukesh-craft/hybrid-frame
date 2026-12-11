# HybridFrame

<p align="center">
  <a href="https://github.com/mukesh-craft/hybrid-frame/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/mukesh-craft/hybrid-frame/ci.yml?branch=checkpoint%2Fhybrid-frame-0.4.0-dev" alt="Build status"></a>
  <a href="https://pypi.org/project/hybrid-frame/"><img src="https://img.shields.io/badge/version-0.4.0-informational.svg" alt="Version 0.4.0 (development)"></a>
  <img src="https://img.shields.io/pypi/pyversions/hybrid-frame.svg" alt="Python versions">
  <img src="https://img.shields.io/pypi/l/hybrid-frame.svg" alt="License">
  <a href="https://colab.research.google/github/mukesh-craft/hybrid-frame/blob/checkpoint/hybrid-frame-0.4.0-dev/examples/quickstart.ipynb"><img src="https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
</p>

<p align="center">
  <strong>One DataFrame API — pandas ergonomics, Rust kernels, DuckDB scale</strong>
</p>

<p align="center">
  HybridFrame wraps pandas-style operations with a cost-based engine selector:
  hot paths run in parallel Rust kernels (<code>hybrid_frame._core</code>),
  large or lazy work runs in DuckDB, and results materialize back to pandas
  (Arrow-backed by default) or ML-ready arrays. No copies between worlds,
  no configuration — pick the operation, HybridFrame picks the engine.
</p>

> **Try it now:** [![Open in Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google/github/mukesh-craft/hybrid-frame/blob/checkpoint/hybrid-frame-0.4.0-dev/examples/quickstart.ipynb) — or browse the [quickstart notebook](examples/quickstart.ipynb) right here on GitHub.

## Table of Contents

- [Quick Start](#quick-start)
- [Installation](#installation)
- [Demo Video](#demo-video)
- [What's New in 0.4.0](#whats-new-in-040)
- [Performance](#performance)
- [API Reference](#api-reference)
  - [Create & Ingest](#create--ingest)
  - [Materialize & Export](#materialize--export)
  - [Filter, Select & Sort](#filter-select--sort)
  - [Aggregations](#aggregations)
  - [Transformations](#transformations)
  - [Joins & Reshape](#joins--reshape)
  - [Windows & Time Series](#windows--time-series)
  - [Indexing](#indexing)
  - [SQL Passthrough](#sql-passthrough)
  - [ML & Streaming Export](#ml--streaming-export)
- [Engine Selection](#engine-selection)
- [Memory Management](#memory-management)
- [Thread Safety](#thread-safety)
- [Development](#development)
- [License](#license)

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

print(result.to_pandas())
#       name  salary         dept
# 2  Charlie   70000  Engineering
# 4      Eve   65000    Marketing
# 1      Bob   60000    Marketing

# Materialize for ML
X, y = result.to_ml_ready("salary")
print(X.shape, y.shape)          # (3, 2) (3,)
print(y[:3].tolist())            # [70000, 65000, 60000]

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
`numpy>=1.22,<3`, `pyarrow>=14,<23` (required).

## Demo Video

A short general overview of what HybridFrame is and how it works:

https://github.com/user-attachments/assets/3790b78f-424f-48ee-95dd-ae1353fb7641

## What's New in 0.4.0

The 0.4.0 line turns HybridFrame from a router into an engine:

- **Native Rust Parquet writer** — `to_parquet` writes through a Rust kernel
  (no pyarrow writer dependency on the hot path): codecs
  (none/snappy/gzip/zstd/brotli/LZ4), dictionary encoding, column
  statistics, Hive `partition_cols`, and `schema=` casts. Types covered
  include booleans, all integer widths (plain, pandas-masked, and Arrow),
  floats incl. float16, strings (plain + dictionary), binary, timestamps
  (s/ms/us/ns, tz-aware), date/timedelta/period, decimals, structs
  (incl. dictionary-encoded string leaves), and deeply nested lists —
  all dual-reader verified (pyarrow + fastparquet) against pyarrow-written
  references, with `ARROW:schema` and index preservation (named, datetime,
  timedelta, period, MultiIndex).
- **Wider Rust kernel coverage** — parallel groupby/clip/fillna/scans/
  argsort/rolling/ewm/resample, hash joins (incl. ordered outer), native
  chain fusion (filter → groupby → top-k), and native writers for
  CSV/JSON/HTML/Excel/HDF/Stata(117)/ORC/SQL.
- **Parity fixes** — merge outer/inner matching for masked-int keys, key
  dtype promotion and sorted outer order; `resample()` and
  `resample(level=...)` return proper DatetimeIndex results like pandas.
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
- `resample()` aggregations return a DatetimeIndex with freq/tz, like pandas.

## Performance

Indicative local medians (Apple Silicon, Dec 2026; reproduce with
`python benchmarks/bench.py`):

| Operation (1M rows) | Pandas | HybridFrame |
|---|---|---|
| `clip` (numeric-only, copy included both sides) | 9.81 ms | **3.23 ms** |
| `cumsum` (numeric-only, copy included both sides) | 7.63 ms | **2.68 ms** |
| Parallel groupby sum | 31.8 ms | **17.8 ms** |

Routing policy (see [`OPTIMIZATION_PLAN.md`](OPTIMIZATION_PLAN.md) and the
current-state matrix in [`OWN_ENGINE.md`](OWN_ENGINE.md)):

- **Rust kernels** win on pandas-resident bulk work (elementwise, scans,
  groupby, joins, resample) once data is large enough to amortize threading.
- **DuckDB** wins on lazy/out-of-core work (large files, chained SQL-style
  analytics) via its relational engine and spill-to-disk execution.
- **Pandas** stays best for tiny metadata-ish ops (`head`, `select`,
  `rename`), which HybridFrame keeps in-engine below per-op size thresholds.

## API Reference

All 209 public pandas DataFrame names are present on `HybridFrame`.
Signatures below are verified against the 0.4.0 source. HybridFrame operations mutate and return the frame itself (chainable builder style, unlike pandas functional style) — capture results (e.g. result = hf.filter(...)) instead of reusing a mutated frame, and each example rebuilds hf from df where needed. Examples assume
`hf` from the [Quick Start](#quick-start) — run them in order, or in the
[Colab notebook](examples/quickstart.ipynb).

### Create & Ingest

<details>
<summary><code>HybridFrame.from_pandas(df, copy=True)</code> — wrap an existing DataFrame</summary>

**Signature:** `from_pandas(df: pd.DataFrame, copy: bool = True, connection=None) -> HybridFrame`

- `df` — source DataFrame (any pandas-backed frame).
- `copy` — deep-copy the input (default). `False` shares memory zero-copy.
- `connection` — optional DuckDB connection to reuse.

**Returns:** `HybridFrame`

```python
hf = HybridFrame.from_pandas(df)                 # copied, safe to mutate
hf_zero_copy = HybridFrame.from_pandas(df, copy=False)
```

</details>

<details>
<summary><code>HybridFrame.from_csv(path)</code> — stream a CSV lazily</summary>

**Signature:** `from_csv(file_path: str | Path, **csv_kwargs) -> HybridFrame`

Streams via DuckDB without loading the file into RAM. CSV kwargs are
allowlist-validated (they become part of a generated `read_csv` call).
File paths are passed as bound parameters, so quotes in paths are safe.

```python
df.to_csv("data.csv", index=False)
hf_csv = HybridFrame.from_csv("data.csv")
hf_csv.filter("age > 1").head(2).to_pandas()
```

</details>

<details>
<summary><code>HybridFrame.from_parquet(path)</code> — stream Parquet lazily</summary>

**Signature:** `from_parquet(file_path: str | Path, **pq_kwargs) -> HybridFrame`

Lazy DuckDB relation over the file — filtering/grouping push down, and
only the columns you materialize are read.

```python
hf_pq = HybridFrame.from_parquet("out.parquet")
hf_pq.groupby_agg(["dept"], {"salary": "sum"}).to_pandas()
```

</details>

### Materialize & Export

<details>
<summary><code>to_pandas()</code> — materialize to a pandas DataFrame</summary>

**Signature:** `to_pandas(force: bool = False, copy: bool = True, arrow_dtype: bool = True) -> pd.DataFrame`

- `arrow_dtype=True` (default) — Arrow-backed dtypes: faster, ~4× less memory on large frames.
- `arrow_dtype=False` — classic numpy/object dtypes (maximum compatibility).
- `force=True` — bypass the OOM-risk guard on large materializations.

```python
pdf = hf.to_pandas()
print(pdf.dtypes)   # age int64[pyarrow], salary double[pyarrow], ...
classic = hf.to_pandas(arrow_dtype=False)
```

</details>

<details>
<summary><code>write_parquet(path, compression=...)</code> — native Rust Parquet writer</summary>

**Signature:** `write_parquet(path: str | Path, **kwargs) -> None`

Writes through the Rust kernel for the gated type subset (codecs:
snappy/gzip/zstd/brotli/LZ4/none, dictionary encoding, Hive
`partition_cols`, `schema=` casts); everything else delegates to
pyarrow with identical behavior.

```python
hf.write_parquet("out.parquet", compression="zstd")
back = HybridFrame.from_parquet("out.parquet")
print(back.shape)   # (5, 4)
```

</details>

<details>
<summary><code>to_csv(path, index=False)</code> — pandas-identical CSV output</summary>

**Signature:** `to_csv(path_or_buf=None, **kwargs)` — pandas-style kwargs.

The pandas-resident subset (single-char separator, `QUOTE_MINIMAL`,
UTF-8) writes through a native Rust formatter, byte-identical to pandas.

```python
hf.to_csv("out.csv", index=False)
```

</details>

<details>
<summary><code>fetch_chunked(batch_size=8192)</code> — stream bounded batches</summary>

**Signature:** `fetch_chunked(batch_size: int = 8192, use_arrow: bool = False)` — iterator of `HybridFrame` chunks.

```python
total = sum(len(chunk) for chunk in hf.fetch_chunked(batch_size=2))
print(total)   # 5
```

</details>

### Filter, Select & Sort

<details>
<summary><code>filter(condition, strict=False)</code> — filter rows by a SQL condition</summary>

**Signature:** `filter(condition: str | list[str], strict: bool = False) -> HybridFrame`

- `condition` — SQL boolean expression (list entries are ANDed).
- `strict=True` — restricted whitelist grammar only (comparisons,
  `IS NULL`, `IN`, `BETWEEN`, `AND/OR/NOT` over columns and literals —
  no subqueries). **Default mode accepts full SQL expressions: only pass trusted input.**

```python
hf.filter("age > 28").head(2).to_pandas()
hf.filter(["age > 25", "salary > 60000"])          # ANDed
hf.filter("age > 28", strict=True)                # whitelist grammar
```

</details>

<details>
<summary><code>select(columns)</code> — project columns and expressions</summary>

**Signature:** `select(columns: str | Sequence[str]) -> HybridFrame`

Plain column names select those columns. Other strings parse as
projection expressions needing an `AS` alias (arithmetic `*`, `ABS(...)`,
`CASE WHEN ...` supported; division is not).

```python
hf.head(3).select(["name", "salary * 2 AS double_salary"]).to_pandas()
#   name  double_salary
# 0  Alice       100000
# 1    Bob       120000
# 2  Charlie      140000
```

</details>

<details>
<summary><code>project(exprs)</code> — computed columns as a dict</summary>

**Signature:** `project(exprs) -> HybridFrame` — `{alias: expression}` dict or list of expression strings (plain columns allowed).

```python
hf.head(2).project({"salary_k": "salary * 2"}).to_pandas()
```

</details>

<details>
<summary><code>query(expr)</code> — pandas query syntax</summary>

**Signature:** `query(expr, **kwargs) -> HybridFrame`

Pandas `query` grammar (distinct from `filter`'s SQL condition, which uses `>`/`AND` SQL operators).

```python
hf.query("age > 28").head(2).to_pandas()
```

</details>

<details>
<summary><code>sort_values(by, ascending=True)</code> — sort by one or more columns</summary>

**Signature:** `sort_values(by: str | list[str], ascending: bool | Sequence[bool] = True) -> HybridFrame`

```python
hf.sort_values("salary", ascending=False).head(3).to_pandas()
hf.sort_values(["dept", "salary"], ascending=[True, False]).head(3).to_pandas()
```

</details>

<details>
<summary><code>head(n=5)</code> / <code>tail(n=5)</code> / <code>limit(n)</code> — first/last/n rows</summary>

**Signatures:** `head(n: int = 5)`, `tail(n: int = 5)`, `limit(n: int)` — all return `HybridFrame`.

```python
hf.head(2).to_pandas()["name"].tolist()    # ['Alice', 'Bob']
hf.tail(2).to_pandas()["name"].tolist()    # ['Diana', 'Eve']
hf.limit(1).to_pandas()["name"].tolist()   # ['Alice']
```

</details>

### Aggregations

<details>
<summary><code>groupby_agg(by, agg_dict)</code> — grouped aggregation</summary>

**Signature:** `groupby_agg(by: Sequence[str], agg_dict: Dict[str, Any]) -> HybridFrame`

Values can be one agg (`"sum"`) or a list (`["sum", "mean"]`); supported
aggs include sum, mean, min, max, count, nunique, std, var, median,
first, last.

```python
HybridFrame.from_pandas(df).groupby_agg(["dept"], {"salary": "sum"}).to_pandas()
HybridFrame.from_pandas(df).groupby_agg(["dept"], {"salary": ["sum", "mean"]}).to_pandas()
#           dept  salary_sum  salary_mean
# 0  Engineering      120000      60000.0
# 1    Marketing      125000      62500.0
# 2        Sales       55000      55000.0
```

</details>

<details>
<summary><code>groupby(by)</code> — pandas-style groupby object</summary>

**Signature:** `groupby(by, **kwargs)` — returns a groupby helper supporting `.mean()`, `.sum()`, `.agg(...)`, etc. (null groups kept — SQL semantics).

```python
hf.groupby("dept").mean().to_pandas()
#           dept  age_mean  salary_mean
# 0  Engineering      30.0      60000.0
# 1    Marketing      31.0      62500.0
# 2        Sales      28.0      55000.0
```

</details>

<details>
<summary><code>sum()</code> · <code>mean()</code> · <code>median()</code> · <code>std()</code> · <code>var()</code> · <code>min()</code> · <code>max()</code> · <code>count()</code> — reductions</summary>

**Signature (pattern):** `sum(axis=0, numeric_only=None, **kwargs) -> pd.Series` — same pattern for the others; `quantile(q=0.5, axis=0, **kwargs)` included below.

```python
hf.sum(numeric_only=True)       # age 150, salary 300000
hf.mean(numeric_only=True)      # age 30.0, salary 60000.0
hf.quantile(0.75, numeric_only=True)   # age 32.0, salary 65000.0
```

</details>

<details>
<summary><code>value_counts(column)</code> — counts per value</summary>

**Signature:** `value_counts(column: str, normalize: bool = False, sort: bool = True, ascending: bool = False, dropna: bool = True) -> pd.Series`

```python
hf.value_counts("dept")
# dept
# Engineering    2
# Marketing      2
# Sales          1
# Name: cnt, dtype: int64[pyarrow]
```

</details>

<details>
<summary><code>nunique()</code> — distinct counts per column</summary>

**Signature:** `nunique() -> pd.Series`

```python
hf.nunique().to_dict()   # {'name': 5, 'age': 5, 'salary': 5, 'dept': 3}
```

</details>

<details>
<summary><code>describe()</code> — summary statistics</summary>

**Signature:** `describe(**kwargs) -> pd.DataFrame` — pandas-shaped output (count/mean/std/min/quartiles/max per numeric column).

```python
print(hf.describe())
```

</details>

<details>
<summary><code>corr(method="pearson")</code> — correlation matrix</summary>

**Signature:** `corr(method: str = "pearson", min_periods: int = 1, numeric_only: bool = False, **kwargs)` — also `cov`, `corrwith`, and rank correlations (`"spearman"`, `"kendall"` via `corr(method=...)`).

```python
round(float(hf.corr(numeric_only=True).loc["age", "salary"]), 3)   # 0.997
```

</details>

### Transformations

<details>
<summary><code>assign(**kwargs)</code> — add computed columns</summary>

**Signature:** `assign(**kwargs) -> HybridFrame` — values may be scalars, lists, Series, or callables taking the frame.

```python
hf.assign(salary_k=lambda d: d["salary"] / 1000).head(2).to_pandas()
#   name  age  salary         dept  salary_k
# 0  Alice   25   50000  Engineering      50.0
# 1    Bob   30   60000    Marketing      60.0
```

</details>

<details>
<summary><code>rename(columns)</code> / <code>drop(columns)</code> — projection-level column ops</summary>

**Signatures:** `rename(columns: dict) -> HybridFrame`, `drop(columns: str | list[str]) -> HybridFrame`

```python
hf.rename(columns={"name": "employee"}).drop(columns=["age"]).head(2).to_pandas()
```

</details>

<details>
<summary><code>fillna(value)</code> / <code>dropna(subset=...)</code> — handle missing values</summary>

**Signatures:** `fillna(value) -> HybridFrame` (scalar or per-column dict), `dropna(axis=0, how="any", subset=None) -> HybridFrame`

```python
import numpy as np
gaps = HybridFrame.from_pandas(pd.DataFrame({"a": [1.0, np.nan, 100.0]}), copy=False)
gaps.fillna(0).clip(upper=50).to_pandas()   # a: 1.0, 0.0, 50.0
```

</details>

<details>
<summary><code>clip(lower, upper)</code> — clamp values to a range</summary>

**Signature:** `clip(lower: float | dict | None = None, upper: float | dict | None = None) -> HybridFrame`

```python
hf = HybridFrame.from_pandas(df)
hf.clip(upper={"salary": 60000}).head(3).to_pandas()
```

</details>

<details>
<summary><code>astype(dtype)</code> — cast columns</summary>

**Signature:** `astype(dtype: str | dict[str, str]) -> HybridFrame` — DuckDB-validated cast targets on the relation route, pandas `astype` otherwise.

```python
hf = HybridFrame.from_pandas(df)
hf.head(2).astype({"age": "float64"}).to_pandas()   # age becomes 25.0, 30.0
```

</details>

<details>
<summary><code>replace(mapping)</code> — value replacement</summary>

**Signature:** `replace(to_replace: dict) -> HybridFrame`

```python
hf = HybridFrame.from_pandas(df)
hf.head(3).replace({"Engineering": "Eng"}).to_pandas()["dept"].tolist()
# ['Eng', 'Marketing', 'Eng']
```

</details>

<details>
<summary><code>one_hot_encode(columns)</code> — dummy encoding for ML</summary>

**Signature:** `one_hot_encode(columns: Sequence[str], drop_first: bool = False, dtype=np.int64) -> HybridFrame`

```python
hf.head(3).one_hot_encode(["dept"]).to_pandas()
#   name  age  salary  dept_Engineering  dept_Marketing
# 0  Alice   25   50000                 1               0
# 1    Bob   30   60000                 0               1
# 2  Charlie   35   70000                 1               0
```

</details>

### Joins & Reshape

<details>
<summary><code>join(other, on, how="inner")</code> — relational join</summary>

**Signature:** `join(other: HybridFrame, on: str | list[str], how: str = "inner", outer_sort: bool = False) -> HybridFrame`

Join types are validated (`inner/left/right/full/cross`); keys are
coalesced like pandas. Hash joins run in the DuckDB/Rust kernels.

```python
lookup = HybridFrame.from_pandas(
    pd.DataFrame({"dept": ["Engineering", "Marketing"], "bonus": [1.0, 2.0]}), copy=False)
hf.head(3).join(lookup, on="dept").to_pandas()
```

</details>

<details>
<summary><code>merge(other, on=..., how="inner")</code> — pandas merge semantics</summary>

**Signature:** `merge(other, on=None, how="inner", left_on=None, right_on=None, **kwargs) -> HybridFrame`

```python
left = HybridFrame.from_pandas(pd.DataFrame({"id": [1, 2], "v": [10, 20]}), copy=False)
right = HybridFrame.from_pandas(pd.DataFrame({"id": [2, 3], "w": [200, 300]}), copy=False)
left.merge(right, on="id", how="outer").to_pandas()
#    id     v      w
# 0   1  10.0    NaN
# 1   2  20.0  200.0
# 2   3   NaN  300.0
```

</details>

<details>
<summary><code>union(other, all=False)</code> · <code>intersect(other)</code> · <code>except_(other)</code> — set operations</summary>

**Signatures:** `union(other, all: bool = False)`, `intersect(other, all: bool = False)`, `except_(other, all: bool = False)` — all return `HybridFrame`. Default is distinct (`UNION`); `all=True` keeps duplicates (`UNION ALL`).

```python
a = HybridFrame.from_pandas(pd.DataFrame({"a": [1, 2]}), copy=False)
b = HybridFrame.from_pandas(pd.DataFrame({"a": [2, 3]}), copy=False)
a.union(b, all=True).to_pandas()["a"].tolist()   # [1, 2, 2, 3] (order not guaranteed)
a.intersect(b).to_pandas()["a"].tolist()          # [2]
a.except_(b).to_pandas()["a"].tolist()            # [1]
```

</details>

<details>
<summary><code>melt(id_vars)</code> / <code>pivot_table(index, columns, values)</code> — reshape</summary>

**Signatures:** `melt(id_vars=None, value_vars=None, var_name=None, value_name="value", ...) -> HybridFrame`, `pivot_table(index=None, columns=None, values=None, aggfunc="mean", ...) -> HybridFrame` (`pivot(...)` also available).

```python
wide = HybridFrame.from_pandas(pd.DataFrame({"id": [1, 2], "x": [10, 20], "y": [30, 40]}), copy=False)
wide.melt(id_vars=["id"]).to_pandas()
```

</details>

### Windows & Time Series

<details>
<summary><code>cumsum(order_by=None)</code> · <code>cumprod()</code> · <code>diff()</code> · <code>shift()</code> — cumulative/shift ops</summary>

**Signatures:** `cumsum(order_by: str | None = None)`, `cumprod(order_by=None)`, `diff(order_by=None)`, `shift(periods=1, fill_value=None)` — all return `HybridFrame`. Numeric columns only. On lazy (DuckDB-resident) frames, pass `order_by` to define the cumulative order.

```python
vals = HybridFrame.from_pandas(pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]}), copy=False)
vals.cumsum().to_pandas()["v"].tolist()   # [1.0, 3.0, 6.0, 10.0]
vals.diff().to_pandas()["v"].tolist()     # [nan, 1.0, 1.0, 1.0]
```

</details>

<details>
<summary><code>rolling(window)</code> · <code>expanding()</code> · <code>ewm(...)</code> — window objects</summary>

**Signatures:** `rolling(window, min_periods=None, center=False, ...) -> _RollingWindow`, `expanding(min_periods=1, ...) -> _ExpandingWindow`, `ewm(com=None, span=None, halflife=None, alpha=None, adjust=True, ..., times=None) -> _EwmWindow` — chain `.mean()/.sum()/.std()/...` to get a new frame.

```python
vals.rolling(3).mean().to_pandas()["v"].tolist()   # [nan, nan, 2.0, 3.0]
vals.ewm(span=2).mean().to_pandas()["v"].tolist()  # [1.0, 1.75, 2.615..., 3.55]
```

</details>

<details>
<summary><code>resample(rule, on=None, level=None)</code> — time-based resampling</summary>

**Signature:** `resample(rule, on=None, level=None, axis=0, **kwargs) -> _Resampler` — chain aggregations like `.sum()`, `.mean()`. Results carry a DatetimeIndex like pandas (fixed, variable, and weekly rules native; `level=` selects a MultiIndex datetime level).

```python
idx = pd.date_range("2024-01-01", periods=5, freq="D")
ts = HybridFrame.from_pandas(pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=idx), copy=False)
ts.resample("2D").sum().to_pandas()
#                 v
# 2024-01-01  3.0
# 2024-01-03  7.0
# 2024-01-05  5.0
```

</details>

<details>
<summary><code>time_series_impute(method, datetime_col=None)</code> — forward/backward fill</summary>

**Signature:** `time_series_impute(method: str = "ffill", datetime_col: str | None = None) -> HybridFrame`

```python
gaps = HybridFrame.from_pandas(
    pd.DataFrame({"d": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
                  "v": [1.0, float("nan"), 3.0]}), copy=False)
gaps.time_series_impute("ffill", datetime_col="d").to_pandas()["v"].tolist()  # [1.0, 1.0, 3.0]
```

</details>

### Indexing

<details>
<summary><code>df["col"]</code> · <code>loc</code> · <code>iloc</code> · <code>at</code> / <code>iat</code> — pandas-style access</summary>

Column access returns a pandas Series; `loc`/`iloc` selection returns pandas objects like pandas; `at`/`iat` scalar access works for get and set.

```python
hf = HybridFrame.from_pandas(df)
hf["name"].head(2).tolist()        # ['Alice', 'Bob']
hf.loc[1, "name"]                  # 'Bob'
hf.iloc[1:3]["name"].tolist()      # ['Bob', 'Charlie']
hf.loc[1, "age"] = 31              # scalar setitem on the pandas-resident frame
```

</details>

### SQL Passthrough

<details>
<summary><code>sql(query)</code> — trusted SQL against this frame as <code>self</code></summary>

**Signature:** `sql(query: str) -> HybridFrame`

Runs DuckDB SQL with this frame registered as the literal table `self`.
**Trusted input only — the query is executed as-is.** For untrusted
predicates prefer `filter(..., strict=True)`.

```python
hf = HybridFrame.from_pandas(df)
hf.sql("""
    SELECT dept, COUNT(*) AS n
    FROM self
    WHERE age > 25
    GROUP BY dept
    HAVING COUNT(*) > 1
""").to_pandas()
#          dept  n
# 0  Marketing  2
```

</details>

### ML & Streaming Export

<details>
<summary><code>to_ml_ready(target)</code> · <code>to_arrow_reader()</code> · <code>to_torch_dataloader()</code> · <code>memory_usage()</code></summary>

**Signatures:**
- `to_ml_ready(target_column: str, force: bool = False) -> (pd.DataFrame, pd.Series)`
- `to_arrow_reader(batch_size: int = 8192)` — pyarrow `RecordBatchReader`
- `to_torch_dataloader(target_column: str, batch_size: int = 32, shuffle: bool = False, **kwargs)` — requires PyTorch; streams `(X, y)` tensor batches
- `memory_usage(deep: bool = False, index: bool = True) -> pd.Series` — per-column accounting incl. Arrow buffers

```python
hf = HybridFrame.from_pandas(df)
X, y = hf.to_ml_ready("salary")                       # X (5, 3), y (5,)
rows = sum(b.num_rows for b in hf.to_arrow_reader(batch_size=2))
print(rows)                                            # 5
print(hf.memory_usage(deep=True).to_dict())            # {'Index': 128, 'name': 308, ...}
```

</details>

## Engine Selection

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

## Memory Management

```python
HybridFrame.set_max_memory_gb(4.0)   # validated; data chunking beyond it
hf.to_pandas(force=True)             # bypass the OOM-risk guard
hf.memory_usage(deep=True)           # native accounting incl. Arrow buffers
```

## Thread Safety

DuckDB access goes through a bounded connection pool:

```python
import threading

chunks = [df.iloc[i:i + 2] for i in range(0, len(df), 2)]

def process_chunk(chunk):
    hf = HybridFrame.from_pandas(chunk)
    return hf.filter("age > 0").to_pandas()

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