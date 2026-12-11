# Benchmarks

Measured timings for HybridFrame vs pandas/DuckDB on this machine.
All numbers below are **medians** of repeated runs (see Methodology);
re-run them yourself with the commands at the bottom — absolute times
will differ on your hardware, ratios should be broadly similar.

## Environment (Dec 2026)

| | |
|---|---|
| Machine | Apple M5 (arm64), macOS |
| Python | 3.9.6 |
| pandas / duckdb / pyarrow | 2.3.3 / 1.4.5 / 21.0.0 |
| HybridFrame | 0.4.0 (checkpoint/hybrid-frame-0.4.0-dev branch) with Rust extension built `--release` |

## `bench.py` @ 1M rows (median of 7)

Command: `python3 benchmarks/bench.py 1000000`

| Operation | Median |
|---|---|
| pandas `head(5)` | 0.012 ms |
| HybridFrame (pandas source) `head(5)` | 0.040 ms |
| pandas `groupby("dept")["salary"].sum()` | 31.59 ms |
| HybridFrame (pandas source) `groupby_agg → to_pandas` | 24.36 ms |
| pandas filter `age > 30` | 17.85 ms |
| HybridFrame (pandas source) `filter → to_pandas` | 38.00 ms |
| HybridFrame `_to_duckdb` only (registration) | 0.82 ms |
| HybridFrame (parquet source) `head(5)` | 3.51 ms |
| HybridFrame (parquet source) `to_pandas` (full) | 50.53 ms |
| HybridFrame (parquet source) `groupby_agg → to_pandas` | 9.60 ms |
| HybridFrame (parquet source) `filter → to_pandas` | 48.71 ms |
| DuckDB relation `.df()` (object materialization) | 147.16 ms |
| DuckDB relation ArrowDtype `to_pandas` | 48.78 ms |
| `hf.dtypes` (cached schema metadata) | 0.010 ms |

Pandas-engine parallel kernels (threshold raised so groupby/sort stay
in-engine). Caution: in `bench.py` the HybridFrame clip/cumsum lambdas
copy the whole mixed frame *inside* the timer while the pandas lambdas
measure a numeric view without copying — those two rows are not
like-for-like; use the symmetric scoped table below for clip/cumsum:

| Operation (1M rows) | pandas | HybridFrame | |
|---|---|---|---|
| `clip` (mixed frame copy incl.) | 13.26 ms | 36.95 ms | copy-dominated, see scoped table |
| `cumsum` (mixed frame copy incl.) | 11.69 ms | 36.62 ms | copy-dominated, see scoped table |
| `sort_values("salary")` | 212.48 ms | **17.79 ms** | parallel argsort |
| `groupby sum` | 31.79 ms | **17.85 ms** | parallel hash-sharded |

## Scoped measurements (median of 5; 3 for Parquet write)

Same 1M-row mixed frame unless noted. HybridFrame numbers include
`from_pandas(df.copy())` inside the timed region.

| Operation | pandas | HybridFrame | Notes |
|---|---|---|---|
| Chain: filter → sort desc → head(10) | 175.6 ms | **56.4 ms** | pending-plan stepwise flush (heavier than the fused groupby chain) |
| `clip` numeric-only (2 cols, copy inside timing for both) | 9.81 ms | **3.23 ms** | parallel elementwise kernel |
| `cumsum` numeric-only (2 cols, copy inside timing for both) | 7.63 ms | **2.68 ms** | blocked parallel scan |
| `clip` mixed frame (copy inside timing for both) | 30.86 ms | 37.16 ms | string-column wrap/copy overhead dominates the kernel on mixed frames |
| `cumsum` mixed frame (copy inside timing for both) | 28.00 ms | 37.97 ms | same overhead caveat |
| Parquet write (mixed frame, default codec) | 165.2 ms (9.26 MB, pyarrow) | 241.6 ms (12.4 MB, Rust writer) | Rust writer is **slower and larger** here despite the real Snappy compressor (hash-table match search); it is a coverage/dependency win, not a speed win |

## How to read these numbers

- **Where HybridFrame wins:** parallel kernels on bulk pandas-resident
  work (sort, groupby, clip, cumsum at scale), DuckDB-resident work from
  Parquet (groupby 9.6 ms, no registration), and multi-op chains.
- **Where pandas wins:** tiny/metadata operations (`head` at 0.012 ms —
  HybridFrame keeps those in-engine below per-op thresholds), and
  single-column small ops where threading overhead dominates.
- **Where it depends:** filter-from-pandas pays the DuckDB registration
  + materialization round trip at 1M rows (37.7 ms vs pandas 17.1 ms);
  from Parquet the same filter is 49.5 ms including scan + Arrow
  materialization. The fused pending-plan chain (filter → groupby →
  sort → head) avoids stepwise materialization entirely — see
  `native_chain_bench.py`.
- Sort tie order is unspecified (integer keys with ties may order
  differently between engines, as with pandas' own unstable sorts).

## Historical reference points (not re-measured above)

- Dec 2026 external audit (1M rows): parallel groupby section improved
  from 41.9–43.2 ms to 15.9 ms between the audit snapshot and the
  kernel work landing (2.7×); quiet-machine clip/cumsum reruns at 1M×2
  numeric cols: HybridFrame 3.7/3.1 ms vs pandas 7.2/13.7 ms.
- `OWN_ENGINE.md` prototype (Arrow-resident, conversion excluded):
  native Rust chain 1.70 ms vs pandas 6.86 ms vs DuckDB single-SQL
  3.67 ms @100k for filter → groupby-mean → top-5. Caveat: starts from
  in-memory Arrow buffers; from-file end-to-end adds scan cost shared
  by all engines.

## Reproduce

```bash
python3 benchmarks/bench.py              # sizes 1k / 100k / 1M
python3 benchmarks/bench.py 1000000      # just 1M
python3 benchmarks/native_chain_bench.py # fused chain vs stepwise
```

Methodology: `bench.py` warmups once, then reports the median of 7
`perf_counter` runs per operation. Scoped tables above use median of
5 (3 for Parquet writes) with a warmup call. Run on a quiet machine —
concurrent builds distort medians noticeably.