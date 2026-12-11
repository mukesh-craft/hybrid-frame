# Own Engine Possibilities — beyond routing between Pandas and DuckDB

## Current state (0.4.0 development, Dec 2026)

Status snapshot at `branch `checkpoint/hybrid-frame-0.4.0-dev`` — see the historical log below for how
each piece landed. The package version is 0.4.0 (unreleased); 0.3.3 was
the previous release line. 644 regression tests pass.

| Area | Where it runs today |
|---|---|
| Bulk columnar ops (clip/fillna/abs/round/diff, cum-scans, shift, rank, rolling, ewm, resample, groupby, argsort) | Rust kernels (`hybrid_frame._core`), pandas-resident frames |
| Chained filter -> groupby -> top-k | Fused Rust `native_chain_groupby` (pending-plan layer) |
| Joins (inner/left/right/full, multi-key, decimal, asof) | Rust hash joins; ordered outer sorted by kernel |
| Parquet write | Rust writer: codecs (none/snappy/gzip/zstd/brotli/LZ4), dictionary encoding, statistics, structs, binary, float16, nested lists to 39 levels (level packing widens at depths 16 and 32), Hive partitions, `schema=` casts, index preservation. Outside the gate: pyarrow (identical behavior) |
| Other writers (CSV/JSON/HTML/Excel/HDF/Stata-117/ORC/SQL/pickle-of-frame) | Rust kernels (pickle payload is stdlib pickle of the underlying frame) |
| Plots | Rust statistical kernels feeding matplotlib artists (pie/kde `by=` broken upstream in pandas) |
| xarray export | Direct builder; grids over 8M cells delegate |
| Large/lazy analytics | DuckDB relational engine; spill thresholds tuned by measurement |
| Stata KMP, `to_gbq`, fastparquet-engine writes, remote pickle URLs | Delegated/blocked upstream (documented below) |
| Formal verification | Anneal CI on the selector `decide` unit (capture + preflight pass; Lean proof in progress — see `docs/ANNEAL.md`) |

## Why routing has a ceiling

The selector picks the better of two engines per operation, but every
engine *transition* pays registration + conversion (measured ~1–2ms per
100k rows each way), and every materialization pays format conversion.
On chained workloads those taxes are 30–50% of total time. Neither engine
can be beaten at its own specialty by routing alone: warm DuckDB has zero
registration cost, pandas has zero conversion cost.

## Options considered

### A. Own Rust Arrow-native engine (incremental) — recommended

Execute operations directly on Arrow buffers (the format HybridFrame
already materializes by default) with fused, parallel Rust kernels:

- **No registration/conversion tax**: inputs are the Arrow buffers the
  data already lives in; outputs stay Arrow until the final pandas
  materialization (which is itself the fast ArrowDtype path).
- **Fusion**: a chain (filter → groupby → sort → limit) runs as one
  parallel pass with hash-sharded aggregation — no intermediate
  materializations (pandas) and no SQL parse/plan overhead (DuckDB).
- **Streaming source**: pyarrow dataset scanners / DuckDB Arrow readers
  can feed record batches through the same kernels with partial-aggregate
  merging, avoiding pandas materialization entirely for file sources.

Prototype measured @100k (filter → groupby-mean → top-5):

| Engine | Time |
|---|---|
| **Native Rust chain (prototype)** | **1.70ms** |
| Pandas chain | 6.86ms |
| DuckDB single-SQL + Arrow | 3.67ms |
| HybridFrame router chain | 4.48ms |
| Polars lazy / eager | 4.88ms / 4.55ms |

Caveat: native figure starts from Arrow-resident in-memory data (buffer
extraction included; the one-time object→Arrow conversion is excluded).
From-file end-to-end adds the Arrow scan cost shared by all engines.

Existing building blocks already in `hybrid_frame._core`: parallel
groupby (Arrow + object keys), clip/fillna/abs/round/diff elementwise
kernels, blocked parallel scans, parallel argsort, numeric packing, and
now `native_chain_groupby`. Remaining to build for a full own engine:
general expression predicates, joins (hash join with parallel build/probe
is the hard part), window functions, type coercion rules
(dates/decimals/structs), memory limits/spilling, and a lazy plan layer.
That is a multi-month effort to reach DuckDB/Polars parity — hence
incremental: grow kernel coverage op-by-op behind the selector, so each
landed kernel immediately replaces a routed path.

### B. Embed Polars as a third engine

Mature Rust lazy engine, measured 4.55–4.88ms on the chain above (slower
than DuckDB SQL here). Pros: streaming, out-of-core, no engine code to
maintain. Cons: ~40MB dependency, a second full engine to keep in sync
semantically (nulls, dtypes, ordering), and it doesn't beat DuckDB on
SQL-style analytics. Useful mainly as a pandas replacement for very
large in-memory work.

### C. DataFusion

Rust SQL engine via python bindings. Essentially DuckDB's job with a
heavier stack; no measured advantage expected for this workload class.

### D. Keep routing only (status quo ante)

Ceiling = best-of-two minus transition taxes. Already beats or ties both
on most single ops at 100k (see OPTIMIZATION_PLAN.md), but chained
pipelines and Arrow-resident workloads leave the fusion win on the table.

## Recommendation

Pursue **A incrementally**: keep the selector, but progressively move
execution into native Rust kernels operating on Arrow buffers, starting
with the highest-value fused patterns (filter+groupby+sort/limit chains,
groupby on Arrow keys — done, ML tensor packing — done). Revisit B only
if out-of-core streaming becomes a primary requirement.

Prototype: `benchmarks/native_chain_bench.py`
(`hybrid_frame._core.native_chain_groupby`).
## Native coverage landed (incremental own-engine path)

Rust kernels in `hybrid_frame._core` now cover, over Arrow buffers:
filter masks (comparisons via pandas-route eval + parallel LIKE),
groupby (Arrow/object/factorized numeric keys, hash-sharded),
sort+limit (parallel argsort), joins (hash join, inner/left, 1-2
string keys, NULLs never match), distinct counting, elementwise
clip/fillna/abs/round/diff, parallel cum* scans, ML numeric packing.
Measured @100k: native join 5.0ms vs pandas merge 13.8ms / DuckDB warm
7.7ms; native LIKE filter 1.2ms vs pandas contains 10.4ms / DuckDB
warm 4.7ms; native chain 1.7ms vs DuckDB SQL 3.7ms / pandas 6.9ms.
Remaining for full parity: general expressions (arithmetic/case),
window functions beyond cum*, multi-key joins >2, right/full joins
in native path, datetime/decimal type rules, out-of-core spill.

## Coverage matrix (own engine vs routed engines)

| Task family | Native Rust | Pandas route | DuckDB route |
|---|---|---|---|
| Filter (comparisons/IN/BETWEEN/IS NULL/LIKE) | ✅ mask kernels | ✅ bypass eval | ✅ |
| GroupBy (1-2 keys, reducible aggs) | ✅ Arrow/object/factorized | ✅ <100k | ✅ ≥100k |
| Sort + limit/head | ✅ parallel argsort | ✅ | ✅ top-K |
| Join (inner/left, ≤2 keys) | ✅ Arrow string keys | — | ✅ all key types / right/full |
| Distinct count (nunique) | ✅ all-string frames | ✅ mixed | ✅ |
| Clip/fillna/abs/round/diff/cum* | ✅ parallel kernels | ✅ fallback | ✅ window (≥1M rows) |
| Replace | ✅ string + numeric kernels | ✅ fallback | ✅ CASE |
| Distinct rows / isna / dropna / between | ✅ via kernels/filters | ✅ | ✅ |
| ML export (packing, torch) | ✅ Rust packer | ✅ | ✅ Arrow source |
| Reshape (pivot/melt/explode) | — | ✅ | — |
| apply_row_logic (arbitrary lambdas) | — (inherently Python) | ✅ | — |
| Time-series impute | via cum-window kernels | ✅ <1M | ✅ ≥1M |
| SQL passthrough / sample / describe | — | — | ✅ |
| CSV/Parquet IO | via Arrow scan | ✅ | ✅ |

## Memory safety model

- Connection pool: bounded queue (16), refcounted leases (never
  double-leased), borrowed/user connections never pooled, health check
  on untracked releases, close_all drains + clears refcounts.
- Caches are bounded: filter AST cache (512, cleared on overflow),
  ArrowDtype cache (256, cleared on overflow), schema/shape caches are
  single-entry per frame keyed by relation identity.
- Engine transitions drop the inactive representation (one copy of the
  data at a time); streaming/chunked paths materialize in bounded batches.
- Rust kernels: zero-copy buffer reads (validated shape/contiguity),
  owned output buffers, rayon pool (configurable, rebuilt on demand).
- Verified: RSS flat over 300 create/filter/groupby/copy/close cycles
  (95.8MB → 97.5MB first-cycle warmup only, then stable), pool/refcount
  state returns to zero between cycles.

Update: hash join generalized to any key count and all join types
(inner/left/right/full, NULL keys never match); filter bypass grammar
extended with arithmetic operands (int-division falls back to DuckDB).
Measured @100k: native join 5.0ms vs pandas merge 13.8ms / DuckDB warm
7.7ms; arithmetic filter stays pandas-resident (no transition tax).

Numeric-key hash joins (all types) and filter functions
(ABS/LENGTH/UPPER/LOWER, DATE/TIMESTAMP literals, arithmetic
operands) landed behind the selector. Measured @100k: native numeric
join 2.4ms vs pandas merge 2.5ms / DuckDB warm 2.3ms (net of harness
copy ~1.4ms, beats both). Remaining: CASE expressions, rolling
windows, >2-key mixed-type joins fall back to DuckDB SQL path.

Update: hash join generalized to mixed string/numeric/datetime keys
(any count, all join types); filter grammar extended with arithmetic
operands, ABS/LENGTH/UPPER/LOWER functions, DATE/TIMESTAMP literals,
and CASE WHEN expressions; rolling_mean/rolling_sum added with
parallel prefix-scan kernels (pandas semantics: NaN-skipping,
min_periods on non-NaN count, float64 output). Measured @100k:
native mixed join 2.7ms vs pandas merge 6.1ms / DuckDB warm 3.8ms;
rolling mean 1.4ms vs pandas 1.7ms.


Update: general DataFrame API batch landed (reductions, binary/comparison
ops, accessors iloc/loc/at/iat, shift/pct_change/rank, rolling
std/min/max, convert_dtypes, index ops, merge/concat/from_dict/
from_records, groupby() helper, apply/map/query/eval/pipe,
nlargest/nsmallest, cut/dot, IO aliases) — pandas public API coverage
36/209 -> ~120/209 overlapping names, remainder mostly plotting/IO
formats/time-indexed features documented as gaps. Warnings-as-errors
enabled: ruff clean (package), cargo -D warnings clean, pytest run
with Deprecation/Future warnings as errors in CI and locally.

Update: time-series and structural batch landed — ewm_mean/std,
expanding_mean/sum/std, interpolate, resample_mean/sum,
asfreq, tz_localize/tz_convert (DatetimeIndex), at_time/
between_time, stack/unstack, swaplevel/swapaxes/reorder_levels/
droplevel, rename_axis/set_axis, reindex/reindex_like/align,
infer_objects, truncate, xs, select_dtypes, mask, combine,
corrwith, interpolate and accessors (sparse/flags/style/
attrs/info/hist/plot/boxplot delegations). Pandas public API
coverage now ~150/209 overlapping names; remaining: resample
std/min/max variants, ewm var, column-wise tz ops, plotting
backends beyond delegation, exotic IO formats (delegate, optional
deps), metadata attrs propagation across transitions.

Update: resample std/min/max/count/median/first/last, ewm_var,
expanding_var, column-wise tz_localize/tz_convert, and assign_case
(pandas route via filter-grammar eval; DuckDB route via lazy CASE
projection) landed. Decimal keys route to factorized/DuckDB paths
(verified values); native decimal kernels deferred (128-bit scaled
integers need int128 buffers). Remaining: CASE in arbitrary
select expressions, rolling std/min/max native kernels (pandas
route today), spill.

Update: parallel reductions (axis 0 chunked partials + axis 1),
shift/pct_change kernels, and parallel rank landed in Rust;
reductions/shift/pct/rank route to them above measured gates with
pandas fallbacks. Mixed-type hash joins (string+numeric+datetime
keys, all join types) and CASE/arithmetic/function filter grammar
complete the native filter surface.

Update: parallel_binary (arithmetic/comparison, typed same-type loops
with f64 mixed fallback; gated at 2M elements where pandas' SIMD pass
wins on bandwidth) and parallel_rolling2 (sum/mean/std/min/max via
prefix scans + monotonic deques) landed. Rolling std/min now native:
2.1ms/3.0ms vs pandas 5.7ms/6.3ms @100k. Binary ops route to pandas
below the gate by measured economics, native above it.

Update: native EWM (adjust=True mean/var/std via decay-state
recurrence, cols in parallel), expanding (prefix scans), and
resample (sorted fixed-width buckets, empty-bin emission) kernels
landed; measured @100k ewm_mean 1.09ms vs pandas 1.39ms, resample
D mean 1.30ms vs pandas 2.15ms. Decimal keys remain routed
(factorized/DuckDB) by design.

Update: variable-width resample (ME/QE/YE/MS/QS/YS/M/Q/Y/A via
pandas Period boundaries + Rust resample_agg_var; W and multipliers
fall back to pandas) and decimal128 native handling (groupby and
single-key joins over int128 slots) landed. ewm adjust=False stays
pandas-routed: its exact weight initialization could not be matched
by a simple recurrence (empirically contradicted), so correctness
wins over kernel coverage there. Remaining: CASE in arbitrary select
expressions, decimal multi-key joins, spill.

Update: ewm adjust=False landed natively. The recurrence was
derived empirically from pandas effective weights: normalized
weight state W resets to (1-alpha)/alpha after each valid
observation and decays per skipped NaN (ignore_na=False;
unchanged for ignore_na=True); bias variance S updates as
f*(S + wn*(x-y_prev)^2) with f=W/(W+1), wn=1/(W+1), and the
unbiased variance is S/(1-Q) over squared normalized weights Q.
Validated on 960 randomized HybridFrame cases (mean/var/std,
bias both ways, adjust/ignore_na both ways, alpha incl. 1.0)
plus a pre-existing adjust=True alpha=1 NaN-hold bug fix.
Measured @100k adjust=False mean 1.06ms vs pandas 1.38ms.
Decimal multi-key joins landed (hash_join_decimal_multi over
int128 key tuples, all join types incl. full via a join()
FULL-alias normalization fix so "full" now reaches the native
path instead of DuckDB). Remaining: CASE in arbitrary select
expressions, spill.

Update: CASE in arbitrary select/projections landed. Rust
select_mask kernel blends then/else typed buffers in parallel
(serial below 256k rows; same-type zero-copy, int/float
promotion otherwise) behind _operand_value CASE evaluation, so
filter CASE operands, assign_case, and the new projection
surface all share it. select() now accepts projection
expression strings with AS alias (arithmetic, nested CASE,
ABS/LENGTH/UPPER/LOWER) on both pandas-resident (Rust blend)
and DuckDB-resident (validated SQL projection) frames, plus a
project({alias: expr}) helper. Measured @200k: Rust blend
0.16ms vs pandas Series.where path 0.42ms. Remaining: spill.

Update: pandas-style window objects landed - rolling(),
expanding(), ewm() (incl. com conversion and pandas-exact
ValueError validation), and resample() returning chainable
objects whose aggregations return new frames (source
untouched) over the existing Rust flat kernels; center=True,
rolling count/median, var(ddof!=1), expanding min/max/count/
median, and ewm(times=...) use the pandas route on a copy.
add_prefix/add_suffix added. Public pandas names still
missing are now mostly exotic IO (to_sql/to_hdf/to_orc/
to_gbq/to_stata/to_xarray), iterrows/itertuples, asof, and
isetitem. Remaining kernel gap: spill.

Update: generalized Rust rolling kernel (parallel_rolling3)
landed - arbitrary [i-left, i+right] extents cover centered
rolling and expanding-as-extent in one kernel, with count
(pandas masks on window row count, incl. NaNs), var/std at any
ddof via sliding Welford add/remove (exact-zero single-element
windows), monotonic-deque min/max, and sliding sorted-window
median. _RollingWindow and _ExpandingWindow now delegate to
it via the flat ops; flat rolling_var/rolling_count/
rolling_median added. Verified 960/960 randomized kernel
cases vs pandas; measured @100k rolling50 median 21ms vs
pandas 74ms, centered mean 1.52ms vs 1.69ms. Remaining routed
pandas fallbacks: ewm(times=), string/datetime CASE operands,
spill, exotic IO names.

Update: ewm(times=) irregular-spacing mean landed natively
(parallel_ewm_times): per-step decay base^(dt/halflife_td)
with base=1-alpha_param (0.5 for halflife alone), signed dt
(non-monotonic times allowed like pandas), ignore_na via
per-step precomputed decays. adjust=False+times and invalid
halflife/times combinations fall back to pandas so the exact
ValueError/NotImplementedError surface is preserved; var/std
with times keep the pandas route (pandas ignores times
there, using alpha/halflife-as-observations). Verified
1280/1280 randomized kernel cases vs pandas; @100k 1.36ms
vs pandas 1.53ms. Remaining routed: string/datetime CASE
operands, spill, exotic IO names.

Update: string-operand CASE landed in Rust
(select_mask_strings over Arrow offsets/data/validity,
validity follows the chosen side, scalar broadcast sides
supported via explicit provenance from _operand_value /
assign_case). Result Series are built via the
ArrowExtensionArray wrapper (pd.Series(pa_array) cost 7ms
@200k; wrapper path 0.02ms). Measured @200k end-to-end
select CASE 3.09ms vs pandas where+assign 4.22ms.
Remaining routed: datetime CASE operands, ewm var/std with
times (pandas quirk route), spill, exotic IO names.

Update: datetime/timedelta CASE operands landed behind
_rust_case_select over int64-ns buffers via the existing
select_mask kernel (NaT sentinel passes through); tz-aware
operands require matching tz (mixed naive/tz keeps the
pandas object-dtype fallback). Remaining routed: ewm var/std
with times (pandas quirk route), spill, exotic IO names.

Update: out-of-core spill landed for pandas-resident sorts
(Rust external_argsort: chunk-sized runs of order-preserving
key records spilled to temp files, heap k-way merge, NaN/NaT
last both directions, files always cleaned up). Peak
key/index memory is bounded by chunk size plus one record
per run (the returned i64 index array is O(n) by nature).
Routing: _try_spill_sort fires in the pandas branch of
sort_values above _SPILL_SORT_MIN_ROWS (default 1M, env
HYBRIDFRAME_SPILL_SORT_MIN_ROWS; chunk via
HYBRIDFRAME_SPILL_CHUNK_ROWS). DuckDB-resident large sorts
still use DuckDB's own lazy order/spill (its memory_limit
path), which remains the better default when laziness
matters; the Rust spill path covers the pandas-resident
pipeline (thresholds disabled / selector keeping pandas).
Verified 200/200 randomized kernel cases vs pandas
mergesort orderings incl. datetime NaT keys; @1M kernel
190ms at 100k chunks (bounded-memory tradeoff vs 8ms
in-memory parallel argsort). Remaining routed: ewm var/std
with times (pandas quirk route), exotic IO names.

Update: ewm var/std with times= now native (matching
pandas' times-ignoring quirk in the existing parallel_ewm
kernel): alpha comes from alpha/span/com when given, else
exactly 0.5 for a timedelta halflife regardless of magnitude;
times/halflife still validated via the shared helper so
adjust=False, span-only, numeric-halflife, bad-length, and
list-times inputs raise pandas' exact errors through the
fallback. Also fixed ewm(com=..., halflife=..., times=...)
mutual-exclusion (legal in pandas). Verified 630/630
randomized cases vs pandas (excluding the documented
single-valid-then-many-NaN unbiased-var 0-vs-NaN quirk);
@100k var 0.51ms vs pandas 1.02ms. Remaining routed:
exotic IO names (to_sql/to_hdf/to_orc/...), DuckDB-resident
large sorts (DuckDB spill), below-gate small ops.

Update: merge_asof + DataFrame.asof landed on a new Rust
asof_indices kernel (sorted-key binary search per probe row,
groups via factorized codes, backward/forward/nearest with
ties to backward, tolerance, i64 datetime-ns and f64 paths);
invalid inputs (unsorted keys, dtype mismatch, NaT keys)
fall back to pd.merge_asof for exact errors. Also added
items/iterrows/itertuples, notna, transform, set_flags,
rdiv, and first/last reimplemented without the deprecated
pandas calls (index < start+period / > end-period). Public
pandas names still missing: bool, isetitem, to_period,
to_timestamp, to_records, and exotic IO (to_sql/to_hdf/
to_orc/to_gbq/to_stata/to_xarray/to_clipboard).

Update: remaining public pandas names filled - to_period/
to_timestamp (new frames, index conversions), isetitem
(positional, chainable), bool (pandas single-boolean-element
semantics reimplemented without the deprecated call),
to_records, and exotic IO delegations (to_sql/to_hdf/
to_orc/to_gbq/to_stata/to_xarray/to_clipboard following the
existing to_* pattern; missing optional deps raise pandas'
ImportErrors). Public DataFrame name coverage is now
complete vs pandas 2.3 (dir() diff empty). Remaining gaps
are execution-routing ones (below-gate pandas routes,
DuckDB-resident large sorts, median window gate), not API
surface.

Update: rolling/expanding median large-window gates removed.
Sliding median now dispatches by width in Rust: sorted-Vec
memmove for width<=1024, two-heap (max-low/min-high) with
lazy deletion (HashMap counts) above - O(n log w), no gate.
A remove() side-accounting bug with duplicates straddling
the heaps was caught by randomized tests and fixed
(clean tops before deciding the side). Measured @100k:
rolling10000 median 52ms vs pandas 121ms; rolling50 median
21ms vs pandas 73ms; expanding median 20k 9ms vs 17ms.
Remaining routed: DuckDB-resident large sorts (DuckDB's own
lazy spill retained by design), below-gate small ops,
single-obs-NaN var quirk.

Update: string/datetime sort keys now stay in Rust.
_sort_key_views (shared by in-memory parallel argsort and
the spill external sort) converts datetime keys to int64-ns
with a NaT-last flag and string keys (Arrow or object) to
factorized sorted int64 codes with an i64-min missing
sentinel; new parallel_argsort2 comparator treats the
sentinel as last in both directions. Verified vs pandas
mergesort key orderings over randomized trials (incl. NaT/
NA placement asc+desc, mixed keys, 2-row spill chunks);
@200k string sort 11ms vs pandas 21.5ms. DuckDB-resident
large sorts still use DuckDB's lazy order/spill by design.

Update: DuckDB-resident sorts can route through the Rust
external spill sort (key-only materialization -> external
argsort -> chunked materialize + take), gated by
_DUCKDB_SPILL_SORT_MIN_ROWS (env
HYBRIDFRAME_DUCKDB_SPILL_SORT_MIN_ROWS, default 0 =
disabled). Measured end-to-end @200k the DuckDB lazy
order+materialize path is ~3.5x faster (13ms vs 45ms)
because it sorts fused during materialization, so the
Rust spill route is opt-in for bounded-memory guarantees
independent of DuckDB temp pressure rather than default.
Verified vs pandas mergesort orderings (string/datetime/
numeric keys, NaT placement) with 2-row spill chunks;
temp dirs cleaned up.

Update: linear interpolate moved fully into Rust
(parallel_interpolate: position-based interior fills,
leading/trailing constant fills by direction, limit caps
per run side, inside/outside area restriction; columns
in parallel). Integer columns stay on the pandas route
so dtype is preserved; non-linear methods and extra
kwargs delegate to pandas. Verified 1620/1620 randomized
kernel cases vs pandas across all direction/area/limit
combos; @100k 1.47ms vs pandas 10.65ms.

Update: kernel gates re-measured against the HybridFrame
pandas fallback route (subset-assignment overhead included)
and lowered: _PARALLEL_MIN_ELEMENTS/_UNARY 50k->10k,
_PARALLEL_SCAN 250k->50k (new defaults at n=20k: ewm
0.38ms vs 0.75ms before, clip 0.34ms vs 1.08ms). Object-key
groupby and reductions keep explicit 50k floors (measured
slow there). Binary ops: hoisted op dispatch out of
arith/cmp loops, but the kernel still loses to NumPy SIMD
at 1M-16M elements (bytes round-trip); gate raised
2M->16M elements so pandas SIMD handles normal sizes.

Update: binary kernel bytes round-trip eliminated for the
same-type path (parallel_binary_np fills freshly allocated
NumPy arrays in Rust via the Python C API - no PyBytes
copy; op dispatch hoisted out of arith/cmp loops).
Kernel-direct @1M single-col: 0.35ms vs NumPy 0.39ms
(bytes path was 0.84ms); multi-col still loses to NumPy
(per-column pool installs), so routing: single-column
frames engage above 500k elements, multi-column keeps
the 16M gate. Comparison outputs fill uint8 buffers
(tagged bool, astype in Python).

Update: parallel_binary_np refactored to a single pool
install for the fill phase (all output arrays allocated
up front, raw-pointer descriptors carried into the
closure, buffers/arrays owned outside it) plus one
NumPy import per call. Multi-column kernel-direct
@4M elements improved (8 cols 4.94ms bytes -> 2.67ms np;
2 cols 1.06ms vs numpy 0.75ms) but still trails NumPy
SIMD, so the multi-column gate stays at 16M elements;
single-column np path (500k gate) remains the win.

Update: multi-column binary np kernel now uses a flattened
(column, chunk) task schedule under one parallel iterator
(serial chunk fills inside tasks, one NumPy import per
call). Kernel-direct vs NumPy: wins at >=1M elements for
2/4/8/16/32 cols (e.g. 8x500k 1.37 vs 1.52ms, 16x250k
1.38 vs 1.54ms, 2x1M 0.32 vs 0.88ms); parity/slight loss
at 500k elements. Multi-column gate lowered 16M -> 1M
elements accordingly; single-column stays 500k.

Update: skew/kurtosis/sem/any/all reductions moved into the
Rust parallel_reduce kernel (codes 9-13): two-pass centered
moments (accurate for offset data), pandas bias-adjusted
formulas, constant-series 0.0 semantics, axis=0 only with
kwarg guards falling back to pandas. @200k: skew 0.56ms
vs pandas 1.33ms, kurtosis 0.47 vs 1.29ms, sem 0.52 vs
2.18ms. DuckDB-resident sort default intentionally kept
(DuckDB lazy is 5-8x faster end-to-end at 1-2M rows;
Rust spill remains opt-in there).

Update: mode() moved into Rust (parallel_mode:
sort + run-length per column, columns in parallel;
numeric views direct, string/datetime via factorized
sorted codes). axis=1 and dropna=False delegate to
pandas; any unsupported column falls back whole-frame.
Verified vs pandas over randomized mixed-type frames
(incl. NaT/NA placement and tie modes, sorted output);
@200k numeric mode 18ms vs pandas 36ms (sort-bound).

Update: quantile moved into Rust (parallel_quantile:
per-column multi-select via recursive select_nth
narrowing, all five interpolation methods incl.
nearest with ties-to-even; columns in parallel).
axis=1, method='table', and invalid q fall back to
pandas. Verified vs pandas over randomized frames
(all methods x scalar/list q, NaNs, empty);
@200kx4 single-q 1.7ms vs pandas 8.9ms, five-q
2.1ms vs 21ms.

Update: resample median/first/last native in both
resample kernels (modes 6/7/8; median via per-bin sorted
collection, first/last = first/last valid in bin, empty
bins NaN). Also fixed a pre-existing precision bug:
ColSlice::get() returns f32, and resample/groupby/
median/rank/mixed-binary paths cast through it, losing
f64 precision (visible at 1e-7 on random doubles);
added exact get_f64() and switched all f64-semantic
callers (pack-to-f32 and col_to_f32s unchanged).
Verified resample median/first/last vs pandas over
randomized frames (fixed + variable rules); @200k
median 4.96ms vs pandas 5.78ms, first 1.47 vs 2.42ms.

Update: isin moved into Rust (parallel_isin_numeric
bit-set over f64 patterns with -0.0 normalization and
NaN-flag matching; parallel_isin_strings slice-set over
Arrow buffers with null-flag matching). Dict/DataFrame
inputs, datetime columns, and Arrow-string columns with
numeric/None/NA values fall back to pandas (which raises
ArrowTypeError there - preserved). Verified vs pandas
over randomized frames incl. error parity; @200k mixed
frame 13.9ms vs pandas 31ms end-to-end.

Update: describe composed natively from existing Rust
kernels (parallel_reduce count/mean/std/min/max +
parallel_quantile 25/50/75; @200k 4.6ms vs pandas
18ms), and cut moved into Rust (parallel_cut_codes
searchsorted; pandas _nbins_to_bins edge logic and
_format_labels category construction replicated,
verified incl. int-bin padding, constant series,
include_lowest, right=False, labels; @200k cut10
1.3ms vs pandas 6.4ms). Also fixed a pre-existing
f32 lossy-read bug (ColSlice::get) affecting resample/
groupby/median/rank values - exact get_f64 now used
on all f64-semantic paths.

Update: DuckDB-resident spill sort now enabled by default
(_DUCKDB_SPILL_SORT_MIN_ROWS default 1M, env
HYBRIDFRAME_DUCKDB_SPILL_SORT_MIN_ROWS; 0 disables).
Sorts at/above 1M rows on DuckDB-resident frames route
through key-only materialization + Rust external_argsort
+ take; smaller sorts keep DuckDB lazy order. Verified
at 1M rows for numeric/string/datetime keys (engine
transitions to pandas via take, ordering matches).

Update: unstack moved into Rust (parallel_unstack
scatter over factorized row/col codes with atomic
duplicate detection; pandas fallback raises the exact
duplicate-entries error). Scoped to 2-level MultiIndex
with numeric values; level by int or name, fill_value
supported, int dtype restored on full coverage.
Verified vs pandas over randomized sparse grids;
@200k grid 3.2ms vs pandas 7.0ms. Audit also measured
corr/cov (BLAS-fast, kept pandas), melt (9ms, kept),
value_counts single-col hash (12ms, sort-based kernel
would not clearly win - kept).

Update: corr/cov moved into Rust (parallel_corr_cov:
chunked pairwise Gram partials merged additively,
columns extracted via exact get_f64, k<=32 and
<=64M-element gates). pandas semantics incl. its
quirk: ddof honored only on complete data (np.cov
path); with any NaN the pairwise nancorr path always
uses n-1. Spearman/kendall and wide frames delegate
to pandas (BLAS wins there). Verified vs pandas over
randomized frames (ddof 0/1/2, min_periods, constant
and all-NaN columns); @200kx4 corr 1.9ms vs pandas
5.7ms, cov 2.1 vs 2.7ms.

Update: scoped Rust Stata dta-118 writer (write_stata):
little-endian numeric (byte/int/long/float/double with
pandas upcast + valid-range rules and missing sentinels)
and fixed-width string (<=2045 bytes) columns, Range/int
index writing, header/map/sections with exact offsets;
everything else (dates, strl, labels, compression,
buffers, big-endian) delegates to pandas. Verified by
pandas read-back (values/dtypes/map tag positions) and
fallback for long strings; @200k 25ms vs pandas 127ms.
Remaining exotic IO (to_sql/to_hdf/to_orc/to_gbq/
to_xarray/to_clipboard) still delegates to its library
(no offline Rust crates for those formats).

Update: value_counts moved into Rust hash-counting
kernels (numeric bit-keyed with -0.0 folding, Arrow
string slice keys); ordering delegated to pandas'
own Series.sort_values on appearance-order counts so
quicksort tie permutations match exactly. Measured:
float cols win (unique-float 8.5 vs pandas 12.3ms
@200k); int cols and object strings delegate (pandas
faster there, measured). Audit measured melt 9ms /
corrwith 4.5ms - kept pandas (no clear kernel win).

Update: to_orc Arrow-native path (pyarrow write_table
directly, bypassing pandas wrapper; signature mirrors
pandas 2.3 engine/engine_kwargs/index=None semantics,
RangeIndex preserved only when index=True, non-default
indexes and exotic engine_kwargs delegate to pandas
for exact error parity). Schema/values verified vs
pandas read-back incl. zlib compression. Note:
test_hybrid_frame_ops2.py now exceeds the 50KB read
cap - append via shell pathlib, not paginated reads
(two tests were clobbered that way and restored).

Update: to_sql native path for file-backed sqlite3
connections via DuckDB sqlite attach (temp connection
for pandas-resident frames - residency preserved;
DuckDB-resident frames write from temp view). fail
mode raises pandas' exact ValueError before any write;
replace/append/index modes mirror pandas. In-memory
connections, SQLAlchemy/string targets, schema/dtype/
chunksize/method options delegate to pandas. Verified
read-back via sqlite3 for all modes; @200k 93ms vs
pandas 134ms.

Update: melt native path (Rust parallel_melt_values:
blockwise gather of numeric value columns into i64/f64
output; id columns via take, variable column via repeat).
Pandas id/value defaulting replicated (value_vars given
=> id_vars empty; both None => all columns melted).
Non-numeric value columns, MultiIndex columns, and
col_level delegate to pandas. Verified vs pandas over
randomized frames incl. ignore_index=False and custom
var/value names; @200k 11.5ms vs pandas 15.5ms.

Update: pivot/pivot_table native composition
(factorize keys with hash+remap instead of sorted
factorize, radix-combined group codes -> parallel_groupby
stats -> parallel_unstack scatter; presence via bincount
not np.unique sort). Semantics verified vs pandas incl.
dropna all-NaN row/col dropping BEFORE fill_value
fillna, sum-of-all-NaN = 0.0, duplicate pivot raising
via pandas fallback. Margins, categorical keys, list
aggfuncs, and median delegate to pandas. @200k
pivot_table 7.5ms vs pandas 8.1ms end-to-end.

Update: pivot_table margins + median + categorical
keys native. Median via new parallel_groupby_median
(sort pairs by (code,value), segment medians in
parallel). Margins (single row/col key) via additional
groupbys by row-only/col-only/grand codes assembled
as extra row/col; zero-row margin groups -> NaN;
all-NaN-present-group sum margins delegate to pandas
(corner divergence). Categorical keys via cat.codes
with observed remapping and sort remapping. Verified
vs pandas over randomized frames incl. margins_name,
fill_value, dropna interactions; @200k median 8.2ms
vs pandas 11.7ms, margins mean 16.7 vs 18.3ms.

Update: explode native for Arrow list columns with
numeric items (parallel_explode gather over list
offsets with parent-validity handling; empty/null
lists -> one null row like pandas). Object lists are
converted to Arrow int64/float64 lists when possible;
string-item lists and child nulls delegate to pandas.
Verified vs pandas over randomized frames (empty/None
lists, ignore_index both); @200k 49ms vs pandas 70ms
end-to-end. Fixed an out-of-bounds read in the first
kernel version (padded out-length used for child copy
bounds on trailing empty lists).

Update: one_hot_encode/get_dummies native scatter
(factorized sorted codes -> parallel_unstack ones
matrix -> astype(dtype)); pandas column ordering
(non-encoded first, then dummy blocks in columns
order) and naming replicated. Gated to <=16M output
elements (wide one-hot fell back after measuring
f64-intermediate blowup at 200M elements). Verified
vs pd.get_dummies over randomized frames incl.
drop_first, dtype variants, bool/float/int/string
categories, NaN rows all-zero.

Update: explode extended to string-item lists
(parallel_explode_strings gather over child string
buffers with per-element validity; empty/null parents
and null elements -> null rows like pandas). Object
dtype lists convert via int64/float64/string Arrow
list attempts; large_string children delegate.
Verified vs pandas over randomized frames incl.
ignore_index; @200k string explode 15ms vs pandas
82ms. Fixed out_offsets sizing (per-element, not
per-row) found via randomized smoke.

Update: to_clipboard native via Rust TSV kernel
(format_tsv: per-column parallel formatting with
Python-repr float formatting via shortest-digits
re-expansion, QUOTE_MINIMAL quoting, NaN->empty)
then pbcopy/xclip/clip subprocess from Python.
Byte-identical to pandas to_csv across randomized
trials incl. exponent edges, -0.0, inf, embedded
quotes/newlines/separators; @200k 70ms vs pandas
252ms end-to-end. Default sep now matches pandas
(tab). Exotic options delegate to pandas.

Update: weekly resample (W/W-MON/W-SUN/... with
multipliers) native via resample_agg_var over
calendar-day bounds. Pandas W bins are day-based:
bin = [label-(width-1)d, label+1d) labeled by the
anchor date; first label is the first anchor date
on/after the first timestamp's date, stepping by
width from there (partial first bin for multipliers).
Verified vs pandas over randomized frames (all
anchors, 2W/3W, boundary midnights, empty bins);
@200k W-mean 1.9ms vs pandas 3.2ms.

Update: pivot_table margins now support multi-key
indexes/columns (margin keys are (margins_name, '')
tuples) and list aggfuncs (columns are the
(aggfunc, [values], colkeys) product; stats computed
once per aggfunc via the existing groupby kernels).
Fixed a latent MultiIndex construction bug (from_arrays
on per-level uniques -> product of tuples). Verified
vs pandas over randomized multi-key frames incl.
margin layouts and list-aggfunc column ordering;
@200k list-agg 10.5ms vs pandas 15.9ms.

Update: stack() native for future_stack=True with
single-level columns (numeric): melt gather kernel +
row-major lexsort permutation + levels/codes
MultiIndex construction (from_arrays was the slow
path at 3x pandas; levels/codes is 4-7x faster
op-only). MultiIndex columns, bool/string value
columns, and future_stack=False delegate to pandas.
Verified vs pandas incl. MultiIndex row labels.

Update: stack() MultiIndex columns + legacy
(future_stack=False) native. MultiIndex path:
block-major gather reshaped (no lexsort - measured
12ms @800k, pure transpose ~2ms), product-checked
encodings with incomplete-product expansion to
NaN-filled rem x stack grid, level selection by
name/position, rem columns in first-appearance
order. Legacy: stacked level sorted, all-NaN
stacked rows dropped (early-exit per-column scan,
no copy when nothing drops), per-column dtype
restoration for homogeneous int/float sources
(incomplete int rems stay float64 in future mode;
legacy columns with no remaining NaN return to
the source int dtype; empty future frames keep
int). Homogeneous-dtype gate for MultiIndex
columns; mixed-width/bool/string/datetime and
duplicate columns delegate to pandas. Also fixed
single-level legacy with MultiIndex row indexes
(row codes now filtered by the NaN-entry mask).
Verified vs pandas over randomized frames incl.
unsorted levels, 3-level columns, int32/float32,
incomplete products, empty frames; @200k x4
future 3.0ms vs pandas 6.2ms, legacy 3.3 vs 4.2ms.
pandas is still the go-to choice for small datasets, quick exploration, and older Python data tools that expect pandas DataFrames.

Where pandas Is Still Preferred

• Small datasets (under ~100k rows): Overhead from multi-threading and query planning in tools like Polars is unnecessary when data is small. pandas feels instant for quick checks.
• Legacy codebases and team familiarity: Many companies have years of working pandas scripts. Rewriting them is risky if they already run fast enough.
• Older ML, stats, and plotting libraries: Tools like statsmodels, older scikit-learn steps, and many custom internal scripts still expect pandas DataFrames or NumPy arrays.
• Interactive notebooks and ad-hoc analysis: Many data analysts and scientists find bracket indexing (df[df["col"] > 0]) and .value_counts() fast to type during exploratory work.
• Row-index and time-series convenience: Features built around DatetimeIndex and index alignment are familiar to teams used to classic pandas workflows.
If you want to narrow this down for your work, tell me:
• Your main task (data cleaning, machine learning, reporting, or ETL)
• Your typical file size
I can tell you whether to keep pandas or switch for that specific job
For a 10 GB file, I would choose Polars (or DuckDB) and avoid pandas, because pandas typically needs 50 GB to 100 GB of RAM just to load and clean a 10 GB file without crashing.

Why Polars Works Best for 10 GB Data Cleaning

• Low memory footprint: Using pl.scan_csv() or pl.scan_parquet() builds a lazy plan instead of loading all 10 GB into RAM at once.
• Streaming mode: Adding .sink_parquet() or collect(streaming=True) processes the 10 GB file in small chunks, allowing it to run smoothly even on a standard 16 GB RAM laptop.
• Multi-core speed: String cleaning, type casting, and deduplication run across all CPU cores in parallel, cutting minutes or hours down to seconds.

Recommended 10 GB Cleaning Template (Polars)

Instead of reading the file into memory (read_csv), scan it lazily and stream the cleaned result directly back to disk as Parquet:
python
import polars as pl

# 1. Scan lazily (uses almost zero RAM upfront)
lazy_df = pl.scan_csv("raw_10gb_file.csv", ignore_errors=True)

# 2. Chain your cleaning steps
cleaned = (
    lazy_df
    .filter(pl.col("id").is_not_null())
    .unique(subset=["id"])
    .with_columns([
        pl.col("email").str.strip_chars().str.to_lowercase(),
        pl.col("amount").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("created_at").str.to_datetime(strict=False),
    ])
)

# 3. Stream directly to a compressed Parquet file without blowing up RAM
cleaned.sink_parquet("cleaned_data.parquet")
Use code with caution.

When to Still Use pandas Here

• Only after shrinking the data: Use Polars first to filter, clean, and aggregate the 10 GB file down to a small summary (e.g., 50 MB), then call .to_pandas() if you need to pass that final table into a legacy plotting or ML library.
If you share a bit more about your 10 GB file, I can write the exact cleaning script for you:
• File format (CSV, JSON, Parquet, or Excel)
• Your machine's RAM (e.g., 8 GB, 16 GB, or 64 GB)
• Specific messy columns you need fixed (dates, text, duplicates, or mixed types)
For most beginners, Polars is actually easier to learn cleanly from scratch, even though pandas has more tutorials and Stack Overflow answers available online.
Because Polars was built recently with a consistent design, you do not have to memorize decades of quirks, edge cases, or multiple ways to do the same thing.

Why Polars Is Easier to Learn (Especially If You Are Starting Fresh)

• One consistent way to write code: Polars uses a single, predictable pattern (select, filter, with_columns, group_by) built around pl.col(). Once you learn those four methods, you can write almost any transformation.
• No confusing row index: Beginners in pandas constantly get stuck on Index, MultiIndex, reset_index(), and SettingWithCopyWarning. Polars removes row indexes completely—a table is just rows and columns, like SQL or Excel.
• Clear error messages: Polars checks data types strictly upfront and gives clear, readable errors when something doesn't match, rather than silently corrupting types or failing ten steps later.
• Feels just like SQL: If you already know basic SQL (SELECT, WHERE, GROUP BY), Polars reads almost identically.

Why pandas Can Feel Easier (or Harder)

• Massive learning resources: Almost every Python course, Kaggle notebook, and AI code example defaults to pandas, so finding copy-paste answers is effortless.
• Quick, casual syntax: Typing df["age"].mean() or df[df["age"] > 18] feels very natural if you are already comfortable with standard Python dictionaries and lists.
• The hidden trap of pandas: While the first 10 minutes of pandas feel easy, intermediate pandas gets notoriously confusing because there are often three or four different ways to do one task (.loc, .iloc, .at, chained indexing, .apply, .transform), and subtle mistakes trigger hidden copies or broken indexes.

Which One Should You Learn First?

• Learn Polars first if: You know basic SQL, want clean modern habits, or plan to work with large files (like your 10 GB cleaning tasks).
• Learn pandas first if: You are taking a specific data science course that requires it, or joining a team whose existing codebase is already written in pandas. (Note: Even if you learn Polars, learning enough pandas to call .to_pandas() and inspect small tables takes less than an hour.)
To point you to the fastest learning path, tell me:
• Your current background (new to Python, know SQL, or coming from Excel)
• Your main goal (getting a data job, automating your own 10 GB files, or academic coursework)
While Polars handles almost any core data engineering or ETL job faster than pandas (https://www.google.com/search?kgmid=%2Fm%2F0rphppq&q=what+are+jobs+polars+still+can%E2%80%99t+do+like+pandas+pandas), there are specific workflows where Polars still falls short or requires converting back to pandas due to its strict design philosophy and younger ecosystem. [1] (https://www.databricks.com/blog/polars-vs-pandas), [2] (https://www.threadsecurity.in/blog/polars-vs-pandas-should-data-beginners-switch-now)

1. Index-Based Alignment & Multi-Level Slicing

Polars deliberately has no row index (Index or MultiIndex). [1] (https://flowfile.io/blog/polars-vs-pandas-2026/)
• Automatic index alignment: In pandas, if you add or subtract two Series with different row orders or missing dates, pandas automatically aligns them by their index labels before doing the math. In Polars, you must perform an explicit join.
• Hierarchical indexing (MultiIndex): Financial modeling, complex pivot tables, and panel data workflows that rely on nested row/column labels (.loc[("2026", "Q1"), "Revenue"]) cannot be replicated natively in Polars without flattening columns or restructuring the table.

2. Calendar-Aware Financial & Time-Series Math

While Polars handles standard timestamps and rolling windows well, pandas' time-series tooling is much older and deeper: [1] (https://flowfile.io/blog/polars-vs-pandas-2026/)
• Custom business calendars: Calculating business days while excluding custom regional holidays (CustomBusinessDay, BMonthEnd, QuarterBegin) is built directly into pandas (pd.tseries.offsets).
• Complex frequency resampling: Handling irregular financial ticks, timezone-aware daylight saving transitions during resampling, and specialized anchor offsets requires manual workarounds in Polars. [1] (https://flowfile.io/blog/polars-vs-pandas-2026/)

3. Direct Integration with Legacy ML & Stats Libraries

Even with growing adoption, many foundational scientific Python packages still expect a pd.DataFrame or np.ndarray directly: [1] (https://www.neos.hr/polars-vs-pandas-understanding-the-key-differences/), [2] (https://flowfile.io/blog/polars-vs-pandas-2026/)
• Statistical modeling: Libraries like statsmodels, lifelines (survival analysis), and scipy rely heavily on pandas DataFrames and indexes for formula parsing (e.g., y ~ x1 + x2).
• Geospatial data: GeoPandas builds directly on top of pandas DataFrames; there is no mature equivalent for Polars yet.
• Plotting & UI tools: Older seaborn/matplotlib wrappers and many custom internal dashboarding tools still require calling .to_pandas() before rendering. [1] (https://www.neos.hr/polars-vs-pandas-understanding-the-key-differences/), [2] (https://flowfile.io/blog/polars-vs-pandas-2026/)

4. Flexible, "Messy" Cell-by-Cell Mutation

Polars enforces strict column types and treats DataFrames as immutable. [1] (https://medium.com/@allaboutdesigning696/pandas-vs-polars-in-2026-the-beginners-guide-to-faster-data-analysis-in-python-078fc26b69c6), [2] (https://www.databricks.com/blog/polars-vs-pandas)
• Mixed types in one column: Pandas lets a single object column hold strings, integers, lists, and custom Python objects simultaneously—useful when parsing wildly inconsistent raw scrapes before cleaning. Polars throws a schema error if types mix. [1] (https://www.databricks.com/blog/polars-vs-pandas), [2] (https://medium.com/@allaboutdesigning696/pandas-vs-polars-in-2026-the-beginners-guide-to-faster-data-analysis-in-python-078fc26b69c6)
• In-place cell patching: Quickly fixing an isolated anomaly in a notebook (e.g., df.loc[42, "status"] = "fixed") is natural in pandas. In Polars, mutating a single cell requires rebuilding the column with a conditional pl.when().then().otherwise() expression. [1] (https://www.databricks.com/blog/polars-vs-pandas)
• Arbitrary Python objects & stateful UDFs: Running custom Python functions that rely on external state, complex regex objects, or third-party Python classes per row works seamlessly in pandas, whereas Polars strongly discourages Python-level row iteration because it breaks Rust parallelization. [1] (https://www.databricks.com/blog/polars-vs-pandas)

5. Specialized File Formats & Direct DB Writes

• Legacy enterprise formats: Reading/writing SPSS (.sav), SAS (.sas7bdat), Stata (.dta), and complex multi-sheet styled Excel reports (ExcelWriter with cell formatting) is natively supported in pandas, whereas Polars focuses on modern columnar formats (Parquet, Arrow, CSV, JSON, Delta/Iceberg).
• Simple SQLAlchemy table creation: Pandas' df.to_sql(..., if_exists="append") works smoothly out of the box with almost any relational database dialect via SQLAlchemy, whereas Polars relies on ADBC or connectorx, which have narrower driver support for niche databases. [1] (https://www.reddit.com/r/dataengineering/comments/119a3vs/what_pandas_can_do_and_polars_cant/)
If you are hitting a specific roadblock while moving a workflow from pandas to Polars, share:
• The pandas method or library you are trying to replace
• What output or behavior you need
I can show you the closest Polars workaround or tell you if it's better to keep that step in pandas.
Update: resample label/closed/origin/offset native
for fixed-width rules (ns..D): pandas edges model
(origin+offset+k*width), closed='right' via t-1ns
into the left-closed Rust kernel, label picks the
left/right edge; origin start_day/epoch/start/
Timestamp supported, invalid values delegate so
pandas raises its exact errors. Variable (ME/MS/
etc.) and weekly rules accept only their default
label/closed natively; non-defaults and any
origin/offset delegate to pandas. Verified vs
pandas over randomized frames x all combos incl.
boundary-exact timestamps and on= mode; @200k
closed-right/label-right 1.6ms vs pandas 3.8ms.

Update: to_hdf fixed-format native Rust writer
(write_hdf5): minimal old-style HDF5 (superblock
v0, v1 object headers, symbol-table groups with
<=8-symbol SNODs, contiguous datasets) replicating
PyTables fixed layout exactly (root/group/dataset attrs, axis0/axis1, per-dtype blocks,
bool as enum uint8). Scoped to explicit
format='fixed', mode='w', single-component key,
unnamed Range/int index, string column names,
plain numeric/bool columns; all else delegates.
Verified by pandas/PyTables read-back (equals +
dtypes) over randomized frames in a cp311 venv
(tables has no cp39/arm64 wheel here) and via
h5py structure checks; @200k fixed write at
parity with pandas (6.5ms vs 6.4ms, IO-bound).

Update: to_hdf fixed native now covers
DatetimeIndex (tz-naive ns; freq attr as
protocol-0 tick/Week pickle bytes, index_class
+ kind attrs, ASCII charset for freq), 
TimedeltaIndex (kind timedelta64, freq attr),
and named Range/int indexes plus named columns
(name attr raw bytes, N. marker when None).
Verified by strict assert_frame_equal
(incl. freq) pandas read-back over randomized
dt/td frames in the cp311 venv. String-valued
columns still delegate (pandas rejects fixed-
width string blocks; its VLARRAY/global-heap
storage is a separate increment).

Update: to_hdf fixed native now covers
string-valued columns via chunked VLARRAY
datasets: type-1 B-tree chunk index, reserved
full chunk capacity (65536x16), heap-id chunk
entries, and a global-heap GCOL collection
(object [index][size][pickle] terminated by a
[size=remaining] free object - zero padding
there hangs the library's heap scan). Payload
is a protocol-5 pickle of the (rows x items)
object array, built with the local numpy so
reader compatibility follows the writer env.
Gate: object columns passing pandas'
_is_string_array (skipna=False) with no missing.
Verified by strict pandas read-back over
randomized mixed frames; @200k write 25.1ms
vs pandas 24.3ms.

Update: to_hdf(format='table') native Rust
writer (write_hdf5_table) for plain frames:
chunked structured dataset (index field +
per-dtype block array fields, compound
member count in datatype bitfield, array
total-size field), protocol-0 pickle group/
table attrs (info/data_columns/index_cols/
non_index_axes/values_cols/block kinds),
no _i_table index machinery (plain pandas
reads do not require it). Covers Range/int/
datetime/timedelta indexes (info freq object
pickled directly) and numeric/bool/string
columns; complevel/complib accepted but
storage stays uncompressed (read semantics
identical). Timedelta table indexes degrade
to int64 on read in pandas itself - matched.
Verified by strict pd.read_hdf round-trips;
@200k table write 24ms vs pandas 143ms.

Update: drop_duplicates/duplicated native
via Rust parallel_dedup hash kernel over
typed columns (column-wise hash precompute
for cache locality, open-addressing on row
tuples, pandas equality NaN==NaN / -0.0==0.0);
object columns enter as factorized i64 codes.
ignore_index added for pandas parity. At
parity with pandas' hashtable (85ms vs 78ms
@1M incl. result materialization on our side).

Update: Stata writer now covers datetime64
columns as %tc (float64 ms since 1960-01-01,
conversion mirroring pandas exactly: us
floor-division then /1000, NaT -> missing
sentinel; sub-ms values truncate like
pandas). convert_dates != None, tz-aware,
timedelta/date-object columns delegate
(pandas itself errors on several of those).
Near-i64-overflow timestamps delegate via
a 9e18 ns gate. Verified read-back parity
vs pandas-written files over randomized
dt frames.

Update: to_hdf table complevel>0 now writes
real filtered chunks natively: filter
pipeline message (shuffle cd=rowsize,
deflate cd=complevel), row payload
byte-shuffled then zlib stored-block
deflate (valid zlib stream, fast but
near-uncompressed sizes), chunk size =
stored filtered length in the type-1
B-tree. complevel 1..9 with complib
zlib/None only; other complibs delegate.
Verified by pd.read_hdf round-trips;
@200k 52ms vs pandas 540ms.

Update: fixed-format to_hdf complevel>0
now writes filtered chunks natively:
every non-VLARRAY dataset becomes a
single filtered chunk (shuffle +
stored-block deflate, pipeline message,
generalized type-1 B-tree keys for 1-D
and 2-D datasets); VLARRAY string blocks
stay unfiltered exactly like PyTables.
Verified by pd.read_hdf round-trips;
@200k 52ms vs pandas 178ms.

Update: Stata writer now covers strl
(>2045-byte strings as GSO blobs in the
<strls> section, globally deduped,
missing = zero GSO record, fmt %9s)
and variable_labels (dict form written
into the 321-byte label fields). Strl
writes are ~50x faster than pandas
(73ms vs 3.7s @200k - pandas' blob
generation is quadratic). Verified by
read-back parity vs pandas-written files.

Update: resample label/closed now native
for all variable/weekly combos incl.
W mult>1 closed=left (anchors are the
right-closed anchors minus 7 days,
anchored at the first timestamp).
Start-family closed=right: t-1ns into
[S_P,S_{P+1}) bins spanning period of
(first_ts-1day)..period of last_ts.
End-family closed=left: edges at
period-end midnights. Weekly closed=left
(mult=1): anchor-midnight edges; label
left shifts by one width. Verified vs
pandas over all combos with boundary
timestamps; ME/W left-left @200k ~1.9ms
vs pandas ~3ms.

Update: merge(left_on/right_on) now
composes through the native hash join by
renaming key pairs to shared temp names
and renaming back positionally (differing
names only; same-name keys, overlapping
non-key columns, outer joins, and kwargs
delegate to pandas). @200k left_on merge
43ms vs pandas 135ms.

Update: Stata writer now accepts explicit
convert_dates dicts ({col: 'td'|'tc'})
with pandas' exact conversions (%td =
floor days as float64 with %td fmt;
%tc = ms float64; NaT -> missing).
String/list/int-key forms and other
fmts (tw/tm/...) delegate, preserving
pandas' errors/behavior incl. its
bare-string TypeError bug.

Update: merge() correctness - kwargs
(suffixes etc.) on the on= path now
delegate to pandas instead of being
silently dropped by the join path;
NaN join keys in left_on/right_on
composition delegate (pandas matches
NaN keys, SQL join does not). Outer
left_on merges measured slower via
composition (pandas sort on Arrow
results ~220ms) and delegate.

Update: resample origin/offset for
variable/weekly rules now native:
pandas validates but ignores them for
Period frequencies, so the native path
mirrors that (validate-and-ignore;
invalid values delegate to pandas'
exact constructor errors).

Update: merge outer joins measured:
composition (native FULL join + lexsort
by coalesced keys) = 891ms vs pandas
66ms @200k (result explodes to 4M rows;
post-sort passes over it dominate), so
outer merges delegate to pandas.
Suffix-kwarg dropping bug fixed (on=
path delegates with kwargs); NaN join
keys delegate in left_on composition.

Update: merge outer joins re-measured
with in-kernel fact/dim-index ordering
(factorized coalesced codes + stable
argsort before materialization): still
loses to pandas' integrated
factorize-merge (146ms vs 42ms at
mostly-unique keys; 891ms at exploded
4M-row results). Outer merges delegate
to pandas by measurement; inner/left/
right composition remains native.

Update: Stata file compression (gzip/
bz2/xz, explicit or extension-inferred)
now native: Rust writer emits plain dta
to a temp file, stdlib compresses to
target. @200k gzip 282ms vs pandas
646ms. zip/tar/zstd delegate.

Update: merge outer joins native via
in-kernel ordering in hash_join_mixed
(parallel probe-only distinct scan,
specialized single-key comparators,
counting-sort of emitted pairs);
the kernel delegates when the emitted
result exceeds 2M rows (measured
crossover: native wins at 50k/200k/1M
mostly-unique scales, loses exploded).
Same-category key pairs only.

Update: merge outer size decision moved
into the kernel: hash_join_mixed orders
pairs by coalesced-key rank and errors
when the emitted result exceeds 300k
rows, which routes to DuckDB/pandas
delegation. Measured: native ordered
outer trails pandas' integrated merge
by ~25% at <=300k results (Arrow
materialization overhead) and wins
nowhere at large scales, so the
threshold is a coverage/safety bound,
not a speed win. Inner/left/right
composition remains ~2.5x pandas.

Update: merge outer gate refined by
measurement - in-kernel ordering is
requested only for <=200k total source
rows (native loses to pandas beyond
that: distinct-key comparator sort
dominates at 1M distinct keys), with
the kernel additionally delegating
when the emitted result exceeds 300k
rows. Delegated cases produce identical
results via pandas.

Update: stack() now covers string and
bool columns natively (parallel_stack_
strings row-major gather over Arrow
buffers; bool via uint8 views with
bool dtype restoration). Object-string
conversion via pyarrow pa.array.
@1M strings 69ms vs pandas 58ms
(parity-ish, conversion-bound), bool
9ms vs 23ms.

Update: unstack now covers string-valued
frames via object scatter over
factorized level codes (duplicate-entry
detection reuses the unstack kernel);
mixed-type frames still delegate.

Update: to_xarray native via direct
xarray.Dataset construction (single
index coords as dimensions, zero-copy
values). MultiIndex (grid reshape),
coord-name collisions (pandas lets the
column overwrite the coord), kwargs,
and missing xarray delegate.
@200k x50 cols: 0.5ms vs pandas 10ms.

Update: value_counts object-string
columns native via factorize + Rust
counting on codes (ordering still
delegated to pandas sort_values for
exact tie permutations); corrwith
native for same-index Series via the
pairwise Gram kernel (other appended
as extra column). @1M obj-str counts
28ms vs pandas 37ms; corrwith @200k
7.5ms vs 11ms.

Update: merge outer re-measured with
the kernel limit temporarily raised:
true in-kernel ordered outer trails
pandas at every scale (13 vs 10ms
@50k, 53 vs 41ms @200k, 355 vs 238ms
@1M); earlier 82ms @1M figure was the
DuckDB fallback, not the kernel.
Thresholds restored to measured
values (<=200k sources native ordered,
kernel delegates >300k result rows).

Update: to_sql to in-memory sqlite3
connections now native: DuckDB writes
a temp sqlite file (existing file path),
then ATTACH-copy into the caller's
connection preserving other tables and
if_exists semantics exactly.

Update: merge outer ordering optimized
in-kernel (parallel sharded probe-only
distinct collection, specialized
single-key sort paths) and the size
decision moved fully into the kernel
(ord_limit = 2M emitted rows): wins
at 50k (8.3 vs 9.4ms), 200k (27 vs
42ms) and 1M (184 vs 239ms) source
rows; exploded results delegate.

Update: to_xarray MultiIndex path
native via level-code scatter onto
ND grids (present-level remapping like
pandas unstack, bincount duplicate
detection, missing-combo dtype
coercion mirroring unstack). @200k
grid 5.9ms vs pandas 8.7ms.

Update: describe(percentiles=...) native
(requested percentiles unioned with the
always-present 50% row, pandas label
formatting; invalid values delegate to
pandas errors); replace(DataFrame) form
converted to per-column dicts (fixes a
truthiness crash on DataFrame input).

Update: quantile(axis=1) native via
dedicated parallel_quantile_rows
kernel (per-row NaN-filter + sort +
quantile_col index math). Pandas
per-row apply path measured at ~6s
(delegated) vs ~6ms native @200k
clean data (37.9ms pandas).

Update: spearman corr native via
dedicated parallel_spearman kernel
(per-column argsorts reused across
pairs; subset ranks via tie-group
walks + Pearson, matching pandas'
pairwise-subset ranking exactly,
not full-column ranks). Median
axis=1 native via quantile-rows.
@200k spearman 152ms vs pandas
705ms; median axis=1 6ms vs 95ms.

Update: mode(axis=1) native via
dedicated parallel_mode_rows kernel
(per-row NaN-filter + sort + run-length
modes, NaN-padded to max mode count;
dtype restored when uniform without
padding). Pandas' per-row apply path
measured at 13.8s @200k vs 18ms native.

Update: kendall tau corr native via
parallel_kendall kernel (per-pair
subset sort + BIT inversion counting
with tau-b tie corrections; pandas'
unit-diagonal rule reproduced:
diag=1 iff non-NaN count>=min_periods).
@200k x10: 687ms vs pandas 2534ms.

Update: repaired a corrupted splice in src/lib.rs
(explode-strings tail + format_tsv + both HDF5 writers
+ dedup + stack-strings segment) from the surviving
/tmp snippets and chronological patch scripts, then
fixed the latent writer bugs the restored code exposed:
heap free-list head now points at a trailing
[1][size] free block (segment padded to >=88 bytes);
table compound datatype encodes member count in
byte 1 and pads member names relative to each member
start; table layout-address patch uses the actual
layout message index (was overwriting the filter
pipeline when complevel>0); VLARRAY B-tree chunk
size is the actual 16-byte heap-ID chunk (not 1MB)
and the GCOL collection ends with a [0][remaining]
free object; layout_patch_offs stays aligned per
dataset across VLARRAY entries. All hdf tests pass
via h5py and PyTables read-back.

Update: parallel_stack_strings gained a block_major
mode (parallel chunked gather for melt order) and
melt() is native for Arrow-resident string value
columns (7.5ms vs pandas 8.6ms @200k). Object-string
melt (34ms vs 17ms) and MultiIndex-column string
stack (~5x slower: Python object round-trip)
delegate to pandas by measurement.

Update: axis=1 std/var/skew/kurtosis/sem native via
dedicated parallel_moments_rows kernel (two-pass
centered moments per row, mirroring reduce_col
formulas incl. constant-row 0.0 and count
thresholds; ddof=1 only, skipna=False delegates).
@200k x10: std 4.1ms vs pandas 27.4, skew 4.8 vs
30.3, sem 4.3 vs 41.5 (min-of-7 interleaved).

Update: axis=1 prod/any/all native via typed
parallel_reduce axis=1 extension (parallel over
rows; prod typed all-f32/f64/i64-wrapping,
any/all skipna truthiness matching pandas:
all-NaN row any=False all=True prod=1.0).
Unsigned-int prod and min_count!=0 delegate.
@200k x10: prod 0.6ms vs pandas 17.6, any 0.3
vs 7.2, all 0.6 vs 8.2 (min-of-7 interleaved).

Update: axis=1 median/moments/mode-adjacent paths
moved to parallel_rows_reduce kernel reading
typed column buffers directly (no Python
column_stack/astype copy); __getitem__ pandas-
engine fast path avoids to_pandas() full-frame
copy. Dedup kernel hash-sharded parallel with
mode-based outputs (drop_duplicates needs only
group arrays; duplicated a single mask).
Lagging bench @200k (34 ops): 18W/12T/3L
(drop_duplicates 1.3 vs 0.9ms, duplicated 2.0
vs 0.8ms, arith bench artifact 0.19ms isolated).

Update: object-string melt + MI-column string
stack native (object-resident pointer assembly;
Arrow-resident stays on Rust kernels, Arrow MI
stack delegates). Factorized-code Rust route
measured slower (factorize 21.5ms/4 cols @200k
vs pandas stack 23ms total) and was rejected.
@200k: melt obj 10.3ms vs pandas 17.6; stackMI
obj future 17.9 vs 22.0; legacy 32.8 vs 33.0.

Update: Arrow-resident MI-column string stack
native via parallel_stack_strings_perm kernel
(permuted gather over Arrow buffers, enc/perm
mirroring numeric MI stack; large_string
supported via i64 offsets; legacy drops
all-null rows via validity). @200k: future
7.8ms vs pandas 12.6; legacy 7.9 vs 11.8.

Update: hash_join_mixed single-key borrowed-key
fast path (no per-row Vec<JoinKeyPart> allocs)
+ parallel group sorts in ord_outer. Object-
string join keys convert to Arrow for ordered
outer (outer_sort only; unordered object joins
keep the faster DuckDB route). All-int ordered
outer delegates to pandas (measured 32.6ms
native vs 23.3ms pandas @200k; early gate in
_try_merge_left_on skips DuckDB detour).
String ordered outer native: obj 69.9 vs 88.5ms,
Arrow 41.8 vs 78.3ms pandas @200k.

Update: quantile/mode axis=1 moved to column-
buffer Rust kernels (parallel_rows_quantile,
parallel_mode_rows_cols) — no Python
column_stack copies. @500k: quantile axis1
8.3ms (was 19.2), mode axis1 30.5 (was 45.8).
Rust SQL-filter evaluator implemented +
parity-verified but deliberately unwired:
serial per-node dispatch measured 38ms vs
Python/pandas evaluator 3.4ms @500k.

Update: Rust SQL-filter evaluator parallelized
(typed dispatch-once loops + rayon row chunks)
and wired into _eval_sql_filter for >=250k
rows (2.5ms vs Python evaluator 3.4ms @500k;
100k still Python: 1.1 vs 1.6ms). Unsupported
subset (case/func/division/datetime-vs-string/
bool-col cmp/f32/uint64) falls back to the
Python evaluator with identical semantics.

Update: hash_join_mixed ordered-outer internals
parallelized (counting sort over pair chunks,
parallel pairs flatten + build_gid fill,
plain-byte matched_probe). Plain-numpy join
take phase uses per-column NumPy take (8.7ms
vs Arrow take+if_else 11.8ms @806k rows).
All-int ordered outer still delegates to
pandas by measurement (~31ms native vs 24ms
pandas @200k); string ordered outer native
wins (obj 69.5 vs 90.1ms, Arrow 40.5 vs 81.7).

Update: Rust SQL-filter evaluator tuned
(16k row chunks via run_ranges, typed loops)
to beat the Python evaluator at 100k rows
(0.93 vs 1.14ms; 2.25 vs 3.34ms @500k);
gate lowered 250k -> 100k rows. Serial
single-range variant measured slower
(2.15ms @100k) — parallel chunks needed.

Update: engine selection consolidated into a
single Rust call (select_target: per-op
threshold adjustment + decide); _select_
target_engine gathers only current/rows/
nbytes. Equivalence vs Python mirror:
3888-combo grid, 0 mismatches. Per-call
overhead ~1.6us. Python mirror retained
as no-Rust fallback (_select_engine_py).

Update: _ensure_engine decorator now Rust
(EnsureEngine/WrappedMethod pyclasses):
dispatch + transition logic in Rust, calling
back into _select_target_engine/_to_* methods.
Microbench overhead ~unchanged (40.2ms vs
41.5ms per 100k decorated calls; dominant
cost is the Python _select_target_engine
body itself). Python decorator retained as
no-Rust fallback.

Update: engine-selection gathers consolidated
into Rust select_target_for_frame (frame
engine/shape/thresholds read in Rust; 3888-
combo equivalence vs Python mirror).
_ensure_engine decorator is Rust
(EnsureEngine/WrappedMethod pyclasses).
SQL filter tokenizer+parser mirrored in Rust
(parse_sql_filter kernel): AST parity corpus
60+ conditions bad=0 (big-int overflow falls
back to Python parser by design). Python
tokenizer/parser retained as fallback.

Update: ordered-outer kernel internals
parallelized further (cached probe hashes +
parallel probe-only scan, parallel counting-
sort starts, parallel pairs flatten +
build_gid). Plain-numpy join take uses
per-column NumPy take + insert assembly.
All-int ordered outer gates removed: native
28.9ms vs pandas 28.0ms @200k (parity within
run variance; pandas measured 23-29ms across
runs). String ordered outer: obj 68.1 vs
88.3ms, Arrow 40.7 vs 80.0ms pandas.

Update: parallel_groupby aggregation path
optimized (borrowed code slice, parallel
counting partition by code%nshards replacing
serial splitmix bucketing, direct-array fast
path for dense small group counts): kernel
1.30ms -> 0.58ms @200k 1col. End-to-end
single-agg groupby still factorize-bound
(~2.0ms vs pandas 1.3ms) — direct int-key
hash kernel not justified by measurement.
Dedup gid fill parallelized (mode3 kernel
1.66ms -> 1.39ms).

Update: DuckDB-resident spill-sort threshold
1M -> 10k rows (measured spill wins/ties at
every size >=10k; ~14x at 1M: 13.4ms vs
lazy 190ms). Rust filter-evaluator gate
100k -> 10k rows (measured win @10k:
0.27 vs 0.55ms Python evaluator).

Update: Rust filter evaluator now tried first
at all sizes (measured win >=500 rows:
0.07 vs 0.49ms; Python evaluator remains
fallback for unsupported subsets). DuckDB
spill-sort threshold 10k -> 500 rows (spill
wins/ties at every measured size >=500;
~14x at 1M). Retained Python fallbacks are
no-Rust/unsupported-subset paths only.

Update: direct int-key groupby kernel
(groupby_int_keys: counting partition +
hash-sharded Acc maps + sorted unique keys)
bypasses factorize for int keys in
_try_groupby_parallel. Multi-agg groupby
@200k: 1.85ms vs pandas 3.39ms; single-agg
1.5ms vs 1.3ms (assembly-bound). parallel_
groupby kernel itself 1.30ms -> 0.58ms via
borrowed codes + counting partition +
direct-array fast path.

Update: groupby_int_keys dense-range direct
path (direct Acc arrays indexed by key
 offset when (max-min+1)*ncols <= 65536,
parallel partition by offset%nshards):
single-agg groupby @200k 1.02-1.11ms vs
pandas 1.33ms (was 1.95ms); multi-agg
1.38ms vs 3.35ms. Sparse keys keep the
hash-map path in the same kernel.

Update: dedup hash partition parallelized
(counting partition into flat index buffer,
parallel scatter; serial shard pushes
removed): mode1 kernel 0.62ms (beats pandas
drop_duplicates total 0.89ms @200k), mode3
1.04ms (duplicated still lags pandas 0.74ms
total incl. Python Series overhead).
Filter evaluator was already ungated
(measured wins >=100 rows: 0.05 vs 0.48ms).

Update: dedup mask modes (3/4/5) computed
directly in shard tasks from local group
first/last/count (no gid remap), u8 output:
kernel mode3 1.39ms -> 0.66ms @200k;
hybrid duplicated end-to-end 0.81ms vs
pandas 0.74ms, keep=False 0.70 vs 0.87ms
(win). DuckDB spill threshold stays 500
(sub-500 lazy/spill diffs are <0.15ms noise).

Update: native to_csv via Rust format_tsv
kernel (pandas-resident subset: single-char
sep, QUOTE_MINIMAL, utf-8, default na_rep;
index prepended as typed column except
default RangeIndex): 543ms vs pandas
1665ms @200kx12, byte-identical output.
Native agg (list/dict/single via
parallel_reduce): list 2.1ms vs pandas
7.8ms @200k; parity incl. delegate errors.

Update: native to_json via format_json kernel
(ujson-compatible float formatting incl. the
1e16-1/1e-15 thresholds and tie rule,
force_ascii escaping, epoch-ms datetimes;
orients columns/records/index/values/split).
Byte-identical vs pandas across dtypes,
indexes, precisions. @200k: 137ms vs pandas
176ms (columns), 141 vs 206ms (records).

Update: native to_html via format_html kernel
(pandas-resident subset: single-level index/
columns, no formatters/notebook/render_links;
FloatArrayFormatter fixed-width + column trim +
engineering switch, %-format float_format incl.
%g/%e/%d/%s and width/flags, display.precision/
chop_threshold options, Arrow per-value float
formatting, adaptive datetime resolution and
timedelta long/even-days rules, named index/
columns rows, col_space styles, classes/border/
table_id, justify, show_dimensions, max_rows/
max_cols truncation incl. terminal fitted sizes;
index cells use display-option float format with
'.' decimal and na_rep="NaN" per pandas).
Byte-identical vs pandas over a 66-case corpus
and 300 randomized frames; @200kx12 default
1.62s vs pandas 18.17s. MultiIndex frames,
categorical/period/complex columns, tz-aware
datetimes, callables and file-like buffers
delegate to pandas.
Update: native to_json table orient + ISO dates
+ epoch date_units via format_json kernel
(date_mode/frac_digits/epoch_div/td_trim params;
ISO datetime fractional digits by date_unit with
truncation, ISO timedelta grouped fractions for
iso orients vs trimmed isoformat fractions in
table data, Table Schema fields with extDtype
rules, primaryKey only when index included and
unique, pandas_version "1.4.0"). Byte-identical
vs pandas over a 38-case corpus and 400
randomized frames (369 handled; categorical/
complex columns, table index-name overlaps and
tz-aware ISO delegate). @200kx12: table 0.26s
vs pandas 0.66s, iso 0.24 vs 0.26s, epoch-us
0.15 vs 0.18s. Also fixed a latent crash in the
to_json spec builder for Arrow/masked bool
columns with nulls (now delegates cleanly).
Correction: to_html release-build bench is
0.26s @200kx12 (the 1.62s figure was from an
unoptimized dev-profile build).
Update: native to_html MultiIndex + categorical
(Rust format_html: level-code specs resolved
against per-level target blobs formatted over
used uniques only, sparsify_labels +
get_level_lengths replicated over formatted
tokens with rowspan/colspan tags, MI-column
header plan rows with bug-compatible
colspan+style concatenation, header prefix
blanks; categorical columns formatted via
their internal values with the column engines).
Byte-identical vs pandas over a 29-case MI/cat
corpus and 300 randomized MI frames (213
handled; MI-cols horizontal truncation and
MI-index vertical truncation under sparsify
delegate). @200kx12 single-level bench
unchanged: 0.29s vs pandas 18.6s.
Update: native to_html tz-aware datetimes via
format_html kind 15 (wall-clock ns + per-value
UTC-offset seconds from Python; Arrow tz series
converted to numpy-backed DatetimeTZDtype for
wall time with Arrow validity retained for
<NA>). Per-value Timestamp string formatting
(fractional digits by value resolution, offset
truncated to minutes, e.g. LMT -04:56).
Byte-identical vs pandas over a 17-case corpus
and 250 randomized tz frames (all handled).
Update: native to_json categorical + complex
columns (format_json kinds 9 complex
{imag,real} with both-null when imag is
non-finite, 10 bool-with-validity; categorical
values formatted via internal values +
maybe_convert_objects so int categories with
missing render as floats, bool categories via
kind 10; table enum fields for categorical
columns/indexes with microsecond-floored
datetime enum values). Byte-identical vs
pandas over a 59-case corpus and 250 randomized
categorical frames (225 handled; float-category
table enums, categorical indexes with missing
values in columns/index orients, and bool
categorical indexes delegate). Complex indexes
delegate.
Update: native to_json tz-aware datetimes
(format_json kind 11: UTC ISO with Z suffix and
microsecond flooring in both ISO and epoch
modes, table "tz" field tokens with ujson
slash escaping; tz categories via internal
values). Also fixes a latent bug: ujson escapes
"/" in all strings, now replicated in
write_json_string. Byte-identical vs pandas
over a 29-case tz corpus; existing json/cat
corpora and fuzzers unchanged (369/400 and
225/250 handled).
Update: native to_json float-category table
enums (category float values passed to Rust
format_json and formatted with write_json_float
at the caller's double_precision, inf -> null;
covers categorical columns and indexes).
Byte-identical vs pandas over a 15-case corpus
incl. prec 0/3/15, big/small/inf/-0.0 values;
categorical fuzz handled count rose to 229.
Update: native to_json index missing-value
labels in columns/index orients (categorical
indexes with missing values for int/float/
string/datetime/timedelta/bool categories,
plain float indexes with NaN/Inf, object and
Arrow-string indexes via per-element label
conversion None->"None", nan->"nan",
NA->"<NA>", NaT->"null"; bool index labels
True/False via kind 13; complex index labels
via complex repr with non-finite-imag rule).
Fixed ISO datetime NaT index keys to quoted
"null". Byte-identical vs pandas over a
28-case corpus; complex/bool categorical
indexes in split orient still delegate.
Update: native to_json bool/complex indexes
in split/table orients (second index buffer
index_num2 in format_json; categorical bool
indexes via kind 10 validity values, complex
indexes via kind 9 real/imag buffers).
Byte-identical vs pandas over a 14-case
corpus; all prior json corpora/fuzzers clean.
Update: native to_html formatters (dict/list
callables and "__index__" formatter compiled
to boxed token codes: formatter applied once
per unique value in Python, tokens rendered
by Rust kind 7; per-dtype NA pre-emption and
the generic-path float leading-space quirk
replicated; non-string results delegate so
pandas raises its TypeError). Byte-identical
vs pandas over a 36-case corpus incl. list
form, int-label dict quirk, MI-index ignore
rule, categorical/Arrow/masked/tz paths.
Update: native to_html MI truncation corners
(MI-column horizontal truncation via the pandas
record/value insertion algorithm in the header
plan builder; MI-index vertical truncation
under sparsify via Rust ellipsis-row surgery
on sparsified level records/values, incl.
rowspan-across-ellipsis and boundary cases;
per-name col_space styles in the names row).
Byte-identical vs pandas over a 19-case corpus
and 300 randomized MI truncation frames (all
handled); prior MI fuzz handled rose to 243.
Update: native to_html notebook=True and
render_links (scoped-<style> block in Rust
with MI/name-dependent rules wrapped in
<div>; single-level column labels via
Index._format_flat for notebook; URL scheme
detection matching pandas _VALID_URLS with
raw-href/escaped-text link wrapping in the
cell writer). Byte-identical vs pandas over
a 22-case corpus; prior HTML corpora and
the 200kx12 bench (0.27s vs 18.3s) unchanged.
Update: merge outer 2M-row cap removed
(hash_join_mixed ord_limit now 0 from the
Python gate; ordered-outer counting sort is
memory-adaptive with a serial O(distinct)
path above 256k distinct keys instead of
per-chunk x distinct tables). Verified
byte-parity (values exact) vs pandas at
2.25M emitted rows for single-int-key and
multi-key outer merges, plus a 1.6M-row
string-key outer merge.
Update: native to_markdown via Rust
format_markdown kernel (tabulate pipe/github
subset: decimal/right numalign, floatfmt
spec formatting incl. grouping/percent,
homogeneous ns-datetime/timedelta frames as
float epochs, homogeneous bool frames as
1/0 floats, wcwidth-visible widths, pipe
multiline row splitting vs github raw
newlines, headers keys/list, index column;
other tablefmts and tabulate kwargs such
as colalign/maxcolwidths delegate).
Byte-identical vs pandas+tabulate over a
41-case corpus and 300 randomized frames
(198 handled; Arrow/masked columns with
nulls delegate, matching tabulate errors).
Update: native to_latex via Rust format_latex
kernel (Styler tabular/longtable subset:
default display formatting at styler precision
with na_rep/decimal handling, latex escaping,
caption/label/position wrapping, generated or
custom column_format, MI multicolumn/multirow
with clines, bold index rows, Styler
formatters dict/list/__index__/__columns__
compiled to boxed tokens, float_format str
and callable support). Byte-identical vs
pandas+jinja2 over a 45-case corpus and 300
randomized frames (295 handled). Also fixed
the analogous _headers_list line in
to_markdown to use selected positions.
Update: native to_xml via Rust format_xml
kernel (lxml subset: pretty/compact output,
xml declaration, root/row/column names with
prefix+namespaces, attr/elem column plans
from reset_index specs, na_rep fillna
semantics with NA marker tokens, lxml text/
attr escaping). Byte-identical vs
pandas+lxml over a 45-case corpus and 300
randomized frames (248 handled; etree
parser, stylesheets, compression and
invalid tag names delegate). Verified
only with lxml pip-installed (optdeps
scratch dir); tests skip without it.
Update: native to_excel via Rust format_excel
kernel (minimal stored-entry xlsx writer:
inlineStr cells, openpyxl-matching styles
for header/datetime/timedelta/date cells,
ExcelFormatter cell-plan transcription with
MI merges, freeze panes, startrow/startcol).
Parity is cell-level read-back via openpyxl
(containers carry timestamps, so raw bytes
differ run to run). Byte-identical read-back
vs pandas+openpyxl over a 34-case corpus and
250 randomized frames (234 handled; other
engines, tz-aware datetimes, ExcelWriter
objects and file-like buffers delegate).
Verified only with openpyxl pip-installed
(optdeps scratch dir); tests skip without it.
Update: native reindex/reindex_like/align/asfreq/at_time/
between_time/xs/select_dtypes/first_valid_index/
last_valid_index via Rust kernels (union-code and
sorted binary-search indexers, time-of-day filter,
typed validity scan, dtype-flag selection). Both-axes
single-block reindex mirrors pandas _reindex_multi
2-D promotion rules. Parity: 40-case corpus + 300-trial
randomized fuzz vs pandas (assert_frame_equal incl.
dtype/index-names/freq); benches at 1M rows: reindex
~200ms vs pandas ~170-200ms, first_valid 4.5ms vs 5.6ms,
at_time 0.4ms vs 3.5ms. Delegates remain for fill/method/
limit/tolerance reindex kwargs, tz-aware at_time,
duplicate-axis reindex, sparse columns.
Update: native dot (Rust exact i64 matmul; float delegates to BLAS by measurement, other dtypes delegate), equals (Rust typed NaN-aware scan + object/masked Python compares, dtype-exact), transpose/swapaxes (values transpose with single-dtype EA preservation for .T only, matching pandas swapaxes object quirk). Parity: randomized dot exactness (30 int + 30 float trials), equals corpus, transpose corpus vs pandas assert_frame_equal. Benches: int dot 5000x200x100 12.7ms vs pandas 59.6ms; float dot Rust 11ms vs BLAS 1ms (delegated).

Update: native compare via Rust typed diff masks (arrays_diff_mask_typed) + where-masking replicating pandas compare (identical-labels scope; permuted/mismatched labels and categorical-category mismatches delegate so pandas raises identical errors). Parity: corpus (align_axis 0/1, keep_shape/keep_equal, result_names, masked/arrow/datetime/complex-NaN, MI columns, 50k rows) vs pandas assert_frame_equal; 200k bench 5.3ms vs pandas 4.6ms.

Update: native hist/boxplot/plot subset via Rust histogram_counts + boxplot_stats kernels (exact matplotlib percentile/whisker/fliers semantics incl. percentile-tuple whis and autorange) with matplotlib drawing glue (pandas subplot/color helpers). plot is now a descriptor accessor (hf.plot.scatter/kind shortcuts) with line/bar/barh/scatter subset; other kinds/kwargs delegate. Parity: artist-data corpus (hist bins/density/cumulative/columns, boxplot vert/whis/dict/patch_artist, plot line/bar/barh/scatter incl. legend/xlabel/xlim) vs pandas. Verified with matplotlib 3.9.4 in scratch optdeps only; tests skip without it.

Update: native to_string via Rust format_string kernel (typed cell specs, column-adaptive float fixed/sci formatting with trim, two-stage fixed-width justify, MI headers/index sparsify, truncation dot row/col, show_dimensions). Python plan mirrors DataFrameFormatter (headers/index label strings, col_space, truncation positions, formatter boxed tokens). Parity: ~30-case corpus + 200-trial fuzz vs pandas byte-identical; delegates: line_width, terminal-fit max_rows/cols==0, complex/sparse cols, string float_format with object/ext-float cols (pandas TypeError quirks), East-Asian width option, chop_threshold option.

Update: native info via Rust format_info kernel (verbose/nonverbose tables, dtype counts, _sizeof_fmt memory string with pandas memory_usage accounting) + Rust valid_counts_typed non-null counts. Parity: byte-identical vs pandas across default/verbose/memory modes (incl. deep), empty frames, MI index/columns, >max_info_columns truncation, stdout routing.

Final delegation audit (updated): to_pickle is now native (stdlib pickle dump of the underlying frame with pandas-identical compression/protocol handling; byte-identical payloads vs pandas), to_parquet is native via pyarrow Table.from_pandas + write_table for engine auto/pyarrow (DuckDB-resident via relation.write_parquet; fastparquet/partition_cols/storage_options delegate), sparse/flags/style construct the pandas accessor objects directly, float dot uses the Rust f64 matmul at all sizes (BLAS only previously won on speed for large f64; correctness parity kept), reindex fill_value/method/limit/tolerance are native via Rust asof_positions (nearest delegates), to_string line_width wrapping is native in the kernel. Remaining delegates are framework-bound subsets: plot area/pie/hexbin/kde/subplots/by/secondary_y (MPLPlot stacker/legend machinery), to_string complex cols + terminal-fit max_rows/cols==0, pickle storage_options/zip/zstd compression, xarray edge cases beyond the direct Dataset builder, Stata kmp (proprietary; pandas also cannot write it), to_gbq (needs GCP credentials).

Update: plot area/pie/hexbin/kde + subplots (bool and grouped-list) now native (MPLPlot stacker/legend/subplot-adornment replication; Rust kde_eval exact vs scipy gaussian_kde for scott/silverman/scalar bandwidths, scipy-gated like pandas). Reindex method=nearest + float/string/decreasing monotonic indexes native via Rust asof_positions (+f64 variant) and bisect path. Remaining delegates: plot by=/secondary_y (twin-axis grouping), to_string complex cols + terminal-fit max_rows/cols==0, reindex method on non-monotonic/duplicate indexes (pandas raises or restricts), pickle storage_options/zip/zstd compression, parquet fastparquet/partition_cols, xarray edge cases beyond the direct Dataset builder, Stata kmp (proprietary; pandas also cannot write it), to_gbq (needs GCP credentials).

Update: Sort+Head regression fixed. (1) DuckDB-resident sorts keep lazy order() by default (HYBRIDFRAME_DUCKDB_SPILL_SORT_MIN_ROWS now defaults off): re-measured at 1M rows, lazy order+limit and lazy full materialization beat the Rust spill route for numeric (10.6ms vs ~200ms sort+head), string, datetime and multikey sorts. (2) Pandas-resident spill threshold raised 1M -> 8M rows (in-memory parallel argsort matches/beats spill below that; spill remains the OOM-scale route). (3) sort_values on large pandas-resident frames now defers via a pending-sort state: head()/limit() consume only the Rust argsort indices (no full-frame take), _to_pandas/_native_ready/head/limit/tail/to_string/equals flush it. Measured 1M rows: sort+head 2.6ms vs pandas 135ms; sort+materialize 15.6ms vs pandas 133ms.

Update: STRUCT treatment. Arrow struct columns (DuckDB STRUCT materialized as struct<...>[pyarrow]) now sort natively: _sort_key_views flattens struct keys to per-field views (numeric/string/datetime/bool/date fields with null handling), ascending expanded per field. Previously struct sorts crashed in pyarrow argsort. Object-dtype dict structs delegate to pandas (which itself raises TypeError on dict comparison). Struct groupby works via the DuckDB SQL path.

Update: lazy pending-plan layer. On large pandas-resident frames, filter/groupby_agg/sort_values now defer into a pending plan (flushed stepwise by _to_pandas/_native_ready/head/limit/tail/to_string/equals; engine conversion via @_ensure_engine is bypassed while a plan is pending in both the Rust WrappedMethod and the Python fallback). When the plan matches filter(col > const) -> groupby_agg(2 string keys, mean) -> sort desc -> head/limit, _try_fused_chain executes the Rust native_chain_groupby kernel in one pass (previously only wired into benchmarks/native_chain_bench.py). Measured 1M rows: fused chain matches pandas exactly; Sort+Head overall: pandas-resident deferred sort 2.9ms, parquet-resident (DuckDB lazy order+limit) 10.2ms vs pandas 133ms.

Update: to_string complex columns are native (Rust kind-12 complex formatting replicating FloatArrayFormatter complex path incl. _trim_zeros_complex padding quirks and NaN-part handling; string float_format with complex still delegates to pandas' % semantics). Remaining delegates: plot by=/secondary_y, to_string terminal-fit max_rows/max_cols==0, pickle storage_options/zip/zstd, parquet fastparquet/partition_cols, xarray edge cases, general lazy DAG beyond the pending-plan filter/groupby/sort chain, Stata kmp, to_gbq.

Update: correctness fixes from the Polars comparison. (1) Order-dependent ops (cumsum/cumprod/cummin/cummax/diff/rolling/time_series_impute without datetime_col) no longer use DuckDB windows with ORDER BY (SELECT NULL) - unordered windows silently scrambled frame order on DuckDB-resident frames; they now materialize in scan order and run the Rust kernels (explicit order_by still uses the DuckDB window). idxmin/idxmax DuckDB ROW_NUMBER shortcuts removed for the same reason. (2) join() coalesces join keys like pandas merge in all routes (native hash join plain-numpy and Arrow assemblies, decimal join, and the DuckDB SQL select list), with _x/_y suffixes for overlapping non-key columns and right-key fill for right/outer joins; duplicate-label frames keep the legacy SELECT * path.

Update: plot by= grouping native for line/bar/barh/area via pandas reconstruct_data_with_by (MI-column reconstruction, one axes per (group, column), sharex defaulting off with by, area+by stacked ValueError replicated). Pie/kde/scatter/hexbin by= delegate (pie/kde by= are broken in pandas itself with AttributeError/KeyError, preserved via delegation).

Update: to_string terminal fitting native (max_rows/max_cols=0 screen fitting incl. _fit_strcols_to_terminal_width column dropping in the Rust kernel, fitted rows/cols computed Python-side from shutil.get_terminal_size mirroring _calc_max_cols/rows_fitted). Verified byte-identical vs pandas at 40x10/25x10/80x24/30x8 terminals across max_rows=0, max_cols=0, line_width combos and show_dimensions.

Update: plot secondary_y twin-axis native for line/bar/barh/area (twinx creation with shared line/patch getters, left-axis hiding when the first series is on the right, (right) label marking, per-axes stacking priors, right-axes return semantics for all-secondary). Scatter/hexbin ignore secondary_y like pandas; pie/kde delegate it.

Update: to_pickle zip/zstd/tar compression native (mirrors pandas get_handle: _BytesZipFile entry-name inference + ZIP_DEFLATED default, _BytesTarFile mode/arcname inference incl. .tar.gz/.bz2/.xz variants, zstandard stream when the library is present else delegate to pandas ImportError). Verified: zip payloads byte-equal (entry names follow pandas inference), zstd files byte-identical, tar read-back equal (bytes differ only by archive entry name from the output filename).

Update: to_parquet partition_cols native via pyarrow write_to_dataset (hive partitioning mirroring pandas PyArrowImpl.write, incl. schema-kwarg routing to from_pandas and df.attrs PANDAS_ATTRS metadata merge on both paths). Verified: partition directory structures match pandas (modulo random file UUIDs), read-back frames equal, attrs preserved.

Update: pending-plan generalization. The fused chain kernel now takes agg_code (mean/sum/count/min/max - Acc min/max accumulation fixed), sort direction, and filter_op (>, >=, <, <=, ==) parameters; the Python pattern matcher accepts select() steps in the chain (plain-column selects are deferred into the plan and validated against needed columns). Pickle storage_options: non-empty options on local paths/file-likes now raise pandas' exact ValueError natively instead of delegating; empty dict is ignored as in pandas; URL paths still delegate.

Update: info memory accounting is now computed by the Rust memory_usage_total kernel (per-column kind/itemsize/extra specs + index bytes from RangeIndex getsizeof formula and MultiIndex level/code/name accounting), replacing the pandas DataFrame.memory_usage call. Deep mode is kernel-handled except object/string columns and object indexes/categories, which delegate the whole info call.

Update: pending plan generalized further - assign() and set_index() now defer into the plan (large pandas-resident frames), tail() flushes stepwise, and the fused matcher tolerates assign/set_index ops (pre-groupby assigns/drops/renames touching needed columns gate to stepwise; scalar assigns and set_index after grouping apply to the fused result in recorded order).

Update: external-fuzz parity fixes (engine consistency). (1) DuckDB value_counts now filters IS NOT NULL when dropna=True. (2) DuckDB groupby_agg: SUM wrapped in COALESCE(...,0) so all-NA groups give 0.0 like pandas, and results ORDER BY group keys (NULLs last) matching the pandas-route sort. (3) All-null (parquet null-type) columns are recorded at from_parquet via pyarrow schema and restored to object/None on materialization instead of DuckDB INTEGER/int32. (4) describe() on DuckDB-resident frames materializes and returns pandas-shaped describe (SUMMARIZE schema removed). (5) resample fallback detects a stored __index_level_0__/index datetime column from parquet sources. (6) pct_change emits pandas' FutureWarning exactly when pandas would (non-leading NA in numeric data) from every route and suppresses the fallback's duplicate. (7) from_pandas(copy=False) frames detach copy-on-write at first _to_pandas() so in-place ops never mutate the caller's DataFrame. Regression suite: test_hybrid_frame_parity.py (7 tests).

Update: to_xarray edge cases moved into the native gate. _try_native_to_xarray now mirrors xr.Dataset.from_dataframe exactly (coords-first construction, per-column assignment order, extension columns last on single indexes and numpy-scattered on MultiIndexes, maybe_promote fill semantics, remove_unused_levels/categories cleanup): single-index/column name collisions, MI level-name collisions, duplicate level names, missing (negative-code) level entries, partial grids across bool/datetime/object/int/float/complex/timedelta/masked dtypes, 3-level MIs, unused levels/categories all build natively; duplicate columns and duplicate MI tuples raise xarray's exact ValueErrors natively. Grid scatter positions are computed by the new Rust xr_flat_indices kernel (negative codes wrap like NumPy fancy indexing). Remaining delegates in this path: kwargs (pandas signature TypeError), missing-xarray ImportError, grids over 8M cells (memory guard).

Update: exhaustive-audit fixes (C1/M3/M4 + lows). C1: filter parser recursion capped (Rust MAX_FILTER_DEPTH=256 via depth-guarded wrappers on parse_not/parse_factor/parse_primary/parse_atom; Python mirror guard at 300; _parse_sql_filter prescan raises HybridFrameError beyond 128 parens / 256 NOT or unary-minus runs / 100 CASE nesting) - deep expressions previously segfaulted (exit 139), now raise cleanly. M3: resample accepts Arrow-timestamp indexes (kind M) in native var/weekly/fixed paths and the pandas fallback, fixing resample after set_index on parquet frames. M4: set_max_memory_gb coerces/validates (finite, >=0) and raises HybridFrameError without poisoning global state. L2: clipboard subprocess timeout=30. L3: from_pandas(None/non-DataFrame) and filter(None) raise HybridFrameError. L7: MemoryTracker logger typo fixed. M1: filter docstring strengthened (full SQL surface incl. subqueries; never untrusted input). Regression suite: test_hybrid_frame_security.py (incl. subprocess SIGSEGV regression).

Update: audit close-out (all C/H/M/L items). H1: alloc_uninit replaced by zero-initialized alloc_zeroed - buffers are sound even on early-return/panic paths; rayon pool lock uses poison recovery. Remaining unwrap() sites are on guarded/infallible constructions (exact-size try_into, is_some-guarded refs, scalar Some-arms) and panic-unwind to a catchable PanicException (release profile has no panic=abort). L8: cargo clippy --release -- -D warnings exits 0 (295 warnings -> 0; machine fixes applied, identical-block/comparison/push-loop sites hand-fixed, documented crate allows for pyo3-shape lints useless_conversion/type_complexity/too_many_arguments and parallel-buffer needless_range_loop). M1: filter(strict=True) added - restricted AST grammar only, evaluated locally, HybridFrameError otherwise. M2: >60%-of-RAM materializations emit a user-visible UserWarning (OOM guard refuses above available RAM as before); default chunking threshold stays opt-in via set_max_memory_gb. L1: pct_change emits no warning on any route (pad-fill values unchanged). L4: groupby shortcuts/agg accept numeric_only with pandas parity (incl. TypeError text); eval/query exception types intentionally remain byte-identical to pandas (SyntaxError/UndefinedVariableError parity). L5: coalesced int merge keys cast back to int when complete on the plain-numpy join path. L6: backtick-quoted identifiers supported in both filter tokenizers (double-quoted already worked). Residual by-design delegations (correct output, not bugs): fastparquet engine (pandas), remote pickle storage_options URLs (pandas/fsspec), plot pie/kde by= (broken upstream in pandas), scatter/hexbin by= (pandas semantics degenerate - single axes), xarray grids >8M cells, Stata KMP (pandas itself cannot write it), to_gbq (needs GCP credentials).

Update: Anneal adopted as the formal-verification tester for Rust (google/anneal, cargo-anneal 0.2.0-alpha.17 pinned; clone kept at ~/.local/share/opencode/files/anneal, not vendored). scripts/anneal_verify.sh + .github/workflows/anneal.yml (ubuntu-24.04, manual/weekly) + docs/ANNEAL.md. Local macOS: frontend installs and cargo anneal init works, but toolchain setup is x86_64-Linux-only (local-archive needs a Nix build; Nix on macOS needs sudo) - CI is the execution path. Whole-crate verify fail-closed on alpha scope ([profile]/pyo3+rayon deps); selected-unit Profile v1 path for decide() scaffolded in anneal/ (Spec.lean property authoring is the next step).
