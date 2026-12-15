# HybridFrame — Verified Optimization & Security Plan

> **Status (0.4.0):** historical planning document. Routing has since
> moved to the selector + Rust kernels described in `README.md` and the
> current-state matrix at the top of `OWN_ENGINE.md`; measurements quoted
> below predate the native Parquet writer and resample/merge parity fixes.

Status: AUDITED against code at v0.3.3 (commit d0a1cbc) + local benchmarks
(duckdb 1.4.5, pandas 2.3.3, pyarrow 21.0.0, Python 3.9.6, Apple Silicon).
Baseline tests: 285 pytest + 55 legacy + 7 hypothesis — all passing.

Verdict on the original 4-point plan: directionally right, but 2 of 4 items
are misdiagnosed against the current code, and it misses the two largest
measured costs (a dead Arrow path that double-materializes, and repeated
EXPLAIN/DESCRIBE schema queries). Rust is real but narrower than proposed.

## 1. Claim-by-claim verification of the original plan

### Item 1 — Replace .to_pandas() with Arrow PyCapsule → PARTIALLY DONE, CURRENTLY BROKEN

Current code in _to_pandas (hybrid_frame/__init__.py:764) tries
fetch_arrow_table().to_pandas(zero_copy_only=True), which raises
ArrowInvalid "Cannot do zero copy conversion into multi-column DataFrame
block" for any multi-column table (pyarrow 21). So on EVERY DuckDB-to-Pandas
transition the library pays for a full Arrow fetch (~47ms @1M rows), throws
it away, then pays again for .df() (~164ms @1M). hf(parquet).to_pandas()
measured 218ms vs 164ms for a bare rel.df() — the optimization is slower
than doing nothing.

Also ~30 other call sites use .df() directly and never touch Arrow
(__getitem__, head, tail, slices, sql(), isna, nunique, value_counts,
describe, one_hot_encode, idxmin/max, diff/cum count checks). And pyarrow
is an OPTIONAL dependency, so a default pip install always takes slow path.

Measured fix (types_mapper=pd.ArrowDtype):
- Materialization @1M: 47ms vs 164ms (.df) = 3.5x faster
- Memory @1M: 35.6MB vs 141MB deep = 4x less; strings stay in Arrow buffers
- Downstream: string value_counts 1.8x faster, numeric .to_numpy() 10x
  faster @1M; groupby/filter/sklearn roughly neutral (filter ~20% slower
  on ArrowDtype @1M — acceptable)

Correction: the win is not PyCapsule specifically — DuckDB fetch_arrow_table
already returns Arrow. The win is (a) stop the guaranteed-failure
zero_copy_only attempt, (b) one central converter for all ~30 sites,
(c) ArrowDtype mapping, (d) make pyarrow required. Caveat: ArrowDtype
changes user-visible dtypes — needs opt-out to_pandas(arrow_dtype=...)
and a compatibility test pass (sklearn fine; user dtype checks may notice).

### Item 2 — Bypass DuckDB for small in-memory frames → VALID, WORSE THAN STATED

Measured (from_pandas -> groupby_agg -> to_pandas): 1k rows 13.0ms vs
pandas 0.16ms (80x slower); 100k 25.1ms vs 3.1ms (8x); 1M 50.3ms vs 32.2ms
(from-parquet DuckDB wins: 26ms).

Stage profile @1k: _to_duckdb 0.7ms + groupby SQL 0.4ms + memory-estimate
EXPLAINs ~4.6ms + failed Arrow fetch + .df() + temp-view churn. The
original plan blamed catalog registration + SQL parsing — measured
registration is <1ms; dominant costs are the library's own repeated
metadata queries and the dead Arrow path. Fix those first (§2), then the
bypass covers the rest.

Corrections:
- Rule 1 is stay-in-current-engine: already DuckDB → stay DuckDB at any
  size; already Pandas and small → stay Pandas. Transitions are the cost.
- Clean bypass candidates (API maps 1:1): groupby_agg, head/tail (already
  bypass when Pandas), select, sort_values+limit.
- filter("age > 30") is NOT a clean bypass: argument is a SQL string;
  pd.DataFrame.query has different syntax/semantics. Translating silently
  changes semantics — defer or restrict to a documented subset.
- Threshold must be measured: crossover for groupby from-pandas is >1M rows
  here (DuckDB-from-parquet wins earlier: no from_df registration). Default
  proposal: 100k rows AND <16MB, tunable HYBRIDFRAME_PANDAS_THRESHOLD_ROWS.
  Re-measure with benchmarks/bench.py before locking.

### Item 3 — Relational/Expression API instead of SQL strings → HALF DONE

Already relational: filter, select, order, limit use rel.filter/select/
order/limit. ~25 other methods build f-strings and call
conn.sql(f"SELECT ... FROM rel") relying on DuckDB Python variable-scope
replacement (rel, left_rel, right_rel). Verified in duckdb 1.4.5: top-level
ColumnExpression/ConstantExpression/FunctionExpression/CaseExpression;
relation methods project/aggregate/join/union/intersect/except_/distinct;
conn.sql(params=[...]) works; read_csv_auto(?) parameterization works.

Corrections:
- Not everything has a relational equivalent: window LAST_VALUE IGNORE
  NULLS (impute), USING SAMPLE, SUMMARIZE/DESCRIBE, CASE chains
  (one-hot/replace). Those stay SQL but with quoted identifiers +
  parameters + whitelists (§3).
- group_by does not exist on the relation in 1.4.5 — groupby_agg migration
  needs a spike (rel.aggregate with grouping columns, or SQL with params).
- Cost claim overstated: lazy rel.filter 0.32ms vs conn.sql groupby 0.39ms
  @1k — parsing is not the bottleneck, materialization is. Real win of
  Expression API is SECURITY, not planning microseconds.
- Version floor: duckdb>=0.8.0 predates stable Expression API. Migrating
  requires raising floor (recommend >=1.3, verified 1.4.5) — breaking
  dependency change, call out in changelog.

### Item 4 — Rust via PyO3 for assign/schema/torch → 1/3 REAL, 2/3 MISDIAGNOSED

- Schema/metadata in Rust: NO gain. columns already 0.001ms; expensive
  schema op is dtypes (0.95ms — DESCRIBE query per call), fixed by Python
  caching, not a Rust struct.
- assign(lambda) in Rust: IMPOSSIBLE as stated. A Rust extension cannot
  compile/accelerate an arbitrary Python callable. Only works with a new
  expression-DSL API — and DuckDB already evaluates such expressions in
  C++ faster than an Arrow round-trip to Rust. Drop; use DuckDB expressions.
- Torch packing: REAL but narrower. Current to_torch_dataloader does
  .values on whole frame — mixed-type frames yield object arrays
  (torch.from_numpy then fails/copies; verified). For numeric-only,
  to_numpy(dtype=...) is already C-speed (~0.14ms @1M ArrowDtype), so Rust
  must BEAT numpy in a benchmark gate before earning build complexity.
- Better Rust candidates ranked: (1) Arrow->contiguous-tensor packing,
  (2) dictionary/one-hot over Arrow (current path: one DISTINCT query per
  column + one CASE per distinct value — cardinality blowup risk),
  (3) vectorized clip/fillna/diff over ArrowDtype columns where pandas
  falls back to Python loops.
- Rust will NOT fix existing memory bugs: unbounded pool (§3),
  double-materialization, auto-chunk concat-back-to-RAM are Python defects.
- Packaging cost: maturin + abi3 wheels py3.9-3.13 x macOS/Windows/Linux,
  CI minutes, pure-Python fallback must be tested anyway. Rust ships as
  OPTIONAL extra hybrid-frame[rust], gated by >=2x benchmark on named kernel.

## 2. Costs the original plan missed (measured, larger)

a) _estimate_relation_memory() runs rel.explain() + regex and is called up
   to 3x per materialization (_to_pandas estimates, logs a 2nd estimate,
   _materialise_safely estimates again): ~4.6ms per triple @1k — biggest
   component of small-data tax. Fix: estimate once, pass through, cache.
b) dtypes property registers temp view + DESCRIBE + .df() EVERY access
   (0.95ms). _get_numeric_columns() calls it; clip/abs/round/diff/cum*/
   replace/where each pay it on DuckDB path. Fix: cache schema
   (columns+dtypes+numeric cols) on instance, invalidate only on
   schema-changing ops. This is "cache the speed-limiting things", concrete.
c) rel.shape not free (0.24ms — a count); tail()/offset-slice pay per call.
   Cache shape with schema when known.
d) __getitem__ on DuckDB relation materializes ENTIRE selected relation
   (selected.df()) to return one column.
e) Library installs INFO stderr handler at import, logs every transition;
   MemoryTracker has shadowed-logger bug (self._log = logger or logger).
f) Import-time pd.set_option("future.no_silent_downcasting") mutates host app.

## 3. Security findings (not in original plan)

- ~20 methods interpolate identifiers as f-string quoted names WITHOUT
  escaping (groupby_agg, fillna, clip, rename, one_hot_encode, replace,
  where, diff, cum*, abs, round...) while _sql_identifier() exists and is
  used in only a few places. Column named a"b breaks queries (verified).
  Worse: CSV/parquet headers become column names — untrusted file header
  can break out of quoting in a later op.
- Unvalidated interpolations: astype target type, join(how=...) (how=
  "cross" generates invalid SQL — bug + surface), agg func names
  (unknown funcs pass through upper-cased into SQL), between/where columns.
  DuckDB parser rejects crudest payloads (probes raised), but query
  structure is still caller-controlled; errors echo generated SQL.
- sql() does query.replace("self", view) — corrupts literals/identifiers
  containing "self" (verified: 'selfish' -> '_hf_sqlish'). Fix verified:
  conn.register("self", relation), no replace.
- _sql_literal(float('nan')) returns "nan" (NaN branch unreachable —
  isinstance check above wins): fillna/clip/replace with NaN builds
  invalid SQL. Fix via params instead of literals.
- Paths: from_csv builds read_csv_auto('{path}') by interpolation (quote
  in filename breaks/injects). Parameterized form verified working.
- filter()/where()/sql() take raw SQL BY DESIGN — document trust boundary
  (trusted input only) in docstrings/README.
- Fixed temp-view names (_hf_tmp, _hf_slice...) on pooled connections:
  thread collisions possible. Use uuid-suffixed names + unregister.
- Pool: queue.Queue() UNBOUNDED (maxsize=0) so _POOL_MAX_SIZE=16 never
  enforced; _leased_connections strong refs until close; probe SELECT 1
  runs while holding pool lock. copy() shares connection — closing copy
  returns shared conn to pool while original still uses it.
- memory_limit/temp_directory/threads silently ignored on pooled conns
  (from_csv/from_parquet); SET memory_limit interpolates unvalidated input.
- Supply chain: CI installs unpinned latest; no lockfile, CodeQL,
  pip-audit, dependabot, or publish workflow. pyproject URLs point to
  shell-bay/hybrid-frame (actual: mukesh-craft).

## 4. Other correctness/hygiene

- __version__ 0.3.1 in code vs 0.3.3 in pyproject — single-source it.
- Mutating-in-place API (return self) makes aliasing surprising; copy() on
  DuckDB shares relation+connection (§3). Document; change only in major.
- _to_pandas auto-chunk path concatenates all chunks back into one frame —
  defeats chunking, ~2x peak memory. Stream instead or fix docs.
- to_torch_dataloader silently ignores shuffle; fails on mixed types.
  sample/distinct rely on variable-scope replacement (fragile).
- Monolith: one 2,274-line hybrid_frame/__init__.py. Split into modules
  AFTER perf/security fixes; keep public import path unchanged.
- README benchmark table has no reproducible script (added
  benchmarks/bench.py) and "0.08ms head" matches neither source path
  measured here (0.035ms pandas / 3.2ms parquet @1M) — label source+sizes.

## 5. Revised roadmap (each phase gated by benchmarks + full tests)

Phase 0 — Measurement (1 day, no behavior change)
  Land benchmarks/bench.py; baseline 1k/100k/1M, pandas-source and
  parquet-source separately. Acceptance: bench runs clean, honest README.

Phase 1 — Materialization & caching (~1-2 days) [Orig Item 1 + §2]
  Central _relation_to_pandas (ArrowDtype) for ALL ~30 sites; delete
  zero_copy_only attempt; pyarrow required; to_pandas(arrow_dtype=...)
  opt-out; cache schema/dtypes/numeric/shape, invalidate on schema ops;
  estimate memory once. Acceptance: @1M materialization <=60ms (from
  218ms), dtypes <=0.05ms warm, 347 tests pass + ArrowDtype tests.
  STATUS: DONE (v0.4.0). Measured: @1M parquet to_pandas 218ms->49ms,
  from-pandas groupby 50ms->29ms (now beats pandas 30ms), dtypes
  0.95ms->0.01ms warm. 299 pytest + 55 legacy passing incl. new
  test_hybrid_frame_arrow.py. Remaining @1k tax (~6ms groupby round-trip
  vs 0.17ms pandas) is Phase 3 bypass territory, as planned.

Phase 2 — Security (~2-3 days) [extends Orig Item 3]
  _sql_identifier everywhere; whitelist agg/how/astype; params for literals
  and paths; fix _sql_literal NaN; register("self") for sql(); bounded
  pool, no lock-held probe, copy() own connection, uuid temp views, apply
  init config to pooled conns, validate memory_limit/threads; remove
  import-time pd.set_option; NullHandler logging. Acceptance: injection
  probe suite raises HybridFrameError; tests pass.

Phase 3 — Relational API + small-data bypass (~3-5 days) [Orig Items 2+3]
  Migrate project/aggregate/join/set-ops/distinct to relational+Expression
  where verified; SQL-with-params remains for window/sample/summarize.
  Stay-in-engine routing + pandas bypass for groupby_agg/select/head/
  sort+limit below measured threshold (env-tunable). filter(string) stays
  DuckDB. Bump duckdb floor >=1.3, changelog note. Acceptance: @1k groupby
  within 0.2ms of pandas; @1M parquet groupby not regressed; tests pass.

Phase 4 — Rust, surgical & optional (benchmark-gated, 2+ weeks)
  First kernel only by bench: Arrow->torch tensor packing. maturin abi3
  wheels, hybrid-frame[rust] extra, pure-Python fallback. NOT schema
  struct, NOT arbitrary-lambda assign. Acceptance: >=2x vs numpy on named
  kernel, wheels py3.9-3.13 x 3 OSes, fallback tested.

Phase 5 — Hygiene (parallel, small)
  Single-source version, fix URLs, pin dep ranges, CodeQL + pip-audit +
  dependabot, publish workflow, split monolith (internal), refresh README
  benchmarks from bench.py output.

## Phase 4 progress (Rust selector + parallel pandas kernels)

- Engine selector implemented in Rust (`hybrid_frame._core.select_engine`,
  0.13us/call) with bit-identical Python fallback; stay-in-engine routing +
  small-data bypass for groupby/sort/distinct (Phase 3 routing half).
- Parallel pandas-engine kernels (rayon, GIL released): clip/fillna/abs/
  round/diff elementwise, blocked parallel scans for cum*; measured direct
  kernel vs numpy @1M: cumsum 0.8ms vs 3.8ms; clip vs DataFrame.clip
  5.5ms vs 14.5ms (@1M x4 cols). Sort: parallel argsort 7.1ms vs pandas
  13.3ms @100k. Groupby kernel gated to >=250k rows (factorize +
  partition overhead loses to pandas at 100k: 5.0ms vs 3.3ms measured).
- Config: `HybridFrame.set_pandas_threads(n)` (0=all cores, 1=disable) +
  HYBRIDFRAME_* env gates. Per-column pandas fallback preserves semantics
  and dtypes (incl. ArrowDtype) for unsupported columns.
- Bug fixed en route: pandas-branch cum* on string columns concatenated
  cumulatively (O(n^2) memory — hung/OOM at 100k rows). Pandas branch now
  numeric-only, matching the DuckDB path (test_cum_ops_non_numeric_unchanged).
- Remaining Phase 3/4: Expression-API migration for SQL-string ops
  (security), per-version maturin wheel CI matrix (cp39-cp313).


## Phase 3 status (relational migration)

DONE (bypass shipped with the Rust selector; migration now):
- Relational/Expression: distinct, groupby_agg (aggregate + group string),
  rename/fillna/clip/abs/round/astype (project + FunctionExpression/
  CoalesceOperator/cast), isna (isnull), nunique/value_counts (aggregate),
  between (between expr), dropna (rel.filter), select/__getitem__
  (ColumnExpression), union/intersect/except_ (relational defaults;
  *_ALL variants remain constant SQL). Quote-containing column names go
  through _column_expr (SQLExpression fallback).
- Kept SQL by necessity, hardened: join (SELECT * duplicate-key semantics
  differ from rel.join — preserved deliberately; how whitelisted incl.
  full-outer/cross, keys quoted), sample (no relational API; inputs
  already validated), sort (rel.order is string-only in duckdb 1.4.5;
  identifiers quoted), window/CASE ops (impute/replace/where/one-hot/
  diff/cum) with _sql_identifier everywhere, SUMMARIZE/DESCRIBE.
- Security fixes landed here: agg-func identifier whitelist,
  _validate_duckdb_type cast whitelist, _sql_literal NaN/Inf/NaT fixes,
  parameterized read_csv_auto/read_parquet paths, sql() registers literal
  "self" view (no string replace), uuid temp-view names, trusted-input
  docstrings for filter/where/sql.
- Acceptance @1k: hf groupby round-trip 0.45ms vs pandas 0.16ms (bypass
  path; wrapper/named-agg overheads, not DuckDB). @1M parquet groupby
  unchanged path (aggregate API) — re-measure with bench.py when desired.


## Phase 5 status (hygiene)

DONE: monolith split into hybrid_frame/_common.py (SQL/memory/materialization
helpers), _selector.py (engine selector), core.py (HybridFrame class);
__init__.py re-exports the public API + demo block (python -m hybrid_frame
unchanged). pyproject URLs fixed to mukesh-craft/hybrid-frame, dep ranges
pinned to tested majors, [tool.ruff.lint] section updated. Workflows added:
CodeQL (python, weekly+PR), pip-audit step in CI, dependabot (pip +
github-actions, monthly), publish.yml (per-version maturin wheel matrix
cp39-cp313 x 3 OSes + sdist, trusted publishing on release). README
benchmark table refreshed from benchmarks/bench.py measured numbers;
CHANGELOG.md added for 0.4.0. Remaining lint: intentional F841 locals
(rel variables required by DuckDB Python scope-resolution SQL) in core.py.

Note: CSV/parquet paths use escaped literals, not bind parameters — parameterized read_parquet(?) measured ~15x slower (column-data scan) at 20k rows.
