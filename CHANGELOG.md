# Changelog

## 0.4.0 (unreleased)

### Added
- Native Rust Parquet writer (`hybrid_frame._core.write_parquet_rust`):
  codecs (uncompressed/snappy/gzip/zstd/brotli/LZ4_RAW), dictionary
  encoding (incl. struct string leaves), column statistics,
  `ARROW:schema` embedding, Hive `partition_cols`, and `schema=` casts.
  Gated type coverage: all integer widths (plain/masked/Arrow), floats
  incl. float16, plain + dictionary strings, binary, timestamps
  (s/ms/us/ns, tz-aware), date/timedelta/period, decimals, structs
  (leaf expansion), and lists nested up to 39 levels (level packing widens at depths 16 and 32). Index
  preservation for named/datetime/timedelta/period/MultiIndex indexes.
  Everything outside the gate delegates to pyarrow with identical
  behavior; gated writes are dual-reader (pyarrow+fastparquet)
  parity-tested against pyarrow-written references.
- Rust kernel breadth: hash joins (incl. ordered outer), native chain
  fusion (filter -> groupby -> top-k), rolling/ewm/expanding/resample,
  corr/cov/moments, melt/pivot/stack, native CSV/JSON/HTML/Excel/HDF/
  Stata(117)/ORC/SQL writers, and a pandas-shaped plot family.
- Public API audit: all 209 pandas DataFrame public names are present
  on HybridFrame (delegated subsets documented in OWN_ENGINE.md).
- `filter(strict=True)` whitelist mode; SQL-filter depth guards.
- Anneal formal-verification CI (`.github/workflows/anneal.yml`) for
  the engine-selector `decide` function (see docs/ANNEAL.md).

### Fixed
- Merge: masked-int key matching across float/int views, coalesced key
  dtype promotion (int32+int64 -> int64), sorted outer order with NA
  keys last.
- Resample aggregations return a DatetimeIndex (with freq and tz)
  instead of a RangeIndex plus index column; `resample(level=...)`
  supported for MultiIndex datetime levels.
- Rust memory safety: zero-initialized allocation in kernels, pool
  lock poison recovery, float-format hardening; clippy `-D warnings`
  clean.

### Performance
- DuckDB->pandas materialization now uses Arrow-backed dtypes by default
  (``to_pandas(arrow_dtype=False)`` for classic numpy/object dtypes):
  ~3-4x faster, ~4x less memory. Fixed a dead ``zero_copy_only`` path that
  double-materialized every transition.
- Schema metadata (``dtypes``/``shape``) cached per relation (~100x faster
  repeated access); memory estimated once per materialization.
- Rust core (``hybrid_frame._core``, optional at runtime with pure-Python
  fallback): engine selector policy, parallel numeric packing for ML/torch
  export, parallel pandas-engine kernels (clip/fillna/abs/round/diff,
  blocked parallel cum* scans, parallel argsort, hash-sharded groupby)
  controlled by ``HybridFrame.set_pandas_threads(n)``.
- Small-data engine bypass: groupby/sort/distinct stay in pandas below
  configurable thresholds instead of paying DuckDB transition costs.
- Bounded connection pool; metadata-only operations no longer transition   engines (selector-driven routing).

### Changed (breaking dependency floors)
- Requires ``duckdb>=1.3``, ``pandas>=2.0``, ``pyarrow>=14`` (now required).
- ``sql()`` registers the frame as literal ``self`` (no string replacement).

### Security
- Relational/Expression API migration for most DuckDB operations; remaining
  SQL builders quote identifiers via ``_sql_identifier``.
- Whitelists for aggregation functions, join types, and cast target types;
  parameterized CSV/parquet file paths; fixed NaN/Inf/NaT SQL literals;
  uuid temp-view names; trusted-input documented for ``filter``/``where``/``sql``.

### Fixed
- Cum* operations on the pandas path no longer concatenate string columns
  (O(n^2) memory); non-numeric columns are left unchanged, matching DuckDB.
- ``sort_values`` per-column ascending lists on the DuckDB path.
- Cross join generation.

### Internal
- Monolith split into ``hybrid_frame/_common.py``, ``_selector.py``, and
  ``core.py`` (public import path unchanged).

## 0.3.3

- Previous release line. 0.4.0 builds on it with the Rust kernel
  expansion above; see git history for the 0.3.x series.
