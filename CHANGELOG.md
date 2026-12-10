# Changelog

## 0.4.0 (unreleased)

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
