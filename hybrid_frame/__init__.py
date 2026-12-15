"""
HybridFrame: A high-performance Python data framework unifying DuckDB and Pandas.

Architecture:
  ┌─────────────────────────────────────────────────┐
  │                  HybridFrame                     │
  │  ┌──────────────┐        ┌───────────────────┐  │
  │  │ DuckDB Engine │◄──────►│  Pandas Engine    │  │
  │  │ (Out-of-core) │  auto  │ (In-memory / ML)  │  │
  │  │  Lazy / SQL   │───────│  Materialized DF   │  │
  │  └──────────────┘ state   └───────────────────┘  │
  │                   machine                         │
  └─────────────────────────────────────────────────┘

Every method is wrapped with @_ensure_engine which transitions
state transparently — no user-facing .compute() calls needed.
"""

from __future__ import annotations

__all__ = ["HybridFrame", "DataFrame", "HybridFrameError"]

try:
    from importlib.metadata import version as _pkg_version

    __version__ = _pkg_version("hybrid-frame")
except Exception:
    __version__ = "0.4.0"

from ._common import (
    HAS_PSUTIL,  # noqa: F401 (re-export)
    HAS_PYARROW,  # noqa: F401 (re-export)
    HAS_RUST,  # noqa: F401 (re-export)
    HAS_TORCH,  # noqa: F401 (re-export)
    Engine,  # noqa: F401 (re-export)
    HybridFrameError,
    MemoryTracker,  # noqa: F401 (re-export)
    _available_ram_gb,  # noqa: F401 (re-export)
    _column_expr,  # noqa: F401 (re-export)
    _core,  # noqa: F401 (re-export)
    _csv_kwargs_to_sql,  # noqa: F401 (re-export)
    _estimate_relation_memory,  # noqa: F401 (re-export)
    _normalise_agg,  # noqa: F401 (re-export)
    _pq_kwargs_to_sql,  # noqa: F401 (re-export)
    _relation_to_pandas,  # noqa: F401 (re-export)
    _sql_identifier,  # noqa: F401 (re-export)
    _sql_literal,  # noqa: F401 (re-export)
    _temp_view,  # noqa: F401 (re-export)
    _total_ram_gb,  # noqa: F401 (re-export)
    _validate_csv_kwargs,  # noqa: F401 (re-export)
    _validate_duckdb_type,  # noqa: F401 (re-export)
    _validate_pq_kwargs,  # noqa: F401 (re-export)
    _warn_if_oom_risk,  # noqa: F401 (re-export)
    logger,  # noqa: F401 (re-export)
    pa,  # noqa: F401 (re-export)
    torch,  # noqa: F401 (re-export)
)
from ._selector import (
    _OP_BY_METHOD,  # noqa: F401 (re-export)
    _OP_COLUMNAR,  # noqa: F401 (re-export)
    _OP_DISTINCT,  # noqa: F401 (re-export)
    _OP_FILTER,  # noqa: F401 (re-export)
    _OP_FILTER_SIMPLE,  # noqa: F401 (re-export)
    _OP_GROUPBY,  # noqa: F401 (re-export)
    _OP_JOIN,  # noqa: F401 (re-export)
    _OP_METADATA,  # noqa: F401 (re-export)
    _OP_PANDAS_ONLY,  # noqa: F401 (re-export)
    _OP_SAMPLE,  # noqa: F401 (re-export)
    _OP_SETOP,  # noqa: F401 (re-export)
    _OP_SORT,  # noqa: F401 (re-export)
    _decide_engine_core,  # noqa: F401 (re-export)
    _ensure_engine,  # noqa: F401 (re-export)
    _env_int,  # noqa: F401 (re-export)
    _select_engine_py,  # noqa: F401 (re-export)
)
from .core import (
    _KERNEL_DTYPE_TAGS,  # noqa: F401 (re-export)
    HybridFrame,
    _numeric_numpy_view,  # noqa: F401 (re-export)
    _pack_numeric_matrix,  # noqa: F401 (re-export)
)

# pandas-style alias: import hybrid_frame as hf; hf.DataFrame({...})
DataFrame = HybridFrame

__all__ = ["HybridFrame", "DataFrame", "HybridFrameError"]
