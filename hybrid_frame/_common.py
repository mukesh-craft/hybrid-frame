"""Shared helpers for HybridFrame: logging, errors, SQL utilities,
memory guards, materialization, and optional-dependency detection."""
from __future__ import annotations

import logging
import math
import os
import re
import tracemalloc
import uuid
from enum import Enum
from typing import Any, Dict, Optional

import duckdb
import numpy as np
import pandas as pd

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

try:
    import pyarrow as pa
    HAS_PYARROW = True
except ImportError:
    pa = None  # type: ignore[assignment]
    HAS_PYARROW = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    from . import _core

    HAS_RUST = True
except Exception:  # extension not built (source tree / pure-Python wheel)
    _core = None  # type: ignore[assignment]
    HAS_RUST = False

# ---------------------------------------------------------------------------
# Logging setup – structured info to stderr
# ---------------------------------------------------------------------------
logger = logging.getLogger("HybridFrame")
logger.addHandler(logging.NullHandler())
logger.propagate = False

# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------
class HybridFrameError(Exception):
    """Base exception for all HybridFrame errors."""


# ---------------------------------------------------------------------------
# Engine state enum
# ---------------------------------------------------------------------------
class Engine(Enum):
    DUCKDB_RELATION = "DUCKDB_RELATION"
    PANDAS_DATAFRAME = "PANDAS_DATAFRAME"


# ---------------------------------------------------------------------------
# Memory guard utilities
# ---------------------------------------------------------------------------
_SYSTEM_MEMORY_GB: Optional[float] = None

if HAS_PSUTIL:

    def _available_ram_gb() -> float:
        return psutil.virtual_memory().available / (1024 ** 3)

    def _total_ram_gb() -> float:
        global _SYSTEM_MEMORY_GB
        if _SYSTEM_MEMORY_GB is None:
            _SYSTEM_MEMORY_GB = psutil.virtual_memory().total / (1024 ** 3)
        return _SYSTEM_MEMORY_GB
else:

    def _available_ram_gb() -> float:
        return 999.0

    def _total_ram_gb() -> float:
        return 999.0

    logger.warning(
        "psutil not installed – memory guard disabled. "
        "Install with: pip install psutil"
    )


def _warn_if_oom_risk(estimated_gb: float) -> None:
    if estimated_gb < 0.01:
        return
    avail = _available_ram_gb()
    if estimated_gb > avail:
        logger.error(
            "OOM RISK: ~%.1f GB needed but only %.1f GB available. "
            "Call .to_pandas(force=True) to override.",
            estimated_gb,
            avail,
        )
        raise MemoryError(
            f"Estimated memory {estimated_gb:.1f} GB exceeds available "
            f"{avail:.1f} GB. Pass force=True to bypass."
        )
    if estimated_gb > avail * 0.6:
        try:
            import warnings as _w

            _w.warn(
                f"Large materialisation ahead: ~{estimated_gb:.1f} GB "
                f"estimated of {avail:.1f} GB available RAM. "
                "Pass force=True to bypass the OOM guard, or use "
                "fetch_chunked for streaming.",
                UserWarning,
                stacklevel=3,
            )
        except Exception:
            pass
        logger.warning(
            "Large materialisation: ~%.1f GB of %.1f GB available. "
            "System may slow down.",
            estimated_gb,
            avail,
        )


_NUMERIC_TYPE_HINTS = {
    "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
    "FLOAT", "DOUBLE", "DECIMAL", "REAL",
}

_DUCKDB_TO_NUMPY_TYPE = {
    "BIGINT": "int64",
    "INTEGER": "int32",
    "SMALLINT": "int16",
    "TINYINT": "int8",
    "HUGEINT": "object",
    "FLOAT": "float32",
    "DOUBLE": "float64",
    "REAL": "float32",
    "DECIMAL": "float64",
    "BOOLEAN": "bool",
    "VARCHAR": "object",
    "DATE": "object",
    "TIMESTAMP": "object",
    "TIMESTAMP WITH TIME ZONE": "object",
    "TIME": "object",
    "BLOB": "object",
    "INTERVAL": "object",
    "UUID": "object",
    "JSON": "object",
    "STRUCT": "object",
    "LIST": "object",
    "MAP": "object",
    "ENUM": "object",
    "UNION": "object",
    "BIT": "object",
}

_DUCKDB_TYPE_STORAGE_BYTES = {
    "BOOLEAN": 1,
    "TINYINT": 1,
    "SMALLINT": 2,
    "INTEGER": 4,
    "BIGINT": 8,
    "HUGEINT": 16,
    "FLOAT": 4,
    "DOUBLE": 8,
    "REAL": 4,
    "DECIMAL": 16,
    "DATE": 4,
    "TIME": 8,
    "TIMESTAMP": 8,
    "TIMESTAMP_S": 8,
    "TIMESTAMP_MS": 8,
    "TIMESTAMP_NS": 8,
    "TIMESTAMP WITH TIME ZONE": 8,
    "INTERVAL": 16,
    "UUID": 16,
}


def _estimate_relation_memory(
    rel: duckdb.DuckDBPyRelation, n_rows: Optional[int] = None
) -> float:
    try:
        if n_rows is None:
            plan = rel.explain()
            match = re.search(r'estimated_cardinality[:\s]+(\d+)', plan, re.IGNORECASE)
            if match:
                n_rows = int(match.group(1))
            else:
                n_rows = rel.shape[0]
        col_types = [str(t) for t in rel.types]
    except Exception:
        return 0.0
    if n_rows == 0:
        return 0.0
    bytes_per_row = 0
    for t in col_types:
        base = t.upper().split("(")[0].split("[")[0].strip()
        bytes_per_row += _DUCKDB_TYPE_STORAGE_BYTES.get(base, 50)
    return n_rows * bytes_per_row / (1024 ** 3)


def _sql_literal(value: Any) -> str:
    """Convert a Python value to a DuckDB SQL literal string."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if math.isnan(fv):
            return "'nan'::DOUBLE"
        if math.isinf(fv):
            return "'inf'::DOUBLE" if fv > 0 else "'-inf'::DOUBLE"
        return str(fv)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, pd._libs.NaTType):
        return "NULL"
    if isinstance(value, pd.Timestamp):
        return "TIMESTAMP '" + str(value).replace("'", "''") + "'"
    if isinstance(value, np.datetime64):
        return "TIMESTAMP '" + str(value).replace("'", "''") + "'"
    return "'" + str(value).replace("'", "''") + "'"


def _sql_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _validate_duckdb_type(target: Any) -> str:
    """Whitelist-validate a DuckDB type name for CAST targets.

    Accepts plain names (``BIGINT``, ``TIMESTAMP WITH TIME ZONE``) with an
    optional size/precision suffix (``DECIMAL(10, 2)``, ``VARCHAR(255)``)
    and optional array marker (``INTEGER[]``); anything else is rejected
    so cast targets cannot inject SQL structure.
    """
    if not isinstance(target, str) or not re.fullmatch(
        r"[A-Za-z][A-Za-z0-9_ ]*(\(\d+(,\s*\d+)?\))?(\[\])?", target.strip()
    ):
        raise HybridFrameError(f"Unsupported cast target type: {target!r}")
    return target.strip()


def _column_expr(name):
    name = str(name)
    if chr(34) in name:
        return duckdb.SQLExpression(_sql_identifier(name))
    return duckdb.ColumnExpression(name)


_ARROW_DTYPE_CACHE: Dict[str, Any] = {}


def _arrow_dtype_for(pa_type):
    """Cached pd.ArrowDtype per pyarrow type (construction is not free
    when called per-column on every materialization)."""
    key = str(pa_type)
    dt = _ARROW_DTYPE_CACHE.get(key)
    if dt is None:
        if len(_ARROW_DTYPE_CACHE) > 256:
            _ARROW_DTYPE_CACHE.clear()
        dt = pd.ArrowDtype(pa_type)
        _ARROW_DTYPE_CACHE[key] = dt
    return dt


def _relation_to_pandas(
    rel: Optional[duckdb.DuckDBPyRelation], arrow_dtype: bool = True
) -> pd.DataFrame:
    """Materialize a DuckDB relation to pandas via Arrow (single path).

    With arrow_dtype=True (default) columns keep Arrow-backed dtypes
    (pd.ArrowDtype): strings stay in contiguous Arrow buffers instead of
    Python object pointers - measured ~3.5x faster materialization and ~4x
    less memory at 1M rows vs rel.df(). arrow_dtype=False returns classic
    numpy/object dtypes. Falls back to rel.df() without pyarrow.
    """
    if rel is None:
        return pd.DataFrame()
    if HAS_PYARROW:
        try:
            table = rel.fetch_arrow_table()
            if arrow_dtype:
                return table.to_pandas(types_mapper=_arrow_dtype_for)
            return table.to_pandas(zero_copy_only=False)
        except Exception:
            pass
    return rel.df()


# ---------------------------------------------------------------------------
# Memory tracing utilities (opt-in via HYBRIDFRAME_MEMORY_TRACE env var)
# ---------------------------------------------------------------------------
_MEMORY_TRACE = os.environ.get("HYBRIDFRAME_MEMORY_TRACE", "").lower() in ("1", "true", "yes")


class MemoryTracker:
    """Context manager that logs peak memory delta for an operation.

    Only active when ``HYBRIDFRAME_MEMORY_TRACE=1`` is set in the environment.
    Uses ``tracemalloc`` to capture Python-side allocations (does not include
    DuckDB/Arrow off-heap buffers).
    """

    def __init__(self, operation: str, detail: str = "", logger: logging.Logger = None):
        self._op = operation
        self._detail = detail
        self._log = logger if logger is not None else logging.getLogger(__name__)
        self._snap_before = None
        self._peak_before = 0

    def __enter__(self) -> "MemoryTracker":
        if _MEMORY_TRACE and tracemalloc.is_tracing():
            self._snap_before = tracemalloc.take_snapshot()
            self._peak_before = tracemalloc.get_traced_memory()[1]
        return self

    def __exit__(self, *args: Any) -> None:
        if not _MEMORY_TRACE or not tracemalloc.is_tracing() or self._snap_before is None:
            return
        snap_after = tracemalloc.take_snapshot()
        peak_after = tracemalloc.get_traced_memory()[1]
        stats = snap_after.compare_to(self._snap_before, "lineno")
        delta = sum(s.size_diff for s in stats)
        peak_delta = peak_after - self._peak_before
        msg = f"MemTrace [{self._op}] delta={delta / 1024 ** 2:.2f} MB  peak_delta={peak_delta / 1024 ** 2:.2f} MB"
        if self._detail:
            msg += f"  ({self._detail})"
        logger.info(msg)


# ---------------------------------------------------------------------------
# Helper: context manager for temporary DuckDB SQL views (materialising ops)
# ---------------------------------------------------------------------------
class _temp_view:
    """Register a DataFrame/relation as a temporary view for immediate queries."""

    def __init__(
        self,
        conn: duckdb.DuckDBPyConnection,
        obj: Any,
        view_name: str = "_hf_tmp",
    ) -> None:
        self._conn = conn
        self._obj = obj
        self._view_name = view_name

    def __enter__(self) -> str:
        self._view_name = f"{self._view_name}_{uuid.uuid4().hex[:8]}"
        self._conn.register(self._view_name, self._obj)
        return self._view_name

    def __exit__(self, *exc: Any) -> None:
        try:
            self._conn.execute(f"DROP VIEW IF EXISTS {self._view_name}")
        except Exception:
            pass


# ===================================================================
# Internal helpers (module-level)
# ===================================================================


def _normalise_agg(func: str) -> str:
    mapping = {
        "avg": "AVG",
        "mean": "AVG",
        "sum": "SUM",
        "count": "COUNT",
        "min": "MIN",
        "max": "MAX",
        "std": "STDDEV_SAMP",
        "var": "VAR_SAMP",
        "nunique": "COUNT(DISTINCT",
        "median": "MEDIAN",
        "first": "FIRST",
        "last": "LAST",
    }
    norm = func.strip().lower()
    mapped = mapping.get(norm)
    if mapped is None:
        name = func.strip()
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            return name.upper()
        raise HybridFrameError(f"Unknown aggregation function {func!r}")
    return mapped


_ALLOWED_CSV_KWARGS = frozenset({
    "delimiter", "sep", "header", "names", "skiprows", "null_value",
    "escapechar", "quotechar", "dateformat", "timestampformat",
    "sample_size", "all_varchar", "normalize_names", "encoding",
    "compression", "parallel", "skip", "auto_detect",
})


def _validate_csv_kwargs(**kwargs: Any) -> None:
    bad = [k for k in kwargs if k not in _ALLOWED_CSV_KWARGS]
    if bad:
        raise HybridFrameError(
            f"Unrecognized CSV kwargs: {bad}. "
            f"Allowed: {sorted(_ALLOWED_CSV_KWARGS)}"
        )


_ALLOWED_PQ_KWARGS = frozenset({
    "compression", "row_group_size", "binary_as_string",
    "file_row_number", "hive_partitioning", "union_by_name",
})


def _validate_pq_kwargs(**kwargs: Any) -> None:
    bad = [k for k in kwargs if k not in _ALLOWED_PQ_KWARGS]
    if bad:
        raise HybridFrameError(
            f"Unrecognized Parquet kwargs: {bad}. "
            f"Allowed: {sorted(_ALLOWED_PQ_KWARGS)}"
        )


def _csv_kwargs_to_sql(**kwargs: Any) -> str:
    if not kwargs:
        return ""
    parts = []
    for k, v in kwargs.items():
        if isinstance(v, bool):
            parts.append(f"{k}={str(v).lower()}")
        elif isinstance(v, str):
            parts.append(f"{k}='{v.replace(chr(39), chr(39)+chr(39))}'")
        else:
            parts.append(f"{k}={v}")
    return ", " + ", ".join(parts)


def _pq_kwargs_to_sql(**kwargs: Any) -> str:
    return _csv_kwargs_to_sql(**kwargs)


