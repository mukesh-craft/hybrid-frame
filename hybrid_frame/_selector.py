"""Engine selector: routing policy (Rust-accelerated with Python fallback)."""
from __future__ import annotations

import os
from functools import wraps
from typing import TYPE_CHECKING, Any, Callable, Optional

from ._common import HAS_RUST, Engine, _core

if TYPE_CHECKING:
    from .core import HybridFrame

# ---------------------------------------------------------------------------
# Engine selector (Rust-accelerated policy in hybrid_frame._core, with a
# bit-identical Python fallback). Codes must match src/lib.rs constants.
# ---------------------------------------------------------------------------
_OP_FILTER = 0
_OP_GROUPBY = 1
_OP_SORT = 2
_OP_DISTINCT = 3
_OP_JOIN = 4
_OP_SETOP = 5
_OP_SAMPLE = 6
_OP_METADATA = 7
_OP_PANDAS_ONLY = 8
_OP_COLUMNAR = 9
_OP_FILTER_SIMPLE = 10

_OP_BY_METHOD = {
    "filter": _OP_FILTER,
    "groupby_agg": _OP_GROUPBY,
    "sort_values": _OP_SORT,
    "distinct": _OP_DISTINCT,
    "join": _OP_JOIN,
    "union": _OP_SETOP,
    "intersect": _OP_SETOP,
    "except_": _OP_SETOP,
    "sample": _OP_SAMPLE,
    "reshape": _OP_PANDAS_ONLY,
    "apply_row_logic": _OP_PANDAS_ONLY,
}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _select_engine_py(
    current: int, op: int, rows: int, nbytes: int,
    thr_rows: int, thr_bytes: int, prefer: int,
) -> int:
    """Python mirror of Rust decide() — keep in sync with src/lib.rs."""
    if current == 2:  # ENG_NONE
        return 0 if op == _OP_PANDAS_ONLY else prefer
    if op == _OP_METADATA:
        return current
    if op == _OP_PANDAS_ONLY:
        return 0
    if op == _OP_COLUMNAR:
        return current
    if current == 1:  # ENG_DUCKDB: stay DuckDB for DuckDB-preferred ops
        return 1
    # In Pandas: bypass-only ops stay Pandas below both thresholds.
    if op in (_OP_GROUPBY, _OP_SORT, _OP_DISTINCT, _OP_FILTER_SIMPLE) and rows >= 0 and rows < thr_rows \
            and (thr_bytes <= 0 or nbytes < 0 or nbytes < thr_bytes):
        return 0
    return 1


def _decide_engine_core(
    current: int, op: int, rows: int, nbytes: int,
    thr_rows: int, thr_bytes: int, prefer: int,
) -> int:
    if HAS_RUST:
        try:
            return int(_core.select_engine(current, op, rows, nbytes, thr_rows, thr_bytes, prefer))
        except Exception:
            pass
    return _select_engine_py(current, op, rows, nbytes, thr_rows, thr_bytes, prefer)


# ---------------------------------------------------------------------------
# The automatic engine-transition decorator (selector-driven)
# ---------------------------------------------------------------------------
def _ensure_engine(target_engine: Engine, op: Optional[int] = None) -> Callable:
    def decorator(method: Callable) -> Callable:
        op_code = op
        if op_code is None:
            op_code = _OP_BY_METHOD.get(
                method.__name__,
                _OP_PANDAS_ONLY if target_engine is Engine.PANDAS_DATAFRAME else _OP_FILTER,
            )
        if HAS_RUST:
            try:
                return _core.EnsureEngine(target_engine, op_code)(method)
            except Exception:
                pass

        @wraps(method)
        def wrapper(self: "HybridFrame", *args: Any, **kwargs: Any) -> Any:
            if getattr(self, "_pending_ops", None):
                return method(self, *args, **kwargs)
            desired = self._select_target_engine(op_code, target_engine)
            if self._engine is not desired:
                if desired is Engine.DUCKDB_RELATION:
                    self._to_duckdb()
                else:
                    self._to_pandas()
            return method(self, *args, **kwargs)
        return wrapper
    return decorator


