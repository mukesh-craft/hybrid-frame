"""HybridFrame core class (dual-engine DuckDB/Pandas DataFrame)."""
from __future__ import annotations

import operator
import os
import queue
import re
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import duckdb
import numpy as np
import pandas as pd

from ._common import (
    _DUCKDB_TO_NUMPY_TYPE,
    HAS_PYARROW,
    HAS_RUST,
    HAS_TORCH,
    Engine,
    HybridFrameError,
    MemoryTracker,
    _arrow_dtype_for,
    _available_ram_gb,
    _column_expr,
    _core,
    _csv_kwargs_to_sql,
    _estimate_relation_memory,
    _normalise_agg,
    _pq_kwargs_to_sql,
    _relation_to_pandas,
    _sql_identifier,
    _sql_literal,
    _temp_view,
    _validate_csv_kwargs,
    _validate_duckdb_type,
    _validate_pq_kwargs,
    _warn_if_oom_risk,
    logger,
    pa,
    torch,
)
from ._selector import (
    _OP_FILTER,
    _OP_FILTER_SIMPLE,
    _OP_GROUPBY,
    _OP_JOIN,
    _OP_SORT,
    _decide_engine_core,
    _ensure_engine,
    _env_int,
)

pd.set_option("future.no_silent_downcasting", True)

try:
    from torch.utils.data import DataLoader, IterableDataset
except ImportError:  # torch optional; guarded by HAS_TORCH at call sites
    DataLoader = IterableDataset = None  # type: ignore[assignment]

_ARROW_NUMPY_DTYPE = {}
if HAS_PYARROW:
    _ARROW_NUMPY_DTYPE = {
        "float": np.dtype("float32"),
        "double": np.dtype("float64"),
        "float32": np.dtype("float32"),
        "float64": np.dtype("float64"),
        "int8": np.dtype("int8"),
        "int16": np.dtype("int16"),
        "int32": np.dtype("int32"),
        "int64": np.dtype("int64"),
        "uint8": np.dtype("uint8"),
        "uint16": np.dtype("uint16"),
        "uint32": np.dtype("uint32"),
        "uint64": np.dtype("uint64"),
    }


_empty_u8_global = np.empty(0, dtype=np.uint8)


def _sys_stdout():
    import sys as _sys_mod

    return _sys_mod.stdout


_NO_FILL = object()


def _isna_scalar_global(_x):
    try:
        _r = pd.isna(_x)
    except Exception:
        return False
    return _r is True or (isinstance(_r, np.bool_) and bool(_r))


def _expand_asc(_asc_list, _counts):
    _out = []
    for _a, _c in zip(_asc_list, _counts):
        _out.extend([bool(_a)] * _c)
    return _out


def _numeric_numpy_view(series: pd.Series) -> np.ndarray:
    """Zero-copy NumPy view over an ArrowDtype numeric column when possible.

    Single-chunk, null-free Arrow columns expose their data buffer directly
    (``np.frombuffer`` over the pyarrow buffer — no copy). Anything else
    falls back to ``Series.to_numpy(copy=False)``.
    """
    dtype = series.dtype
    if HAS_PYARROW and isinstance(dtype, pd.ArrowDtype):
        try:
            chunked = series.array.__arrow_array__()
            arr = chunked.combine_chunks()
            np_dtype = _ARROW_NUMPY_DTYPE.get(str(arr.type))
            if np_dtype is not None and arr.null_count == 0:
                view = np.frombuffer(arr.buffers()[1], dtype=np_dtype)
                return view[arr.offset : arr.offset + len(arr)]
        except Exception:
            pass
    return series.to_numpy(copy=False)


def _pack_numeric_matrix(df: pd.DataFrame, columns: List[str]) -> np.ndarray:
    """Stack numeric columns into one contiguous float32 matrix.

    Uses the Rust packer (parallel, zero-copy Arrow views) when available;
    falls back to a single pandas conversion. Replaces the old
    ``df.drop(...).values`` path, which produced object arrays (and failed
    in torch) for mixed-type frames.
    """
    if not columns:
        return np.empty((len(df), 0), dtype=np.float32)
    if HAS_RUST:
        try:
            arrays = [_numeric_numpy_view(df[c]) for c in columns]
            raw, rows, cols = _core.pack_numeric(arrays)
            return np.frombuffer(raw, dtype=np.float32).reshape(rows, cols).copy()
        except Exception:
            pass
    return df[columns].to_numpy(dtype=np.float32, copy=False)


def _is_arrow_string_dtype(dtype) -> bool:
    """True for Arrow-backed string dtypes (ArrowDtype string/large_string
    or pandas StringDtype with pyarrow storage)."""
    if not HAS_PYARROW:
        return False
    if isinstance(dtype, pd.ArrowDtype):
        return pa.types.is_string(dtype.pyarrow_dtype) or pa.types.is_large_string(
            dtype.pyarrow_dtype
        )
    if isinstance(dtype, pd.StringDtype):
        return dtype.storage == "pyarrow"
    return False


def _arrow_string_buffers(series):
    """Zero-copy (offsets int32, data, validity, has_validity, voff) views
    over an Arrow-backed string Series for Rust kernels."""
    chunked = series.array.__arrow_array__().combine_chunks()
    bufs = chunked.buffers()
    if pa.types.is_large_string(chunked.type):
        off = np.frombuffer(bufs[1], dtype=np.int64).astype(np.int32)
    else:
        off = np.frombuffer(bufs[1], dtype=np.int32)
    off = off[chunked.offset : chunked.offset + len(chunked) + 1]
    data = np.frombuffer(bufs[2], dtype=np.uint8)
    if bufs[0] is None:
        return off, data, np.empty(0, dtype=np.uint8), False, int(chunked.offset)
    return (
        off,
        data,
        np.frombuffer(bufs[0], dtype=np.uint8),
        True,
        int(chunked.offset),
    )


def _native_arrow_string_series(series):
    """Arrow-backed string Series for a string column, or None."""
    if not HAS_PYARROW:
        return None
    if _is_arrow_string_dtype(series.dtype):
        return series
    if series.dtype.kind != "O":
        return None
    from pandas._libs.lib import is_string_array as _isa

    if not _isa(series.to_numpy(copy=False), skipna=True):
        return None
    try:
        return pd.Series(
            pd.arrays.ArrowExtensionArray(
                pa.chunked_array(
                    [pa.array(series.to_numpy(copy=False), type=pa.string())]
                )
            ),
            index=series.index,
        )
    except Exception:
        return None



def _is_decimal_dtype(dtype) -> bool:
    return (
        HAS_PYARROW
        and isinstance(dtype, pd.ArrowDtype)
        and pa.types.is_decimal(dtype.pyarrow_dtype)
    )


def _decimal_buffers(series):
    """(data u8 view over 16-byte slots, validity view, has_validity, voff)
    for an Arrow decimal128 Series."""
    chunked = series.array.__arrow_array__().combine_chunks()
    bufs = chunked.buffers()
    data = np.frombuffer(bufs[1], dtype=np.uint8)[chunked.offset * 16:]
    if bufs[0] is None:
        return data, np.empty(0, dtype=np.uint8), False, int(chunked.offset)
    return (
        data,
        np.frombuffer(bufs[0], dtype=np.uint8),
        True,
        int(chunked.offset),
    )

_KERNEL_DTYPE_TAGS = {
    "f32": np.dtype("float32"),
    "f64": np.dtype("float64"),
    "i64": np.dtype("int64"),
    "i32": np.dtype("int32"),
    "u64": np.dtype("uint64"),
    "u32": np.dtype("uint32"),
    "i16": np.dtype("int16"),
    "u16": np.dtype("uint16"),
    "i8": np.dtype("int8"),
    "u8": np.dtype("uint8"),
    "bool": np.dtype(bool),
}
# parallel_columnar op codes (mirror src/lib.rs)
_K_CLIP, _K_FILLNA, _K_ABS, _K_ROUND, _K_DIFF = 0, 1, 2, 3, 4
_K_CUMSUM, _K_CUMPROD, _K_CUMMIN, _K_CUMMAX = 5, 6, 7, 8


# --- Restricted SQL filter subset for the pandas-engine bypass --------------
# Grammar: OR/AND/NOT/parens over comparisons, IS [NOT] NULL, [NOT] IN (...),
# [NOT] BETWEEN .. AND ... Operands are columns or literals only (no
# arithmetic, functions, or subqueries). Anything outside the grammar
# returns None and the caller routes to DuckDB, preserving exact SQL
# semantics. Evaluation implements SQL three-valued logic: comparisons
# involving NULL are UNKNOWN and excluded by WHERE (handled explicitly,
# since pandas NaN != x is True while SQL NULL != x is UNKNOWN).

class _FilterParseFail(Exception):
    pass


_FILTER_TOKEN_RE = re.compile(
    r"""\s*(?:(?P<str>'(?:[^']|'')*')|(?P<qident>"(?:[^"]|"")*"|`(?:[^`]|``)*`)|(?P<number>\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|(?P<op><=|>=|<>|!=|=|<|>)|(?P<lp>\()|(?P<rp>\))|(?P<comma>,)|(?P<minus>-)|(?P<plus>\+)|(?P<star>\*)|(?P<slash>/)|(?P<ident>[A-Za-z_][A-Za-z0-9_]*))"""
)

_FILTER_KEYWORDS = {"AND", "OR", "NOT", "IN", "IS", "BETWEEN"}


def _tokenize_filter(cond: str):
    toks = []
    pos, n = 0, len(cond)
    while pos < n:
        if cond[pos].isspace():
            pos += 1
            continue
        m = _FILTER_TOKEN_RE.match(cond, pos)
        if not m or m.end() == pos:
            raise _FilterParseFail()
        pos = m.end()
        kind = m.lastgroup
        text = m.group(kind)
        if kind == "str":
            toks.append(("LIT", text[1:-1].replace("''", "'")))
        elif kind == "qident":
            if text.startswith("`"):
                toks.append(("COL", text[1:-1].replace("``", "`")))
            else:
                toks.append(("COL", text[1:-1].replace('""', '"')))
        elif kind == "number":
            toks.append(("LIT", float(text) if ("." in text or "e" in text.lower()) else int(text)))
        elif kind == "ident":
            toks.append(("IDENT", text))
        else:
            toks.append((kind.upper(), text))
    toks.append(("EOF", ""))
    return toks


class _FilterParser:
    def __init__(self, toks):
        self.toks = toks
        self.i = 0
        self.depth = 0

    def peek(self):
        return self.toks[self.i]

    def next(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def accept_kw(self, kw):
        k, t = self.peek()
        if k == "IDENT" and t.upper() == kw:
            self.i += 1
            return True
        return False

    def expect_kw(self, kw):
        if not self.accept_kw(kw):
            raise _FilterParseFail()

    def expect(self, kind):
        k, _t = self.next()
        if k != kind:
            raise _FilterParseFail()

    def parse(self):
        node = self.parse_or()
        if self.peek()[0] != "EOF":
            raise _FilterParseFail()
        return node

    def parse_value(self):
        node = self.parse_add()
        if self.peek()[0] != "EOF":
            raise _FilterParseFail()
        return node

    def parse_or(self):
        node = self.parse_and()
        while self.accept_kw("OR"):
            node = ("or", node, self.parse_and())
        return node

    def parse_and(self):
        node = self.parse_not()
        while self.accept_kw("AND"):
            node = ("and", node, self.parse_not())
        return node

    def parse_not(self):
        if self.accept_kw("NOT"):
            return ("not", self.parse_not())
        return self.parse_atom()

    def parse_add(self):
        node = self.parse_mul()
        while self.peek()[0] in ("PLUS", "MINUS"):
            op = "+" if self.next()[0] == "PLUS" else "-"
            node = ("arith", op, node, self.parse_mul())
        return node

    def parse_mul(self):
        node = self.parse_factor()
        while self.peek()[0] in ("STAR", "SLASH"):
            op = "*" if self.next()[0] == "STAR" else "/"
            node = ("arith", op, node, self.parse_factor())
        return node

    def parse_factor(self):
        if self.peek()[0] == "MINUS":
            self.next()
            return ("neg", self.parse_factor())
        return self.parse_primary()

    def parse_primary(self):
        if self.peek()[0] == "LP":
            self.next()
            node = self.parse_add()
            self.expect("RP")
            return node
        k, t = self.peek()
        if k == "COL":
            self.next()
            return ("col", t)
        if k == "IDENT":
            u = t.upper()
            if u == "CASE":
                self.next()
                self.expect_kw("WHEN")
                cond = self.parse_or()
                self.expect_kw("THEN")
                then_node = self.parse_add()
                self.expect_kw("ELSE")
                else_node = self.parse_add()
                self.expect_kw("END")
                return ("case", cond, then_node, else_node)
            if u in ("ABS", "LENGTH", "LEN", "UPPER", "LOWER"):
                self.next()
                self.expect("LP")
                arg = self.parse_add()
                self.expect("RP")
                return ("func", u, arg)
            if u in ("DATE", "TIMESTAMP"):
                nxt = (
                    self.toks[self.i + 1]
                    if self.i + 1 < len(self.toks)
                    else ("EOF", "")
                )
                if nxt[0] == "LIT" and isinstance(nxt[1], str):
                    self.next()
                    self.next()
                    try:
                        return ("lit", pd.Timestamp(nxt[1]))
                    except Exception:
                        raise _FilterParseFail()
            if u in ("TRUE", "FALSE", "NULL"):
                return ("lit", self.parse_literal())
            if u in _FILTER_KEYWORDS:
                raise _FilterParseFail()
            self.next()
            return ("col", t)
        if k == "LIT":
            self.next()
            return ("lit", t)
        raise _FilterParseFail()

    def parse_atom(self):
        if self.peek()[0] == "LP":
            _save = self.i
            try:
                self.next()
                node = self.parse_or()
                self.expect("RP")
                return node
            except _FilterParseFail:
                self.i = _save
        left = self.parse_add()
        if self.accept_kw("IS"):
            neg = self.accept_kw("NOT")
            self.expect_kw("NULL")
            return ("isnull", left, neg)
        neg = False
        if self.peek()[0] == "IDENT" and self.peek()[1].upper() == "NOT":
            nxt = self.toks[self.i + 1] if self.i + 1 < len(self.toks) else ("EOF", "")
            if nxt[0] == "IDENT" and nxt[1].upper() in ("IN", "BETWEEN", "LIKE"):
                self.next()
                neg = True
        k2, t2 = self.peek()
        if k2 == "IDENT" and t2.upper() == "IN":
            self.next()
            self.expect("LP")
            lits = [self.parse_literal()]
            while self.peek()[0] == "COMMA":
                self.next()
                lits.append(self.parse_literal())
            self.expect("RP")
            node = ("in", left, lits)
            return ("not", node) if neg else node
        if k2 == "IDENT" and t2.upper() == "BETWEEN":
            self.next()
            lo = self.parse_add()
            self.expect_kw("AND")
            hi = self.parse_add()
            node = ("and", ("cmp", left, ">=", lo), ("cmp", left, "<=", hi))
            return ("not", node) if neg else node
        if k2 == "IDENT" and t2.upper() == "LIKE":
            self.next()
            pat = self.parse_operand()
            if pat[0] != "lit" or not isinstance(pat[1], str):
                raise _FilterParseFail()
            node = ("like", left, pat[1])
            return ("not", node) if neg else node
        if neg:
            raise _FilterParseFail()
        k, t = self.next()
        if k != "OP":
            raise _FilterParseFail()
        return ("cmp", left, t, self.parse_add())

    def parse_literal(self):
        neg = False
        if self.peek()[0] == "MINUS":
            self.next()
            neg = True
        k, t = self.next()
        if k == "LIT":
            if neg:
                if isinstance(t, bool) or not isinstance(t, (int, float)):
                    raise _FilterParseFail()
                return -t
            return t
        if k == "IDENT" and not neg:
            u = t.upper()
            if u == "TRUE":
                return True
            if u == "FALSE":
                return False
            if u == "NULL":
                return None
        raise _FilterParseFail()

    def parse_operand(self):
        if self.peek()[0] == "MINUS":
            return ("lit", self.parse_literal())
        k, t = self.peek()
        if k == "COL":
            self.next()
            return ("col", t)
        if k == "IDENT":
            u = t.upper()
            if u in ("TRUE", "FALSE", "NULL"):
                return ("lit", self.parse_literal())
            if u in _FILTER_KEYWORDS:
                raise _FilterParseFail()
            self.next()
            return ("col", t)
        if k == "LIT":
            self.next()
            return ("lit", t)
        raise _FilterParseFail()


def _filter_depth_guard(_fn):
    def _wrapped(self, *args, **kwargs):
        _d = getattr(self, "depth", 0) + 1
        if _d > 300:
            raise _FilterParseFail()
        self.depth = _d
        try:
            return _fn(self, *args, **kwargs)
        finally:
            self.depth = _d - 1

    return _wrapped


for _guarded in ("parse_not", "parse_factor", "parse_primary", "parse_atom"):
    setattr(_FilterParser, _guarded, _filter_depth_guard(getattr(_FilterParser, _guarded)))
del _guarded


_FILTER_AST_CACHE: Dict[str, Any] = {}


def _parse_sql_filter(cond: Any):
    """Parse a filter condition under the restricted bypass grammar.
    Returns an AST tuple, or None if outside the grammar (route to DuckDB)."""
    if not isinstance(cond, str) or not cond.strip():
        return None
    if cond in _FILTER_AST_CACHE:
        return _FILTER_AST_CACHE[cond]
    # Depth pre-scan: absurd nesting must error here rather than
    # recurse in a parser (stack overflow in Rust) or fall through
    # to DuckDB with a pathological expression.
    try:
        _scan_toks = _tokenize_filter(cond)
    except Exception:
        _scan_toks = None
    if _scan_toks is not None:
        _paren = _case = _not_run = _minus_run = 0
        for _kind, _val in _scan_toks:
            if _kind == "LP":
                _paren += 1
                _not_run = _minus_run = 0
                if _paren > 128:
                    raise HybridFrameError("filter expression too deeply nested")
            elif _kind == "RP":
                _paren = max(0, _paren - 1)
                _not_run = _minus_run = 0
            elif _kind == "IDENT":
                _u = _val.upper() if isinstance(_val, str) else ""
                if _u == "NOT":
                    _not_run += 1
                    if _not_run > 256:
                        raise HybridFrameError("filter expression too deeply nested")
                elif _u == "CASE":
                    _case += 1
                    _not_run = 0
                    if _case > 100:
                        raise HybridFrameError("filter expression too deeply nested")
                elif _u == "END":
                    _case = max(0, _case - 1)
                    _not_run = 0
                else:
                    _not_run = 0
                _minus_run = 0
            elif _kind == "MINUS":
                _minus_run += 1
                if _minus_run > 256:
                    raise HybridFrameError("filter expression too deeply nested")
            else:
                _not_run = _minus_run = 0
    ast = None
    if HAS_RUST:
        try:
            ast = _core.parse_sql_filter(cond, False)
        except Exception:
            ast = None
    if ast is None:
        try:
            ast = _FilterParser(_tokenize_filter(cond)).parse()
        except Exception:
            return None
    if len(_FILTER_AST_CACHE) > 512:
        _FILTER_AST_CACHE.clear()
    _FILTER_AST_CACHE[cond] = ast
    return ast


_ARITH_OPS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
}


def _is_int_operand(ov) -> bool:
    if ov[0] == "scalar":
        return isinstance(ov[1], int) and not isinstance(ov[1], bool)
    return ov[1].dtype.kind in "iu"


_CMP_OPS = {
    "=": operator.eq,
    "!=": operator.ne,
    "<>": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


_SCALAR_MISSING = object()


def _rust_case_select_strings(cond_mask, then_s, else_s, then_scalar, else_scalar):
    """Rust CASE blend for Arrow string operands (scalar broadcast
    supported); returns None outside the supported subset."""
    n = len(cond_mask)

    def _side(series, scalar):
        if scalar is not _SCALAR_MISSING:
            if isinstance(scalar, str):
                return ("bcast", (), scalar.encode())
            return None
        if _is_arrow_string_dtype(series.dtype):
            return ("arrow", _arrow_string_buffers(series), b"")
        return None

    _ts = _side(then_s, then_scalar)
    _es = _side(else_s, else_scalar)
    if _ts is None or _es is None:
        return None
    if _ts[0] == "bcast" and _es[0] == "bcast":
        return None
    _empty = np.empty(0, dtype=np.uint8)
    _eoff = np.empty(0, dtype=np.int32)

    def _bufs(side):
        if side[0] == "bcast":
            return _eoff, _empty, _empty, False, 0
        _off, _data, _val, _has, _voff = side[1]
        if len(_off) - 1 != n:
            return None
        return _off, _data, _val, _has, _voff

    _tb = _bufs(_ts)
    _eb = _bufs(_es)
    if _tb is None or _eb is None:
        return None
    # Result Arrow type: from an Arrow side; both sides must agree
    # when both are Arrow (offsets are int32 either way here).
    _ptype = None
    for _series, _side_kind in ((then_s, _ts[0]), (else_s, _es[0])):
        if _side_kind == "arrow":
            _t = getattr(_series.dtype, "pyarrow_dtype", None)
            if _t is None:
                _t = pa.string()
            if _ptype is not None and _t != _ptype:
                return None
            _ptype = _t
    cond = np.ascontiguousarray(cond_mask, dtype=np.uint8)
    _ob, _db, _vb, _has = _core.select_mask_strings(
        cond,
        _tb[0], _tb[1], _tb[2], _tb[3], _tb[4],
        _eb[0], _eb[1], _eb[2], _eb[3], _eb[4],
        _ts[0] == "bcast", _es[0] == "bcast",
        _ts[2], _es[2],
    )
    _arr = pa.Array.from_buffers(
        _ptype,
        n,
        [
            pa.py_buffer(_vb) if _has else None,
            pa.py_buffer(_ob),
            pa.py_buffer(_db),
        ],
    )
    try:
        from pandas.core.arrays import ArrowExtensionArray as _AEA

        return pd.Series(_AEA(_arr), index=then_s.index)
    except Exception:
        return pd.Series(_arr, index=then_s.index)




def _rust_case_select_temporal(cond_mask, then_s, else_s):
    """Rust CASE blend for datetime/timedelta operands over int64
    buffers (NaT is the i64-min sentinel and passes through the
    numeric select unchanged). Mixed naive/tz operands fall back
    (pandas where() yields object dtype there)."""
    if not HAS_RUST:
        return None
    _tk = getattr(then_s.dtype, "kind", None)
    _ek = getattr(else_s.dtype, "kind", None)
    if _tk not in ("M", "m") or _tk != _ek:
        return None
    _ttz = getattr(then_s.dtype, "tz", None)
    _etz = getattr(else_s.dtype, "tz", None)
    if _tk == "M" and str(_ttz) != str(_etz):
        return None
    try:
        n = len(cond_mask)
        _unit = "datetime64[ns]" if _tk == "M" else "timedelta64[ns]"

        def _view(_s):
            if len(_s) != n:
                return None
            _arr = _s.to_numpy(dtype=_unit)
            return np.ascontiguousarray(_arr.view("int64"))

        _tv = _view(then_s)
        _ev = _view(else_s)
        if _tv is None or _ev is None:
            return None
        _cond = np.ascontiguousarray(cond_mask, dtype=np.uint8)
        _raw, _tag = _core.select_mask(_cond, _tv, _ev)
        _ints = np.frombuffer(_raw, dtype=np.int64)
        if _tk == "m":
            return pd.Series(_ints.view("timedelta64[ns]"), index=then_s.index)
        _out = pd.Series(_ints.view("datetime64[ns]"), index=then_s.index)
        if _ttz is not None:
            _out = _out.dt.tz_localize("UTC").dt.tz_convert(_ttz)
        return _out
    except Exception:
        return None


def _rust_case_select(cond_mask, then_s, else_s, then_scalar=_SCALAR_MISSING, else_scalar=_SCALAR_MISSING):
    """Rust CASE blend over numeric/bool/string operands, or None to
    fall back to the pandas where() route (datetime/object operands,
    mismatched string types). Scalar operands are passed explicitly
    via then_scalar/else_scalar by callers that know provenance."""
    if not HAS_RUST:
        return None
    # String operands: Arrow buffers in, Arrow buffers out.
    if HAS_PYARROW:
        try:
            _str = _rust_case_select_strings(
                cond_mask, then_s, else_s, then_scalar, else_scalar
            )
            if _str is not None:
                return _str
        except Exception:
            pass
    # Datetime/timedelta operands over int64 buffers.
    try:
        _temporal = _rust_case_select_temporal(cond_mask, then_s, else_s)
        if _temporal is not None:
            return _temporal
    except Exception:
        pass
    try:
        n = len(cond_mask)
        def _view(s):
            v = _numeric_numpy_view(s)
            if not isinstance(v, np.ndarray):
                return None, False
            is_bool = v.dtype.kind == "b"
            if is_bool:
                v = v.astype(np.uint8)
            if v.dtype.kind not in "fiu":
                return None, False
            if not v.flags.c_contiguous:
                v = np.ascontiguousarray(v)
            return v, is_bool
        tv, tb = _view(then_s)
        ev, eb = _view(else_s)
        if tv is None or ev is None or len(tv) != n or len(ev) != n:
            return None
        dt = np.result_type(tv.dtype, ev.dtype)
        if tv.dtype != dt:
            tv = tv.astype(dt)
        if ev.dtype != dt:
            ev = ev.astype(dt)
        cond = np.ascontiguousarray(cond_mask, dtype=np.uint8)
        raw, tag = _core.select_mask(cond, tv, ev)
        arr = np.frombuffer(raw, dtype=_KERNEL_DTYPE_TAGS[tag])
        if tb and eb:
            arr = arr.astype(bool)
        return pd.Series(arr, index=then_s.index)
    except Exception:
        return None


_PROJ_ALIAS_RE = re.compile(
    r'^\s*(.+)\s+AS\s+("(?:[^"]|"")*"|[^\s]+)\s*$', re.I | re.S
)


def _split_expr_alias(text):
    m = _PROJ_ALIAS_RE.match(text.strip())
    if not m:
        return text.strip(), None
    alias = m.group(2).strip()
    if len(alias) >= 2 and alias[0] == '"' and alias[-1] == '"':
        alias = alias[1:-1].replace('""', '"')
    return m.group(1).strip(), alias


def _parse_value_expr(text):
    if not isinstance(text, str) or not text.strip():
        return None
    if HAS_RUST:
        try:
            return _core.parse_sql_filter(text, True)
        except Exception:
            pass
    try:
        return _FilterParser(_tokenize_filter(text)).parse_value()
    except Exception:
        return None


def _operand_value(node, df):
    if node[0] == "case":
        cr = _eval_filter(node[1], df)
        if cr is None:
            return None
        res, unk = cr
        tv = _operand_value(node[2], df)
        ev = _operand_value(node[3], df)
        if tv is None or ev is None:
            return None
        def _to_series(ov):
            return ov[1] if ov[0] == "series" else pd.Series(ov[1], index=df.index)
        try:
            _mask = np.asarray(res & (~unk), dtype=bool)
            _rust = _rust_case_select(
                _mask,
                _to_series(tv),
                _to_series(ev),
                then_scalar=tv[1] if tv[0] == "scalar" else _SCALAR_MISSING,
                else_scalar=ev[1] if ev[0] == "scalar" else _SCALAR_MISSING,
            )
            if _rust is not None:
                return ("series", _rust)
            cond_s = pd.Series(_mask, index=df.index)
            out = _to_series(tv).where(cond_s, _to_series(ev))
        except Exception:
            return None
        return ("series", out)
    if node[0] == "func":
        ov = _operand_value(node[2], df)
        if ov is None:
            return None
        name = node[1]
        try:
            if ov[0] == "scalar":
                v = ov[1]
                if name == "ABS":
                    return ("scalar", abs(v))
                if name in ("LENGTH", "LEN"):
                    return ("scalar", len(v)) if isinstance(v, str) else None
                if name == "UPPER":
                    return ("scalar", v.upper()) if isinstance(v, str) else None
                if name == "LOWER":
                    return ("scalar", v.lower()) if isinstance(v, str) else None
                return None
            s = ov[1]
            if name == "ABS":
                return ("series", s.abs())
            if name in ("LENGTH", "LEN"):
                return ("series", s.str.len())
            if name == "UPPER":
                return ("series", s.str.upper())
            if name == "LOWER":
                return ("series", s.str.lower())
        except Exception:
            return None
        return None
    if node[0] == "arith":
        lo = _operand_value(node[2], df)
        ro = _operand_value(node[3], df)
        if lo is None or ro is None:
            return None
        if node[1] == "/":
            # Integer division semantics differ (DuckDB truncates); and
            # division by zero must fall back to DuckDB's own handling.
            if _is_int_operand(lo) and _is_int_operand(ro):
                return None
            try:
                if ro[0] == "scalar":
                    if ro[1] == 0:
                        return None
                elif bool((ro[1] == 0).any()):
                    return None
            except Exception:
                return None
        try:
            res = _ARITH_OPS[node[1]](lo[1], ro[1])
        except Exception:
            return None
        if isinstance(res, pd.Series):
            return ("series", res)
        return ("scalar", res)
    if node[0] == "neg":
        ov = _operand_value(node[1], df)
        if ov is None:
            return None
        try:
            return (ov[0], -ov[1])
        except Exception:
            return None
    if node[0] == "col":
        if node[1] not in df.columns:
            return None
        return ("series", df[node[1]])
    return ("scalar", node[1])


def _bool_array(values, n):
    arr = np.asarray(values, dtype=bool)
    if arr.ndim == 0:
        arr = np.full(n, bool(arr), dtype=bool)
    return arr


def _eval_filter(node, df):
    """Evaluate AST to (result, unknown) boolean arrays, or None to fall back."""
    kind = node[0]
    n = len(df)
    zeros = np.zeros(n, dtype=bool)
    if kind in ("and", "or"):
        a = _eval_filter(node[1], df)
        b = _eval_filter(node[2], df)
        if a is None or b is None:
            return None
        (ra, ua), (rb, ub) = a, b
        if kind == "and":
            unk = (ua & ub) | (ua & (~ub) & rb) | (ub & (~ua) & ra)
            return (ra & rb, unk)
        unk = (ua & ub) | (ua & (~ub) & (~rb)) | (ub & (~ua) & (~ra))
        return (ra | rb, unk)
    if kind == "not":
        r = _eval_filter(node[1], df)
        if r is None:
            return None
        res, unk = r
        return ((~res) & (~unk), unk)
    if kind == "isnull":
        ov = _operand_value(node[1], df)
        if ov is None:
            return None
        if ov[0] == "scalar":
            base = ov[1] is None
            return (np.full(n, (not base) if node[2] else base, dtype=bool), zeros.copy())
        m = np.asarray(ov[1].isna(), dtype=bool)
        return ((~m) if node[2] else m, zeros.copy())
    if kind == "in":
        ov = _operand_value(node[1], df)
        if ov is None:
            return None
        lits = node[2]
        has_null = any(v is None for v in lits)
        if ov[0] == "scalar":
            v = ov[1]
            if v is None:
                return (zeros.copy(), np.ones(n, dtype=bool))
            matched = v in lits
            unk = (not matched) and has_null
            return (np.full(n, matched, dtype=bool), np.full(n, unk, dtype=bool))
        s = ov[1]
        matched = np.asarray(s.isin(lits), dtype=bool)
        base_unk = np.asarray(s.isna(), dtype=bool)
        if has_null:
            return (matched & (~base_unk), base_unk | (~matched))
        return (matched, base_unk)
    if kind == "like":
        ov = _operand_value(node[1], df)
        if ov is None or ov[0] != "series":
            return None
        series = ov[1]
        pattern = node[2]
        if not HAS_RUST or "\\" in pattern or not _is_arrow_string_dtype(series.dtype):
            return None
        try:
            _o, _d, _v, _hv, _vo = _arrow_string_buffers(series)
            mask_b = _core.filter_like_mask(_o, _d, _v, _hv, _vo, pattern.encode())
        except Exception:
            return None
        res = np.frombuffer(mask_b, dtype=np.uint8).astype(bool)
        unk = np.asarray(series.isna(), dtype=bool)
        return (res, unk)
    if kind == "cmp":
        _k, left, op_s, right = node
        lo = _operand_value(left, df)
        ro = _operand_value(right, df)
        if lo is None or ro is None:
            return None
        if (lo[0] == "scalar" and lo[1] is None) or (ro[0] == "scalar" and ro[1] is None):
            return (zeros.copy(), np.ones(n, dtype=bool))
        fn = _CMP_OPS[op_s]
        try:
            res = fn(lo[1], ro[1])
        except Exception:
            return None
        if isinstance(res, pd.Series):
            if res.dtype == bool:
                arr = res.to_numpy(dtype=bool, copy=False)
            else:
                arr = res.fillna(False).to_numpy(dtype=bool, copy=False)
        else:
            arr = _bool_array(res, n)
        valid = np.ones(n, dtype=bool)
        for ov in (lo, ro):
            if ov[0] == "series":
                _dt = ov[1].dtype
                # Plain numpy int/uint/bool operands cannot be null: skip
                # the notna scan (valid stays all-True for them).
                if isinstance(_dt, pd.ArrowDtype) or _dt.kind not in "iub":
                    valid = valid & np.asarray(ov[1].notna(), dtype=bool)
        return (arr & valid, ~valid)
    return None


class _FilterBail(Exception):
    pass


def _flatten_filter_ast(ast, df):
    """Flatten filter AST (post-order) for the Rust evaluator.
    Returns (nodes, col_class, num_arrays, str_specs, f64_lits,
    i64_lits, str_offs, str_data) or None outside the Rust subset
    (Python evaluator then handles it with identical semantics)."""
    if df.columns.duplicated().any():
        return None
    _col_pos = {c: i for i, c in enumerate(df.columns)}
    _nodes = []
    _f64_lits = []
    _i64_lits = []
    _str_lits = []
    _num_arrays = []
    _str_specs = []
    _col_class = [0] * len(df.columns)
    _reg = {}

    def _emit(kind, a, b, c):
        _nodes.append((kind, a, b, c))
        return len(_nodes) - 1

    def _reg_col(name):
        if name in _reg:
            return _reg[name]
        if name not in _col_pos:
            raise _FilterBail()
        _s = df[name]
        _dt = _s.dtype
        _df_idx = _col_pos[name]
        if _is_arrow_string_dtype(_dt):
            _sub = len(_str_specs)
            _str_specs.append(_arrow_string_buffers(_s))
            _col_class[_df_idx] = 1
            _reg[name] = (_df_idx, _sub, "str")
            return _reg[name]
        if _dt.kind in "Mm":
            if _dt.itemsize != 8 or getattr(_dt, "tz", None) is not None:
                raise _FilterBail()
            _unit = "datetime64[ns]" if _dt.kind == "M" else "timedelta64[ns]"
            _arr = np.ascontiguousarray(
                _s.to_numpy(dtype=_unit, copy=False).view("int64")
            )
            _sub = len(_num_arrays)
            _num_arrays.append(_arr)
            _col_class[_df_idx] = 2
            _reg[name] = (_df_idx, _sub, "dt")
            return _reg[name]
        if _dt.kind == "b":
            _arr = np.ascontiguousarray(_s.to_numpy(dtype=np.uint8))
            _sub = len(_num_arrays)
            _num_arrays.append(_arr)
            _reg[name] = (_df_idx, _sub, "bool")
            return _reg[name]
        if _dt.kind == "f":
            if _dt.itemsize != 8:
                raise _FilterBail()
            _arr = _s.to_numpy(copy=False)
            if not isinstance(_arr, np.ndarray):
                raise _FilterBail()
            _sub = len(_num_arrays)
            _num_arrays.append(np.ascontiguousarray(_arr))
            _reg[name] = (_df_idx, _sub, "float")
            return _reg[name]
        if _dt.kind in "iu":
            if _dt.itemsize == 8 and _dt.kind == "u":
                raise _FilterBail()
            _arr = _numeric_numpy_view(_s)
            if not isinstance(_arr, np.ndarray) or _arr.dtype.kind not in "iu":
                raise _FilterBail()
            _sub = len(_num_arrays)
            _num_arrays.append(np.ascontiguousarray(_arr))
            _reg[name] = (_df_idx, _sub, "int")
            return _reg[name]
        raise _FilterBail()

    def _walk(node):
        kind = node[0]
        if kind == "col":
            _df_idx, _sub, _logic = _reg_col(node[1])
            return _emit(9, _df_idx, _sub, 0), _logic
        if kind == "lit":
            _v = node[1]
            if _v is None:
                return _emit(14, 0, 0, 0), "null"
            if isinstance(_v, bool):
                return _emit(13, 1 if _v else 0, 0, 0), "bool"
            if isinstance(_v, (int, np.integer)):
                _iv = int(_v)
                if -(2**63) <= _iv < 2**63:
                    _i64_lits.append(_iv)
                    return _emit(11, len(_i64_lits) - 1, 0, 0), "int"
                _f64_lits.append(float(_v))
                return _emit(10, len(_f64_lits) - 1, 0, 0), "float"
            if isinstance(_v, (float, np.floating)):
                _f64_lits.append(float(_v))
                return _emit(10, len(_f64_lits) - 1, 0, 0), "float"
            if isinstance(_v, str):
                _str_lits.append(_v.encode())
                return _emit(12, len(_str_lits) - 1, 0, 0), "str"
            if isinstance(_v, pd.Timestamp):
                _i64_lits.append(int(_v.value))
                return _emit(17, len(_i64_lits) - 1, 0, 0), "dt"
            raise _FilterBail()
        if kind == "neg":
            _ci, _cl = _walk(node[1])
            if _cl not in ("int", "float"):
                raise _FilterBail()
            return _emit(16, _ci, 0, 0), _cl
        if kind == "arith":
            _op = node[1]
            if _op not in ("+", "-", "*"):
                raise _FilterBail()
            _li, _ll = _walk(node[2])
            _ri, _rl = _walk(node[3])
            if _ll not in ("int", "float") or _rl not in ("int", "float"):
                raise _FilterBail()
            _logic = "int" if _ll == "int" and _rl == "int" else "float"
            return _emit(15, {"+": 0, "-": 1, "*": 2}[_op], _li, _ri), _logic
        if kind == "cmp":
            _li, _ll = _walk(node[1])
            _ri, _rl = _walk(node[3])
            _num = ("int", "float", "bool")
            _ok = (
                (_ll in _num and _rl in _num)
                or (_ll == "str" and _rl == "str")
                or (_ll == "dt" and _rl == "dt")
                or _ll == "null"
                or _rl == "null"
            )
            if not _ok:
                raise _FilterBail()
            _op = {"=": 0, "!=": 1, "<>": 1, "<": 2, "<=": 3, ">": 4, ">=": 5}[node[2]]
            return _emit(4, _op, _li, _ri), "mask"
        if kind == "isnull":
            _ci, _cl = _walk(node[1])
            if _cl == "mask":
                raise _FilterBail()
            return _emit(3, _ci, 1 if node[2] else 0, 0), "mask"
        if kind == "in":
            _ci, _cl = _walk(node[1])
            _lits = node[2]
            _has_null = any(_v is None for _v in _lits)
            _nn = [_v for _v in _lits if _v is not None]
            _pack = (1 << 32) if _has_null else 0
            if _cl == "str":
                if not all(isinstance(_v, str) for _v in _nn):
                    raise _FilterBail()
                _start = len(_str_lits)
                for _v in _nn:
                    _str_lits.append(_v.encode())
                return _emit(7, _ci, _start, _pack + len(_nn)), "mask"
            if _cl in ("int", "bool") and all(
                isinstance(_v, (int, np.integer)) and not isinstance(_v, bool)
                or isinstance(_v, bool)
                for _v in _nn
            ):
                _start = len(_i64_lits)
                for _v in _nn:
                    _i64_lits.append(int(_v))
                return _emit(6, _ci, _start, _pack + len(_nn)), "mask"
            if _cl in ("int", "float", "bool") and all(
                isinstance(_v, (int, float, np.integer, np.floating))
                and not isinstance(_v, bool)
                for _v in _nn
            ):
                _start = len(_f64_lits)
                for _v in _nn:
                    _f64_lits.append(float(_v))
                return _emit(5, _ci, _start, _pack + len(_nn)), "mask"
            raise _FilterBail()
        if kind == "like":
            if "\\" in node[2]:
                raise _FilterBail()
            _ci, _cl = _walk(node[1])
            if _cl != "str" or node[1][0] != "col":
                raise _FilterBail()
            _str_lits.append(node[2].encode())
            return _emit(8, _ci, len(_str_lits) - 1, 0), "mask"
        if kind in ("and", "or"):
            _li, _ll = _walk(node[1])
            _ri, _rl = _walk(node[2])
            if _ll != "mask" or _rl != "mask":
                raise _FilterBail()
            return _emit(0 if kind == "and" else 1, 0, _li, _ri), "mask"
        if kind == "not":
            _ci, _cl = _walk(node[1])
            if _cl != "mask":
                raise _FilterBail()
            return _emit(2, _ci, 0, 0), "mask"
        raise _FilterBail()

    try:
        _root, _root_logic = _walk(ast)
    except _FilterBail:
        return None
    if _root_logic != "mask":
        return None
    _str_offs = [0]
    for _b in _str_lits:
        _str_offs.append(_str_offs[-1] + len(_b))
    return (
        _nodes,
        _col_class,
        _num_arrays,
        _str_specs,
        _f64_lits,
        _i64_lits,
        np.array(_str_offs, dtype=np.int32),
        np.frombuffer(b"".join(_str_lits), dtype=np.uint8),
    )


def _try_rust_eval_filter(ast, df):
    """Rust subset filter evaluation; None -> Python evaluator.
    Parity-verified vs the Python evaluator on the supported
    subset; wired in _eval_sql_filter for large frames."""
    if not HAS_RUST:
        return None
    try:
        _flat = _flatten_filter_ast(ast, df)
    except Exception:
        return None
    if _flat is None:
        return None
    (_nodes, _col_class, _num_arrays, _str_specs, _f64_lits,
     _i64_lits, _str_offs, _str_data) = _flat
    try:
        _rb, _ub = _core.eval_sql_filter(
            _nodes, _col_class, _num_arrays, _str_specs,
            _f64_lits, _i64_lits, _str_offs, _str_data, len(df),
        )
    except Exception:
        return None
    return (
        np.frombuffer(_rb, dtype=np.uint8).astype(bool),
        np.frombuffer(_ub, dtype=np.uint8).astype(bool),
    )


def _eval_sql_filter(ast, df):
    """Top-level WHERE evaluation: UNKNOWN rows are excluded."""
    # Rust subset evaluator (typed tight loops + rayon chunks):
    # measured faster than the Python evaluator at every size
    # >= 100 rows (0.05ms vs 0.48ms @100; 0.93 vs 1.14ms @100k;
    # 2.25 vs 3.34ms @500k) — Python per-node dispatch dominates
    # at small sizes. Unsupported subsets fall back below.
    if HAS_RUST:
        _rust = _try_rust_eval_filter(ast, df)
        if _rust is not None:
            _rres, _runk = _rust
            return _rres & (~_runk)
    r = _eval_filter(ast, df)
    if r is None:
        return None
    res, unk = r
    return res & (~unk)


class _ILocIndexer:
    """Positional indexer (pandas .iloc semantics via the pandas route)."""

    def __init__(self, hf):
        self._hf = hf

    def __getitem__(self, key):
        self._hf._to_pandas()
        return self._hf._df.iloc[key]

    def __setitem__(self, key, value):
        self._hf._to_pandas()
        self._hf._df.iloc[key] = value


class _LocIndexer:
    """Label indexer (pandas .loc semantics via the pandas route)."""

    def __init__(self, hf):
        self._hf = hf

    def __getitem__(self, key):
        self._hf._to_pandas()
        return self._hf._df.loc[key]

    def __setitem__(self, key, value):
        self._hf._to_pandas()
        self._hf._df.loc[key] = value


class _AtIndexer:
    def __init__(self, hf):
        self._hf = hf

    def __getitem__(self, key):
        self._hf._to_pandas()
        return self._hf._df.at[key]

    def __setitem__(self, key, value):
        self._hf._to_pandas()
        self._hf._df.at[key] = value


class _IAtIndexer:
    def __init__(self, hf):
        self._hf = hf

    def __getitem__(self, key):
        self._hf._to_pandas()
        return self._hf._df.iat[key]

    def __setitem__(self, key, value):
        self._hf._to_pandas()
        self._hf._df.iat[key] = value


class _HybridGroupBy:
    """pandas-style groupby helper: ``hf.groupby('dept').agg({...})`` /
    ``.sum()`` / ``.mean()`` etc. Returns a new HybridFrame (the source
    frame is not mutated). Sort/dropna kwargs are not supported (SQL
    semantics are always sort=True, null-groups kept)."""

    def __init__(self, hf, by):
        self._hf = hf
        self._by = [by] if isinstance(by, str) else list(by)

    def agg(self, func_or_dict, numeric_only=None):
        if numeric_only is False and isinstance(func_or_dict, str):
            # pandas route: aggregates non-numeric columns too (and
            # raises pandas' TypeError for string columns, as pandas).
            hf = self._hf.copy()
            hf._to_pandas()
            _fn = {"avg": "mean"}.get(str(func_or_dict).lower(), str(func_or_dict).lower())
            _res = hf._df.groupby(self._by, dropna=False).agg(
                _fn, numeric_only=False
            )
            return HybridFrame.from_pandas(_res.reset_index(), copy=False)
        hf = self._hf.copy()
        if callable(func_or_dict):
            hf._to_pandas()
            result = hf._df.groupby(self._by, dropna=False).agg(func_or_dict)
            if isinstance(result, pd.Series):
                return HybridFrame.from_pandas(
                    result.to_frame().reset_index(), copy=False
                )
            if isinstance(result, pd.DataFrame):
                return HybridFrame.from_pandas(result.reset_index(), copy=False)
            return result
        if isinstance(func_or_dict, dict):
            return hf.groupby_agg(self._by, func_or_dict)
        agg_dict = {c: func_or_dict for c in hf._get_numeric_columns()}
        return hf.groupby_agg(self._by, agg_dict)

    aggregate = agg

    def _shortcut(self, func, numeric_only=None, **kwargs):
        if kwargs:
            raise TypeError(
                f"{func}() got an unexpected keyword argument "
                f"{next(iter(kwargs))!r}"
            )
        return self.agg(func, numeric_only=numeric_only)

    def sum(self, numeric_only=None, **kwargs):
        return self._shortcut("sum", numeric_only=numeric_only, **kwargs)

    def mean(self, numeric_only=None, **kwargs):
        return self._shortcut("mean", numeric_only=numeric_only, **kwargs)

    def min(self, **kwargs):
        if kwargs:
            raise TypeError(
                f"min() got an unexpected keyword argument "
                f"{next(iter(kwargs))!r}"
            )
        return self._shortcut("min")

    def max(self, **kwargs):
        if kwargs:
            raise TypeError(
                f"max() got an unexpected keyword argument "
                f"{next(iter(kwargs))!r}"
            )
        return self._shortcut("max")

    def count(self, **kwargs):
        if kwargs:
            raise TypeError(
                f"count() got an unexpected keyword argument "
                f"{next(iter(kwargs))!r}"
            )
        return self._shortcut("count")

    def std(self, numeric_only=None, **kwargs):
        return self._shortcut("std", numeric_only=numeric_only, **kwargs)

    def var(self, numeric_only=None, **kwargs):
        return self._shortcut("var", numeric_only=numeric_only, **kwargs)

    def median(self, numeric_only=None, **kwargs):
        return self._shortcut("median", numeric_only=numeric_only, **kwargs)


# ===================================================================
# HybridFrame
# ===================================================================
class _PlotAccessor:
    """pandas-style plot accessor (df.plot.scatter(...), df.plot(...))."""

    def __init__(self, frame):
        self._frame = frame

    def __call__(self, *args, **kwargs):
        return self._frame._plot_impl(*args, **kwargs)

    def line(self, *args, **kwargs):
        kwargs.setdefault("kind", "line")
        return self._frame._plot_impl(*args, **kwargs)

    def bar(self, *args, **kwargs):
        kwargs.setdefault("kind", "bar")
        return self._frame._plot_impl(*args, **kwargs)

    def barh(self, *args, **kwargs):
        kwargs.setdefault("kind", "barh")
        return self._frame._plot_impl(*args, **kwargs)

    def scatter(self, *args, **kwargs):
        kwargs.setdefault("kind", "scatter")
        return self._frame._plot_impl(*args, **kwargs)

    def hist(self, *args, **kwargs):
        kwargs.setdefault("kind", "hist")
        return self._frame._plot_impl(*args, **kwargs)

    def box(self, *args, **kwargs):
        kwargs.setdefault("kind", "box")
        return self._frame._plot_impl(*args, **kwargs)

    def area(self, *args, **kwargs):
        kwargs.setdefault("kind", "area")
        return self._frame._plot_impl(*args, **kwargs)

    def kde(self, *args, **kwargs):
        kwargs.setdefault("kind", "kde")
        return self._frame._plot_impl(*args, **kwargs)

    def density(self, *args, **kwargs):
        kwargs.setdefault("kind", "density")
        return self._frame._plot_impl(*args, **kwargs)

    def hexbin(self, *args, **kwargs):
        kwargs.setdefault("kind", "hexbin")
        return self._frame._plot_impl(*args, **kwargs)

    def pie(self, *args, **kwargs):
        kwargs.setdefault("kind", "pie")
        return self._frame._plot_impl(*args, **kwargs)


class _PlotDescriptor:
    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return _PlotAccessor(obj)

class HybridFrame:
    """A dual-engine DataFrame that transparently shifts between
    DuckDB (lazy / out-of-core) and Pandas (materialised / in-memory).

    Basic usage
    -----------
    >>> hf = HybridFrame.from_csv("data.csv")
    >>> hf.filter("age > 21").select(["name", "salary"]) \\
    ...    .groupby_agg(["name"], {"salary": "sum"}) \\
    ...    .reshape("pivot", ...)   # auto → Pandas
    >>> X, y = hf.to_ml_ready("target")
    """

    # -- class-level connection pool ------------------------------------
    _POOL_MAX_SIZE: int = 16
    _pool: "queue.Queue[duckdb.DuckDBPyConnection]" = queue.Queue(maxsize=_POOL_MAX_SIZE)
    _leased_connections: "set[duckdb.DuckDBPyConnection]" = set()
    _conn_refcounts: "Dict[duckdb.DuckDBPyConnection, int]" = {}
    _borrowed_conns: "set[duckdb.DuckDBPyConnection]" = set()
    _pool_lock = threading.Lock()
    _pool_lock_inner = threading.Lock()

    # -- memory limit ---------------------------------------------------
    _MAX_MEMORY_GB: float = 0.0
    _OOM_GUARD: bool = True

    # -- engine-selector thresholds (stay-in-Pandas small-data bypass) --
    _PANDAS_THRESHOLD_ROWS: int = _env_int("HYBRIDFRAME_PANDAS_THRESHOLD_ROWS", 100_000)
    _PANDAS_THRESHOLD_BYTES: int = _env_int("HYBRIDFRAME_PANDAS_THRESHOLD_BYTES", 0)
    # Per-op bypass floors (applied when the base threshold was not set
    # explicitly): filter stays in pandas the longest (boolean mask vs
    # registration+conversion tax), then groupby; sort/distinct use base.
    _GROUPBY_THRESHOLD_ROWS: int = _env_int(
        "HYBRIDFRAME_GROUPBY_THRESHOLD_ROWS", 500_000
    )
    _SORT_THRESHOLD_ROWS: int = _env_int(
        "HYBRIDFRAME_SORT_THRESHOLD_ROWS", 500_000
    )
    _FILTER_BYPASS_MAX_ROWS: int = _env_int(
        "HYBRIDFRAME_FILTER_BYPASS_MAX_ROWS", 2_000_000
    )
    _THRESHOLD_EXPLICIT: bool = False

    # -- pandas-engine parallelism (Rust kernels; 0 = all cores, 1 = off) --
    _PANDAS_THREADS: int = _env_int("HYBRIDFRAME_PANDAS_THREADS", 0)
    # Gates measured vs the HybridFrame pandas fallback route (which
    # pays subset-assignment overhead): native kernels win from
    # ~10k elements for ewm/rolling/columnar ops.
    _PARALLEL_MIN_ELEMENTS: int = _env_int("HYBRIDFRAME_PARALLEL_MIN_ELEMENTS", 10_000)
    _PARALLEL_UNARY_MIN_ELEMENTS: int = _env_int(
        "HYBRIDFRAME_PARALLEL_UNARY_MIN_ELEMENTS", 10_000
    )
    _PARALLEL_GROUPBY_MIN_ROWS: int = _env_int(
        "HYBRIDFRAME_PARALLEL_GROUPBY_MIN_ROWS", 250_000
    )
    _PARALLEL_SCAN_MIN_ELEMENTS: int = _env_int(
        "HYBRIDFRAME_PARALLEL_SCAN_MIN_ELEMENTS", 50_000
    )
    # Out-of-core external sort: rows above this threshold spill to
    # temp-file runs instead of an in-memory argsort.
    _SPILL_SORT_MIN_ROWS: int = _env_int("HYBRIDFRAME_SPILL_SORT_MIN_ROWS", 8_000_000)
    _SPILL_CHUNK_ROWS: int = _env_int("HYBRIDFRAME_SPILL_CHUNK_ROWS", 262_144)
    # DuckDB-resident sorts keep DuckDB's lazy order() by default:
    # measured 2026 re-bench at 1M rows shows lazy order()+limit
    # (top-k pushdown) and lazy full materialization both beat the
    # Rust spill route for numeric, string, datetime and multikey
    # sorts (e.g. numeric sort+head 10.6ms lazy vs ~200ms spill).
    # The spill route remains available via env override.
    _DUCKDB_SPILL_SORT_MIN_ROWS: int = _env_int(
        "HYBRIDFRAME_DUCKDB_SPILL_SORT_MIN_ROWS", 10**15
    )

    @classmethod
    def set_max_memory_gb(cls, limit: float) -> None:
        """Set the DuckDB memory limit / chunked-materialization
        threshold in GB (0 = unlimited chunking threshold, the
        default). Independent of this, the OOM guard still estimates
        relation size on materialization and refuses/warns when the
        estimate approaches available RAM."""
        try:
            _limit = float(limit)
        except (TypeError, ValueError) as e:
            raise HybridFrameError(
                f"max memory limit must be a number, got {limit!r}"
            ) from e
        if not (_limit >= 0.0) or _limit in (float("inf"), float("-inf")):
            raise HybridFrameError(
                "max memory limit must be finite and non-negative (0 disables)"
            )
        cls._MAX_MEMORY_GB = _limit

    @classmethod
    def set_oom_guard(cls, enabled: bool) -> None:
        """Enable/disable the pre-materialization OOM estimate.

        Enabled (default) preserves the MemoryError guard; disabling skips
        the EXPLAIN-based estimate on the hot path (faster small ops).
        """
        cls._OOM_GUARD = bool(enabled)

    @classmethod
    def set_pandas_threshold(
        cls, rows: Optional[int] = None, max_bytes: Optional[int] = None
    ) -> None:
        """Tune the stay-in-Pandas bypass (selector thresholds)."""
        if rows is not None:
            cls._PANDAS_THRESHOLD_ROWS = int(rows)
            cls._THRESHOLD_EXPLICIT = True
        if max_bytes is not None:
            cls._PANDAS_THRESHOLD_BYTES = int(max_bytes)

    @classmethod
    def set_pandas_threads(cls, n: int) -> None:
        """Set worker threads for the pandas-engine Rust kernels.

        ``0`` = all cores (default), ``1`` = disable parallel kernels
        (pure single-threaded pandas paths), ``>1`` = that many threads.
        Also sets the rayon pool used by numeric packing/ML export.
        """
        cls._PANDAS_THREADS = int(n)
        if HAS_RUST:
            try:
                _core.set_thread_count(int(n))
            except Exception:
                pass

    def _parallel_ok(self, total_elements: int, unary: bool = False) -> bool:
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return False
        gate = (
            type(self)._PARALLEL_UNARY_MIN_ELEMENTS
            if unary
            else type(self)._PARALLEL_MIN_ELEMENTS
        )
        return total_elements >= gate

    def _assign_kernel_column(self, col: str, raw: bytes, tag: str) -> None:
        arr = np.frombuffer(raw, dtype=_KERNEL_DTYPE_TAGS[tag])
        orig = self._df[col].dtype
        if isinstance(orig, pd.ArrowDtype):
            _compat = (
                (tag in ("f64", "f32") and orig.kind == "f")
                or (tag == "i64" and orig.kind in "iu")
                or (tag == "bool" and orig.kind == "b")
            )
            if _compat:
                try:
                    self._df[col] = pd.array(arr, dtype=orig)
                    return
                except Exception:
                    pass
        self._df[col] = arr

    def _try_parallel_columnar(
        self,
        op: int,
        cols: Sequence[str],
        params: Optional[Dict[str, Tuple[float, float]]] = None,
        kinds: str = "fiu",
    ) -> set:
        """Run a Rust parallel kernel over eligible columns of the pandas
        frame; returns the set of columns handled. Unsupported columns are
        left for the caller's single-threaded pandas fallback, so semantics
        (including dtype rules) are preserved per column."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1 or self._df is None:
            return set()
        # Cheap upper-bound pre-gate before building any column views:
        # eligible elements <= rows * n_cols, so below the gate there is
        # nothing to do (avoids view overhead on small frames).
        if op in (_K_CLIP, _K_FILLNA, _K_ABS, _K_ROUND):
            _pre_gate = type(self)._PARALLEL_UNARY_MIN_ELEMENTS
        elif op >= _K_DIFF:
            _pre_gate = type(self)._PARALLEL_SCAN_MIN_ELEMENTS
        else:
            _pre_gate = type(self)._PARALLEL_MIN_ELEMENTS
        if len(self._df) * max(1, len(cols)) < _pre_gate:
            return set()
        params = params or {}
        eligible: List[Tuple[str, np.ndarray]] = []
        for c in cols:
            if c not in self._df.columns:
                continue
            if op == _K_DIFF and isinstance(self._df[c].dtype, pd.ArrowDtype) \
                    and self._df[c].dtype.kind in "iu":
                continue  # pandas ArrowDtype int diff semantics: fall back
            try:
                view = _numeric_numpy_view(self._df[c])
            except Exception:
                continue
            if isinstance(view, np.ndarray) and view.dtype.kind in kinds:
                eligible.append((c, view))
        total = sum(len(v) for _, v in eligible)
        if op in (_K_CLIP, _K_FILLNA, _K_ABS, _K_ROUND):
            _gate = type(self)._PARALLEL_UNARY_MIN_ELEMENTS
        elif op >= _K_DIFF:
            _gate = type(self)._PARALLEL_SCAN_MIN_ELEMENTS
        else:
            _gate = type(self)._PARALLEL_MIN_ELEMENTS
        if not eligible or type(self)._PANDAS_THREADS == 1 or total < _gate:
            return set()
        try:
            raw_list, tags = _core.parallel_columnar(
                op,
                [v for _, v in eligible],
                [float(params.get(c, (np.nan, np.nan))[0]) for c, _ in eligible],
                [float(params.get(c, (np.nan, np.nan))[1]) for c, _ in eligible],
            )
        except Exception:
            return set()
        handled = set()
        for (c, _), raw, tag in zip(eligible, raw_list, tags):
            self._assign_kernel_column(c, raw, tag)
            handled.add(c)
        return handled

    def _select_target_engine(self, op: int, prefer: Engine) -> Engine:
        """Ask the engine selector (Rust if available) for the target engine.

        Row/byte counts are only gathered on the Pandas side, where they are
        cheap; on the DuckDB side the selector keeps DuckDB without needing
        a count query, and for empty frames it returns ``prefer``.
        Threshold adjustment + decide() run in Rust (select_target);
        the Python mirror below is the no-Rust fallback.
        """
        if HAS_RUST:
            try:
                _code = int(_core.select_target_for_frame(self, op, prefer))
                return Engine.PANDAS_DATAFRAME if _code == 0 else Engine.DUCKDB_RELATION
            except Exception:
                pass
        thr_bytes = type(self)._PANDAS_THRESHOLD_BYTES
        if self._engine is Engine.PANDAS_DATAFRAME and self._df is not None:
            current = 0
            rows = int(self._df.shape[0])
            nbytes = -1
            if thr_bytes > 0 and rows < max(
                type(self)._PANDAS_THRESHOLD_ROWS,
                type(self)._FILTER_BYPASS_MAX_ROWS,
                type(self)._GROUPBY_THRESHOLD_ROWS,
                type(self)._SORT_THRESHOLD_ROWS,
            ):
                try:
                    nbytes = int(self._df.memory_usage(deep=False).sum())
                except Exception:
                    nbytes = -1
        elif self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            current, rows, nbytes = 1, -1, -1
        else:
            current, rows, nbytes = 2, -1, -1
        _prefer = 0 if prefer is Engine.PANDAS_DATAFRAME else 1
        if HAS_RUST:
            try:
                code = int(_core.select_target(
                    current, op, rows, nbytes,
                    int(type(self)._PANDAS_THRESHOLD_ROWS), int(thr_bytes),
                    int(type(self)._FILTER_BYPASS_MAX_ROWS),
                    int(type(self)._GROUPBY_THRESHOLD_ROWS),
                    int(type(self)._SORT_THRESHOLD_ROWS),
                    bool(type(self)._THRESHOLD_EXPLICIT),
                    _prefer,
                ))
                return Engine.PANDAS_DATAFRAME if code == 0 else Engine.DUCKDB_RELATION
            except Exception:
                pass
        thr_rows = type(self)._PANDAS_THRESHOLD_ROWS
        if thr_rows > 0 and not type(self)._THRESHOLD_EXPLICIT:
            if op == _OP_FILTER_SIMPLE:
                thr_rows = max(thr_rows, type(self)._FILTER_BYPASS_MAX_ROWS)
            elif op == _OP_GROUPBY:
                thr_rows = max(thr_rows, type(self)._GROUPBY_THRESHOLD_ROWS)
            elif op == _OP_SORT:
                thr_rows = max(thr_rows, type(self)._SORT_THRESHOLD_ROWS)
        code = _decide_engine_core(
            current, op, rows, nbytes, thr_rows, thr_bytes, _prefer,
        )
        return Engine.PANDAS_DATAFRAME if code == 0 else Engine.DUCKDB_RELATION

    @classmethod
    def acquire_connection(cls) -> duckdb.DuckDBPyConnection:
        """Return a live connection from the pool, or create a new one."""
        while True:
            try:
                conn = cls._pool.get_nowait()
            except queue.Empty:
                break
            # No health probe: pooled connections are library-owned (user
            # connections are borrowed and never pooled), drained by
            # close_all_connections, and refcounted against double-lease.
            with cls._pool_lock:
                cls._leased_connections.add(conn)
                cls._conn_refcounts[conn] = 1
            return conn
        with cls._pool_lock:
            conn = duckdb.connect()
            cls._leased_connections.add(conn)
            cls._conn_refcounts[conn] = 1
            return conn

    @classmethod
    def _incr_conn_ref(
        cls, conn: duckdb.DuckDBPyConnection, borrowed: bool = False
    ) -> None:
        with cls._pool_lock:
            cls._conn_refcounts[conn] = cls._conn_refcounts.get(conn, 0) + 1
            cls._leased_connections.add(conn)
            if borrowed:
                cls._borrowed_conns.add(conn)

    @classmethod
    def release_connection(cls, conn: duckdb.DuckDBPyConnection) -> None:
        """Release one reference to a connection.

        Connections may be shared (copy()/slices): the connection returns
        to the pool (or is closed when full) only when the last reference
        is released, so a pooled connection is never leased twice.
        """
        if conn is None:
            return
        with cls._pool_lock:
            _tracked = conn in cls._conn_refcounts
            n = cls._conn_refcounts.get(conn, 1) - 1
            if n > 0:
                cls._conn_refcounts[conn] = n
                return
            cls._conn_refcounts.pop(conn, None)
            cls._leased_connections.discard(conn)
            if conn in cls._borrowed_conns:
                # User-supplied connection: owner manages its lifecycle;
                # never pool it (it may already be closed by the owner).
                cls._borrowed_conns.discard(conn)
                return
            if not _tracked:
                # Untracked connections (e.g. assigned directly to _conn)
                # may have been closed by the caller: verify before pooling.
                # Tracked library-owned pooled conns skip the probe.
                try:
                    conn.execute("SELECT 1")
                except Exception:
                    return
            try:
                cls._pool.put_nowait(conn)
            except queue.Full:
                try:
                    conn.close()
                except Exception:
                    pass

    @classmethod
    def close_all_connections(cls) -> None:
        """Drain the pool and close every leased connection."""
        with cls._pool_lock:
            while not cls._pool.empty():
                try:
                    conn = cls._pool.get_nowait()
                    conn.close()
                except Exception:
                    pass
            for conn in list(cls._leased_connections):
                try:
                    conn.close()
                except Exception:
                    pass
            cls._leased_connections.clear()
            cls._conn_refcounts.clear()
            cls._borrowed_conns.clear()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def __init__(
        self,
        memory_limit: Optional[str] = None,
        temp_directory: Optional[str] = None,
        threads: Optional[int] = None,
        connection: Optional[duckdb.DuckDBPyConnection] = None,
    ) -> None:
        if connection is not None:
            self._conn = connection
            type(self)._incr_conn_ref(connection, borrowed=True)
        else:
            self._conn = None
        self._init_config: Dict[str, str] = {}
        if memory_limit is not None:
            self._init_config["memory_limit"] = memory_limit
        if temp_directory is not None:
            self._init_config["temp_directory"] = temp_directory
        if threads is not None:
            self._init_config["threads"] = str(threads)
        self._engine: Engine = Engine.DUCKDB_RELATION
        self._relation: Optional[duckdb.DuckDBPyRelation] = None
        self._df: Optional[pd.DataFrame] = None
        # Schema caches keyed by relation identity (strong ref prevents id
        # reuse). DuckDB ops rebind _relation, so a new object automatically
        # invalidates; pandas-side dtypes/shape are cheap and uncached.
        self._schema_rel: Optional[duckdb.DuckDBPyRelation] = None
        self._cached_dtypes: Optional[pd.Series] = None
        self._shape_rel: Optional[duckdb.DuckDBPyRelation] = None
        self._cached_shape: Optional[Tuple[int, int]] = None
        # Upper-bound row-count hint for cheap memory estimation (avoids
        # EXPLAIN on the hot path). Maintained conservatively: cleared
        # when an operation can grow the row count (join/union/reshape/sql).
        self._rows_hint: Optional[int] = None
        self._skip_next_estimate: bool = False
        self._attrs: Dict[str, Any] = {}

    # -- class constructors -------------------------------------------

    @classmethod
    def from_csv(cls, file_path: Union[str, Path], **csv_kwargs: Any) -> "HybridFrame":
        """Stream a CSV file lazily via DuckDB without loading into RAM."""
        path = cls._resolve_path(file_path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"CSV file not found: {path}")
        _validate_csv_kwargs(**csv_kwargs)
        logger.info("Streaming CSV from %s via DuckDB ...", path)
        hf = cls()
        if hf._conn is None:
            hf._conn = cls.acquire_connection()
        extra = _csv_kwargs_to_sql(**csv_kwargs)
        try:
            # Escaped literal path, not a parameter: parameterized
            # read_csv_auto(?) degrades to a slow column-data scan in
            # DuckDB (measured ~15x slower); quote-doubling keeps any
            # filename (incl. embedded quotes) safe as a literal.
            hf._relation = hf._conn.sql(
                f"SELECT * FROM read_csv_auto({_sql_literal(path)}{extra})"
            )
        except duckdb.Error as e:
            raise HybridFrameError(f"Failed to read CSV '{path}': {e}") from e
        hf._engine = Engine.DUCKDB_RELATION
        return hf

    @classmethod
    def from_parquet(cls, file_path: Union[str, Path], **pq_kwargs: Any) -> "HybridFrame":
        """Stream a Parquet file lazily via DuckDB."""
        path = cls._resolve_path(file_path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Parquet file not found: {path}")
        _validate_pq_kwargs(**pq_kwargs)
        logger.info("Streaming Parquet from %s via DuckDB ...", path)
        hf = cls()
        if hf._conn is None:
            hf._conn = cls.acquire_connection()
        extra = _pq_kwargs_to_sql(**pq_kwargs)
        try:
            hf._relation = hf._conn.sql(
                f"SELECT * FROM read_parquet({_sql_literal(path)}{extra})"
            )
        except duckdb.Error as e:
            raise HybridFrameError(f"Failed to read Parquet '{path}': {e}") from e
        hf._engine = Engine.DUCKDB_RELATION
        try:
            import pyarrow.parquet as _pq

            _pq_schema = _pq.read_schema(path)
            hf._pq_null_columns = tuple(
                _f.name for _f in _pq_schema if pa.types.is_null(_f.type)
            )
        except Exception:
            hf._pq_null_columns = ()
        try:
            _shape = hf._relation.shape
            hf._shape_rel = hf._relation
            hf._cached_shape = _shape
            hf._rows_hint = int(_shape[0])
        except Exception:
            pass
        return hf

    @classmethod
    def from_pandas(
        cls,
        df: pd.DataFrame,
        copy: bool = True,
        connection: Optional[duckdb.DuckDBPyConnection] = None,
    ) -> "HybridFrame":
        """Wrap an existing Pandas DataFrame in HybridFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Source DataFrame.
        copy : bool
            If True (default), deep-copy the input DataFrame. Set to False
            to share memory when the caller guarantees no mutation.
        connection : duckdb.DuckDBPyConnection, optional
            Reuse an existing DuckDB connection.  When omitted the instance
            acquires one from the class-level pool.
        """
        if not isinstance(df, pd.DataFrame):
            raise HybridFrameError(
                f"from_pandas requires a DataFrame, got {type(df).__name__}"
            )
        hf = cls(connection=connection)
        with MemoryTracker("from_pandas", f"shape={df.shape} copy={copy}"):
            hf._df = df.copy() if copy else df
            # copy=False shares storage; detach (copy-on-write) before
            # the first materializing/mutating op so in-place ops never
            # mutate the caller's DataFrame.
            hf._df_shared = not copy
            hf._rows_hint = int(df.shape[0])
            hf._engine = Engine.PANDAS_DATAFRAME
            logger.info("Wrapped Pandas DataFrame (shape=%s) in HybridFrame.", df.shape)
            return hf

    @classmethod
    def concat(cls, frames, ignore_index: bool = True) -> "HybridFrame":
        """Concatenate frames (pandas-concat semantics, UNION ALL when
        any frame is DuckDB-resident). Inputs are not mutated."""
        frames = list(frames)
        if not frames:
            return cls.from_pandas(pd.DataFrame(), copy=False)
        if all(f._engine is Engine.PANDAS_DATAFRAME for f in frames):
            return cls.from_pandas(
                pd.concat([f._df for f in frames], ignore_index=ignore_index),
                copy=False,
            )
        result = frames[0].copy()
        for f in frames[1:]:
            result = result.union(f.copy(), all=True)
        return result

    @classmethod
    def from_dict(cls, data, orient: str = "columns", **kwargs) -> "HybridFrame":
        return cls.from_pandas(
            pd.DataFrame.from_dict(data, orient=orient, **kwargs), copy=False
        )

    @classmethod
    def from_records(cls, data, columns=None, **kwargs) -> "HybridFrame":
        return cls.from_pandas(
            pd.DataFrame.from_records(data, columns=columns, **kwargs),
            copy=False,
        )

    @staticmethod
    def _resolve_path(file_path: Union[str, Path]) -> str:
        return os.path.abspath(os.path.expanduser(str(file_path)))

    def close(self) -> None:
        """Drop local references and return the connection to the class pool."""
        self._relation = None
        self._df = None
        self._engine = Engine.DUCKDB_RELATION
        if self._conn is not None:
            self.release_connection(self._conn)
            self._conn = None  # type: ignore[assignment]

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def copy(self) -> "HybridFrame":
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            hf = self.__class__()
            hf._relation = self._relation
            hf._engine = Engine.DUCKDB_RELATION
            hf._conn = self._conn
            self._incr_conn_ref(self._conn)
            return hf
        return self.__class__.from_pandas(self.to_pandas(copy=False))

    def __repr__(self) -> str:
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            return (
                f"<HybridFrame engine=DuckDB "
                f"shape={self._relation.shape} "
                f"columns={self._relation.columns}>"
            )
        if self._engine is Engine.PANDAS_DATAFRAME and self._df is not None:
            return (
                f"<HybridFrame engine=Pandas "
                f"shape={self._df.shape} "
                f"columns={list(self._df.columns)}>"
            )
        return "<HybridFrame engine=None>"

    def __len__(self) -> int:
        return self.shape[0]

    # ------------------------------------------------------------------
    # Properties — read-only, no engine transition
    # ------------------------------------------------------------------
    @property
    def columns(self) -> List[str]:
        if self._engine is Engine.PANDAS_DATAFRAME and self._df is not None:
            return list(self._df.columns)
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            return list(self._relation.columns)
        return []

    @property
    def shape(self) -> Tuple[int, int]:
        if self._engine is Engine.PANDAS_DATAFRAME and self._df is not None:
            return self._df.shape
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            rel = self._relation
            if (
                getattr(self, "_shape_rel", None) is rel
                and getattr(self, "_cached_shape", None) is not None
            ):
                return self._cached_shape  # type: ignore[return-value]
            shape = rel.shape
            self._shape_rel = rel
            self._cached_shape = shape
            return shape
        return (0, 0)

    @property
    def dtypes(self) -> pd.Series:
        if self._engine is Engine.PANDAS_DATAFRAME and self._df is not None:
            return self._df.dtypes
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            rel = self._relation
            if (
                getattr(self, "_schema_rel", None) is rel
                and getattr(self, "_cached_dtypes", None) is not None
            ):
                return self._cached_dtypes.copy()  # type: ignore[union-attr]
            try:
                raw_types = [str(t) for t in rel.types]
                col_names = list(rel.columns)
            except Exception:
                with _temp_view(self._conn, rel, "_hf_dtypes") as v:
                    result = _relation_to_pandas(
                        self._conn.sql(
                            f"SELECT column_name, column_type FROM (DESCRIBE {v})"
                        ),
                        arrow_dtype=False,
                    )
                raw_types = [str(t) for t in result["column_type"].values]
                col_names = list(result["column_name"].values)
            np_types = []
            for t in raw_types:
                base = t.upper().split("(")[0].split("[")[0].strip()
                np_types.append(np.dtype(_DUCKDB_TO_NUMPY_TYPE.get(base, "object")))
            result = pd.Series(np_types, index=col_names)
            self._schema_rel = rel
            self._cached_dtypes = result
            return result.copy()
        return pd.Series(dtype=object)

    # ------------------------------------------------------------------
    # Column accessor
    # ------------------------------------------------------------------
    def __getitem__(self, key: Union[str, List[str], slice, Callable, List[bool]]) -> Union[pd.Series, pd.DataFrame, "HybridFrame"]:
        if isinstance(key, slice):
            return self._getitem_slice(key)
        if callable(key):
            return self._getitem_callable(key)
        if isinstance(key, (list, np.ndarray)):
            if len(key) > 0 and isinstance(key[0], (bool, np.bool_)):
                return self._getitem_boolean(key)
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            if isinstance(key, str):
                try:
                    selected = self._relation.select(_column_expr(key))
                    self._materialise_checked(selected)
                    return _relation_to_pandas(selected)[key]
                except duckdb.Error as e:
                    raise HybridFrameError(f"Column access failed: {e}") from e
            if isinstance(key, list):
                try:
                    selected = self._relation.select(*[_column_expr(k) for k in key])
                    self._materialise_checked(selected)
                    return _relation_to_pandas(selected)
                except duckdb.Error as e:
                    raise HybridFrameError(f"Column access failed: {e}") from e
        if self._engine is Engine.PANDAS_DATAFRAME and self._df is not None:
            # Avoid to_pandas()'s full-frame copy on the hot path;
            # pandas __getitem__ semantics on the resident frame.
            return self._df[key]
        return self.to_pandas()[key]

    def _getitem_slice(self, key: slice) -> "HybridFrame":
        start = key.start or 0
        stop = key.stop
        step = key.step or 1
        if step != 1:
            raise HybridFrameError("Slice step must be 1")
        if start < 0:
            raise HybridFrameError("Negative slice start not supported")
        if stop is None:
            return self.copy()
        n = stop - start
        if n < 0:
            raise HybridFrameError("Slice stop must be greater than start")
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            if start == 0:
                hf = HybridFrame()
                hf._relation = self._relation.limit(n)
                hf._engine = Engine.DUCKDB_RELATION
                hf._conn = self._conn
                self._incr_conn_ref(self._conn)
                return hf
            with _temp_view(self._conn, self._relation, "_hf_slice") as v:
                result = self._conn.sql(
                    f"SELECT * FROM {v} LIMIT {n} OFFSET {start}"
                )
                try:
                    self._materialise_checked(result)
                    pdf = _relation_to_pandas(result)
                except duckdb.Error as e:
                    raise HybridFrameError(f"Slice failed: {e}") from e
            return HybridFrame.from_pandas(pdf)
        self._to_pandas()
        return HybridFrame.from_pandas(self._df.iloc[start:stop:step])

    def _getitem_callable(self, key: Callable) -> "HybridFrame":
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            try:
                self._materialise_checked(self._relation)
                pdf = _relation_to_pandas(self._relation)
            except duckdb.Error as e:
                raise HybridFrameError(f"Materialisation for callable index failed: {e}") from e
            mask = key(pdf)
            return HybridFrame.from_pandas(pdf[mask])
        self._to_pandas()
        mask = key(self._df)
        return HybridFrame.from_pandas(self._df[mask])

    def _getitem_boolean(self, key: Union[List[bool], np.ndarray]) -> "HybridFrame":
        bool_list = list(key)
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            try:
                self._materialise_checked(self._relation)
                pdf = _relation_to_pandas(self._relation)
            except duckdb.Error as e:
                raise HybridFrameError(f"Materialisation for bool index failed: {e}") from e
            return HybridFrame.from_pandas(pdf[bool_list])
        self._to_pandas()
        return HybridFrame.from_pandas(self._df[bool_list])

    def __setitem__(self, key: str, value: Any) -> None:
        if not isinstance(key, str):
            raise HybridFrameError("Column name must be a string")
        if self._df is None and self._relation is None:
            self._df = pd.DataFrame()
            self._engine = Engine.PANDAS_DATAFRAME
        else:
            self._to_pandas()
        self._df[key] = value

    def pop(self, column: str) -> pd.Series:
        s = self[column].copy()
        self.drop(column)
        return s

    def assign(self, **kwargs: Any) -> "HybridFrame":
        if (
            HAS_RUST
            and self._engine is Engine.PANDAS_DATAFRAME
            and self._df is not None
            and not getattr(self, "_in_plan_flush", False)
            and len(self._df) >= 50_000
        ):
            _plan = getattr(self, "_pending_ops", None)
            if _plan is None:
                _plan = self._pending_ops = []
            _plan.append(("assign", dict(kwargs)))
            return self
        if self._df is None and self._relation is None:
            self._df = pd.DataFrame()
            self._engine = Engine.PANDAS_DATAFRAME
        else:
            self._to_pandas()
        for name, value in kwargs.items():
            if callable(value):
                self._df[name] = value(self._df)
            else:
                self._df[name] = value
        return self

    # ------------------------------------------------------------------
    # Internal state-transition helpers
    # ------------------------------------------------------------------
    def _to_duckdb(self) -> "HybridFrame":
        if self._engine is Engine.DUCKDB_RELATION:
            return self
        if self._df is None:
            raise HybridFrameError("No data loaded in HybridFrame.")
        if self._conn is None:
            if self._init_config:
                self._conn = duckdb.connect(config=self._init_config)
                self._incr_conn_ref(self._conn)
            else:
                self._conn = self.acquire_connection()
            if self._MAX_MEMORY_GB > 0:
                try:
                    self._conn.execute(f"SET memory_limit = '{self._MAX_MEMORY_GB}GB'")
                except Exception:
                    pass
        logger.info(
            "Registering Pandas DataFrame (shape=%s) into DuckDB ...",
            self._df.shape,
        )
        self._relation = self._conn.from_df(self._df)
        self._df = None
        self._engine = Engine.DUCKDB_RELATION
        return self

    def _materialize_chunked_arrow(self, arrow_dtype: bool = True) -> pd.DataFrame:
        """Stream-materialize an over-limit relation in one Arrow concat.

        Replaces the old path (per-chunk pandas frames held in a list, then
        pd.concat) which peaked at ~2x memory with classic object dtypes.
        """
        if HAS_PYARROW and self._relation is not None:
            try:
                table = pa.Table.from_batches(
                    self._relation.fetch_arrow_reader(8192)
                )
                if arrow_dtype:
                    return table.to_pandas(
                        types_mapper=_arrow_dtype_for
                    )
                return table.to_pandas(zero_copy_only=False)
            except Exception:
                pass
        chunks = [c._df for c in self.fetch_chunked() if c._df is not None]
        return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()

    def _restore_pq_null_columns(self) -> None:
        """Parquet null-typed columns (all-None object columns) come back
        from DuckDB as INTEGER; pandas/pyarrow reads them as object
        None. Restore object dtype on materialization."""
        _null_cols = getattr(self, "_pq_null_columns", ()) or ()
        if not _null_cols or self._df is None:
            return
        for _c in _null_cols:
            if _c in self._df.columns:
                _pos = list(self._df.columns).index(_c)
                _vals = pd.Series(
                    [None] * len(self._df), dtype=object, index=self._df.index
                )
                try:
                    self._df.isetitem(_pos, _vals)
                except Exception:
                    self._df[_c] = _vals

    def _to_pandas(
        self, force: bool = False, arrow_dtype: bool = True
    ) -> "HybridFrame":
        self._flush_pending_sort()
        if self._engine is Engine.PANDAS_DATAFRAME:
            if getattr(self, "_df_shared", False) and self._df is not None:
                self._df = self._df.copy()
                self._df_shared = False
            return self
        if self._relation is None:
            raise HybridFrameError("No data loaded in HybridFrame.")
        max_mem = self._MAX_MEMORY_GB
        if getattr(self, "_skip_next_estimate", False):
            # Join results: output size is bounded by inputs the caller
            # already held in memory; skip the EXPLAIN estimate (seconds
            # on complex join plans) for this materialization.
            self._skip_next_estimate = False
            est = 0.0
        elif max_mem > 0 or type(self)._OOM_GUARD:
            _known_rows = (
                self._cached_shape[0]
                if (
                    getattr(self, "_shape_rel", None) is self._relation
                    and getattr(self, "_cached_shape", None) is not None
                )
                else getattr(self, "_rows_hint", None)
            )
            est = _estimate_relation_memory(self._relation, _known_rows)
        else:
            est = 0.0
        if not force and max_mem > 0 and est > max_mem:
            logger.info(
                "Auto-chunking materialisation (%.4f GB > max %.4f GB)...",
                est, max_mem,
            )
            self._df = self._materialize_chunked_arrow(arrow_dtype=arrow_dtype)
            self._restore_pq_null_columns()
            self._rows_hint = int(self._df.shape[0])
            self._relation = None
            self._schema_rel = None
            self._cached_dtypes = None
            self._shape_rel = None
            self._cached_shape = None
            self._engine = Engine.PANDAS_DATAFRAME
            return self
        with MemoryTracker("_to_pandas", f"est={est:.3f} GB"):
            self._materialise_safely(self._relation, force=force, est=est)
            logger.info(
                "Materialising DuckDB relation (%.1f GB estimated) into Pandas RAM ...",
                est,
            )
            self._df = _relation_to_pandas(self._relation, arrow_dtype=arrow_dtype)
            self._df_shared = False
            self._restore_pq_null_columns()
            self._rows_hint = int(self._df.shape[0])
        self._relation = None
        self._schema_rel = None
        self._cached_dtypes = None
        self._shape_rel = None
        self._cached_shape = None
        self._engine = Engine.PANDAS_DATAFRAME
        return self

    @staticmethod
    def _materialise_safely(
        rel: duckdb.DuckDBPyRelation, force: bool = False, est: Optional[float] = None
    ) -> None:
        if est is None:
            est = _estimate_relation_memory(rel)
        if not force:
            _warn_if_oom_risk(est)

    def _materialise_checked(
        self, rel: duckdb.DuckDBPyRelation, force: bool = False
    ) -> None:
        """OOM-check a relation derived from this frame without EXPLAIN.

        Derived relations (select/filter/slice/distinct/isna projections)
        never exceed the input row count, so the cached shape / rows hint
        is a valid upper bound for the memory estimate. Falls back to the
        EXPLAIN-based estimate when no hint is known."""
        rows = None
        if (
            getattr(self, "_shape_rel", None) is self._relation
            and getattr(self, "_cached_shape", None) is not None
        ):
            rows = self._cached_shape[0]
        elif getattr(self, "_rows_hint", None) is not None:
            rows = self._rows_hint
        est = _estimate_relation_memory(rel, rows) if rows is not None else None
        self._materialise_safely(rel, force=force, est=est)

    # ------------------------------------------------------------------
    # DuckDB-engine methods  (lazy / out-of-core, using native relation API)
    # ------------------------------------------------------------------
    def filter(
        self, condition: Union[str, List[str]], strict: bool = False
    ) -> "HybridFrame":
        """Filter rows by a SQL condition.

        With ``strict=True`` the condition must parse under the
        restricted AST grammar (comparisons, IS NULL, IN, BETWEEN,
        AND/OR/NOT over columns and literals — no subqueries, no
        arbitrary SQL) and is evaluated locally; anything outside the
        grammar raises HybridFrameError instead of reaching DuckDB.
        Use strict mode whenever the condition may be influenced by
        untrusted input. Strict evaluation materializes the frame
        to pandas first (local AST evaluation).

        When *condition* is a list of strings they are joined with `` AND ``.
        The condition is evaluated by DuckDB as a SQL expression — only
        pass trusted input — this is a full SQL surface (including
        subqueries against the connection's catalog): never pass
        untrusted input. Simple conditions (comparisons, IS NULL, IN,
        BETWEEN, AND/OR/NOT over columns and literals) on small
        pandas-resident frames are routed to pandas by the engine selector
        with identical SQL three-valued-logic semantics; everything else
        stays on the lazy DuckDB relation.

        **Complexity:** O(n) — full scan when materialised.
        """
        if condition is None:
            raise HybridFrameError("filter condition must not be None")
        if isinstance(condition, list):
            condition = " AND ".join(condition)
        if strict:
            if not isinstance(condition, str):
                raise HybridFrameError("strict filter requires a string condition")
            _ast = _parse_sql_filter(condition)
            if _ast is None:
                raise HybridFrameError(
                    "filter condition outside strict grammar "
                    "(subqueries/arbitrary SQL are not allowed in strict mode)"
                )
            if getattr(self, "_pending_ops", None) is not None:
                self._flush_pending_ops()
            self._to_pandas()
            _mask = _eval_sql_filter(_ast, self._df)
            if _mask is None:
                raise HybridFrameError(
                    "strict filter evaluation unsupported for this condition"
                )
            self._df = self._df[_mask]
            return self
        if (
            HAS_RUST
            and self._engine is Engine.PANDAS_DATAFRAME
            and self._df is not None
            and isinstance(condition, str)
            and not getattr(self, "_in_plan_flush", False)
            and len(self._df) >= 50_000
        ):
            _plan = getattr(self, "_pending_ops", None)
            if _plan is None:
                _plan = self._pending_ops = []
            _plan.append(("filter", condition))
            return self
        if (
            self._engine is Engine.PANDAS_DATAFRAME
            and self._df is not None
            and (
                type(self)._THRESHOLD_EXPLICIT
                and len(self._df) < type(self)._PANDAS_THRESHOLD_ROWS
                or not type(self)._THRESHOLD_EXPLICIT
                and len(self._df)
                < max(
                    type(self)._PANDAS_THRESHOLD_ROWS,
                    type(self)._FILTER_BYPASS_MAX_ROWS,
                )
            )
            and isinstance(condition, str)
        ):
            _ast = _parse_sql_filter(condition)
            if _ast is not None and self._select_target_engine(
                _OP_FILTER_SIMPLE, Engine.DUCKDB_RELATION
            ) is Engine.PANDAS_DATAFRAME:
                _mask = _eval_sql_filter(_ast, self._df)
                if _mask is not None:
                    self._df = self._df[_mask]
                    return self
        _desired = self._select_target_engine(_OP_FILTER, Engine.DUCKDB_RELATION)
        if self._engine is not _desired:
            if _desired is Engine.DUCKDB_RELATION:
                self._to_duckdb()
            else:
                self._to_pandas()
        try:
            self._relation = self._relation.filter(condition)
        except duckdb.Error as e:
            raise HybridFrameError(f"Filter condition failed: {e}") from e
        return self

    def select(self, columns: Union[str, Sequence[str]]) -> "HybridFrame":
        """Select plain columns and/or projection expressions.

        Items matching an existing column are selected as-is. Any
        other string is parsed as a value expression in the restricted
        projection grammar (arithmetic, CASE WHEN, ABS/LENGTH/UPPER/
        LOWER, literals, columns) and must carry an AS alias suffix,
        e.g. "CASE WHEN a > 5 THEN a ELSE b END AS picked".
        DuckDB-resident frames evaluate the validated expression via
        SQL projection; pandas-resident frames evaluate it with the
        Rust CASE blend behind _operand_value.
        """
        if isinstance(columns, str):
            columns = [columns]
        columns = list(columns)
        _avail = self.columns
        _items = []
        _all_plain = True
        for _c in columns:
            try:
                _is_col = _c in _avail
            except Exception:
                _is_col = False
            if _is_col:
                _items.append(("plain", _c, _c, None))
                continue
            _all_plain = False
            if not isinstance(_c, str):
                raise HybridFrameError(f"Columns not found: {[_c]}")
            _expr, _alias = _split_expr_alias(_c)
            _node = _parse_value_expr(_expr)
            if _node is None:
                raise HybridFrameError(f"Columns not found: {[_c]}")
            if _node[0] == "col" and _node[1] not in _avail:
                raise HybridFrameError(f"Columns not found: {[_c]}")
            if _alias is None:
                if _node[0] == "col":
                    _alias = _node[1]
                else:
                    raise HybridFrameError(
                        "Projection expression requires AS alias: " + repr(_c)
                    )
            _items.append(("expr", _expr, _alias, _node))
        if (
            getattr(self, "_pending_ops", None) is not None
            and not getattr(self, "_in_plan_flush", False)
        ):
            if _all_plain:
                self._pending_ops.append(("select", list(columns)))
                return self
            self._flush_pending_ops()
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            _exprs = [
                _column_expr(_expr)
                if _kind == "plain"
                else duckdb.SQLExpression(
                    "(" + _expr + ") AS " + _sql_identifier(_alias)
                )
                for _kind, _expr, _alias, _node in _items
            ]
            try:
                self._relation = self._relation.select(*_exprs)
            except duckdb.Error as e:
                raise HybridFrameError(f"Select columns failed: {e}") from e
            return self
        self._to_pandas()
        if _all_plain:
            self._df = self._df[columns]
            return self
        _parts = []
        for _kind, _expr, _alias, _node in _items:
            if _kind == "plain":
                _parts.append(self._df[_expr].rename(_alias))
            else:
                _ov = _operand_value(_node, self._df)
                if _ov is None:
                    raise HybridFrameError(
                        "Unsupported projection expression: " + repr(_expr)
                    )
                _s = (
                    _ov[1]
                    if _ov[0] == "series"
                    else pd.Series(_ov[1], index=self._df.index)
                )
                _parts.append(_s.rename(_alias))
        self._df = (
            pd.concat(_parts, axis=1)
            if _parts
            else pd.DataFrame(index=self._df.index)
        )
        return self

    def project(self, exprs) -> "HybridFrame":
        """Project computed columns: dict {alias: expression} or a list
        of expression strings (plain columns allowed; expressions need
        AS alias). See select() for the grammar."""
        if isinstance(exprs, dict):
            _cols = [
                "(" + e + ") AS " + _sql_identifier(a) for a, e in exprs.items()
            ]
        else:
            _cols = list(exprs)
        return self.select(_cols)

    @_ensure_engine(Engine.DUCKDB_RELATION)
    def sort_values(
        self,
        by: Union[str, List[str]],
        ascending: Union[bool, Sequence[bool]] = True,
    ) -> "HybridFrame":
        if isinstance(by, str):
            by = [by]
        if getattr(self, "_pending_ops", None) is not None:
            _asc_rec = (
                list(ascending)
                if isinstance(ascending, (list, tuple))
                else [ascending] * len(by)
            )
            self._pending_ops.append(("sort", list(by), _asc_rec))
            return self
        valid = set(self.columns)
        for c in by:
            if c not in valid:
                raise HybridFrameError(f"Column {c!r} not found in DataFrame columns: {self.columns}")
        if self._engine is Engine.PANDAS_DATAFRAME:
            self._flush_pending_sort()
            # Deferred sort for large frames: record the sort and let
            # head()/limit() consume only the argsort (no full-frame
            # take); _to_pandas/_native_ready flush it fully.
            if (
                len(self._df) >= 250_000
                and self._parallel_ok(len(self._df))
            ):
                _asc_list = (
                    list(ascending)
                    if isinstance(ascending, (list, tuple))
                    else [ascending] * len(by)
                )
                if len(_asc_list) == len(by) and self._sort_key_views(by) is not None:
                    self._pending_sort = (list(by), _asc_list)
                    return self
            # Selector small-data bypass (or already Pandas): pandas sort
            # semantics match, including per-column ascending lists.
            # Large frames spill to the external merge sort first.
            if self._try_spill_sort(by, ascending):
                return self
            if self._try_parallel_sort(by, ascending):
                return self
            self._df = self._df.sort_values(by=list(by), ascending=ascending)
            return self
        if self._try_duckdb_spill_sort(by, ascending):
            return self
        if isinstance(ascending, (list, tuple)):
            if len(ascending) != len(by):
                raise HybridFrameError(
                    "sort_values ascending list must match number of columns"
                )
            order_expr = ", ".join(
                f'{_sql_identifier(c)} {"ASC" if a else "DESC"}'
                for c, a in zip(by, ascending)
            )
        else:
            order = "ASC" if ascending else "DESC"
            order_expr = ", ".join(f'{_sql_identifier(c)} {order}' for c in by)
        try:
            self._relation = self._relation.order(order_expr)
        except duckdb.Error as e:
            raise HybridFrameError(f"Sort failed: {e}") from e
        return self

    def limit(self, n: int) -> "HybridFrame":
        if n < 0:
            raise HybridFrameError("Limit must be non-negative.")
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            try:
                self._relation = self._relation.limit(n)
            except duckdb.Error as e:
                raise HybridFrameError(f"Limit failed: {e}") from e
            return self
        if getattr(self, "_pending_ops", None) is not None:
            _fused = self._try_fused_chain(n)
            if _fused is not None:
                self._df = _fused._df
                return self
            if not getattr(self, "_in_plan_flush", False):
                self._pending_ops.append(("limit", int(n)))
                return self
            self._flush_pending_ops()
        if getattr(self, "_pending_sort", None) is not None:
            _idx = self._pending_sort_indices()
            if _idx is not None:
                self._df = self._df.take(_idx[:n])
                self._pending_sort = None
                return self
            self._flush_pending_sort()
        self._to_pandas()
        self._df = self._df.iloc[:n].copy()
        return self

    @_ensure_engine(Engine.DUCKDB_RELATION)
    def distinct(self) -> "HybridFrame":
        """Remove duplicate rows via ``SELECT DISTINCT *``.

        **Complexity:** O(n log n) — full scan + sort/hash for dedup.
        """
        if self._df is None and self._relation is None:
            return HybridFrame()
        if self._engine is Engine.PANDAS_DATAFRAME:
            self._df = self._df.drop_duplicates().reset_index(drop=True)
            return self
        rel = self._relation  # noqa: F841 (DuckDB scope resolution)
        try:
            self._relation = self._relation.distinct()
        except duckdb.Error as e:
            raise HybridFrameError(f"distinct failed: {e}") from e
        return self

    @_ensure_engine(Engine.DUCKDB_RELATION)
    def sample(
        self,
        n: Union[int, float],
        method: str = "reservoir",
    ) -> "HybridFrame":
        """Sample rows using DuckDB's ``USING SAMPLE`` clause.

        Parameters
        ----------
        n : int or float
            If int, number of rows.  If float (0–100), percentage of rows.
        method : str
            One of ``'bernoulli'``, ``'system'``, ``'reservoir'`` (default).

        **Complexity:** O(n) — full scan with reservoir / bernoulli sampling.
        """
        if method not in ("bernoulli", "system", "reservoir"):
            raise HybridFrameError(
                f"Unknown sample method {method!r}; "
                f"use 'bernoulli', 'system', or 'reservoir'."
            )
        if isinstance(n, float):
            if not 0 <= n <= 100:
                raise HybridFrameError("Percentage n must be between 0 and 100.")
            sample_clause = f"{n} PERCENT ({method})"
        else:
            if n < 0:
                raise HybridFrameError("Sample n must be non-negative.")
            sample_clause = f"{n} ROWS ({method})"
        rel = self._relation  # noqa: F841 (DuckDB scope resolution)
        try:
            self._relation = self._conn.sql(
                f"SELECT * FROM rel USING SAMPLE {sample_clause}"
            )
        except duckdb.Error as e:
            raise HybridFrameError(f"sample failed: {e}") from e
        return self

    def head(self, n: int = 5) -> "HybridFrame":
        if self._df is None and self._relation is None:
            return HybridFrame.from_pandas(pd.DataFrame())
        if self._engine is Engine.PANDAS_DATAFRAME:
            if self._df is None:
                return HybridFrame.from_pandas(pd.DataFrame())
            if getattr(self, "_pending_ops", None) is not None:
                _fused = self._try_fused_chain(n)
                if _fused is not None:
                    return _fused
                self._flush_pending_ops()
            if getattr(self, "_pending_sort", None) is not None:
                _idx = self._pending_sort_indices()
                if _idx is not None:
                    return HybridFrame.from_pandas(
                        self._df.take(_idx[:n] if n >= 0 else _idx[:n])
                    )
                self._flush_pending_sort()
            return HybridFrame.from_pandas(self._df.head(n))
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            try:
                limited = self._relation.limit(n)
                if n <= 1000:
                    _res = HybridFrame.from_pandas(limited.df(), copy=False)
                else:
                    _res = HybridFrame.from_pandas(
                        _relation_to_pandas(limited), copy=False
                    )
                _res._pq_null_columns = getattr(self, "_pq_null_columns", ())
                _res._restore_pq_null_columns()
                return _res
            except duckdb.Error as e:
                raise HybridFrameError(f"head failed: {e}") from e
        return HybridFrame.from_pandas(pd.DataFrame())

    def tail(self, n: int = 5) -> "HybridFrame":
        if self._df is None and self._relation is None:
            return HybridFrame.from_pandas(pd.DataFrame())
        if self._engine is Engine.PANDAS_DATAFRAME:
            if self._df is None:
                return HybridFrame.from_pandas(pd.DataFrame())
            self._flush_pending_sort()
            return HybridFrame.from_pandas(self._df.tail(n))
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            try:
                count = self._relation.shape[0]
                offset = max(0, count - n)
                with _temp_view(self._conn, self._relation, "_hf_tail") as v:
                    result = self._conn.sql(
                        f"SELECT * FROM {v} LIMIT {n} OFFSET {offset}"
                    )
                    if n <= 1000:
                        _res = HybridFrame.from_pandas(result.df(), copy=False)
                    else:
                        _res = HybridFrame.from_pandas(
                            _relation_to_pandas(result), copy=False
                        )
                    _res._pq_null_columns = getattr(self, "_pq_null_columns", ())
                    _res._restore_pq_null_columns()
                    return _res
            except duckdb.Error as e:
                raise HybridFrameError(f"tail failed: {e}") from e
        return HybridFrame.from_pandas(pd.DataFrame())

    def _assemble_groupby_result(
        self, key_col, keys, raw, specs, views, unique_cols
    ) -> bool:
        stats: Dict[str, Dict[str, np.ndarray]] = {}
        for idx, col in enumerate(unique_cols):
            base = idx * 5
            stats[col] = {
                "count": np.frombuffer(raw[base], dtype=np.int64),
                "sum": np.frombuffer(raw[base + 1], dtype=np.float64),
                "min": np.frombuffer(raw[base + 2], dtype=np.float64),
                "max": np.frombuffer(raw[base + 3], dtype=np.float64),
                "sumsq": np.frombuffer(raw[base + 4], dtype=np.float64),
            }
        result = pd.DataFrame({key_col: keys})
        for col, orig_f, pf in specs:
            st = stats[col]
            cnt_f = st["count"].astype(np.float64)
            is_f32 = views[col].dtype == np.dtype("float32")
            if pf == "count":
                arr: Any = st["count"]
            elif pf == "sum":
                arr = st["sum"].astype(np.float32) if is_f32 else st["sum"]
            elif pf == "mean":
                arr = np.divide(
                    st["sum"], cnt_f,
                    out=np.full(len(cnt_f), np.nan), where=cnt_f > 0,
                )
                if is_f32:
                    arr = arr.astype(np.float32)
            elif pf == "min":
                arr = np.where(st["count"] > 0, st["min"], np.nan)
                if is_f32:
                    arr = arr.astype(np.float32)
            elif pf == "max":
                arr = np.where(st["count"] > 0, st["max"], np.nan)
                if is_f32:
                    arr = arr.astype(np.float32)
            else:  # std / var (ddof=1, like pandas and STDDEV_SAMP)
                with np.errstate(divide="ignore", invalid="ignore"):
                    var = np.where(
                        cnt_f > 1,
                        (st["sumsq"] - st["sum"] ** 2 / np.where(cnt_f > 0, cnt_f, 1.0))
                        / np.where(cnt_f > 1, cnt_f - 1.0, 1.0),
                        np.nan,
                    )
                var = np.maximum(var, 0.0)
                arr = np.sqrt(var) if pf == "std" else var
                if is_f32:
                    arr = arr.astype(np.float32)
            result[f"{col}_{orig_f}"] = arr
        self._df = result
        return True

    def _try_rust_arrow_groupby(
        self, key_col, specs, views, unique_cols
    ) -> bool:
        """Rust parallel groupby over Arrow string key buffers (zero-copy)."""
        key = self._df[key_col]
        try:
            chunked = key.array.__arrow_array__().combine_chunks()
            bufs = chunked.buffers()
            if pa.types.is_large_string(chunked.type):
                off_view = np.frombuffer(bufs[1], dtype=np.int64).astype(np.int32)
            else:
                off_view = np.frombuffer(bufs[1], dtype=np.int32)
            off_view = off_view[
                chunked.offset : chunked.offset + len(chunked) + 1
            ]
            data_view = np.frombuffer(bufs[2], dtype=np.uint8)
            if bufs[0] is None:
                val_view = np.empty(0, dtype=np.uint8)
                has_val = False
            else:
                val_view = np.frombuffer(bufs[0], dtype=np.uint8)
                has_val = True
            uniques_off_b, uniques_data_b, has_null, raw = _core.groupby_arrow_keys(
                off_view,
                data_view,
                val_view,
                has_val,
                int(chunked.offset),
                [views[c] for c in unique_cols],
            )
        except Exception:
            return False
        try:
            _k = len(uniques_off_b) // 4 - 1
            _offs = np.frombuffer(uniques_off_b, dtype=np.int32)
            _data = np.frombuffer(uniques_data_b, dtype=np.uint8)
            uniques_arr = pa.Array.from_buffers(
                pa.string(),
                _k,
                [None, pa.py_buffer(_offs), pa.py_buffer(_data)],
            )
            keys_real = pd.array(uniques_arr)
        except Exception:
            return False
        if has_null:
            try:
                keys = pd.array(list(keys_real) + [None], dtype=key.dtype)
            except Exception:
                keys = pd.Index(list(keys_real) + [None])
        else:
            keys = keys_real
        return self._assemble_groupby_result(
            key_col, keys, raw, specs, views, unique_cols
        )

    def _try_rust_object_groupby(
        self, key_col, specs, views, unique_cols
    ) -> bool:
        """Rust parallel groupby over Python string objects (raw buffer
        extraction + parallel hash-sharded aggregation in Rust)."""
        key = self._df[key_col]
        try:
            arr = key.to_numpy(dtype=object, copy=False)
            if arr.dtype.kind != "O":
                return False
            uniques_list, has_null, raw = _core.groupby_object_keys(
                arr, [views[c] for c in unique_cols]
            )
        except Exception:
            return False
        keys = pd.Index(uniques_list + [None]) if has_null else pd.Index(uniques_list)
        return self._assemble_groupby_result(
            key_col, keys, raw, specs, views, unique_cols
        )

    def _try_decimal_groupby(self, key_col, specs, views, unique_cols) -> bool:
        """Native decimal128-key groupby via int128 slot buffers."""
        key = self._df[key_col]
        try:
            _data, _val, _has, _voff = _decimal_buffers(key)
            _uniq_b, _has_null, raw = _core.groupby_decimal_keys(
                _data, _val, _has, _voff, [views[c] for c in unique_cols]
            )
            _ptype = key.dtype.pyarrow_dtype
            _k = len(_uniq_b) // 16
            _uniq_arr = pa.Array.from_buffers(
                _ptype, _k, [None, pa.py_buffer(_uniq_b)]
            )
            keys_real = pd.array(_uniq_arr)
        except Exception:
            return False
        if _has_null:
            try:
                keys = pd.array(list(keys_real) + [None], dtype=key.dtype)
            except Exception:
                keys = pd.Index(list(keys_real) + [None])
        else:
            keys = keys_real
        return self._assemble_groupby_result(
            key_col, keys, raw, specs, views, unique_cols
        )

    def _try_groupby_parallel(
        self, key_col: str, specs: List[Tuple[str, str, str]]
    ) -> bool:
        """Rust parallel groupby for a single key + float aggregations.

        Engaged only when every aggregation is in
        {sum, mean, count, min, max, std, var} and every value column is a
        float view; otherwise returns False and the caller uses pandas.
        Per-group accumulation order matches serial pandas (hash-sharded
        by group code, rows kept in original order within each shard).
        """
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return False
        if len(self._df) < min(
            type(self)._PARALLEL_MIN_ELEMENTS,
            type(self)._PARALLEL_GROUPBY_MIN_ROWS,
        ):
            return False
        _allowed = {"sum", "mean", "count", "min", "max", "std", "var"}
        if any(pf not in _allowed for _, _, pf in specs):
            return False
        unique_cols: List[str] = []
        for col, _, _ in specs:
            if col not in unique_cols:
                unique_cols.append(col)
        views: Dict[str, np.ndarray] = {}
        for col in unique_cols:
            try:
                view = _numeric_numpy_view(self._df[col])
            except Exception:
                return False
            if not isinstance(view, np.ndarray) or view.dtype.kind != "f":
                return False
            views[col] = view
        # Arrow string keys: zero-copy parallel dedupe+agg in Rust
        # (measured 1.7ms at 100k rows vs pandas groupby 3.1ms).
        _key_dtype = self._df[key_col].dtype
        _is_arrow_str = HAS_PYARROW and (
            (
                isinstance(_key_dtype, pd.ArrowDtype)
                and (
                    pa.types.is_string(_key_dtype.pyarrow_dtype)
                    or pa.types.is_large_string(_key_dtype.pyarrow_dtype)
                )
            )
            or (
                # pandas' StringDtype(storage="pyarrow") is always string-typed
                isinstance(_key_dtype, pd.StringDtype)
                and _key_dtype.storage == "pyarrow"
            )
        )
        if _is_arrow_str and len(self._df) >= type(self)._PARALLEL_MIN_ELEMENTS:
            if self._try_rust_arrow_groupby(key_col, specs, views, unique_cols):
                return True
        if _is_decimal_dtype(_key_dtype) and len(self._df) >= type(self)._PARALLEL_MIN_ELEMENTS:
            if self._try_decimal_groupby(key_col, specs, views, unique_cols):
                return True
        if _key_dtype.kind == "O" and len(self._df) >= max(type(self)._PARALLEL_MIN_ELEMENTS, 50_000):
            if self._try_rust_object_groupby(key_col, specs, views, unique_cols):
                return True
        # Direct int-key hash aggregation (no factorize pass):
        # measured kernel ~0.9ms vs factorize+codes ~1.3ms @200k.
        if (
            _key_dtype.kind == "i"
            or (_key_dtype.kind == "u" and _key_dtype.itemsize < 8)
        ) and len(self._df) >= type(self)._PARALLEL_MIN_ELEMENTS:
            try:
                _karr = _numeric_numpy_view(self._df[key_col])
                if isinstance(_karr, np.ndarray) and _karr.dtype.kind in "iu":
                    _keys_b, _raw = _core.groupby_int_keys(
                        np.ascontiguousarray(_karr),
                        [views[c] for c in unique_cols],
                    )
                    _keys_arr = np.frombuffer(_keys_b, dtype=np.int64)
                    if _keys_arr.dtype != _key_dtype:
                        _keys_idx = pd.Index(_keys_arr.astype(_key_dtype, copy=False))
                    else:
                        _keys_idx = pd.Index(_keys_arr)
                    return self._assemble_groupby_result(
                        key_col, _keys_idx, _raw, specs, views, unique_cols
                    )
            except Exception:
                pass
        # Factorize + stable partition have serial overheads; below this
        # many rows single-threaded pandas groupby is faster (measured).
        if len(self._df) < type(self)._PARALLEL_GROUPBY_MIN_ROWS:
            return False
        try:
            codes_raw, uniques = pd.factorize(self._df[key_col], sort=True)
        except Exception:
            return False
        codes = np.ascontiguousarray(codes_raw, dtype=np.int64)
        uniques_index = pd.Index(uniques)
        has_nan_group = bool((codes < 0).any())
        if has_nan_group:
            codes = codes.copy()
            codes[codes < 0] = len(uniques_index)
        n_groups = len(uniques_index) + (1 if has_nan_group else 0)
        try:
            raw = _core.parallel_groupby(
                codes, n_groups, [views[c] for c in unique_cols]
            )
        except Exception:
            return False
        if has_nan_group:
            try:
                keys = pd.array(
                    list(uniques_index) + [np.nan], dtype=uniques_index.dtype
                )
            except Exception:
                keys = pd.Index(list(uniques_index) + [np.nan])
        else:
            keys = uniques_index
        return self._assemble_groupby_result(
            key_col, keys, raw, specs, views, unique_cols
        )

    def _sort_key_view_for_series(self, _s):
        """(view, nat_last) for one sort-key series, or None."""
        try:
            _dt = _s.dtype
            if _dt.kind == "M":
                return (
                    np.ascontiguousarray(
                        _s.to_numpy(dtype="datetime64[ns]").view("int64")
                    ),
                    True,
                )
            if HAS_PYARROW and isinstance(_dt, pd.ArrowDtype):
                _t = _dt.pyarrow_dtype
                if pa.types.is_struct(_t):
                    return None
                if pa.types.is_boolean(_t):
                    _ch = _s.array.__arrow_array__().combine_chunks()
                    _packed = np.frombuffer(_ch.buffers()[1], dtype=np.uint8)
                    _bits = np.unpackbits(
                        _packed, bitorder="little"
                    )[_ch.offset : _ch.offset + len(_s)]
                    _val = self._series_validity_u8(_s)
                    if _val is not None and _val[1]:
                        _codes = np.where(
                            _val[0].astype(bool),
                            _bits.astype(np.int64),
                            2,
                        )
                    else:
                        _codes = _bits.astype(np.int64)
                    return (np.ascontiguousarray(_codes), False)
                if pa.types.is_timestamp(_t) and _t.tz is None:
                    return (
                        np.ascontiguousarray(
                            _s.to_numpy(dtype="datetime64[ns]", copy=False).view(
                                "int64"
                            )
                        ),
                        True,
                    )
                if pa.types.is_date32(_t):
                    _ch = _s.array.__arrow_array__().combine_chunks()
                    _data = np.frombuffer(
                        _ch.buffers()[1], dtype=np.int32
                    )[_ch.offset : _ch.offset + len(_s)].astype(np.int64)
                    _val = self._series_validity_u8(_s)
                    if _val is not None and _val[1]:
                        _data = np.where(
                            _val[0].astype(bool),
                            _data,
                            np.iinfo(np.int64).min,
                        )
                    return (np.ascontiguousarray(_data), True)
                _npdt = _ARROW_NUMPY_DTYPE.get(str(_t))
                if _npdt is not None:
                    _ch = _s.array.__arrow_array__().combine_chunks()
                    _data = np.frombuffer(_ch.buffers()[1], dtype=_npdt)[
                        _ch.offset : _ch.offset + len(_s)
                    ]
                    if _ch.null_count:
                        _val = self._series_validity_u8(_s)
                        if _val is None or not _val[1]:
                            return None
                        _fdata = _data.astype(np.float64)
                        _fdata[~_val[0].astype(bool)] = np.nan
                        return (np.ascontiguousarray(_fdata), False)
                    return (np.ascontiguousarray(_data), False)
                if _is_arrow_string_dtype(_dt):
                    pass  # fall through to factorize path below
                else:
                    return None
            if _dt.kind == "b" and isinstance(_dt, np.dtype):
                return (
                    np.ascontiguousarray(
                        _s.to_numpy(dtype=np.uint8, copy=False)
                    ),
                    False,
                )
            from pandas.core.dtypes.dtypes import (
                BaseMaskedDtype as _MaskedDtSK,
            )

            if isinstance(_dt, _MaskedDtSK) and _dt.kind == "b":
                _val = self._series_validity_u8(_s)
                if _val is None or not _val[1]:
                    return None
                _data = np.asarray(_s.array._data, dtype=np.int64)
                _codes = np.where(_val[0].astype(bool), _data, 2)
                return (np.ascontiguousarray(_codes), False)
            if _is_arrow_string_dtype(_dt) or _dt.kind == "O":
                _nn = _s.dropna()
                if len(_nn) and not isinstance(_nn.iloc[0], str):
                    return None
                _codes, _uniques = pd.factorize(_s, sort=True)
                _arr = np.where(
                    _codes < 0,
                    np.iinfo(np.int64).min,
                    _codes.astype(np.int64) + 1,
                )
                return (np.ascontiguousarray(_arr), True)
            view = _numeric_numpy_view(_s)
            if not isinstance(view, np.ndarray) or view.dtype.kind not in "fiu":
                return None
            if not view.flags.c_contiguous:
                view = np.ascontiguousarray(view)
            return (view, False)
        except Exception:
            return None

    def _sort_key_views(self, by):
        """(views, nat_last) for Rust sort kernels: numeric views as-is,
        datetime as int64-ns (NaT flagged), strings factorized to
        sorted int64 codes (missing -> i64-min sentinel, flagged),
        Arrow struct keys flattened to per-field views.
        None when any key is unsupported."""
        views: List[np.ndarray] = []
        nat_last: List[bool] = []
        _counts: List[int] = []
        for c in by:
            _s = self._df[c]
            try:
                if (
                    HAS_PYARROW
                    and isinstance(_s.dtype, pd.ArrowDtype)
                    and pa.types.is_struct(_s.dtype.pyarrow_dtype)
                ):
                    _chunked = _s.array.__arrow_array__()
                    _field_names = _chunked.type.names
                    for _fname in _field_names:
                        _field_arr = pa.compute.struct_field(
                            _chunked, _fname
                        )
                        _sub = self._sort_key_view_for_series(
                            pd.Series(_field_arr)
                        )
                        if _sub is None:
                            return None
                        views.append(_sub[0])
                        nat_last.append(_sub[1])
                    _counts.append(len(_field_names))
                    continue
            except Exception:
                return None
            _sub = self._sort_key_view_for_series(_s)
            if _sub is None:
                return None
            views.append(_sub[0])
            nat_last.append(_sub[1])
            _counts.append(1)
        return views, nat_last, _counts
    def _flush_pending_ops(self):
        """Execute deferred filter/groupby/sort ops stepwise."""
        _plan = getattr(self, "_pending_ops", None)
        if not _plan:
            return
        self._pending_ops = None
        self._in_plan_flush = True
        try:
            for _op in _plan:
                if _op[0] == "filter":
                    self.filter(_op[1])
                elif _op[0] == "groupby":
                    self.groupby_agg(_op[1], _op[2])
                elif _op[0] == "sort":
                    self.sort_values(_op[1], ascending=_op[2])
                elif _op[0] == "select":
                    self.select(_op[1])
                elif _op[0] == "rename":
                    self.rename(_op[1])
                elif _op[0] == "drop":
                    self.drop(_op[1])
                elif _op[0] == "limit":
                    self.limit(_op[1])
                elif _op[0] == "assign":
                    self.assign(**_op[1])
                elif _op[0] == "set_index":
                    self.set_index(_op[1], drop=_op[2])
        finally:
            self._in_plan_flush = False

    def _try_fused_chain(self, n):
        """Fused filter->groupby(agg)->sort->head/limit via the Rust
        native_chain_groupby kernel, tolerating interleaved select /
        rename / drop / assign / set_index ops (validated against
        needed columns; post-sort scalar assigns and set_index applied
        to the result). Returns HybridFrame or None (pattern mismatch
        -> stepwise flush by caller)."""
        _plan = getattr(self, "_pending_ops", None)
        if not _plan or n < 0:
            return None
        _fop = _gop = _sop = None
        _limit_n = None
        _selects = []
        _ren_pre = []
        _ren_mid = []
        _ren_post_gb = []
        _drops_pre_gb = []
        _post_ops = []
        _agg_out = None
        _resolved = None
        for _idx_op, _op in enumerate(_plan):
            _k = _op[0]
            if _k == "filter" and _fop is None and _gop is None:
                _fop = _op
            elif _k == "select" and _gop is None:
                _selects.append(_op)
            elif _k == "rename":
                if _gop is None and _fop is None:
                    _ren_pre.append(_op[1])
                elif _gop is None:
                    _ren_mid.append(_op[1])
                elif _sop is None:
                    _ren_post_gb.append(_op[1])
                    _post_ops.append(_op)
                    if _resolved is not None:
                        _resolved = _op[1].get(_resolved, _resolved)
                else:
                    _post_ops.append(_op)
            elif _k == "drop":
                if _gop is None:
                    _drops_pre_gb.append(_op[1])
                else:
                    if (
                        _sop is None
                        and _resolved is not None
                        and _resolved in list(_op[1])
                    ):
                        return None
                    _post_ops.append(_op)
            elif _k == "assign":
                if _gop is None:
                    _ren_mid.append({})  # phase marker only
                    _post_ops.append(_op) if False else None
                    # pre-groupby assigns: treat keys as touched (gate below)
                    _ren_mid[-1] = dict(_op[1])
                elif _sop is None:
                    if _resolved is not None and _resolved in _op[1]:
                        return None
                    _post_ops.append(_op)
                else:
                    _post_ops.append(_op)
            elif _k == "set_index":
                if _gop is None:
                    _keys_si = [_op[1]] if isinstance(_op[1], str) else list(_op[1])
                    _drops_pre_gb.append(_keys_si)
                else:
                    if (
                        _sop is None
                        and _op[2]
                        and _resolved is not None
                        and _resolved
                        in ([_op[1]] if isinstance(_op[1], str) else list(_op[1]))
                    ):
                        return None
                    _post_ops.append(_op)
            elif _k == "groupby" and _fop is not None and _gop is None:
                _gop = _op
                _agg_d = _gop[2]
                if len(_agg_d) == 1:
                    _vc0, _fn0 = next(iter(_agg_d.items()))
                    if isinstance(_fn0, str):
                        _agg_out = f"{_vc0}_{_fn0}"
                        _resolved = _agg_out
            elif _k == "sort" and _gop is not None and _sop is None:
                _sop = _op
            elif (
                _k == "limit"
                and _sop is not None
                and _idx_op == len(_plan) - 1
            ):
                _limit_n = _op[1]
            else:
                return None
        if _fop is None or _gop is None or _sop is None:
            return None
        if _limit_n is not None:
            n = min(n, int(_limit_n))
        if not HAS_RUST or not HAS_PYARROW or self._df is None:
            return None
        import re as _re

        _parts = _re.split(r"\s+AND\s+", _fop[1].strip(), flags=_re.I)
        if not (1 <= len(_parts) <= 2):
            return None
        _conds = []
        for _part in _parts:
            _m = _re.match(
                r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(>=|<=|==|!=|>|<)\s*(-?\d+)\s*$",
                _part,
            )
            if _m is None:
                return None
            _conds.append((_m.group(1), _m.group(2), int(_m.group(3))))
        if len({_c[0] for _c in _conds}) != 1:
            return None
        _fcol = _conds[0][0]
        _op_codes = {">": 0, ">=": 1, "<": 2, "<=": 3, "==": 4, "!=": 5}
        _filter_op = _op_codes[_conds[0][1]]
        _thr = _conds[0][2]
        _filter_op2 = _op_codes[_conds[1][1]] if len(_conds) > 1 else 6
        _thr2 = _conds[1][2] if len(_conds) > 1 else 0
        _by = list(_gop[1])
        _agg = _gop[2]
        if len(_by) != 2 or len(_agg) != 1:
            return None
        _val_col, _func = next(iter(_agg.items()))
        if not isinstance(_func, str):
            return None
        _agg_codes = {"mean": 0, "avg": 0, "sum": 1, "count": 2, "min": 3, "max": 4}
        _agg_code = _agg_codes.get(_func.lower())
        if _agg_code is None:
            return None
        _agg_out = f"{_val_col}_{_func}"
        _resolved2 = _agg_out
        for _rn in _ren_post_gb:
            _resolved2 = _rn.get(_resolved2, _resolved2)
        if _sop[1] != [_resolved2] or list(_sop[2]) not in ([False], [True]):
            return None
        _ascending = bool(list(_sop[2])[0])
        _df = self._df
        if _fcol not in _df.columns:
            return None
        _needed = {_fcol, _by[0], _by[1], _val_col}
        for _sel in _selects:
            if not _needed.issubset(set(_sel[1])):
                return None
        _touched = set()
        for _rn in _ren_pre + _ren_mid:
            _touched |= set(_rn.keys()) | set(_rn.values())
        for _d in _drops_pre_gb:
            _touched |= set(_d)
        if _needed & _touched:
            return None
        for _po in _post_ops:
            if _po[0] == "assign":
                for _av in _po[1].values():
                    if not isinstance(
                        _av, (int, float, str, bool, type(None), np.integer, np.floating, np.bool_)
                    ):
                        return None
        _thr = int(_thr)
        try:
            _filt_dtype = _df[_fcol].dtype
            if getattr(_filt_dtype, "kind", None) not in "iu":
                return None
            _filt = np.ascontiguousarray(
                _df[_fcol].to_numpy(dtype=np.int64, copy=False)
            )
            _val_dtype = _df[_val_col].dtype
            if getattr(_val_dtype, "kind", None) not in "iuf":
                return None
            if _agg_code == 1 and _val_dtype.kind != "f":
                return None
            _val = _numeric_numpy_view(_df[_val_col])
            if not isinstance(_val, np.ndarray) or _val.dtype.kind not in "iuf":
                return None
            if _agg_code in (3, 4) and _val.dtype.kind in "iu" and len(_val):
                if int(_val.min()) < -9007199254740991 or int(
                    _val.max()
                ) > 9007199254740991:
                    return None
            _val = np.ascontiguousarray(_val)
            _bufs = []
            for _kc in _by:
                _ks = _df[_kc]
                _kdt = _ks.dtype
                if _is_arrow_string_dtype(_kdt):
                    _bufs.append(_arrow_string_buffers(_ks))
                elif _kdt.kind == "O":
                    _chunked = pa.chunked_array([pa.array(_ks.tolist())])
                    if not (
                        pa.types.is_string(_chunked.type)
                        or pa.types.is_large_string(_chunked.type)
                    ):
                        return None
                    from pandas.core.arrays.arrow.array import (
                        ArrowExtensionArray as _ArrowExtArr,
                    )

                    _bufs.append(
                        _arrow_string_buffers(
                            pd.Series(_ArrowExtArr(_chunked))
                        )
                    )
                else:
                    return None
            (o1, d1, v1, hv1, vo1), (o2, d2, v2, hv2, vo2) = _bufs
            _out = _core.native_chain_groupby(
                o1, d1, v1, hv1, vo1, o2, d2, v2, hv2, vo2,
                _filt, int(_thr), _val, int(n),
                int(_agg_code), bool(_ascending), int(_filter_op),
                int(_filter_op2), int(_thr2),
            )
        except Exception:
            return None
        try:
            _off1_b, _data1_b, _val1_b, _off2_b, _data2_b, _val2_b, _means_b = _out
            _means = np.frombuffer(_means_b, dtype=np.float64).copy()
            _k = len(_means)
            if _agg_code == 2:
                _agg_vals = _means.astype(np.int64)
            elif _agg_code in (3, 4) and _val_dtype.kind in "iu":
                _agg_vals = _means.astype(np.int64)
            else:
                _agg_vals = _means

            def _keys(off_b, data_b, val_b):
                _offs = np.frombuffer(off_b, dtype=np.int32)
                _arr = pa.Array.from_buffers(
                    pa.string(),
                    _k,
                    [
                        pa.py_buffer(val_b),
                        pa.py_buffer(_offs),
                        pa.py_buffer(data_b),
                    ],
                )
                return pd.array(_arr)

            _result = pd.DataFrame(
                {
                    _by[0]: _keys(_off1_b, _data1_b, _val1_b),
                    _by[1]: _keys(_off2_b, _data2_b, _val2_b),
                    _agg_out: _agg_vals,
                }
            )
            for _po in _post_ops:
                if _po[0] == "rename":
                    _result = _result.rename(columns=_po[1])
                elif _po[0] == "drop":
                    _result = _result.drop(
                        columns=[c for c in _po[1] if c in _result.columns]
                    )
                elif _po[0] == "assign":
                    for _ak, _av in _po[1].items():
                        _result[_ak] = _av
                elif _po[0] == "set_index":
                    _result = _result.set_index(_po[1], drop=_po[2])
        except Exception:
            return None
        self._pending_ops = None
        return HybridFrame.from_pandas(_result, copy=False)
    def _flush_pending_sort(self):
        """Execute a deferred sort_values (see sort_values deferral)."""
        self._flush_pending_ops()
        _pending = getattr(self, "_pending_sort", None)
        if _pending is None:
            return
        self._pending_sort = None
        _by, _asc = _pending
        if self._df is None:
            return
        if self._try_spill_sort(_by, _asc):
            return
        if self._try_parallel_sort(_by, _asc):
            return
        self._df = self._df.sort_values(by=list(_by), ascending=_asc)

    def _pending_sort_indices(self):
        """Full sorted-row indices for the pending sort (argsort only,
        no frame take); None when not computable via Rust kernels."""
        _pending = getattr(self, "_pending_sort", None)
        if _pending is None or self._df is None or not HAS_RUST:
            return None
        _by, _asc_list = _pending
        _kv = self._sort_key_views(_by)
        if _kv is None:
            return None
        views, nat_last, _counts = _kv
        try:
            if len(self._df) >= type(self)._SPILL_SORT_MIN_ROWS:
                import shutil as _shutil2
                import tempfile as _tempfile2

                _tmp = _tempfile2.mkdtemp(prefix="hybridframe_spill_")
                try:
                    raw, _w = _core.external_argsort(
                        views,
                        _expand_asc(_asc_list, _counts),
                        nat_last,
                        int(type(self)._SPILL_CHUNK_ROWS),
                        _tmp,
                    )
                finally:
                    _shutil2.rmtree(_tmp, ignore_errors=True)
                return np.frombuffer(raw, dtype=np.int64).copy()
            raw = _core.parallel_argsort2(
                views, _expand_asc(_asc_list, _counts), nat_last
            )
            return np.frombuffer(raw, dtype=np.uint32).astype(
                np.int64, copy=False
            )
        except Exception:
            return None
    def _try_duckdb_spill_sort(self, by, ascending) -> bool:
        """DuckDB-resident large sorts via the Rust external sort:
        materialize only the key columns, spill-sort their indices,
        then materialize the frame (chunked) and take the indices.
        Below _DUCKDB_SPILL_SORT_MIN_ROWS or on any failure the
        caller keeps DuckDB's lazy order() path."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return False
        if self._engine is not Engine.DUCKDB_RELATION or self._relation is None:
            return False
        _rows = self._rows_known_upper()
        _thr = type(self)._DUCKDB_SPILL_SORT_MIN_ROWS
        if _thr <= 0 or _rows is None or _rows < _thr:
            return False
        asc_list = (
            list(ascending)
            if isinstance(ascending, (list, tuple))
            else [ascending] * len(by)
        )
        if len(asc_list) != len(by):
            return False
        try:
            _keys_rel = self._relation.select(*[_column_expr(c) for c in by])
            try:
                _table = _keys_rel.fetch_arrow_table()
            except AttributeError:
                _table = _keys_rel.arrow()
            _keys_df = _table.to_pandas(types_mapper=_arrow_dtype_for)
        except Exception:
            return False
        _holder = HybridFrame.from_pandas(_keys_df, copy=False)
        _kv = _holder._sort_key_views(by)
        if _kv is None:
            return False
        views, nat_last, _counts = _kv
        import shutil as _shutil
        import tempfile as _tempfile

        _tmp = _tempfile.mkdtemp(prefix="hybridframe_spill_")
        try:
            raw, _written = _core.external_argsort(
                views,
                _expand_asc(asc_list, _counts),
                nat_last,
                int(type(self)._SPILL_CHUNK_ROWS),
                _tmp,
            )
        except Exception:
            return False
        finally:
            _shutil.rmtree(_tmp, ignore_errors=True)
        _idx = np.frombuffer(raw, dtype=np.int64)
        self._to_pandas()
        self._df = self._df.take(_idx)
        return True

    def _try_spill_sort(self, by, ascending) -> bool:
        """Out-of-core external merge sort (Rust) for large frames:
        chunk-sized runs are spilled to temp files and k-way merged,
        so peak key/index memory stays bounded by the chunk size
        plus one record per run. Numeric and datetime keys, NaN/NaT
        last in both directions. Returns False to use in-memory."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return False
        if self._df is None or len(self._df) < type(self)._SPILL_SORT_MIN_ROWS:
            return False
        asc_list = (
            list(ascending)
            if isinstance(ascending, (list, tuple))
            else [ascending] * len(by)
        )
        if len(asc_list) != len(by):
            return False
        _kv = self._sort_key_views(by)
        if _kv is None:
            return False
        views, nat_last, _counts = _kv
        import shutil as _shutil
        import tempfile as _tempfile

        _tmp = _tempfile.mkdtemp(prefix="hybridframe_spill_")
        try:
            raw, _written = _core.external_argsort(
                views,
                _expand_asc(asc_list, _counts),
                nat_last,
                int(type(self)._SPILL_CHUNK_ROWS),
                _tmp,
            )
        except Exception:
            return False
        finally:
            _shutil.rmtree(_tmp, ignore_errors=True)
        idx = np.frombuffer(raw, dtype=np.int64)
        self._df = self._df.take(idx)
        return True

    def _try_parallel_sort(
        self, by: Sequence[str], ascending: Any
    ) -> bool:
        """Rust parallel argsort for numeric/datetime/string keys
        (NaN/NaT last, like pandas). Returns False to fall back to
        ``DataFrame.sort_values``."""
        if not self._parallel_ok(len(self._df)):
            return False
        asc_list = (
            list(ascending)
            if isinstance(ascending, (list, tuple))
            else [ascending] * len(by)
        )
        if len(asc_list) != len(by):
            return False
        _kv = self._sort_key_views(by)
        if _kv is None:
            return False
        views, nat_last, _counts = _kv
        try:
            raw = _core.parallel_argsort2(
                views, _expand_asc(asc_list, _counts), nat_last
            )
        except Exception:
            return False
        idx = np.frombuffer(raw, dtype=np.uint32)
        self._df = self._df.take(idx.astype(np.int64, copy=False))
        return True

    def _groupby_agg_pandas(
        self, by: Sequence[str], agg_dict: Dict[str, Any]
    ) -> "HybridFrame":
        """Small-data Pandas groupby matching the DuckDB path's output:
        columns are ``by`` then ``f"{col}_{func}"`` per aggregation, and
        NULL groups are kept (``dropna=False``, like SQL GROUP BY)."""
        _pandas_funcs = {
            "avg": "mean", "mean": "mean", "sum": "sum", "count": "count",
            "min": "min", "max": "max", "std": "std", "var": "var",
            "nunique": "nunique", "median": "median", "first": "first",
            "last": "last",
        }
        by = list(by)
        for c in by:
            if c not in self._df.columns:
                raise HybridFrameError(f"Column {c!r} not found in DataFrame columns: {self.columns}")
        specs: List[Tuple[str, str, str]] = []
        for col, func in agg_dict.items():
            if col not in self._df.columns:
                raise HybridFrameError(f"Column {col!r} not found in DataFrame columns: {self.columns}")
            funcs = [func] if isinstance(func, str) else list(func)
            for f in funcs:
                pf = _pandas_funcs.get(str(f).strip().lower())
                if pf is None:
                    raise HybridFrameError(f"Unknown aggregation function {f!r}")
                specs.append((col, str(f), pf))
        if len(by) == 1 and self._try_groupby_parallel(by[0], specs):
            return self
        # Scalar label for single-key groupby avoids MultiIndex grouper
        # construction. dropna=False keeps NULL groups (SQL semantics);
        # null detection via a separate isna scan costs the same ~2ms at
        # 100k rows, so the single-pass path is kept.
        grouped = self._df.groupby(
            by[0] if len(by) == 1 else by, dropna=False, sort=True
        )
        if len(specs) == 1:
            _col, _orig_f, _pf = specs[0]
            self._df = grouped[_col].agg(_pf).rename(f"{_col}_{_orig_f}").reset_index()
            return self
        parts = {
            f"{col}_{orig_f}": grouped[col].agg(pf) for col, orig_f, pf in specs
        }
        self._df = pd.DataFrame(parts).reset_index()
        return self

    @_ensure_engine(Engine.DUCKDB_RELATION)
    def groupby_agg(
        self,
        by: Sequence[str],
        agg_dict: Dict[str, Any],
    ) -> "HybridFrame":
        if not by:
            raise HybridFrameError("groupby_agg 'by' list must not be empty.")
        if not agg_dict:
            raise HybridFrameError("groupby_agg 'agg_dict' must not be empty.")
        if self._engine is Engine.PANDAS_DATAFRAME:
            if (
                HAS_RUST
                and not getattr(self, "_in_plan_flush", False)
                and self._df is not None
                and (
                    getattr(self, "_pending_ops", None) is not None
                    or len(self._df) >= 50_000
                )
            ):
                _plan = getattr(self, "_pending_ops", None)
                if _plan is None:
                    _plan = self._pending_ops = []
                _plan.append(("groupby", list(by), dict(agg_dict)))
                return self
            try:
                return self._groupby_agg_pandas(by, agg_dict)
            except HybridFrameError as e:
                # Same user-visible error prefix on both engines.
                raise HybridFrameError(f"Group-by aggregation failed: {e}") from e
        agg_exprs: List[Any] = [_column_expr(c) for c in by]
        for col, func in agg_dict.items():
            funcs = [func] if isinstance(func, str) else list(func)
            for f in funcs:
                alias = f"{col}_{f}"
                if str(f).strip().lower() == "nunique":
                    agg_exprs.append(
                        duckdb.SQLExpression(
                            f"COUNT(DISTINCT {_sql_identifier(col)})"
                        ).alias(alias)
                    )
                elif str(f).strip().lower() == "sum":
                    # pandas sum(min_count=0) is 0.0 for all-NA groups;
                    # SQL SUM is NULL there.
                    agg_exprs.append(
                        duckdb.SQLExpression(
                            f"COALESCE(SUM({_sql_identifier(col)}), 0)"
                        ).alias(alias)
                    )
                else:
                    sql_func = _normalise_agg(str(f))
                    agg_exprs.append(
                        duckdb.FunctionExpression(
                            sql_func, _column_expr(col)
                        ).alias(alias)
                    )
        group_str = ", ".join(_sql_identifier(c) for c in by)
        try:
            # ORDER BY group keys (NULLs last in DuckDB ASC) matches the
            # pandas route's sort=True deterministically.
            self._relation = self._relation.aggregate(agg_exprs, group_str).order(
                group_str
            )
        except duckdb.Error as e:
            raise HybridFrameError(f"Group-by aggregation failed: {e}") from e
        return self

    def _coalesce_join_tables(
        self, fact_table, dim_table, fact_idx, dim_idx, keys
    ):
        """Assemble joined Arrow tables with pandas-merge key coalescing:
        join keys appear once (left value, filled from right for
        right-only rows); overlapping non-key columns get _x/_y suffixes."""
        import pyarrow.compute as pc

        def _take_nullified(table, idx):
            unmatched = idx < 0
            if not unmatched.any():
                return table.take(pa.array(idx, type=pa.int64()))
            clipped = np.where(unmatched, 0, idx)
            taken = table.take(pa.array(clipped, type=pa.int64()))
            if len(taken) == 0:
                return taken
            cols = [
                pc.if_else(
                    pa.array(unmatched),
                    pa.scalar(None, type=col.type),
                    col,
                )
                for col in taken.columns
            ]
            return pa.Table.from_arrays(cols, names=table.column_names)

        joined_fact = _take_nullified(fact_table, fact_idx)
        joined_dim = _take_nullified(dim_table, dim_idx)
        _key_set = set(keys)
        _overlap = (set(fact_table.column_names) - _key_set) & (
            set(dim_table.column_names) - _key_set
        )
        _fact_names = [
            f"{c}_x" if c in _overlap else c
            for c in fact_table.column_names
        ]
        _dim_keep = [c for c in dim_table.column_names if c not in _key_set]
        _dim_names = [f"{c}_y" if c in _overlap else c for c in _dim_keep]
        _fact_cols = list(joined_fact.columns)
        if bool((fact_idx < 0).any()):
            for _k in keys:
                if _k not in fact_table.column_names:
                    continue
                _fi = fact_table.column_names.index(_k)
                _fcol = _fact_cols[_fi]
                _dcol = joined_dim.column(_k)
                try:
                    _dcol = _dcol.cast(_fcol.type)
                except Exception:
                    continue
                _fact_cols[_fi] = pc.if_else(
                    pc.is_null(_fcol), _dcol, _fcol
                )
        return pa.Table.from_arrays(
            [*_fact_cols, *[joined_dim[c] for c in _dim_keep]],
            names=[*_fact_names, *_dim_names],
        )
    def _try_native_join_decimal(
        self, other, key, how_norm, _keep_both_keys: bool = False
    ) -> bool:
        """Native decimal128 hash join, one or more keys (inner/left/right/full)."""
        if not HAS_RUST or not HAS_PYARROW:
            return False
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return False
        if other._engine is not Engine.PANDAS_DATAFRAME or other._df is None:
            return False
        try:
            import pyarrow.compute as pc

            _how_code = {"INNER": 0, "LEFT": 1, "RIGHT": 2, "FULL OUTER": 3}[how_norm]
            _keys = [key] if isinstance(key, str) else list(key)
            if len(_keys) == 1:
                _ld, _lv, _lh, _lvo = _decimal_buffers(self._df[_keys[0]])
                _rd, _rv, _rh, _rvo = _decimal_buffers(other._df[_keys[0]])
                li_b, ri_b = _core.hash_join_decimal(
                    _ld, _lv, _lh, _lvo, _rd, _rv, _rh, _rvo, _how_code
                )
            else:
                _lb = [_decimal_buffers(self._df[_k]) for _k in _keys]
                _rb = [_decimal_buffers(other._df[_k]) for _k in _keys]
                li_b, ri_b = _core.hash_join_decimal_multi(
                    [_b[0] for _b in _lb],
                    [_b[1] for _b in _lb],
                    [_b[2] for _b in _lb],
                    [_b[3] for _b in _lb],
                    [_b[0] for _b in _rb],
                    [_b[1] for _b in _rb],
                    [_b[2] for _b in _rb],
                    [_b[3] for _b in _rb],
                    _how_code,
                )
            fact_idx = np.frombuffer(li_b, dtype=np.int64)
            dim_idx = np.frombuffer(ri_b, dtype=np.int64)
            fact_table = pa.Table.from_pandas(self._df, preserve_index=False)
            dim_table = pa.Table.from_pandas(other._df, preserve_index=False)

            def _take_nullified(table, idx):
                unmatched = idx < 0
                if not unmatched.any():
                    return table.take(pa.array(idx, type=pa.int64()))
                clipped = np.where(unmatched, 0, idx)
                taken = table.take(pa.array(clipped, type=pa.int64()))
                if len(taken) == 0:
                    return taken
                cols = [
                    pc.if_else(
                        pa.array(unmatched),
                        pa.scalar(None, type=col.type),
                        col,
                    )
                    for col in taken.columns
                ]
                return pa.Table.from_arrays(cols, names=table.column_names)

            if _keep_both_keys:
                joined_fact = _take_nullified(fact_table, fact_idx)
                joined_dim = _take_nullified(dim_table, dim_idx)
                joined = pa.Table.from_arrays(
                    [*joined_fact.columns, *joined_dim.columns],
                    names=[*fact_table.column_names, *dim_table.column_names],
                )
            else:
                joined = self._coalesce_join_tables(
                    fact_table, dim_table, fact_idx, dim_idx, _keys
                )
            self._df = joined.to_pandas(types_mapper=_arrow_dtype_for)
        except Exception:
            return False
        self._rows_hint = len(joined)
        self._skip_next_estimate = False
        return True

    def _try_native_join(
        self, other, on, how_norm, outer_sort: bool = False, _keep_both_keys: bool = False
    ) -> bool:
        """Native Rust hash-join (inner/left/right/full, any #keys, mixed
        string/numeric/datetime key types) for pandas-resident frames.
        Falls back to the DuckDB SQL join otherwise — semantics preserved
        (NULL keys never match; duplicate key columns retained)."""
        if not HAS_RUST or not HAS_PYARROW:
            return False
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return False
        if other._engine is not Engine.PANDAS_DATAFRAME or other._df is None:
            return False
        keys = [on] if isinstance(on, str) else list(on)
        if not keys:
            return False
        if keys and not outer_sort and all(
            _k in self._df.columns
            and _k in other._df.columns
            and _is_decimal_dtype(self._df[_k].dtype)
            and self._df[_k].dtype == other._df[_k].dtype
            for _k in keys
        ):
            return self._try_native_join_decimal(
                other, keys, how_norm, _keep_both_keys=_keep_both_keys
            )
        if outer_sort:
            # In-kernel outer ordering compares typed key values;
            # restrict to same-category key pairs (str/int/float/
            # datetime) so the comparator is exact.
            for _k in keys:
                if _k not in self._df.columns or _k not in other._df.columns:
                    return False
                _ld = self._df[_k].dtype
                _rd = other._df[_k].dtype
                _ls = _is_arrow_string_dtype(_ld)
                _rs = _is_arrow_string_dtype(_rd)
                if _ls and _rs:
                    continue
                if _ld.kind == "M" and _rd.kind == "M":
                    continue
                if _ld.kind in "iu" and _rd.kind in "iu":
                    continue
                if _ld.kind == "f" and _rd.kind == "f":
                    continue
                if _ld.kind == "O" and _rd.kind == "O":
                    continue
                return False
        modes = []
        lstr, rstr, lnum, rnum = [], [], [], []
        for k in keys:
            if k not in self._df.columns or k not in other._df.columns:
                return False
            ld, rd = self._df[k].dtype, other._df[k].dtype
            if _is_arrow_string_dtype(ld) and _is_arrow_string_dtype(rd):
                modes.append(0)
                lstr.append(_arrow_string_buffers(self._df[k]))
                rstr.append(_arrow_string_buffers(other._df[k]))
            elif ld.kind == "O" and rd.kind == "O" and outer_sort:
                _las = _native_arrow_string_series(self._df[k])
                _ras = _native_arrow_string_series(other._df[k])
                if _las is None or _ras is None:
                    return False
                modes.append(0)
                lstr.append(_arrow_string_buffers(_las))
                rstr.append(_arrow_string_buffers(_ras))
            elif ld.kind in "iufM" and rd.kind in "iufM":
                lv = _numeric_numpy_view(self._df[k])
                rv = _numeric_numpy_view(other._df[k])
                if lv.dtype.kind == "M" or rv.dtype.kind == "M":
                    if lv.dtype.kind != "M" or rv.dtype.kind != "M":
                        return False
                    lv64 = lv.view("int64")
                    rv64 = rv.view("int64")
                    _nat = np.iinfo(np.int64).min
                    if (lv64 == _nat).any() or (rv64 == _nat).any():
                        return False  # NaT keys route to DuckDB semantics
                    lv, rv = lv64, rv64
                if lv.dtype.kind not in "iuf" or rv.dtype.kind not in "iuf":
                    return False
                modes.append(1)
                lnum.append(lv)
                rnum.append(rv)
            else:
                return False
        try:
            import pyarrow.compute as pc

            how_code = {"INNER": 0, "LEFT": 1, "RIGHT": 2, "FULL OUTER": 3}[how_norm]
            li_b, ri_b = _core.hash_join_mixed(
                lstr, lnum, rstr, rnum, modes, how_code,
                bool(outer_sort and how_code == 3),
                0,
            )
            fact_idx = np.frombuffer(li_b, dtype=np.int64)
            dim_idx = np.frombuffer(ri_b, dtype=np.int64)
            _plain_numpy = (
                self._df.columns.is_unique
                and other._df.columns.is_unique
                and all(
                    isinstance(_dt, np.dtype) and _dt.kind not in "Ob"
                    for _dt in self._df.dtypes
                )
                and all(
                    isinstance(_dt, np.dtype) and _dt.kind not in "Ob"
                    for _dt in other._df.dtypes
                )
            )
            if _plain_numpy:
                def _take_df(_df, _idx):
                    _unmatched = _idx < 0
                    _clipped = np.where(_unmatched, 0, _idx)
                    _out = {}
                    for _col in _df.columns:
                        _arr = _df[_col].to_numpy(copy=False)[_clipped]
                        if _unmatched.any():
                            if _arr.dtype.kind in "iu":
                                _arr = _arr.astype(np.float64)
                                _arr[_unmatched] = np.nan
                            elif _arr.dtype.kind == "M":
                                _arr[_unmatched] = np.datetime64("NaT")
                            elif _arr.dtype.kind == "m":
                                _arr[_unmatched] = np.timedelta64("NaT")
                            else:
                                _arr[_unmatched] = np.nan
                        _out[_col] = _arr
                    return pd.DataFrame(_out)

                _left_taken = _take_df(self._df, fact_idx)
                _right_taken = _take_df(other._df, dim_idx)
                if _keep_both_keys:
                    for _col in other._df.columns:
                        _left_taken.insert(
                            len(_left_taken.columns), _col,
                            _right_taken[_col].to_numpy(copy=False),
                            allow_duplicates=True,
                        )
                    self._df = _left_taken
                    self._rows_hint = len(_left_taken)
                    self._skip_next_estimate = False
                    return True
                _key_set = set(keys)
                _overlap = (set(self._df.columns) - _key_set) & (
                    set(other._df.columns) - _key_set
                )
                if _overlap:
                    _left_taken = _left_taken.rename(
                        columns={_c: f"{_c}_x" for _c in _overlap}
                    )
                for _col in other._df.columns:
                    if _col in _key_set:
                        continue
                    _left_taken.insert(
                        len(_left_taken.columns),
                        f"{_col}_y" if _col in _overlap else _col,
                        _right_taken[_col].to_numpy(copy=False),
                        allow_duplicates=True,
                    )
                _key_dtypes = { _k: self._df[_k].dtype for _k in keys }
                if bool((fact_idx < 0).any()):
                    for _k in keys:
                        _left_taken[_k] = _left_taken[_k].where(
                            fact_idx >= 0, _right_taken[_k]
                        )
                    # Coalesced int keys stay int64 in pandas when the
                    # result is complete (no nulls); the float fill used
                    # for unmatched rows must not stick when filled.
                    for _k in keys:
                        _od = _key_dtypes[_k]
                        if isinstance(_od, np.dtype) and _od.kind in "iu":
                            _kv = _left_taken[_k]
                            if _kv.dtype.kind == "f" and not bool(_kv.isna().any()):
                                _back = _kv.astype(_od)
                                if bool(
                                    (
                                        _back.to_numpy(dtype=np.float64)
                                        == _kv.to_numpy(dtype=np.float64)
                                    ).all()
                                ):
                                    _left_taken[_k] = _back
                self._df = _left_taken
                joined = self._df
            else:
                fact_table = pa.Table.from_pandas(self._df, preserve_index=False)
                dim_table = pa.Table.from_pandas(other._df, preserve_index=False)

                def _take_nullified(table, idx):
                    unmatched = idx < 0
                    if not unmatched.any():
                        return table.take(pa.array(idx, type=pa.int64()))
                    clipped = np.where(unmatched, 0, idx)
                    taken = table.take(pa.array(clipped, type=pa.int64()))
                    if len(taken) == 0:
                        return taken
                    cols = [
                        pc.if_else(
                            pa.array(unmatched),
                            pa.scalar(None, type=col.type),
                            col,
                        )
                        for col in taken.columns
                    ]
                    return pa.Table.from_arrays(cols, names=table.column_names)

                if _keep_both_keys:
                    joined_fact = _take_nullified(fact_table, fact_idx)
                    joined_dim = _take_nullified(dim_table, dim_idx)
                    joined = pa.Table.from_arrays(
                        [*joined_fact.columns, *joined_dim.columns],
                        names=[*fact_table.column_names, *dim_table.column_names],
                    )
                else:
                    joined = self._coalesce_join_tables(
                        fact_table, dim_table, fact_idx, dim_idx, keys
                    )
                self._df = joined.to_pandas(types_mapper=_arrow_dtype_for)
        except Exception:
            return False
        self._rows_hint = len(joined)
        self._skip_next_estimate = False
        return True

    def join(
        self,
        other: "HybridFrame",
        on: Union[str, List[str]],
        how: str = "inner",
        outer_sort: bool = False,
        _keep_both_keys: bool = False,
    ) -> "HybridFrame":
        """Join two HybridFrame streams inside DuckDB before materialisation.

        **Complexity:** O(left × right) — hash join, full scan of both sides.

        Notes
        -----
        Uses DuckDB's Python local-variable scope-resolution for aliased joins.
        Compatible with duckdb >= 0.8.
        """
        _how_norm = " ".join(str(how).upper().split())
        if _how_norm in ("OUTER", "FULL"):
            _how_norm = "FULL OUTER"
        if _how_norm in ("INNER", "LEFT", "RIGHT", "FULL OUTER") and self._try_native_join(
            other, on, _how_norm, outer_sort=outer_sort,
            _keep_both_keys=_keep_both_keys,
        ):
            return self
        _desired = self._select_target_engine(_OP_JOIN, Engine.DUCKDB_RELATION)
        if self._engine is not _desired:
            if _desired is Engine.DUCKDB_RELATION:
                self._to_duckdb()
            else:
                self._to_pandas()
        other._to_duckdb()
        if other._conn is not self._conn:
            self._ensure_both_duckdb(other)
        if isinstance(on, str):
            keys = [on]
        else:
            keys = list(on)
        left_rel = self._relation  # noqa: F841 (DuckDB scope resolution)
        right_rel = other._relation  # noqa: F841 (DuckDB scope resolution)
        _how = " ".join(str(how).upper().split())
        if _how in {"OUTER", "FULL"}:
            _how = "FULL OUTER"
        if _how not in {"INNER", "LEFT", "RIGHT", "FULL OUTER", "CROSS"}:
            raise HybridFrameError(
                f"Unknown join type {how!r}; use inner/left/right/full/cross."
            )
        if _how == "CROSS":
            join_sql = "SELECT * FROM left_rel l CROSS JOIN right_rel r"
        else:
            cond = " AND ".join(
                f"l.{_sql_identifier(k)} = r.{_sql_identifier(k)}" for k in keys
            )
            if (
                not _keep_both_keys
                and pd.Index(self.columns).is_unique
                and pd.Index(other.columns).is_unique
            ):
                _key_set = set(keys)
                _overlap_s = (set(self.columns) - _key_set) & (
                    set(other.columns) - _key_set
                )
                _sel_parts = []
                for _c in self.columns:
                    if _c in _key_set and _how != "INNER":
                        _coal = " OR ".join(
                            f"l.{_sql_identifier(_c)}"
                            if _i == 0
                            else f"r.{_sql_identifier(_c)}"
                            for _i in range(2)
                        )
                        _sel_parts.append(
                            f"COALESCE(l.{_sql_identifier(_c)}, r.{_sql_identifier(_c)}) AS {_sql_identifier(_c)}"
                        )
                    elif _c in _overlap_s:
                        _sel_parts.append(
                            f"l.{_sql_identifier(_c)} AS {_sql_identifier(str(_c) + '_x')}"
                        )
                    else:
                        _sel_parts.append(f"l.{_sql_identifier(_c)}")
                for _c in other.columns:
                    if _c in _key_set:
                        continue
                    if _c in _overlap_s:
                        _sel_parts.append(
                            f"r.{_sql_identifier(_c)} AS {_sql_identifier(str(_c) + '_y')}"
                        )
                    else:
                        _sel_parts.append(f"r.{_sql_identifier(_c)}")
                join_sql = (
                    f"SELECT {', '.join(_sel_parts)} FROM left_rel l "
                    f"{_how} JOIN right_rel r ON {cond}"
                )
            else:
                join_sql = f"SELECT * FROM left_rel l {_how} JOIN right_rel r ON {cond}"
        try:
            self._relation = self._conn.sql(join_sql)
        except duckdb.Error as e:
            raise HybridFrameError(f"Join failed: {e}") from e
        self._rows_hint = None
        self._skip_next_estimate = True
        return self

    def _ensure_both_duckdb(self, other: "HybridFrame") -> None:
        """Transition both frames to DuckDB on the same connection."""
        other._to_duckdb()
        if other._conn is not self._conn:
            try:
                other._materialise_checked(other._relation)
                arrow_table = other._relation.fetch_arrow_table()
            except duckdb.Error as e:
                raise HybridFrameError(f"Cross-connection transfer failed: {e}") from e
            self.release_connection(other._conn)
            other._conn = self._conn
            self._incr_conn_ref(other._conn)
            other._relation = self._conn.from_arrow(arrow_table)
            other._engine = Engine.DUCKDB_RELATION

    def union(self, other: "HybridFrame", all: bool = False) -> "HybridFrame":
        """Return the set union of two HybridFrames.

        Uses DuckDB SQL: ``SELECT * FROM left_rel UNION ALL SELECT * FROM right_rel``
        (or ``UNION`` when *all* is False).

        Parameters
        ----------
        other : HybridFrame
        all : bool
            If True, use ``UNION ALL`` (keep duplicates).  Default False.

        **Complexity:** O(n + m) — full scan of both sides.
        """
        self._to_duckdb()
        self._ensure_both_duckdb(other)
        rel = self._relation  # noqa: F841 (DuckDB scope resolution)
        other_rel = other._relation  # noqa: F841 (DuckDB scope resolution)
        try:
            _lh, _rh = self._rows_hint, getattr(other, "_rows_hint", None)
            combined = self._relation.union(other._relation)
            self._relation = combined if all else combined.distinct()
            self._rows_hint = (
                _lh + _rh if (_lh is not None and _rh is not None) else None
            )
        except duckdb.Error as e:
            raise HybridFrameError(f"union failed: {e}") from e
        return self

    def intersect(self, other: "HybridFrame", all: bool = False) -> "HybridFrame":
        """Return the set intersection of two HybridFrames.

        Uses DuckDB SQL: ``SELECT * FROM left_rel INTERSECT ALL SELECT * FROM right_rel``
        (or ``INTERSECT`` when *all* is False).

        Parameters
        ----------
        other : HybridFrame
        all : bool
            If True, use ``INTERSECT ALL``.  Default False.

        **Complexity:** O(n + m) — full scan of both sides.
        """
        self._to_duckdb()
        self._ensure_both_duckdb(other)
        rel = self._relation  # noqa: F841 (DuckDB scope resolution)
        other_rel = other._relation  # noqa: F841 (DuckDB scope resolution)
        try:
            if all:
                self._relation = self._conn.sql(
                    "SELECT * FROM rel INTERSECT ALL SELECT * FROM other_rel"
                )
            else:
                self._relation = self._relation.intersect(other._relation)
        except duckdb.Error as e:
            raise HybridFrameError(f"intersect failed: {e}") from e
        return self

    def except_(self, other: "HybridFrame", all: bool = False) -> "HybridFrame":
        """Return the set difference of two HybridFrames.

        Uses DuckDB SQL: ``SELECT * FROM left_rel EXCEPT ALL SELECT * FROM right_rel``
        (or ``EXCEPT`` when *all* is False).

        Parameters
        ----------
        other : HybridFrame
        all : bool
            If True, use ``EXCEPT ALL``.  Default False.

        **Complexity:** O(n + m) — full scan of both sides.
        """
        self._to_duckdb()
        self._ensure_both_duckdb(other)
        rel = self._relation  # noqa: F841 (DuckDB scope resolution)
        other_rel = other._relation  # noqa: F841 (DuckDB scope resolution)
        try:
            if all:
                self._relation = self._conn.sql(
                    "SELECT * FROM rel EXCEPT ALL SELECT * FROM other_rel"
                )
            else:
                self._relation = self._relation.except_(other._relation)
        except duckdb.Error as e:
            raise HybridFrameError(f"except_ failed: {e}") from e
        return self

    @_ensure_engine(Engine.DUCKDB_RELATION)
    def sql(self, query: str) -> "HybridFrame":
        """Run a trusted SQL query against this frame as table ``self``.

        The query is executed by DuckDB as-is — only pass trusted input.
        Refer to the frame as ``self`` (e.g. ``SELECT ... FROM self``);
        the name is registered literally, so string literals and column
        names containing "self" are not rewritten.
        """
        try:
            self._conn.register("self", self._relation)
        except Exception:
            pass
        try:
            result = self._conn.sql(query)
            self._materialise_safely(result)
            pdf = _relation_to_pandas(result)
        except duckdb.Error as e:
            raise HybridFrameError(f"SQL query failed: {e}") from e
        finally:
            try:
                self._conn.unregister("self")
            except Exception:
                pass
        self._df = pdf
        self._rows_hint = int(pdf.shape[0])
        self._engine = Engine.PANDAS_DATAFRAME
        self._relation = None
        self._schema_rel = None
        self._cached_dtypes = None
        self._shape_rel = None
        self._cached_shape = None
        return self

    def show_plan(self) -> str:
        """Return the DuckDB query plan (EXPLAIN output) for debugging.

        **Complexity:** O(1) — generates the plan without executing the query.

        Returns
        -------
        str
            Formatted query plan from the DuckDB optimiser.
        """
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            return self._relation.explain()
        raise HybridFrameError("show_plan() requires a DuckDB relation. Call ._to_duckdb() first.")

    # ------------------------------------------------------------------
    # Pandas-engine methods  (feature engineering / reshaping)
    # ------------------------------------------------------------------
    @_ensure_engine(Engine.PANDAS_DATAFRAME)
    def reshape(self, method: str, **kwargs: Any) -> "HybridFrame":
        self._rows_hint = None  # row count changes unpredictably
        method_map: Dict[str, Callable] = {
            "pivot": lambda df, **kw: df.pivot(**kw),
            "melt": lambda df, **kw: df.melt(**kw),
            "explode": lambda df, **kw: df.explode(**kw),
            "pivot_table": lambda df, **kw: df.pivot_table(**kw),
        }
        fn = method_map.get(method)
        if fn is None:
            raise HybridFrameError(
                f"Unknown reshape method {method!r}. "
                f"Supported: {list(method_map)}"
            )
        result = fn(self._df, **kwargs)
        if isinstance(result, pd.DataFrame):
            self._df = result
        elif isinstance(result, pd.Series):
            self._df = result.to_frame(name=kwargs.get("values", "value"))
        else:
            self._df = pd.DataFrame(result)
        return self

    def time_series_impute(
        self,
        method: str = "ffill",
        datetime_col: Optional[str] = None,
    ) -> "HybridFrame":
        """Forward / backward fill nulls using LAST_VALUE window function.

        **Complexity:** O(n log n) — requires sort on datetime_col for DuckDB path.
        """
        if (
            datetime_col is not None
            and self._engine is Engine.DUCKDB_RELATION
            and self._relation is not None
        ):
            _rows = self._rows_known_upper()
            if _rows is None or _rows >= 1_000_000:
                if method not in ("ffill", "bfill"):
                    raise HybridFrameError(
                        f"Unknown impute method {method!r}; use 'ffill' or 'bfill'."
                    )
                order_col = _sql_identifier(datetime_col) if datetime_col else None
                if order_col:
                    order_expr = f"ORDER BY {order_col}" + (" DESC" if method == "bfill" else "")
                else:
                    order_expr = ""
                rel = self._relation  # noqa: F841 (DuckDB scope resolution)
                exprs = []
                for c in self.columns:
                    _cid = _sql_identifier(c)
                    exprs.append(
                        f"COALESCE({_cid}, LAST_VALUE({_cid} IGNORE NULLS) "
                        f"OVER ({order_expr} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)) "
                        f"AS {_cid}"
                    )
                sql = f"SELECT {', '.join(exprs)} FROM rel"
                try:
                    self._relation = self._conn.sql(sql)
                except duckdb.Error as e:
                    raise HybridFrameError(f"time_series_impute failed: {e}") from e
                return self
        self._to_pandas()
        if datetime_col is not None:
            self._df = self._df.sort_values(datetime_col)
        if method == "ffill":
            self._df = self._df.ffill()
        elif method == "bfill":
            self._df = self._df.bfill()
        else:
            raise HybridFrameError(
                f"Unknown impute method {method!r}; use 'ffill' or 'bfill'."
            )
        return self

    def one_hot_encode(
        self,
        columns: Sequence[str],
        drop_first: bool = False,
        dtype: type = np.int64,
    ) -> "HybridFrame":
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            if isinstance(columns, str):
                columns = [columns]
            rel = self._relation  # noqa: F841 (DuckDB scope resolution)
            values: Dict[str, List[Any]] = {}
            for col in columns:
                try:
                    distinct = self._conn.sql(
                        f'SELECT DISTINCT {_sql_identifier(col)} FROM rel ORDER BY {_sql_identifier(col)}'
                    )
                    self._materialise_checked(distinct)
                    pdf = _relation_to_pandas(distinct)
                except duckdb.Error as e:
                    raise HybridFrameError(f"one_hot_encode failed: {e}") from e
                vals = pdf.iloc[:, 0].tolist()
                if drop_first and len(vals) > 1:
                    vals = vals[1:]
                values[col] = vals
            ddl_cast = "::INTEGER" if dtype == np.int64 else ""
            exprs = []
            for c in self.columns:
                if c in values:
                    for v in values[c]:
                        safe_val = _sql_literal(v)
                        col_name = str(v).replace("'", "").replace('"', "").replace(" ", "_")
                        exprs.append(
                            f"CASE WHEN {_sql_identifier(c)} = {safe_val} THEN 1{ddl_cast} "
                            f'ELSE 0{ddl_cast} END AS {_sql_identifier(c + "_" + col_name)}'
                        )
                else:
                    exprs.append(_sql_identifier(c))
            sql = f"SELECT {', '.join(exprs)} FROM rel"
            try:
                self._relation = self._conn.sql(sql)
            except duckdb.Error as e:
                raise HybridFrameError(f"one_hot_encode failed: {e}") from e
            return self
        self._to_pandas()
        _native = self._try_native_one_hot(columns, drop_first, dtype)
        if _native is not None:
            self._df = _native
            return self
        self._df = pd.get_dummies(
            self._df,
            columns=list(columns),
            drop_first=drop_first,
            dtype=dtype,
        )
        return self

    def _try_native_one_hot(self, columns, drop_first, dtype):
        """get_dummies via factorized codes + Rust unstack scatter
        (ones into a zero-filled matrix); None -> pandas route."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1 or self._df is None:
            return None
        if len(self._df) < type(self)._PARALLEL_MIN_ELEMENTS:
            return None
        try:
            _out_dtype = np.dtype(dtype)
        except Exception:
            return None
        if _out_dtype.kind not in "iufb":
            return None
        _cols = [columns] if isinstance(columns, str) else list(columns)
        if any(_c not in self._df.columns for _c in _cols):
            return None
        _n = len(self._df)

        def _factorize_sorted(_s):
            if isinstance(_s.dtype, pd.CategoricalDtype):
                _codes = _s.cat.codes.to_numpy(dtype=np.int64, copy=False)
                _uniq = _s.cat.categories
                _order = np.argsort(np.asarray(_uniq))
                _remap = np.empty(len(_uniq), dtype=np.int64)
                _remap[_order] = np.arange(len(_uniq))
                _codes = np.where(_codes < 0, -1, _remap[np.maximum(_codes, 0)])
                return _codes, _uniq.take(_order)
            if _is_arrow_string_dtype(_s.dtype):
                import pyarrow.compute as _pc

                _enc = _pc.dictionary_encode(_s.array.__arrow_array__())
                _chunk = _enc.combine_chunks()
                _codes = np.frombuffer(
                    _chunk.buffers()[1], dtype=np.int32
                ).astype(np.int64, copy=False)
                _valid = _chunk.buffers()[0]
                if _valid is not None:
                    _vb = np.frombuffer(_valid, dtype=np.uint8)
                    _bits = np.unpackbits(_vb, count=len(_s), bitorder="little")
                    _codes = np.where(_bits > 0, _codes, -1)
                _uniq_arr = _chunk.type.dictionary
                _order = np.argsort(_uniq_arr.to_numpy(zero_copy_only=False))
                _remap = np.empty(len(_uniq_arr), dtype=np.int64)
                _remap[_order] = np.arange(len(_uniq_arr))
                _codes = np.where(_codes < 0, -1, _remap[np.maximum(_codes, 0)])
                return _codes, pd.Index(_uniq_arr.take(_order))
            try:
                _v = _numeric_numpy_view(_s)
            except Exception:
                _v = None
            _codes, _uniq = pd.factorize(
                _v if isinstance(_v, np.ndarray) and _v.dtype.kind in "iufb" else _s,
                sort=False,
            )
            if len(_uniq):
                _order = np.argsort(np.asarray(_uniq))
                _remap = np.empty(len(_uniq), dtype=np.int64)
                _remap[_order] = np.arange(len(_uniq))
                _codes = np.where(_codes < 0, -1, _remap[np.maximum(_codes, 0)])
                _uniq = _uniq.take(_order)
            return _codes, pd.Index(_uniq)

        try:
            _encoded = {}
            for _c in _cols:
                _codes, _uniq = _factorize_sorted(self._df[_c])
                _encoded[_c] = (_codes, _uniq)
        except Exception:
            return None
        _total_dummy = sum(
            max(0, len(_encoded[_c][1]) - (1 if drop_first else 0)) for _c in _cols
        )
        if _n * max(1, _total_dummy) > 16_000_000:
            return None
        _data = {}
        for _c in self._df.columns:
            if _c not in _cols:
                _data[_c] = self._df[_c]._values
        for _c in _cols:
            _codes, _uniq = _encoded[_c]
            _k = len(_uniq) - (1 if drop_first else 0)
            if _k <= 0:
                continue
            _entry_mask = (_codes >= (1 if drop_first else 0))
            _rows = np.flatnonzero(_entry_mask).astype(np.int32)
            _colcodes = (_codes[_entry_mask] - (1 if drop_first else 0)).astype(np.int32)
            _ones = np.ones(len(_rows), dtype=np.float64)
            try:
                _raws, _dup = _core.parallel_unstack(
                    np.ascontiguousarray(_rows),
                    np.ascontiguousarray(_colcodes),
                    [_ones],
                    int(_n),
                    int(_k),
                    0.0,
                    True,
                )
            except Exception:
                return None
            if _dup:
                return None
            _mat = np.frombuffer(_raws[0], dtype=np.float64).reshape(_n, _k).astype(_out_dtype)
            _cats_out = _uniq[1:] if drop_first else _uniq
            for _j, _val in enumerate(_cats_out):
                _data[f"{_c}_{_val}"] = _mat[:, _j]
        return pd.DataFrame(_data, index=self._df.index)

    @_ensure_engine(Engine.PANDAS_DATAFRAME)
    def apply_row_logic(self, func: Callable, **kwargs: Any) -> "HybridFrame":
        """Apply a row-wise Python function (materialises to Pandas first).

        **Complexity:** O(n × func) — full materialisation + Python loop.
        """
        result = self._df.apply(func, axis=1, **kwargs)
        if isinstance(result, pd.DataFrame):
            self._df = result
        elif isinstance(result, pd.Series):
            if result.name is None:
                result.name = "apply_result"
            self._df[result.name] = result
        else:
            self._df["apply_result"] = result
        return self

    def rename(self, columns: Dict[str, str]) -> "HybridFrame":
        """Rename columns via alias projection.

        **Complexity:** O(1) (projection pushdown — rows are not scanned).
        """
        if (
            getattr(self, "_pending_ops", None) is not None
            and not getattr(self, "_in_plan_flush", False)
            and isinstance(columns, dict)
        ):
            self._pending_ops.append(("rename", dict(columns)))
            return self
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            existing = set(self.columns)
            for old, new in columns.items():
                if new in existing and new != old:
                    raise HybridFrameError(
                        f"Column {new!r} already exists. Cannot rename {old!r} to {new!r}."
                    )
            try:
                self._relation = self._relation.project(
                    *[
                        _column_expr(c).alias(columns.get(c, c))
                        for c in self.columns
                    ]
                )
            except duckdb.Error as e:
                raise HybridFrameError(f"rename failed: {e}") from e
            return self
        self._to_pandas()
        self._df = self._df.rename(columns=columns)
        return self

    def drop(self, columns: Union[str, List[str]]) -> "HybridFrame":
        """Drop column(s) via projection.

        **Complexity:** O(1) (projection pushdown).
        """
        if (
            getattr(self, "_pending_ops", None) is not None
            and not getattr(self, "_in_plan_flush", False)
        ):
            _drop_cols = [columns] if isinstance(columns, str) else list(columns)
            self._pending_ops.append(("drop", _drop_cols))
            return self
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            if isinstance(columns, str):
                columns = [columns]
            keep = [c for c in self.columns if c not in columns]
            if not keep:
                raise HybridFrameError("Cannot drop all columns.")
            return self.select(keep)
        self._to_pandas()
        if isinstance(columns, str):
            columns = [columns]
        existing = [c for c in columns if c in self._df.columns]
        if not existing:
            return self
        keep = [c for c in self._df.columns if c not in existing]
        if not keep:
            raise HybridFrameError("Cannot drop all columns.")
        self._df = self._df.drop(columns=existing)
        return self

    def fillna(self, value: Any) -> "HybridFrame":
        """Fill null values with a scalar or dict of per-column fill values.

        **Complexity:** O(n) — full scan with COALESCE per column.
        """
        if value is None:
            return self
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            is_dict = isinstance(value, dict)
            exprs = []
            for c in self.columns:
                val = value.get(c) if is_dict else value
                if val is not None:
                    exprs.append(
                        duckdb.CoalesceOperator(
                            _column_expr(c),
                            duckdb.ConstantExpression(val),
                        ).alias(c)
                    )
                else:
                    exprs.append(_column_expr(c))
            try:
                self._relation = self._relation.project(*exprs)
            except duckdb.Error as e:
                raise HybridFrameError(f"fillna failed: {e}") from e
            return self
        self._to_pandas()
        _handled: set = set()
        _params: Dict[str, Tuple[float, float]] = {}
        if isinstance(value, dict):
            _params = {
                c: (float(value[c]), float("nan"))
                for c in value
                if c in self.columns
                and isinstance(value[c], (int, float))
                and not isinstance(value[c], bool)
            }
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            _params = {c: (float(value), float("nan")) for c in self.columns}
        if _params:
            _handled = self._try_parallel_columnar(
                _K_FILLNA, list(_params), params=_params, kinds="f"
            )
        _remaining = [c for c in self.columns if c not in _handled]
        if _remaining:
            if isinstance(value, dict):
                _fb = [c for c in _remaining if c in value]
                _sub = {c: value[c] for c in _fb}
            elif isinstance(value, str):
                _fb = _remaining
                _sub = value
            else:
                # Numeric/bool scalar: object columns are not scanned
                # (pandas fillna on object strings is a full scan; scalar
                # numeric fills do not target string columns in practice).
                # Plain numpy int/uint/bool columns cannot contain nulls and
                # are skipped; object/Arrow/float/datetime columns keep
                # exact pandas fillna semantics (incl. string nulls).
                _fb = [
                    c
                    for c in _remaining
                    if isinstance(self._df[c].dtype, pd.ArrowDtype)
                    or self._df[c].dtype.kind not in "iub"
                ]
                _sub = value
            if _fb and not (isinstance(_sub, dict) and not _sub):
                self._df[_fb] = self._df[_fb].fillna(_sub)
        return self

    def clip(
        self,
        lower: Union[float, Dict[str, float], None] = None,
        upper: Union[float, Dict[str, float], None] = None,
    ) -> "HybridFrame":
        """Clip values to a threshold range.

        DuckDB path uses ``LEAST/GREATEST`` per numeric column.
        Pandas path delegates to ``pd.DataFrame.clip``.

        Parameters
        ----------
        lower : float or dict, optional
            Minimum value (or per-column dict).
        upper : float or dict, optional
            Maximum value (or per-column dict).

        **Complexity:** O(n) — full scan.
        """
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            if lower is None and upper is None:
                return self
            num = set(self._get_numeric_columns())
            exprs = []
            for c in self.columns:
                lo = lower.get(c) if isinstance(lower, dict) else lower
                hi = upper.get(c) if isinstance(upper, dict) else upper
                col_expr = _column_expr(c)
                if (lo is not None or hi is not None) and c in num:
                    if lo is not None:
                        col_expr = duckdb.FunctionExpression(
                            "greatest", col_expr, duckdb.ConstantExpression(lo)
                        )
                    if hi is not None:
                        col_expr = duckdb.FunctionExpression(
                            "least", col_expr, duckdb.ConstantExpression(hi)
                        )
                    exprs.append(col_expr.alias(c))
                else:
                    exprs.append(col_expr)
            try:
                self._relation = self._relation.project(*exprs)
            except duckdb.Error as e:
                raise HybridFrameError(f"clip failed: {e}") from e
            return self
        self._to_pandas()
        num_cols = self._get_numeric_columns()
        if num_cols:
            _params = {}
            for c in num_cols:
                _lo = lower.get(c) if isinstance(lower, dict) else lower
                _hi = upper.get(c) if isinstance(upper, dict) else upper
                if _lo is not None or _hi is not None:
                    _params[c] = (
                        float("nan") if _lo is None else float(_lo),
                        float("nan") if _hi is None else float(_hi),
                    )
            _handled = (
                self._try_parallel_columnar(_K_CLIP, list(_params), params=_params)
                if _params
                else set()
            )
            with pd.option_context("mode.chained_assignment", None):
                for c in num_cols:
                    if c in _handled:
                        continue
                    lo = lower.get(c) if isinstance(lower, dict) else lower
                    hi = upper.get(c) if isinstance(upper, dict) else upper
                    if lo is not None or hi is not None:
                        self._df[c] = self._df[c].clip(lower=lo, upper=hi)
        return self

    def astype(self, dtype: Union[str, Dict[str, str]]) -> "HybridFrame":
        """Cast columns to a new type.

        DuckDB path: ``SELECT col::new_type AS col`` (per column or dict of columns).
        Pandas path delegates to ``pd.DataFrame.astype``.

        Parameters
        ----------
        dtype : str or dict
            Target type (e.g. ``'BIGINT'``) or per-column dict like
            ``{'age': 'BIGINT', 'salary': 'DOUBLE'}``.

        **Complexity:** O(n) — full scan when materialised.
        """
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            is_dict = isinstance(dtype, dict)
            exprs = []
            for c in self.columns:
                target = dtype.get(c) if is_dict else dtype
                if target is not None:
                    exprs.append(
                        _column_expr(c)
                        .cast(_validate_duckdb_type(target))
                        .alias(c)
                    )
                else:
                    exprs.append(_column_expr(c))
            try:
                self._relation = self._relation.project(*exprs)
            except duckdb.Error as e:
                raise HybridFrameError(f"astype failed: {e}") from e
            return self
        self._to_pandas()
        if isinstance(dtype, str):
            pd_dtype = _DUCKDB_TO_NUMPY_TYPE.get(dtype.upper(), dtype)
        elif isinstance(dtype, dict):
            pd_dtype = {k: _DUCKDB_TO_NUMPY_TYPE.get(v.upper(), v) for k, v in dtype.items()}
        else:
            pd_dtype = dtype
        try:
            self._df = self._df.astype(pd_dtype)
        except Exception as e:
            raise HybridFrameError(f"astype failed: {e}") from e
        return self

    def notna(self) -> pd.DataFrame:
        if self._df is None and self._relation is None:
            return pd.DataFrame()
        self._to_pandas()
        return self._df.notna()

    def isna(self) -> pd.DataFrame:
        if self._df is None and self._relation is None:
            return pd.DataFrame()
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            try:
                result = self._relation.project(
                    *[
                        _column_expr(c).isnull().alias(c)
                        for c in self.columns
                    ]
                )
                self._materialise_checked(result)
                return _relation_to_pandas(result)
            except duckdb.Error as e:
                raise HybridFrameError(f"isna failed: {e}") from e
        self._to_pandas()
        return self._df.isna()

    def _try_native_nunique(self):
        """Native distinct counts: Rust Arrow-string dedupe for string
        columns, NumPy unique for numeric columns. None -> pandas path."""
        if not HAS_RUST or self._df is None:
            return None
        # Native path wins only for all-string frames (parallel dedupe);
        # mixed/numeric frames are faster via pandas nunique (measured).
        if not all(_is_arrow_string_dtype(self._df[c].dtype) for c in self._df.columns):
            return None
        counts = {}
        for c in self._df.columns:
            s = self._df[c]
            try:
                if _is_arrow_string_dtype(s.dtype):
                    o, d, v, hv, vo = _arrow_string_buffers(s)
                    counts[c] = int(_core.count_distinct_arrow(o, d, v, hv, vo))
                else:
                    view = _numeric_numpy_view(s)
                    if not isinstance(view, np.ndarray) or view.dtype.kind not in "iuf":
                        return None
                    if view.dtype.kind == "f":
                        view = view[~np.isnan(view)]
                    counts[c] = int(np.unique(view).size)
            except Exception:
                return None
        return pd.Series(counts, dtype=np.int64)

    # -- reductions (materializing; pandas semantics incl. skipna) --
    def _reduce(self, func_name, axis=0, **kwargs):
        _native = self._try_native_reduce(func_name, axis, **kwargs)
        if _native is not None:
            return _native
        self._to_pandas()
        return getattr(self._df, func_name)(axis=axis, **kwargs)

    def _try_native_kendall(self, min_periods, numeric_only):
        """Kendall tau-b via the Rust pair-counting kernel;
        None -> pandas route."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1 or self._df is None:
            return None
        _cols = []
        _views = []
        for _c in self._df.columns:
            _s = self._df[_c]
            try:
                _v = _numeric_numpy_view(_s)
            except Exception:
                _v = None
            if isinstance(_v, np.ndarray) and _v.dtype.kind in "iuf":
                _cols.append(_c)
                _views.append(_v)
            elif not numeric_only:
                return None
        if not _cols or len(_cols) > 32:
            return None
        _total = len(self._df) * len(_cols)
        if _total < type(self)._PARALLEL_MIN_ELEMENTS or _total > 64_000_000:
            return None
        try:
            _raw = _core.parallel_kendall(_views, int(min_periods))
        except Exception:
            return None
        _mat = np.frombuffer(_raw, dtype=np.float64).reshape(len(_cols), len(_cols)).copy()
        # pandas' nancorr kendall sets a unit diagonal whenever the
        # column has at least one non-NaN observation.
        _mp = 1 if min_periods is None else int(min_periods)
        for _i, _v in enumerate(_views):
            _cnt = int(np.count_nonzero(~np.isnan(_v.astype(np.float64, copy=False))))
            _mat[_i, _i] = 1.0 if _cnt >= max(1, _mp) else np.nan
        return pd.DataFrame(_mat, index=pd.Index(_cols), columns=pd.Index(_cols))

    def _try_native_spearman(self, min_periods, numeric_only):
        """Spearman corr via Rust rank + pairwise Gram kernels;
        None -> pandas route."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1 or self._df is None:
            return None
        _cols = []
        _views = []
        for _c in self._df.columns:
            _s = self._df[_c]
            try:
                _v = _numeric_numpy_view(_s)
            except Exception:
                _v = None
            if isinstance(_v, np.ndarray) and _v.dtype.kind in "iuf":
                _cols.append(_c)
                _views.append(_v)
            elif not numeric_only:
                return None
        if not _cols or len(_cols) > 32:
            return None
        _total = len(self._df) * len(_cols)
        if _total < type(self)._PARALLEL_MIN_ELEMENTS or _total > 64_000_000:
            return None
        try:
            _raw = _core.parallel_spearman(_views, int(min_periods))
        except Exception:
            return None
        _mat = np.frombuffer(_raw, dtype=np.float64).reshape(len(_cols), len(_cols))
        return pd.DataFrame(_mat, index=pd.Index(_cols), columns=pd.Index(_cols))

    def _try_native_reduce(self, func_name, axis=0, **kwargs):
        """Rust parallel reductions for pandas-resident numeric frames.
        Returns a Series, or None to fall back to the pandas route."""
        if not HAS_RUST or self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return None
        if type(self)._PANDAS_THREADS == 1:
            return None
        _codes = {"sum": 0, "mean": 1, "min": 2, "max": 3, "count": 4,
                  "prod": 5, "std": 6, "var": 7, "median": 8,
                  "any": 9, "all": 10, "skew": 11, "kurtosis": 12, "sem": 13}
        code = _codes.get(func_name)
        if code is None or axis not in (0, 1):
            return None
        if func_name == "prod" and kwargs.get("min_count", 0) != 0:
            return None
        if axis == 1 and code not in (0, 1, 2, 3, 4):
            if (
                func_name == "median"
                and set(kwargs) <= {"skipna", "numeric_only"}
                and kwargs.get("skipna") is not False
            ):
                return self._try_native_median_axis1(kwargs)
            if func_name == "prod":
                if (
                    set(kwargs) <= {"skipna", "numeric_only"}
                    and kwargs.get("skipna") is not False
                    and kwargs.get("min_count", 0) == 0
                ):
                    return self._try_native_prod_any_all_axis1(code, kwargs)
            if func_name in ("any", "all"):
                if set(kwargs) <= {"skipna"} and kwargs.get("skipna") is not False:
                    return self._try_native_prod_any_all_axis1(code, kwargs)
            if func_name in ("std", "var", "skew", "kurtosis", "sem"):
                _allowed = {"skipna", "numeric_only"}
                if func_name in ("std", "var", "sem"):
                    _allowed.add("ddof")
                if (
                    set(kwargs) <= _allowed
                    and kwargs.get("skipna") is not False
                    and kwargs.get("ddof", 1) == 1
                ):
                    return self._try_native_moments_axis1(code, kwargs)
            return None
        if kwargs.get("skipna") is False or kwargs.get("numeric_only") is False:
            return None
        if func_name in ("std", "var") and kwargs.get("ddof", 1) != 1:
            return None
        if func_name in ("any", "all", "skew", "kurtosis") and set(kwargs) - {"skipna"}:
            return None
        if func_name == "sem" and (
            set(kwargs) - {"skipna", "ddof"} or kwargs.get("ddof", 1) != 1
        ):
            return None
        numeric_only = bool(kwargs.get("numeric_only", False))
        cols = []
        views = {}
        for c in self._df.columns:
            s = self._df[c]
            try:
                v = _numeric_numpy_view(s)
            except Exception:
                v = None
            if isinstance(v, np.ndarray) and v.dtype.kind in "iuf":
                cols.append(c)
                views[c] = v
            elif not numeric_only:
                return None  # non-numeric col: preserve pandas error semantics
        if not cols:
            return None
        total = len(self._df) * len(cols)
        if total < max(type(self)._PARALLEL_MIN_ELEMENTS, 50_000):
            return None
        try:
            raw_list, tags = _core.parallel_reduce(
                [views[c] for c in cols], code, int(axis)
            )
        except Exception:
            return None
        if axis == 0:
            vals = {}
            for c, raw, tag in zip(cols, raw_list, tags):
                dt = _KERNEL_DTYPE_TAGS[tag]
                vals[c] = np.frombuffer(raw, dtype=dt)[0].item()
            return pd.Series(vals)
        dt = _KERNEL_DTYPE_TAGS[tags[0]]
        return pd.Series(np.frombuffer(raw_list[0], dtype=dt), index=self._df.index)
    def _try_native_prod_any_all_axis1(self, code, kwargs):
        """Per-row prod/any/all via the Rust parallel_reduce
        axis=1 path (skipna semantics in the kernel)."""
        if kwargs.get("skipna") is False:
            return None
        _numeric_only = bool(kwargs.get("numeric_only", False))
        _views = []
        for _c in self._df.columns:
            _s = self._df[_c]
            try:
                _v = _numeric_numpy_view(_s)
            except Exception:
                _v = None
            if isinstance(_v, np.ndarray) and _v.dtype.kind in "iuf":
                _views.append(_v)
            elif not _numeric_only:
                return None
        if not _views:
            return None
        if code == 5 and any(_v.dtype.kind == "u" for _v in _views):
            # Unsigned prod: pandas returns unsigned dtype; the
            # kernel accumulates in i64, so delegate.
            return None
        _total = len(self._df) * len(_views)
        if _total < type(self)._PARALLEL_MIN_ELEMENTS:
            return None
        try:
            _raw_list, _tags = _core.parallel_reduce(_views, int(code), 1)
        except Exception:
            return None
        _dt = _KERNEL_DTYPE_TAGS[_tags[0]]
        return pd.Series(
            np.frombuffer(_raw_list[0], dtype=_dt), index=self._df.index
        )

    def _try_native_moments_axis1(self, code, kwargs):
        """Per-row std/var/skew/kurtosis/sem via the Rust
        moments-rows kernel (ddof=1)."""
        if kwargs.get("skipna") is False:
            return None
        _numeric_only = bool(kwargs.get("numeric_only", False))
        _views = []
        for _c in self._df.columns:
            _s = self._df[_c]
            try:
                _v = _numeric_numpy_view(_s)
            except Exception:
                _v = None
            if isinstance(_v, np.ndarray) and _v.dtype.kind in "iuf":
                _views.append(_v)
            elif not _numeric_only:
                return None
        if not _views:
            return None
        _total = len(self._df) * len(_views)
        if _total < type(self)._PARALLEL_MIN_ELEMENTS:
            return None
        try:
            _raw = _core.parallel_rows_reduce(_views, int(code))
        except Exception:
            return None
        return pd.Series(
            np.frombuffer(_raw, dtype=np.float64), index=self._df.index
        )

    def _try_native_median_axis1(self, kwargs):
        """Per-row median via the Rust rows-quantile kernel."""
        if kwargs.get("skipna") is False:
            return None
        _numeric_only = bool(kwargs.get("numeric_only", False))
        _views = []
        for _c in self._df.columns:
            _s = self._df[_c]
            try:
                _v = _numeric_numpy_view(_s)
            except Exception:
                _v = None
            if isinstance(_v, np.ndarray) and _v.dtype.kind in "iuf":
                _views.append(_v)
            elif not _numeric_only:
                return None
        if not _views:
            return None
        _total = len(self._df) * len(_views)
        if _total < type(self)._PARALLEL_MIN_ELEMENTS:
            return None
        try:
            _raw = _core.parallel_rows_reduce(_views, 8)
        except Exception:
            return None
        return pd.Series(
            np.frombuffer(_raw, dtype=np.float64), index=self._df.index
        )


    def sum(self, axis=0, **kwargs):
        return self._reduce("sum", axis, **kwargs)

    def mean(self, axis=0, **kwargs):
        return self._reduce("mean", axis, **kwargs)

    def median(self, axis=0, **kwargs):
        return self._reduce("median", axis, **kwargs)

    def min(self, axis=0, **kwargs):
        return self._reduce("min", axis, **kwargs)

    def max(self, axis=0, **kwargs):
        return self._reduce("max", axis, **kwargs)

    def std(self, axis=0, **kwargs):
        return self._reduce("std", axis, **kwargs)

    def var(self, axis=0, **kwargs):
        return self._reduce("var", axis, **kwargs)

    def prod(self, axis=0, **kwargs):
        return self._reduce("prod", axis, **kwargs)

    product = prod

    def count(self, axis=0, **kwargs):
        return self._reduce("count", axis, **kwargs)

    def any(self, axis=0, **kwargs):
        return self._reduce("any", axis, **kwargs)

    def all(self, axis=0, **kwargs):
        return self._reduce("all", axis, **kwargs)

    def sem(self, axis=0, **kwargs):
        return self._reduce("sem", axis, **kwargs)

    def skew(self, axis=0, **kwargs):
        return self._reduce("skew", axis, **kwargs)

    def kurtosis(self, axis=0, **kwargs):
        return self._reduce("kurtosis", axis, **kwargs)

    kurt = kurtosis

    def _try_native_mode_axis1(self, **kwargs):
        """Per-row modes via the Rust rows kernel; None -> pandas."""
        if set(kwargs) - {"dropna"} or kwargs.get("dropna", True) is False:
            return None
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1 or self._df is None:
            return None
        _views = []
        _all_same_dtype = True
        _first_dtype = None
        for _c in self._df.columns:
            _s = self._df[_c]
            try:
                _v = _numeric_numpy_view(_s)
            except Exception:
                return None
            if not isinstance(_v, np.ndarray) or _v.dtype.kind not in "iuf":
                return None
            if _first_dtype is None:
                _first_dtype = _v.dtype
            elif _v.dtype != _first_dtype:
                _all_same_dtype = False
            if _v.dtype.itemsize == 8 and _v.dtype.kind in "iu" and len(_v):
                if float(np.max(np.abs(_v.astype(np.float64)))) > 2**53:
                    return None
            _views.append(_v)
        if not _views:
            return None
        _total = len(self._df) * len(_views)
        if _total < max(type(self)._PARALLEL_MIN_ELEMENTS, 50_000):
            return None
        try:
            _raw, _width = _core.parallel_mode_rows_cols(_views)
        except Exception:
            return None
        if _width == 0:
            return None
        _arr = np.frombuffer(_raw, dtype=np.float64).reshape(len(self._df), int(_width))
        if _all_same_dtype and not bool(np.isnan(_arr).any()):
            _arr = _arr.astype(_first_dtype, copy=False)
        return pd.DataFrame(_arr, index=self._df.index)

    def _try_native_mode(self, **kwargs):
        """Rust per-column mode via sort+run-length; string/datetime
        columns go through factorized sorted codes. None -> pandas."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return None
        if kwargs.get("dropna", True) is False or set(kwargs) - {"dropna"}:
            return None
        if self._df is None or len(self._df.columns) == 0:
            return None
        total = len(self._df) * len(self._df.columns)
        if total < type(self)._PARALLEL_MIN_ELEMENTS:
            return None
        _views = []
        _kinds = []
        _uniques = []
        for _c in self._df.columns:
            _s = self._df[_c]
            try:
                _v = _numeric_numpy_view(_s)
            except Exception:
                _v = None
            if isinstance(_v, np.ndarray) and _v.dtype.kind in "iuf":
                _views.append(_v)
                _kinds.append("num")
                _uniques.append(None)
                continue
            _is_str = _is_arrow_string_dtype(_s.dtype) or (
                _s.dtype.kind == "O"
                and (
                    len(_s.dropna()) == 0
                    or isinstance(_s.dropna().iloc[0], (str, bytes))
                )
            )
            if _is_str or _s.dtype.kind in "mM":
                try:
                    _codes, _uniq = pd.factorize(_s, sort=True)
                except Exception:
                    return None
                _fview = np.where(_codes < 0, np.nan, _codes.astype(np.float64))
                _views.append(np.ascontiguousarray(_fview))
                _kinds.append("codes")
                _uniques.append(_uniq)
                continue
            return None
        try:
            _raws, _tags, _counts = _core.parallel_mode(_views)
        except Exception:
            return None
        _parts = {}
        for _c, _kind, _uniq, _raw, _tag, _cnt in zip(
            self._df.columns, _kinds, _uniques, _raws, _tags, _counts
        ):
            _arr = np.frombuffer(_raw, dtype=_KERNEL_DTYPE_TAGS[_tag])[:_cnt]
            if _kind == "codes":
                _parts[_c] = pd.Series(_uniq.take(_arr.astype(np.int64)))
            else:
                _parts[_c] = pd.Series(_arr)
        if not _parts:
            return None
        return pd.concat(_parts, axis=1)

    def mode(self, axis=0, **kwargs):
        if axis in (1, "columns"):
            self._to_pandas()
            _native = self._try_native_mode_axis1(**kwargs)
            if _native is not None:
                return _native
        if axis in (0, "index"):
            self._to_pandas()
            _native = self._try_native_mode(**kwargs)
            if _native is not None:
                return _native
        self._to_pandas()
        return self._df.mode(axis=axis, **kwargs)

    def _try_native_quantile(self, q, **kwargs):
        """Rust per-column quantiles via selection (axis=0, linear and
        friends). None -> pandas route."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1 or self._df is None:
            return None
        _method_name = kwargs.get("interpolation", "linear")
        _methods = {"linear": 0, "lower": 1, "higher": 2, "midpoint": 3, "nearest": 4}
        if _method_name not in _methods or kwargs.get("method", "single") != "single":
            return None
        if set(kwargs) - {"interpolation", "method", "numeric_only"}:
            return None
        _numeric_only = bool(kwargs.get("numeric_only", False))
        _scalar_q = isinstance(q, (int, float)) and not isinstance(q, bool)
        try:
            _qs = [float(q)] if _scalar_q else [float(x) for x in q]
        except Exception:
            return None
        if not _qs or any(not (0.0 <= _x <= 1.0) for _x in _qs):
            return None
        _cols = []
        _views = {}
        for _c in self._df.columns:
            _s = self._df[_c]
            try:
                _v = _numeric_numpy_view(_s)
            except Exception:
                _v = None
            if isinstance(_v, np.ndarray) and _v.dtype.kind in "iuf":
                _cols.append(_c)
                _views[_c] = _v
            elif not _numeric_only:
                return None
        if not _cols:
            return None
        _total = sum(len(_views[_c]) for _c in _cols)
        if _total < type(self)._PARALLEL_MIN_ELEMENTS:
            return None
        try:
            _raws = _core.parallel_quantile(
                [_views[_c] for _c in _cols], _qs, _methods[_method_name]
            )
        except Exception:
            return None
        _data = {
            _c: np.frombuffer(_raw, dtype=np.float64)
            for _c, _raw in zip(_cols, _raws)
        }
        if _scalar_q:
            return pd.Series({c: float(v[0]) for c, v in _data.items()})
        return pd.DataFrame(_data, index=pd.Index(_qs))

    def quantile(self, q=0.5, axis=0, **kwargs):
        if axis in (0, "index"):
            self._to_pandas()
            _native = self._try_native_quantile(q, **kwargs)
            if _native is not None:
                return _native
        elif axis in (1, "columns"):
            self._to_pandas()
            _native = self._try_native_quantile_axis1(q, **kwargs)
            if _native is not None:
                return _native
        self._to_pandas()
        return self._df.quantile(q, axis=axis, **kwargs)

    def _try_native_quantile_axis1(self, q, **kwargs):
        """Per-row quantiles via the Rust quantile kernel over
        transposed row views; None -> pandas route."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1 or self._df is None:
            return None
        _method_name = kwargs.get("interpolation", "linear")
        _methods = {"linear": 0, "lower": 1, "higher": 2, "midpoint": 3, "nearest": 4}
        if _method_name not in _methods or kwargs.get("method", "single") != "single":
            return None
        if set(kwargs) - {"interpolation", "method", "numeric_only"}:
            return None
        _numeric_only = bool(kwargs.get("numeric_only", False))
        _scalar_q = isinstance(q, (int, float)) and not isinstance(q, bool)
        try:
            _qs = [float(q)] if _scalar_q else [float(x) for x in q]
        except Exception:
            return None
        if not _qs or any(not (0.0 <= _x <= 1.0) for _x in _qs):
            return None
        _views = []
        for _c in self._df.columns:
            _s = self._df[_c]
            try:
                _v = _numeric_numpy_view(_s)
            except Exception:
                _v = None
            if isinstance(_v, np.ndarray) and _v.dtype.kind in "iuf":
                _views.append(_v)
            elif not _numeric_only:
                return None
        if not _views:
            return None
        _total = len(self._df) * len(_views)
        if _total < type(self)._PARALLEL_MIN_ELEMENTS:
            return None
        try:
            _raw = _core.parallel_rows_quantile(
                _views, _qs, _methods[_method_name]
            )
        except Exception:
            return None
        _arr = np.frombuffer(_raw, dtype=np.float64).reshape(len(self._df), len(_qs))
        if _scalar_q:
            return pd.Series(_arr[:, 0], index=self._df.index, name=q)
        return pd.DataFrame(
            _arr.T, index=pd.Index(_qs, dtype=np.float64), columns=self._df.index
        )

    def _try_native_corr_cov(self, mode, min_periods, ddof, numeric_only):
        """Rust pairwise Gram corr/cov for numeric frames (k <= 32);
        None -> pandas route."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1 or self._df is None:
            return None
        _cols = []
        _views = []
        for _c in self._df.columns:
            _s = self._df[_c]
            try:
                _v = _numeric_numpy_view(_s)
            except Exception:
                _v = None
            if isinstance(_v, np.ndarray) and _v.dtype.kind in "iuf":
                _cols.append(_c)
                _views.append(_v)
            elif not numeric_only:
                return None
        if not _cols or len(_cols) > 32:
            return None
        _total = len(self._df) * len(_cols)
        if _total < type(self)._PARALLEL_MIN_ELEMENTS or _total > 64_000_000:
            return None
        if mode == 1 and any(
            _v.dtype.kind == "f" and bool(np.isnan(_v).any()) for _v in _views
        ):
            # pandas' pairwise nancorr path ignores ddof (always n-1);
            # the complete-data np.cov path honors it.
            ddof = 1.0
        try:
            _raw = _core.parallel_corr_cov(
                _views, int(mode), int(min_periods), float(ddof)
            )
        except Exception:
            return None
        _mat = np.frombuffer(_raw, dtype=np.float64).reshape(len(_cols), len(_cols))
        return pd.DataFrame(_mat, index=pd.Index(_cols), columns=pd.Index(_cols))

    def corr(self, method: str = "pearson", min_periods: int = 1, numeric_only: bool = False, **kwargs):
        if method == "kendall" and not kwargs:
            self._to_pandas()
            _native = self._try_native_kendall(min_periods, numeric_only)
            if _native is not None:
                return _native
        if method == "spearman" and not kwargs:
            self._to_pandas()
            _native = self._try_native_spearman(min_periods, numeric_only)
            if _native is not None:
                return _native
        if method == "pearson" and not kwargs:
            self._to_pandas()
            _native = self._try_native_corr_cov(0, min_periods, 1.0, numeric_only)
            if _native is not None:
                return _native
        self._to_pandas()
        return self._df.corr(method=method, min_periods=min_periods, numeric_only=numeric_only, **kwargs)

    def cov(self, min_periods=None, ddof=1, numeric_only: bool = False, **kwargs):
        if not kwargs:
            self._to_pandas()
            _native = self._try_native_corr_cov(
                1,
                1 if min_periods is None else int(min_periods),
                1.0 if ddof is None else float(ddof),
                numeric_only,
            )
            if _native is not None:
                return _native
        self._to_pandas()
        return self._df.cov(min_periods=min_periods, ddof=ddof, numeric_only=numeric_only, **kwargs)

    def agg(self, func, axis=0, **kwargs):
        """Whole-frame aggregation (pandas .agg semantics)."""
        _native = self._try_native_agg(func, axis, kwargs)
        if _native is not None:
            return _native
        self._to_pandas()
        return self._df.agg(func, axis=axis, **kwargs)

    def _try_native_agg(self, func, axis, kwargs):
        """agg() over numeric columns via Rust parallel_reduce:
        single str func, list of funcs, and dict forms. None ->
        pandas route (mixed frames, first/last, kwargs, axis=1)."""
        if kwargs or axis not in (0, "index"):
            return None
        _canon = {
            "sum": ("sum", 0), "mean": ("mean", 1), "min": ("min", 2),
            "max": ("max", 3), "count": ("count", 4), "prod": ("prod", 5),
            "product": ("prod", 5), "std": ("std", 6), "var": ("var", 7),
            "median": ("median", 8), "any": ("any", 9), "all": ("all", 10),
            "skew": ("skew", 11), "kurtosis": ("kurtosis", 12),
            "kurt": ("kurtosis", 12), "sem": ("sem", 13),
        }
        if isinstance(func, str):
            if func not in _canon:
                return None
            return self._try_native_reduce(_canon[func][0], 0)
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return None
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return None
        _is_dict = isinstance(func, dict)
        if _is_dict:
            if not func or any(_c not in self._df.columns for _c in func):
                return None
            _per_col = {}
            for _c, _f in func.items():
                _fl = [_f] if isinstance(_f, str) else list(_f)
                if not _fl or any(_x not in _canon for _x in _fl):
                    return None
                _per_col[_c] = _fl
            _cols = list(_per_col.keys())
        elif isinstance(func, (list, tuple)):
            _fl = list(func)
            if not _fl or any(_x not in _canon for _x in _fl):
                return None
            if len(set(_fl)) != len(_fl):
                return None  # pandas raises SpecificationError; delegate
            _per_col = {_c: _fl for _c in self._df.columns}
            _cols = list(self._df.columns)
        else:
            return None
        _views = {}
        for _c in _cols:
            try:
                _v = _numeric_numpy_view(self._df[_c])
            except Exception:
                return None
            if not isinstance(_v, np.ndarray) or _v.dtype.kind not in "iuf":
                return None
            _views[_c] = _v
        if not _views:
            return None
        if len(self._df) * len(_views) < max(type(self)._PARALLEL_MIN_ELEMENTS, 50_000):
            return None

        def _vals_for(_code, _sub_cols):
            _raws, _tags = _core.parallel_reduce(
                [_views[_c] for _c in _sub_cols], _code, 0
            )
            return {
                _c: np.frombuffer(_r, dtype=_KERNEL_DTYPE_TAGS[_t])[0].item()
                for _c, _r, _t in zip(_sub_cols, _raws, _tags)
            }

        try:
            if _is_dict and all(len(_v) == 1 and isinstance(func[_c], str) for _c, _v in _per_col.items()):
                _vals = {}
                _by_code = {}
                for _c, _fl in _per_col.items():
                    _by_code.setdefault(_canon[_fl[0]][1], []).append(_c)
                for _code, _sub in _by_code.items():
                    _vals.update(_vals_for(_code, _sub))
                return pd.Series(
                    [_vals[_c] for _c in _cols], index=pd.Index(_cols)
                )
            _funcs_union = []
            for _c in _cols:
                for _f in _per_col[_c]:
                    if _f not in _funcs_union:
                        _funcs_union.append(_f)
            _by_func = { _f: [] for _f in _funcs_union }
            for _c in _cols:
                for _f in _per_col[_c]:
                    _by_func[_f].append(_c)
            _computed = {}
            for _f, _sub in _by_func.items():
                _computed[_f] = _vals_for(_canon[_f][1], _sub)
            _data = {
                _c: [
                    _computed[_f][_c] if _c in _computed[_f] else np.nan
                    for _f in _funcs_union
                ]
                for _c in _cols
            }
            return pd.DataFrame(_data, index=pd.Index(_funcs_union))
        except Exception:
            return None

    aggregate = agg

    def groupby(self, by, **kwargs):
        """pandas-style groupby helper returning a _HybridGroupBy.
        Supported kwargs: none (sort=True, null-groups kept — SQL semantics)."""
        if kwargs:
            raise HybridFrameError(
                f"groupby unsupported kwargs: {sorted(kwargs)}"
            )
        return _HybridGroupBy(self, by)

    # -- binary arithmetic / comparison (materializing, pandas alignment) --
    def _try_native_binary(self, other, pandas_name, reflected=False, compare=False):
        """Native Rust binary/comparison kernel for pandas-resident
        numeric frames. Returns True (arithmetic, self updated), a bool
        DataFrame (compare), or None to fall back to the pandas route."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return None
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return None
        _codes = (
            {"eq": 10, "ne": 11, "lt": 12, "le": 13, "gt": 14, "ge": 15}
            if compare
            else {"add": 0, "sub": 1, "mul": 2, "truediv": 3, "floordiv": 4, "mod": 5, "pow": 6}
        )
        code = _codes.get(pandas_name)
        if code is None:
            return None
        scalar_other = isinstance(other, (int, float)) and not isinstance(other, bool)
        if reflected and scalar_other and pandas_name not in ("add", "mul"):
            return None  # non-commutative reflected scalar: pandas route
        if not scalar_other and not isinstance(other, HybridFrame):
            return None
        if isinstance(other, HybridFrame):
            if other._engine is not Engine.PANDAS_DATAFRAME or other._df is None:
                return None
            if list(self._df.columns) != list(other._df.columns):
                return None
            if not self._df.index.equals(other._df.index):
                return None
        cols = list(self._df.columns)
        _gate = type(self)._PARALLEL_MIN_ELEMENTS
        if _gate > 0:
            # The bytes-returning kernel loses to pandas' SIMD pass at
            # every measured size (bytes round-trip copy). The
            # direct-numpy kernel (parallel_binary_np) wins for
            # single-column frames above ~500k elements; multi-column
            # frames keep the high gate.
            _gate = max(_gate, 500_000 if len(cols) == 1 else 1_000_000)
        if len(self._df) * len(cols) < _gate:
            return None
        try:
            lviews = [_numeric_numpy_view(self._df[c]) for c in cols]
            if scalar_other:
                rviews = []
                scalars = [float(other)] * len(cols)
            else:
                rviews = [_numeric_numpy_view(other._df[c]) for c in cols]
                scalars = []
            if any(
                not isinstance(v, np.ndarray) or v.dtype.kind not in "iuf"
                for v in lviews + rviews
            ):
                return None
            # Direct-numpy path (same-type columns): fills freshly
            # allocated ndarrays in Rust under one flattened
            # (column, chunk) schedule, no bytes copy.
            _np_same = scalar_other or all(
                _lv.dtype == _rv.dtype for _lv, _rv in zip(lviews, rviews)
            )
            if _np_same:
                try:
                    if reflected and not scalar_other:
                        _arrs, _tags = _core.parallel_binary_np(code, rviews, lviews, [], False)
                    elif scalar_other:
                        _arrs, _tags = _core.parallel_binary_np(code, lviews, [], scalars, True)
                    else:
                        _arrs, _tags = _core.parallel_binary_np(code, lviews, rviews, [], False)
                    if compare:
                        return pd.DataFrame(
                            {c: a.astype(bool) for c, a in zip(cols, _arrs)},
                            index=self._df.index,
                        )
                    for _c0, _arr0, _tag0 in zip(cols, _arrs, _tags):
                        _orig = self._df[_c0].dtype
                        if isinstance(_orig, pd.ArrowDtype):
                            _compat = (
                                (_tag0 in ("f64", "f32") and _orig.kind == "f")
                                or (_tag0 == "i64" and _orig.kind in "iu")
                                or (_tag0 == "bool" and _orig.kind == "b")
                            )
                            if _compat:
                                try:
                                    self._df[_c0] = pd.array(_arr0, dtype=_orig)
                                    continue
                                except Exception:
                                    pass
                        self._df[_c0] = _arr0
                    return True
                except Exception:
                    pass
            if reflected:
                # kernel computes left OP right; swap operand roles
                if scalar_other:
                    return None  # handled above for non-commutative; commutative same either way
                raw_list, tags = _core.parallel_binary(code, rviews, lviews, [], False)
            elif scalar_other:
                raw_list, tags = _core.parallel_binary(code, lviews, [], scalars, True)
            else:
                raw_list, tags = _core.parallel_binary(code, lviews, rviews, [], False)
        except Exception:
            return None
        if compare:
            return pd.DataFrame(
                {
                    c: np.frombuffer(raw, dtype=_KERNEL_DTYPE_TAGS[tag])
                    for c, raw, tag in zip(cols, raw_list, tags)
                },
                index=self._df.index,
            )
        for c, raw, tag in zip(cols, raw_list, tags):
            self._assign_kernel_column(c, raw, tag)
        return True

    def _binary_op(self, other, pandas_name, reflected=False):
        if self._try_native_binary(other, pandas_name, reflected=reflected) is True:
            return self
        self._to_pandas()
        other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
        fn = getattr(self._df, pandas_name)
        try:
            if reflected:
                result = getattr(other_df, pandas_name)(self._df) if hasattr(other_df, pandas_name) else fn(other_df)
                # reflected ops on scalars/DataFrames: fall back to operator semantics
                import operator as _op

                _map = {"add": _op.add, "sub": _op.sub, "mul": _op.mul,
                        "truediv": _op.truediv, "floordiv": _op.floordiv,
                        "mod": _op.mod, "pow": _op.pow}
                result = _map[pandas_name](other_df, self._df)
            else:
                result = fn(other_df)
        except Exception as e:
            raise HybridFrameError(f"{pandas_name} failed: {e}") from e
        self._df = result
        return self

    def _compare_op(self, other, pandas_name):
        _native = self._try_native_binary(other, pandas_name, compare=True)
        if _native is not None:
            return _native
        self._to_pandas()
        other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
        try:
            return getattr(self._df, pandas_name)(other_df)
        except Exception as e:
            raise HybridFrameError(f"{pandas_name} failed: {e}") from e

    def add(self, other, fill_value=None):
        if fill_value is not None:
            self._to_pandas()
            other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
            self._df = self._df.add(other_df, fill_value=fill_value)
            return self
        return self._binary_op(other, "add")

    def sub(self, other, fill_value=None):
        if fill_value is not None:
            self._to_pandas()
            other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
            self._df = self._df.sub(other_df, fill_value=fill_value)
            return self
        return self._binary_op(other, "sub")

    subtract = sub

    def mul(self, other, fill_value=None):
        if fill_value is not None:
            self._to_pandas()
            other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
            self._df = self._df.mul(other_df, fill_value=fill_value)
            return self
        return self._binary_op(other, "mul")

    multiply = mul

    def truediv(self, other, fill_value=None):
        if fill_value is not None:
            self._to_pandas()
            other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
            self._df = self._df.truediv(other_df, fill_value=fill_value)
            return self
        return self._binary_op(other, "truediv")

    divide = truediv
    div = truediv

    def floordiv(self, other, fill_value=None):
        if fill_value is not None:
            self._to_pandas()
            other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
            self._df = self._df.floordiv(other_df, fill_value=fill_value)
            return self
        return self._binary_op(other, "floordiv")

    def mod(self, other, fill_value=None):
        if fill_value is not None:
            self._to_pandas()
            other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
            self._df = self._df.mod(other_df, fill_value=fill_value)
            return self
        return self._binary_op(other, "mod")

    def pow(self, other, fill_value=None):
        if fill_value is not None:
            self._to_pandas()
            other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
            self._df = self._df.pow(other_df, fill_value=fill_value)
            return self
        return self._binary_op(other, "pow")

    def radd(self, other):
        return self._binary_op(other, "add", reflected=True)

    def rsub(self, other):
        return self._binary_op(other, "sub", reflected=True)

    def rmul(self, other):
        return self._binary_op(other, "mul", reflected=True)

    def rtruediv(self, other):
        return self._binary_op(other, "truediv", reflected=True)

    def rfloordiv(self, other):
        return self._binary_op(other, "floordiv", reflected=True)

    def rmod(self, other):
        return self._binary_op(other, "mod", reflected=True)

    def rpow(self, other):
        return self._binary_op(other, "pow", reflected=True)

    def eq(self, other):
        return self._compare_op(other, "eq")

    def ne(self, other):
        return self._compare_op(other, "ne")

    def lt(self, other):
        return self._compare_op(other, "lt")

    def le(self, other):
        return self._compare_op(other, "le")

    def gt(self, other):
        return self._compare_op(other, "gt")

    def ge(self, other):
        return self._compare_op(other, "ge")

    # -- accessors / export helpers (materializing reads) --
    @property
    def iloc(self):
        return _ILocIndexer(self)

    @property
    def loc(self):
        return _LocIndexer(self)

    @property
    def at(self):
        return _AtIndexer(self)

    @property
    def iat(self):
        return _IAtIndexer(self)

    @property
    def empty(self) -> bool:
        return self.shape[0] == 0

    @property
    def ndim(self) -> int:
        return 2

    @property
    def size(self) -> int:
        return self.shape[0] * self.shape[1]

    @property
    def index(self):
        if self._engine is Engine.PANDAS_DATAFRAME and self._df is not None:
            return self._df.index
        return pd.RangeIndex(self.shape[0])

    @property
    def axes(self):
        return [self.index, pd.Index(self.columns)]

    @property
    def values(self):
        return self.to_pandas(copy=False).values

    def keys(self):
        return pd.Index(self.columns)

    def get(self, key, default=None):
        try:
            return self[key]
        except Exception:
            return default

    def to_numpy(self, dtype=None, copy=False):
        return self.to_pandas(copy=False).to_numpy(dtype=dtype, copy=copy)

    def to_dict(self, orient="dict", into=dict, **kwargs):
        return self.to_pandas(copy=False).to_dict(orient=orient, into=into, **kwargs)

    def to_string(self, **kwargs):
        _handled, _result = self._try_native_to_string(kwargs)
        if _handled:
            return _result
        return self.to_pandas(copy=False).to_string(**kwargs)

    def equals(self, other) -> bool:
        _handled, _val = self._try_native_equals(other)
        if _handled:
            return _val
        other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
        return self.to_pandas(copy=False).equals(other_df)

    def compare(self, other, **kwargs):
        _native = self._try_native_compare(other, kwargs)
        if _native is not None:
            return _native
        other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
        return self.to_pandas(copy=False).compare(other_df, **kwargs)

    def take(self, indices, axis=0):
        self._to_pandas()
        return HybridFrame.from_pandas(
            self._df.take(indices, axis=axis), copy=False
        )

    def squeeze(self, axis=None):
        self._to_pandas()
        result = self._df.squeeze(axis=axis)
        if isinstance(result, pd.DataFrame):
            return HybridFrame.from_pandas(result, copy=False)
        return result

    def to_csv(self, path_or_buf=None, **kwargs):
        """pandas-style to_csv (index preserved unless specified)."""
        if (
            self._engine is Engine.DUCKDB_RELATION
            and self._relation is not None
            and not kwargs
        ):
            self._relation.write_csv(str(path_or_buf))
            return None
        _handled, _ret = self._try_native_to_csv(path_or_buf, kwargs)
        if _handled:
            return _ret
        return self.to_pandas(copy=False).to_csv(path_or_buf, **kwargs)

    def _try_native_to_csv(self, path_or_buf, kwargs):
        """Rust TSV/CSV formatting (format_tsv kernel) for the
        pandas-resident subset: single-char sep, QUOTE_MINIMAL,
        default na_rep/decimal/lineterminator, utf-8. Returns
        (handled, result); result is the CSV string when
        path_or_buf is None, else None after writing the file.
        Anything outside the subset delegates to pandas."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return False, None
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return False, None
        if set(kwargs) - {
            "sep", "index", "header", "index_label", "lineterminator",
            "quoting", "na_rep", "float_format", "decimal", "encoding",
        }:
            return False, None
        import csv as _csv
        from pathlib import Path as _Path

        _sep = kwargs.get("sep", ",")
        if not isinstance(_sep, str):
            return False, None
        _sep_bytes = _sep.encode("utf-8")
        if len(_sep_bytes) != 1:
            return False, None
        if kwargs.get("decimal", ".") != ".":
            return False, None
        if kwargs.get("lineterminator", "\n") != "\n":
            return False, None
        if kwargs.get("quoting", None) not in (None, _csv.QUOTE_MINIMAL):
            return False, None
        if kwargs.get("na_rep", "") not in (None, ""):
            return False, None
        if kwargs.get("float_format", None) is not None:
            return False, None
        if kwargs.get("encoding", None) not in (None, "utf-8", "UTF-8"):
            return False, None
        _header = kwargs.get("header", True)
        if not isinstance(_header, (bool, np.bool_)):
            return False, None
        _index = kwargs.get("index", True)
        if not isinstance(_index, (bool, np.bool_)):
            return False, None
        _index_label = kwargs.get("index_label", None)
        _to_string = path_or_buf is None
        if not _to_string and not isinstance(path_or_buf, (str, _Path)):
            return False, None
        _df = self._df
        if len(_df) == 0 or _df.columns.duplicated().any():
            return False, None
        _col_names = []
        _col_kinds = []
        _num_arrays = []
        _num_kinds = []
        _str_offs = []
        _str_datas = []
        _str_vals = []
        _str_has = []
        _str_voffs = []

        def _append_series(_name, _s):
            _col_names.append(str(_name))
            if _s.dtype.kind == "b":
                _col_kinds.append(2)
                _num_arrays.append(np.ascontiguousarray(_s.to_numpy(dtype=np.uint8)))
                _num_kinds.append(2)
                return True
            try:
                _v = _numeric_numpy_view(_s)
            except Exception:
                _v = None
            if isinstance(_v, np.ndarray) and _v.dtype.kind in "iuf":
                if _v.dtype.kind in "iu" and len(_v) and int(np.max(np.abs(_v.astype(np.float64)))) > 2**53:
                    return False
                _col_kinds.append(0 if _v.dtype.kind == "f" else 1)
                _num_arrays.append(np.ascontiguousarray(_v))
                _num_kinds.append(0 if _v.dtype.kind == "f" else 1)
                return True
            if _s.dtype.kind in "Mm":
                _as = _native_arrow_string_series(_s.astype(str))
                if _as is None:
                    return False
                _col_kinds.append(3)
                _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_as)
                _str_offs.append(_o)
                _str_datas.append(_d)
                _str_vals.append(_v2)
                _str_has.append(bool(_hv))
                _str_voffs.append(int(_vo))
                return True
            if _is_arrow_string_dtype(_s.dtype):
                _col_kinds.append(3)
                _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_s)
                _str_offs.append(_o)
                _str_datas.append(_d)
                _str_vals.append(_v2)
                _str_has.append(bool(_hv))
                _str_voffs.append(int(_vo))
                return True
            if _s.dtype.kind == "O":
                _as = _native_arrow_string_series(_s)
                if _as is None:
                    return False
                _col_kinds.append(3)
                _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_as)
                _str_offs.append(_o)
                _str_datas.append(_d)
                _str_vals.append(_v2)
                _str_has.append(bool(_hv))
                _str_voffs.append(int(_vo))
                return True
            return False

        _index_mode = 0
        _index_name = ""
        if _index:
            _idx = _df.index
            if isinstance(_idx, pd.MultiIndex):
                return False, None
            if (
                isinstance(_idx, pd.RangeIndex)
                and _idx.start == 0
                and _idx.step == 1
            ):
                _index_mode = 1
                _index_name = str(_index_label or _idx.name or "")
            else:
                _iname = str(_index_label) if _index_label is not None else (_idx.name or "")
                if not _append_series(_iname, pd.Series(_idx)):
                    return False, None
        for _c in _df.columns:
            if not _append_series(_c, _df[_c]):
                return False, None
        try:
            _csv_bytes = _core.format_tsv(
                _sep_bytes[0], bool(_header), int(_index_mode), str(_index_name),
                _col_names, _col_kinds, _num_arrays, _num_kinds,
                _str_offs, _str_datas, _str_vals, _str_has, _str_voffs,
            )
        except Exception:
            return False, None
        if _to_string:
            return True, _csv_bytes.decode("utf-8")
        try:
            with open(path_or_buf, "wb") as _f:
                _f.write(_csv_bytes)
        except Exception:
            return False, None
        return True, None

    def to_json(self, path_or_buf=None, **kwargs):
        _handled, _ret = self._try_native_to_json(path_or_buf, kwargs)
        if _handled:
            return _ret
        return self.to_pandas(copy=False).to_json(path_or_buf, **kwargs)

    def _try_native_to_json(self, path_or_buf, kwargs):
        """Rust JSON writer (format_json kernel, ujson-compatible
        float formatting) for the pandas-resident subset: orients
        columns/records/index/values/split/table, epoch dates with
        any date_unit, ISO dates (fractional digits by date_unit;
        table timedelta uses trimmed isoformat fractions).
        Returns (handled, result); result is the JSON string when
        path_or_buf is None, else None after writing the file.
        Anything outside the subset delegates to pandas."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return False, None
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return False, None
        if set(kwargs) - {
            "orient", "date_format", "double_precision", "force_ascii",
            "date_unit", "default_handler", "indent", "index",
        }:
            return False, None
        _orient_name = kwargs.get("orient", "columns") or "columns"
        _orient_map = {
            "columns": 0, "records": 1, "index": 2, "values": 3,
            "split": 4, "table": 5,
        }
        if _orient_name not in _orient_map:
            return False, None
        _raw_date_format = kwargs.get("date_format", None)
        if _orient_name == "table":
            if _raw_date_format == "epoch":
                return False, None
            if _raw_date_format not in (None, "iso"):
                return False, None
            _iso = True
        elif _raw_date_format is None or _raw_date_format == "epoch":
            _iso = False
        elif _raw_date_format == "iso":
            _iso = True
        else:
            return False, None
        _prec = kwargs.get("double_precision", 10)
        if isinstance(_prec, bool) or not isinstance(_prec, (int, np.integer)):
            return False, None
        _prec = int(_prec)
        if _prec < 0 or _prec > 15:
            return False, None
        _force_ascii = kwargs.get("force_ascii", True)
        if not isinstance(_force_ascii, (bool, np.bool_)):
            return False, None
        _date_unit = kwargs.get("date_unit", "ms")
        if _date_unit not in ("s", "ms", "us", "ns"):
            return False, None
        _index_param = kwargs.get("index", True)
        if not isinstance(_index_param, (bool, np.bool_)):
            return False, None
        if "index" in kwargs and _orient_name != "table":
            return False, None
        if kwargs.get("default_handler", None) is not None:
            return False, None
        if kwargs.get("indent", None) is not None:
            return False, None
        from pathlib import Path as _Path

        _to_string = path_or_buf is None
        if not _to_string and not isinstance(path_or_buf, (str, _Path)):
            return False, None
        _df = self._df
        if _df.columns.duplicated().any():
            return False, None
        if len(_df) == 0 and _orient_name != "table":
            return False, None
        if isinstance(_df.columns, pd.MultiIndex):
            return False, None
        if _orient_name == "table":
            _need_index = bool(_index_param)
        else:
            _need_index = _orient_name in ("columns", "index", "split")
        if _need_index and isinstance(_df.index, pd.MultiIndex):
            return False, None
        if _orient_name in ("columns", "index") and not _df.index.is_unique:
            return False, None
        _col_names = []
        _col_kinds = []
        _num_arrays = []
        _num_kinds = []
        _str_offs = []
        _str_datas = []
        _str_vals = []
        _str_has = []
        _str_voffs = []

        def _append_series(_name, _s):
            _col_names.append(str(_name))
            if isinstance(_s.dtype, pd.CategoricalDtype):
                return _append_categorical(_s)
            return _append_typed(_s)

        def _append_categorical(_s):
            try:
                _cats = _s.dtype.categories
                if isinstance(_cats, pd.MultiIndex):
                    return False
                _internal = _s.array._internal_get_values()
                if isinstance(_internal, pd.MultiIndex):
                    return False
                _arr = np.asarray(_internal, dtype=object)
                if _cats.dtype.kind == "b":
                    _valid = (~pd.isna(_arr)).astype(np.uint8)
                    _vals = np.where(
                        _valid.astype(bool), _arr == True, False  # noqa: E712
                    ).astype(np.uint8)
                    _num_arrays.append(np.ascontiguousarray(_vals))
                    _num_kinds.append(10)
                    _num_arrays.append(np.ascontiguousarray(_valid))
                    _num_kinds.append(10)
                    _col_kinds.append(10)
                    return True
                from pandas._libs import lib as _pdlib3

                _conv = _pdlib3.maybe_convert_objects(_arr)
                if _conv.dtype == object:
                    _mask = pd.isna(_conv)
                    if bool(_mask.any()):
                        _conv = _conv.copy()
                        _conv[_mask] = None
                return _append_typed(pd.Series(_conv))
            except Exception:
                return False

        def _append_typed(_s):
            if _s.dtype.kind == "b" and isinstance(_s.dtype, np.dtype):
                _col_kinds.append(2)
                _num_arrays.append(np.ascontiguousarray(_s.to_numpy(dtype=np.uint8)))
                _num_kinds.append(2)
                return True
            try:
                _v = _numeric_numpy_view(_s)
            except Exception:
                _v = None
            if isinstance(_v, np.ndarray) and _v.dtype.kind in "iuf":
                _kind = 0 if _v.dtype.kind == "f" else 1
                _col_kinds.append(_kind)
                _num_arrays.append(np.ascontiguousarray(_v))
                _num_kinds.append(_kind)
                return True
            if _s.dtype.kind == "M" and _s.dtype.itemsize == 8:
                _is_tz = isinstance(
                    _s.dtype, pd.DatetimeTZDtype
                ) or (
                    HAS_PYARROW
                    and isinstance(_s.dtype, pd.ArrowDtype)
                    and pa.types.is_timestamp(_s.dtype.pyarrow_dtype)
                    and _s.dtype.pyarrow_dtype.tz is not None
                )
                _arr = np.ascontiguousarray(
                    _s.to_numpy(dtype="datetime64[ns]", copy=False).view("int64")
                )
                _col_kinds.append(11 if _is_tz else 4)
                _num_arrays.append(_arr)
                _num_kinds.append(11 if _is_tz else 4)
                return True
            if _s.dtype.kind == "m" and _s.dtype.itemsize == 8:
                _arr = np.ascontiguousarray(
                    _s.to_numpy(dtype="timedelta64[ns]", copy=False).view("int64")
                )
                _col_kinds.append(5)
                _num_arrays.append(_arr)
                _num_kinds.append(5)
                return True
            if _is_arrow_string_dtype(_s.dtype):
                _col_kinds.append(3)
                _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_s)
                _str_offs.append(_o)
                _str_datas.append(_d)
                _str_vals.append(_v2)
                _str_has.append(bool(_hv))
                _str_voffs.append(int(_vo))
                return True
            if _s.dtype.kind == "c":
                _arr = _s.to_numpy(dtype=np.complex128, copy=False)
                _num_arrays.append(np.ascontiguousarray(_arr.real))
                _num_kinds.append(9)
                _num_arrays.append(np.ascontiguousarray(_arr.imag))
                _num_kinds.append(9)
                _col_kinds.append(9)
                return True
            if _s.dtype.kind == "O":
                _as = _native_arrow_string_series(_s)
                if _as is None:
                    return False
                _col_kinds.append(3)
                _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_as)
                _str_offs.append(_o)
                _str_datas.append(_d)
                _str_vals.append(_v2)
                _str_has.append(bool(_hv))
                _str_voffs.append(int(_vo))
                return True
            return False

        for _c in _df.columns:
            if not _append_series(_c, _df[_c]):
                return False, None
        def _index_label_str(_x):
            if isinstance(_x, str):
                return _x
            if _x is pd.NA:
                return "<NA>"
            if _x is pd.NaT:
                return "null"
            if isinstance(_x, (float, np.floating)) and bool(np.isnan(_x)):
                return "nan"
            return str(_x)

        def _complex_label(_z):
            _im = float(_z.imag)
            if not np.isfinite(_im):
                _im_s = (
                    "nan" if np.isnan(_im) else ("inf" if _im > 0 else "-inf")
                )
                _sign = "+" if (_im > 0 or np.isnan(_im)) else ""
                return f"(nan{_sign}{_im_s}j)"
            return str(_z)
        _has_index = False
        _index_kind = 6
        _index_num = np.empty(0, dtype=np.int64)
        _index_num2 = np.empty(0, dtype=np.int64)
        _index_str_off = np.empty(0, dtype=np.int32)
        _index_str_data = np.empty(0, dtype=np.uint8)
        _index_str_val = np.empty(0, dtype=np.uint8)
        _index_str_has = False
        _index_str_voff = 0
        if _need_index:
            _has_index = True
            _idx = _df.index
            if (
                isinstance(_idx.dtype, pd.CategoricalDtype)
                and _idx.dtype.categories.dtype.kind == "b"
                and _orient_name not in ("columns", "index")
            ):
                _internal_b = pd.Series(_idx).array._internal_get_values()
                if isinstance(_internal_b, pd.MultiIndex):
                    return False, None
                _arr_b = np.asarray(_internal_b, dtype=object)
                _valid_b = (~pd.isna(_arr_b)).astype(np.uint8)
                _index_kind = 10
                _index_num = np.ascontiguousarray(
                    np.where(
                        _valid_b.astype(bool), _arr_b == True, False  # noqa: E712
                    ).astype(np.uint8)
                )
                _index_num2 = np.ascontiguousarray(_valid_b)
            elif isinstance(_idx.dtype, pd.CategoricalDtype):
                _cats = _idx.dtype.categories
                if isinstance(_cats, pd.MultiIndex):
                    return False, None
                if _cats.dtype.kind == "b" and _orient_name not in (
                    "columns",
                    "index",
                ):
                    return False, None
                _internal = pd.Series(_idx).array._internal_get_values()
                if isinstance(_internal, pd.MultiIndex):
                    return False, None
                from pandas._libs import lib as _pdlib4

                _conv = _pdlib4.maybe_convert_objects(
                    np.asarray(_internal, dtype=object)
                )
                _s2 = pd.Series(_conv)
                if _s2.dtype.kind in "iu":
                    _v = _numeric_numpy_view(_s2)
                    if not isinstance(_v, np.ndarray) or _v.dtype.kind not in "iu":
                        return False, None
                    _index_kind = 1
                    _index_num = np.ascontiguousarray(_v)
                elif _s2.dtype.kind == "f":
                    _fv = _s2.to_numpy(dtype=float)
                    _index_kind = (
                        7 if _orient_name in ("columns", "index") else 0
                    )
                    _index_num = np.ascontiguousarray(_fv)
                elif _s2.dtype.kind == "M" and _s2.dtype.itemsize == 8:
                    _index_kind = (
                        11
                        if isinstance(_s2.dtype, pd.DatetimeTZDtype)
                        else 4
                    )
                    _index_num = np.ascontiguousarray(
                        _s2.to_numpy(dtype="datetime64[ns]", copy=False).view(
                            "int64"
                        )
                    )
                elif _s2.dtype.kind == "m" and _s2.dtype.itemsize == 8:
                    _index_kind = 5
                    _index_num = np.ascontiguousarray(
                        _s2.to_numpy(dtype="timedelta64[ns]", copy=False).view(
                            "int64"
                        )
                    )
                elif _s2.dtype.kind in ("O", "b"):
                    if _s2.dtype.kind == "b" and _orient_name not in (
                        "columns",
                        "index",
                    ):
                        return False, None
                    if _orient_name in ("columns", "index"):
                        _as = _native_arrow_string_series(
                            pd.Series(
                                [
                                    _index_label_str(x)
                                    for x in _s2.to_numpy(
                                        dtype=object, copy=False
                                    )
                                ],
                                dtype=object,
                            )
                        )
                    else:
                        _arr2 = _s2.to_numpy(dtype=object, copy=False).copy()
                        _mask2 = pd.isna(_arr2)
                        if bool(_mask2.any()):
                            _arr2[_mask2] = None
                        _as = _native_arrow_string_series(pd.Series(_arr2))
                    if _as is None:
                        return False, None
                    _index_kind = 3
                    _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_as)
                    _index_str_off = np.ascontiguousarray(_o)
                    _index_str_data = np.ascontiguousarray(_d)
                    _index_str_val = np.ascontiguousarray(_v2)
                    _index_str_has = bool(_hv)
                    _index_str_voff = int(_vo)
                else:
                    return False, None
            elif (
                isinstance(_idx, pd.RangeIndex)
                and _idx.start == 0
                and _idx.step == 1
            ):
                _index_kind = 6
            elif _idx.dtype.kind == "b":
                _index_kind = (
                    13 if _orient_name in ("columns", "index") else 2
                )
                _index_num = np.ascontiguousarray(
                    pd.Series(_idx).to_numpy(dtype=np.uint8)
                )
            elif _idx.dtype.kind in "iu":
                _v = _numeric_numpy_view(pd.Series(_idx))
                if not isinstance(_v, np.ndarray) or _v.dtype.kind not in "iu":
                    return False, None
                _index_kind = 1
                _index_num = np.ascontiguousarray(_v)
            elif _idx.dtype.kind == "f":
                _v = _numeric_numpy_view(pd.Series(_idx))
                if not isinstance(_v, np.ndarray) or _v.dtype.kind != "f":
                    return False, None
                _index_kind = 7 if _orient_name in ("columns", "index") else 0
                _index_num = np.ascontiguousarray(_v)
            elif _idx.dtype.kind == "M" and _idx.dtype.itemsize == 8:
                _is_tz_idx = isinstance(
                    _idx.dtype, pd.DatetimeTZDtype
                ) or (
                    HAS_PYARROW
                    and isinstance(_idx.dtype, pd.ArrowDtype)
                    and pa.types.is_timestamp(_idx.dtype.pyarrow_dtype)
                    and _idx.dtype.pyarrow_dtype.tz is not None
                )
                _index_kind = 11 if _is_tz_idx else 4
                _index_num = np.ascontiguousarray(_idx.asi8)
            elif _idx.dtype.kind == "m" and _idx.dtype.itemsize == 8:
                _index_kind = 5
                _index_num = np.ascontiguousarray(_idx.asi8)
            elif _idx.dtype.kind == "c":
                if _orient_name in ("split", "table"):
                    _arr_c = _idx.to_numpy(dtype=np.complex128, copy=False)
                    _index_kind = 9
                    _index_num = np.ascontiguousarray(_arr_c.real)
                    _index_num2 = np.ascontiguousarray(_arr_c.imag)
                elif _orient_name in ("columns", "index"):
                    _as = _native_arrow_string_series(
                        pd.Series(
                            [_complex_label(x) for x in _idx], dtype=object
                        )
                    )
                    if _as is None:
                        return False, None
                    _index_kind = 3
                    _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_as)
                    _index_str_off = np.ascontiguousarray(_o)
                    _index_str_data = np.ascontiguousarray(_d)
                    _index_str_val = np.ascontiguousarray(_v2)
                    _index_str_has = bool(_hv)
                    _index_str_voff = int(_vo)
                else:
                    return False, None
            else:
                if _orient_name in ("columns", "index") and (
                    _idx.dtype.kind == "O"
                    or _is_arrow_string_dtype(_idx.dtype)
                ):
                    _as = _native_arrow_string_series(
                        pd.Series(
                            [
                                _index_label_str(x)
                                for x in pd.Series(_idx)
                            ],
                            dtype=object,
                        )
                    )
                else:
                    _as = _native_arrow_string_series(pd.Series(_idx))
                if _as is None:
                    return False, None
                _index_kind = 3
                _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_as)
                _index_str_off = np.ascontiguousarray(_o)
                _index_str_data = np.ascontiguousarray(_d)
                _index_str_val = np.ascontiguousarray(_v2)
                _index_str_has = bool(_hv)
                _index_str_voff = int(_vo)
        _field_name_tokens = []
        _field_keys = []
        _field_types = []
        _field_exts = []
        _primary_key_tokens = []
        _field_enums = []
        _field_ordered = []
        _field_tz_tokens = []
        _field_enum_floats = []
        _field_has_float_enum = []
        if _orient_name == "table":
            import json as _json_mod

            def _field_info(_dt):
                try:
                    if HAS_PYARROW and isinstance(_dt, pd.ArrowDtype):
                        _t = _dt.pyarrow_dtype
                        if pa.types.is_string(_t) or pa.types.is_large_string(_t):
                            return ("string", "string")
                        if pa.types.is_boolean(_t):
                            return ("boolean", str(_dt))
                        if pa.types.is_integer(_t) or pa.types.is_unsigned_integer(
                            _t
                        ):
                            return ("integer", str(_dt))
                        if pa.types.is_floating(_t):
                            return ("number", str(_dt))
                        if (
                            pa.types.is_timestamp(_t)
                            or pa.types.is_duration(_t)
                            or pa.types.is_date32(_t)
                            or pa.types.is_date64(_t)
                        ):
                            return ("any", str(_dt))
                        return None
                    from pandas.core.dtypes.dtypes import (
                        BaseMaskedDtype as _MaskedDt3,
                    )

                    if isinstance(_dt, _MaskedDt3):
                        if _dt.kind in "iu":
                            return ("integer", str(_dt))
                        if _dt.kind == "f":
                            return ("number", str(_dt))
                        if _dt.kind == "b":
                            return ("boolean", str(_dt))
                        return None
                    if isinstance(_dt, pd.StringDtype):
                        return ("string", str(_dt))
                    if isinstance(_dt, np.dtype):
                        if _dt.kind in "iu":
                            return ("integer", "")
                        if _dt.kind == "f":
                            return ("number", "")
                        if _dt.kind == "c":
                            return ("number", "")
                        if _dt.kind == "b":
                            return ("boolean", "")
                        if _dt.kind == "M":
                            return ("datetime", "")
                        if _dt.kind == "m":
                            return ("duration", "")
                        if _dt.kind == "O":
                            return ("string", "")
                    return None
                except Exception:
                    return None

            def _cat_field_info(_dt):
                try:
                    _cats = _dt.categories
                    if isinstance(_cats, pd.MultiIndex):
                        return None
                    if bool(pd.isna(_cats).any()):
                        return None
                    _kind = _cats.dtype.kind
                    if _kind == "b":
                        _vals = [bool(x) for x in _cats]
                        _type = "boolean"
                    elif _kind in "iu":
                        _vals = [int(x) for x in _cats]
                        _type = "any"
                    elif _kind == "M":
                        _tsmap = {
                            "s": "seconds",
                            "ms": "milliseconds",
                            "us": "microseconds",
                            "ns": "nanoseconds",
                        }
                        if getattr(_cats, "tz", None) is not None:
                            _vals = [
                                pd.Timestamp(x)
                                .tz_convert("UTC")
                                .floor("us")
                                .isoformat(timespec=_tsmap[_date_unit])
                                .removesuffix("+00:00")
                                + "Z"
                                for x in _cats
                            ]
                        else:
                            _vals = [
                                pd.Timestamp(x)
                                .floor("us")
                                .isoformat(timespec=_tsmap[_date_unit])
                                for x in _cats
                            ]
                        _type = "any"
                    elif _kind == "m":
                        _vals = [pd.Timedelta(x).isoformat() for x in _cats]
                        _type = "any"
                    elif _kind == "O" and all(
                        isinstance(x, str) for x in _cats
                    ):
                        _vals = list(_cats)
                        _type = "any"
                    elif _kind == "f":
                        return (
                            "any",
                            "",
                            "",
                            bool(_dt.ordered),
                            [float(x) for x in _cats],
                        )
                    else:
                        return None
                    _frag = _json_mod.dumps(
                        _vals,
                        ensure_ascii=bool(_force_ascii),
                        separators=(",", ":"),
                    ).replace("/", "\\/")
                    return (_type, "", _frag, bool(_dt.ordered), None)
                except Exception:
                    return None

            def _field_entry(_dt):
                if isinstance(_dt, pd.CategoricalDtype):
                    _r = _cat_field_info(_dt)
                    if _r is None:
                        return None
                    return (_r[0], _r[1], _r[2], _r[3], "", _r[4])
                if isinstance(_dt, pd.DatetimeTZDtype):
                    _tok = _json_mod.dumps(
                        str(_dt.tz),
                        ensure_ascii=bool(_force_ascii),
                        separators=(",", ":"),
                    ).replace("/", "\\/")
                    return ("datetime", "", "", False, _tok, None)
                _info = _field_info(_dt)
                if _info is None:
                    return None
                return (_info[0], _info[1], "", False, "", None)
            def _name_token(_obj):
                if isinstance(_obj, str):
                    return _json_mod.dumps(
                        _obj,
                        ensure_ascii=bool(_force_ascii),
                        separators=(",", ":"),
                    ).replace("/", "\\/")
                if isinstance(_obj, (bool, np.bool_)):
                    return "true" if bool(_obj) else "false"
                if _obj is None:
                    return "null"
                if isinstance(_obj, (int, np.integer)):
                    return str(int(_obj))
                return None

            if _need_index:
                _idx_name_obj = (
                    _df.index.name if _df.index.name is not None else "index"
                )
                _idx_key = str(_idx_name_obj)
                if _idx_key in _col_names:
                    return False, None
                _idx_tok = _name_token(_idx_name_obj)
                _idx_dtype = (
                    np.dtype("int64")
                    if isinstance(_df.index, pd.RangeIndex)
                    else pd.Series(_df.index).dtype
                )
                _idx_info = _field_entry(_idx_dtype)
                if _idx_tok is None or _idx_info is None:
                    return False, None
                _field_name_tokens.append(_idx_tok)
                _field_keys.append(_idx_key)
                _field_types.append(_idx_info[0])
                _field_exts.append(_idx_info[1])
                _field_enums.append(_idx_info[2])
                _field_ordered.append(bool(_idx_info[3]))
                _field_tz_tokens.append(_idx_info[4])
                _field_enum_floats.append(
                    _idx_info[5] if _idx_info[5] is not None else []
                )
                _field_has_float_enum.append(_idx_info[5] is not None)
            for _c in _df.columns:
                _tok = _name_token(_c)
                _info = _field_entry(_df[_c].dtype)
                if _tok is None or _info is None:
                    return False, None
                _field_name_tokens.append(_tok)
                _field_keys.append(str(_c))
                _field_types.append(_info[0])
                _field_exts.append(_info[1])
                _field_enums.append(_info[2])
                _field_ordered.append(bool(_info[3]))
                _field_tz_tokens.append(_info[4])
                _field_enum_floats.append(
                    _info[5] if _info[5] is not None else []
                )
                _field_has_float_enum.append(_info[5] is not None)
            if _need_index and _df.index.is_unique:
                _primary_key_tokens.append(_field_name_tokens[0])
        try:
            _json_bytes = _core.format_json(
                _orient_map[_orient_name], _prec, bool(_force_ascii),
                _col_names, _col_kinds, _num_arrays, _num_kinds,
                _str_offs, _str_datas, _str_vals, _str_has, _str_voffs,
                _has_index, _index_kind,
                _index_num, _index_str_off, _index_str_data, _index_str_val,
                _index_str_has, _index_str_voff, len(_df),
                1 if _iso else 0,
                {"s": 0, "ms": 3, "us": 6, "ns": 9}[_date_unit] if _iso else 0,
                {"s": 1_000_000_000, "ms": 1_000_000, "us": 1_000, "ns": 1}[
                    _date_unit
                ],
                _orient_name == "table",
                _field_name_tokens,
                _field_keys,
                _field_types,
                _field_exts,
                _primary_key_tokens,
                _field_enums,
                _field_ordered,
                _field_tz_tokens,
                _field_enum_floats,
                _field_has_float_enum,
                _index_num2,
            )
        except Exception:
            return False, None
        if _to_string:
            return True, _json_bytes.decode("utf-8")
        try:
            with open(path_or_buf, "wb") as _f:
                _f.write(_json_bytes)
        except Exception:
            return False, None
        return True, None

    def to_parquet(self, path, **kwargs):
        """pandas-style to_parquet (index preserved unless specified)."""
        if (
            self._engine is Engine.DUCKDB_RELATION
            and self._relation is not None
            and not kwargs
        ):
            self._relation.write_parquet(str(path))
            return None
        if self._try_native_to_parquet(path, kwargs):
            return None
        return self.to_pandas(copy=False).to_parquet(path, **kwargs)

    def to_feather(self, path, **kwargs):
        if not HAS_PYARROW:
            raise HybridFrameError("pyarrow is required for to_feather()")
        table = pa.Table.from_pandas(self.to_pandas(copy=False), preserve_index=False)
        pa.feather.write_feather(table, path, **kwargs)

    # -- mutating pandas-route ops --
    def shift(self, periods: int = 1, fill_value=None) -> "HybridFrame":
        """Shift numeric columns (pandas semantics)."""
        if not isinstance(periods, int) or isinstance(periods, bool):
            raise HybridFrameError("shift periods must be an int")
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            _rows = self._rows_known_upper()
            if _rows is not None and _rows >= 1_000_000:
                num = set(self._get_numeric_columns())
                fn = "LAG" if periods >= 0 else "LEAD"
                off = abs(periods)
                exprs = []
                for c in self.columns:
                    if c in num:
                        cid = _sql_identifier(c)
                        fill = (
                            f", {_sql_literal(fill_value)}"
                            if fill_value is not None
                            else ""
                        )
                        exprs.append(f"{fn}({cid}, {off}{fill}) AS {cid}")
                    else:
                        exprs.append(_sql_identifier(c))
                try:
                    self._relation = self._relation.project(*exprs)
                except duckdb.Error as e:
                    raise HybridFrameError(f"shift failed: {e}") from e
                return self
        self._to_pandas()
        num_cols = self._get_numeric_columns()
        if num_cols:
            if fill_value is None:
                _kcols = num_cols
            else:
                _kcols = [
                    c for c in num_cols
                    if isinstance(self._df[c].dtype, pd.ArrowDtype)
                    or self._df[c].dtype.kind == "f"
                ]
            _handled = (
                self._try_parallel_columnar(
                    9, _kcols,
                    params={c: (float(periods), float("nan")) for c in _kcols},
                )
                if _kcols
                else set()
            )
            _rem = [c for c in num_cols if c not in _handled]
            if _rem:
                self._df[_rem] = self._df[_rem].shift(
                    periods, fill_value=fill_value
                )
        return self

    def pct_change(self, periods: int = 1) -> "HybridFrame":
        """Percent change of numeric columns (pandas semantics)."""
        self._to_pandas()
        num_cols = self._get_numeric_columns()
        if num_cols:
            # HF's pct_change keeps pandas' current pad-fill values but
            # never leaks pandas' deprecation FutureWarning (the Rust
            # kernel has no warning; the pandas fallback's is suppressed
            # below). Warnings-as-errors users stay safe.
            import warnings as _warnings_pc

            _handled = self._try_parallel_columnar(
                10, num_cols,
                params={c: (float(periods), float("nan")) for c in num_cols},
            )
            _rem = [c for c in num_cols if c not in _handled]
            if _rem:
                with _warnings_pc.catch_warnings():
                    _warnings_pc.filterwarnings(
                        "ignore",
                        message=".*default fill_method='pad'.*pct_change.*",
                        category=FutureWarning,
                    )
                    self._df[_rem] = self._df[_rem].pct_change(periods=periods)
        return self

    def rank(self, method: str = "average", ascending: bool = True, pct: bool = False) -> "HybridFrame":
        """Rank numeric columns (pandas semantics)."""
        self._to_pandas()
        num_cols = self._get_numeric_columns()
        if num_cols:
            _handled = set()
            if HAS_RUST and type(self)._PANDAS_THREADS != 1:
                _fcols = []
                _fviews = {}
                for c in num_cols:
                    try:
                        _v = _numeric_numpy_view(self._df[c])
                    except Exception:
                        continue
                    if isinstance(_v, np.ndarray) and _v.dtype.kind == "f":
                        _fcols.append(c)
                        _fviews[c] = _v
                if _fcols and len(self._df) * len(_fcols) >= type(self)._PARALLEL_MIN_ELEMENTS:
                    try:
                        _mcode = {"average": 0, "min": 1, "max": 2, "first": 3, "dense": 4}[method]
                        _raws, _tags = _core.parallel_rank(
                            [_fviews[c] for c in _fcols], bool(ascending), _mcode, bool(pct)
                        )
                        for c, raw in zip(_fcols, _raws):
                            self._df[c] = np.frombuffer(raw, dtype=np.float64)
                            _handled.add(c)
                    except Exception:
                        _handled = set()
            _rem = [c for c in num_cols if c not in _handled]
            if _rem:
                self._df[_rem] = self._df[_rem].rank(
                    method=method, ascending=ascending, pct=pct
                )
        return self

    def convert_dtypes(self, dtype_backend=None) -> "HybridFrame":
        """Convert columns to best pandas dtypes (materializing)."""
        self._to_pandas()
        if dtype_backend is None:
            self._df = self._df.convert_dtypes()
        else:
            self._df = self._df.convert_dtypes(dtype_backend=dtype_backend)
        return self

    def sort_index(self, ascending: bool = True) -> "HybridFrame":
        """Sort by index (pandas route; index is lost on DuckDB transitions)."""
        self._to_pandas()
        self._df = self._df.sort_index(ascending=ascending)
        return self

    def set_index(self, keys, drop: bool = True) -> "HybridFrame":
        """Set index columns (pandas route; index is lost on DuckDB transitions)."""
        if (
            HAS_RUST
            and self._engine is Engine.PANDAS_DATAFRAME
            and self._df is not None
            and not getattr(self, "_in_plan_flush", False)
            and len(self._df) >= 50_000
        ):
            _plan = getattr(self, "_pending_ops", None)
            if _plan is None:
                _plan = self._pending_ops = []
            _plan.append(("set_index", keys, drop))
            return self
        self._to_pandas()
        self._df = self._df.set_index(keys, drop=drop)
        return self

    def reset_index(self, drop: bool = False) -> "HybridFrame":
        """Reset index into columns (pandas route)."""
        self._to_pandas()
        self._df = self._df.reset_index(drop=drop)
        return self

    def insert(self, loc: int, column, value, allow_duplicates: bool = False) -> "HybridFrame":
        """Insert a column (pandas route)."""
        self._to_pandas()
        self._df.insert(loc, column, value, allow_duplicates=allow_duplicates)
        return self

    def update(self, other) -> "HybridFrame":
        """Update values from another frame (pandas route)."""
        self._to_pandas()
        other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
        self._df.update(other_df)
        return self

    def combine_first(self, other) -> "HybridFrame":
        """Combine with another frame, preferring own values (pandas route)."""
        self._to_pandas()
        other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
        self._df = self._df.combine_first(other_df)
        return self

    def _dedup_kernel_out(self, subset, mode=0):
        """Factorized-code dedup via the Rust hash kernel.
        mode 0: (first_of_row, last_of_row, count_of_row,
        firsts_in_order, counts_in_order, lasts_sorted);
        mode 1: (firsts, counts, lasts_sorted);
        mode 2: per-row trio; modes 3/4/5: duplicated mask.
        None -> pandas route."""
        if not HAS_RUST or self._df is None or len(self._df) == 0:
            return None
        if len(self._df) < type(self)._PARALLEL_MIN_ELEMENTS:
            return None
        if subset is None:
            _cols = list(self._df.columns)
        elif isinstance(subset, str):
            _cols = [subset]
        else:
            try:
                _cols = list(subset)
            except Exception:
                return None
        if any(_c not in self._df.columns for _c in _cols):
            return None
        _arrays = []
        for _c in _cols:
            _s = self._df[_c]
            _dt = _s.dtype
            if not isinstance(_dt, np.dtype):
                return None
            if _dt.kind == "O":
                try:
                    _codes, _uniques = pd.factorize(_s, sort=False)
                except Exception:
                    return None
                _arrays.append(np.ascontiguousarray(_codes.astype(np.int64)))
            elif _dt.kind == "b":
                _arrays.append(np.ascontiguousarray(_s.to_numpy(dtype=np.uint8)))
            elif _dt.kind in "iuf":
                _arrays.append(np.ascontiguousarray(_s.to_numpy(copy=False)))
            elif _dt.kind in "Mm" and _dt.itemsize == 8:
                _arrays.append(
                    np.ascontiguousarray(_s.to_numpy(copy=False).view("int64"))
                )
            else:
                return None
        if not _arrays:
            _arrays = [np.zeros(len(self._df), dtype=np.int64)]
        try:
            _raw = _core.parallel_dedup(_arrays, mode)
        except Exception:
            return None
        if mode >= 3:
            return (np.frombuffer(_raw[0], dtype=np.uint8).astype(bool),)
        return tuple(np.frombuffer(_r, dtype=np.int64) for _r in _raw)

    def drop_duplicates(self, subset=None, keep: str = "first", ignore_index: bool = False) -> "HybridFrame":
        """Drop duplicate rows (Rust hash-dedup kernel)."""
        self._to_pandas()
        if keep == "first" or keep == "last" or keep is False:
            _out = self._dedup_kernel_out(subset, mode=1)
            if _out is not None:
                _firsts, _counts, _lasts_sorted = _out
                if keep == "first":
                    _order = _firsts
                elif keep == "last":
                    _order = _lasts_sorted
                else:
                    _order = _firsts[_counts == 1]
                self._df = self._df.iloc[_order]
                if ignore_index:
                    self._df = self._df.reset_index(drop=True)
                return self
        self._df = self._df.drop_duplicates(
            subset=subset, keep=keep, ignore_index=ignore_index
        )
        return self

    def duplicated(self, subset=None, keep: str = "first") -> pd.Series:
        """Boolean Series marking duplicate rows (Rust hash-dedup kernel)."""
        self._to_pandas()
        if keep == "first" or keep == "last" or keep is False:
            _mode = 3 if keep == "first" else (4 if keep == "last" else 5)
            _out = self._dedup_kernel_out(subset, mode=_mode)
            if _out is not None:
                return pd.Series(_out[0], index=self._df.index)
        return self._df.duplicated(subset=subset, keep=keep)

    def _try_native_isin(self, values):
        """Rust membership test for numeric/string columns; None ->
        pandas route (dict/DataFrame inputs, datetime columns,
        unsupported value types)."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1 or self._df is None:
            return None
        if isinstance(values, (dict, pd.DataFrame)):
            return None
        try:
            _vals = values.tolist() if isinstance(values, pd.Series) else list(values)
        except Exception:
            return None
        _num_vals = []
        _str_vals = []
        _nan_in = False
        _none_in = False
        _na_in = False
        for _v in _vals:
            if _v is None:
                _none_in = True
            elif isinstance(_v, bool):
                _num_vals.append(1.0 if _v else 0.0)
            elif isinstance(_v, (int, float, np.integer, np.floating)):
                _fv = float(_v)
                if _fv != _fv:
                    _nan_in = True
                else:
                    _num_vals.append(_fv)
            elif isinstance(_v, str):
                _str_vals.append(_v.encode())
            elif _v is pd.NA or _v is pd.NaT:
                _na_in = True
            else:
                return None
        _total = len(self._df) * len(self._df.columns)
        if _total < type(self)._PARALLEL_MIN_ELEMENTS:
            return None
        _num_views = []
        _num_cols = []
        _str_jobs = []
        for _c in self._df.columns:
            _s = self._df[_c]
            if _s.dtype.kind in "mM":
                return None
            try:
                _v = _numeric_numpy_view(_s)
            except Exception:
                _v = None
            if isinstance(_v, np.ndarray) and _v.dtype.kind in "iuf":
                _num_views.append(_v)
                _num_cols.append(_c)
                continue
            if isinstance(_v, np.ndarray) and _v.dtype.kind == "b":
                _num_views.append(np.ascontiguousarray(_v.astype(np.uint8)))
                _num_cols.append(_c)
                continue
            if _is_arrow_string_dtype(_s.dtype):
                # pandas raises ArrowTypeError for numeric/None/NA
                # values against Arrow string columns; keep that route.
                if _num_vals or _nan_in or _none_in or _na_in:
                    return None
                _str_jobs.append((_c, _s))
                continue
            if _s.dtype.kind == "O":
                _nn = _s.dropna()
                if len(_nn) and not isinstance(_nn.iloc[0], (str, bytes)):
                    return None
                try:
                    _arr = pd.array(_s, dtype=pd.ArrowDtype(pa.string()))
                except Exception:
                    return None
                _str_jobs.append((_c, pd.Series(_arr, index=_s.index)))
                continue
            return None
        _out = {}
        if _num_views:
            try:
                _raws = _core.parallel_isin_numeric(_num_views, _num_vals, _nan_in)
            except Exception:
                return None
            for _c, _raw in zip(_num_cols, _raws):
                _out[_c] = np.frombuffer(_raw, dtype=np.uint8).astype(bool)
        for _c, _s in _str_jobs:
            try:
                _o, _d, _v, _hv, _vo = _arrow_string_buffers(_s)
                _raw = _core.parallel_isin_strings(
                    _o, _d, _v, _hv, _vo, _str_vals, _none_in
                )
            except Exception:
                return None
            _out[_c] = np.frombuffer(_raw, dtype=np.uint8).astype(bool)
        if not _out:
            return None
        return pd.DataFrame({c: _out[c] for c in self._df.columns}, index=self._df.index)

    def isin(self, values):
        """Element-wise membership test returning a bool DataFrame."""
        self._to_pandas()
        _native = self._try_native_isin(values)
        if _native is not None:
            return _native
        return self._df.isin(values)

    def transpose(self) -> "HybridFrame":
        """Transpose (returns a new frame; materializes)."""
        _native = self._try_native_transpose()
        if _native is not None:
            return _native
        return HybridFrame.from_pandas(self.to_pandas(copy=False).T.copy(), copy=False)

    @property
    def T(self) -> "HybridFrame":
        return self.transpose()

    # -- aliases delegating to existing tested paths --
    def ffill(self) -> "HybridFrame":
        return self.time_series_impute("ffill")

    def pad(self) -> "HybridFrame":
        return self.time_series_impute("ffill")

    def bfill(self) -> "HybridFrame":
        return self.time_series_impute("bfill")

    def backfill(self) -> "HybridFrame":
        return self.time_series_impute("bfill")

    def get_dummies(self, columns=None, drop_first: bool = False, dtype=np.int64) -> "HybridFrame":
        cols = list(columns) if columns is not None else list(self.columns)
        return self.one_hot_encode(cols, drop_first=drop_first, dtype=dtype)

    def explode(self, column, ignore_index: bool = False) -> "HybridFrame":
        _native = self._try_native_explode(column, ignore_index)
        if _native is not None:
            self._df = _native
            self._rows_hint = len(_native)
            return self
        return self.reshape("explode", column=column, ignore_index=ignore_index)

    def _try_native_explode(self, column, ignore_index):
        """Rust-gather explode for Arrow list columns with numeric
        items; None -> pandas route."""
        if not HAS_RUST or not HAS_PYARROW or type(self)._PANDAS_THREADS == 1:
            return None
        self._to_pandas()
        if self._df is None or column not in self._df.columns:
            return None
        _s = self._df[column]
        _arr = None
        if isinstance(_s.dtype, pd.ArrowDtype) and (
            pa.types.is_list(_s.dtype.pyarrow_dtype)
            or pa.types.is_large_list(_s.dtype.pyarrow_dtype)
        ):
            _arr = _s.array.__arrow_array__().combine_chunks()
        elif _s.dtype.kind == "O":
            _nn = _s.dropna()
            if len(_nn) and not isinstance(
                _nn.iloc[0], (list, tuple, np.ndarray, pd.Series)
            ):
                return None
            _arr = None
            for _item_type in (pa.int64(), pa.float64()):
                try:
                    _cand = pd.array(
                        _s, dtype=pd.ArrowDtype(pa.list_(_item_type))
                    )
                except Exception:
                    continue
                _arr = _cand.__arrow_array__().combine_chunks()
                break
            if _arr is None:
                return None
        else:
            return None
        _child = _arr.values
        if pa.types.is_string(_child.type):
            _bufs = _arr.buffers()
            if pa.types.is_large_list(_arr.type):
                _off64 = np.frombuffer(_bufs[1], dtype=np.int64)
                _offsets = _off64[_arr.offset:_arr.offset + len(_arr) + 1]
                if len(_offsets) and int(_offsets[-1]) > np.iinfo(np.int32).max:
                    return None
                _offsets = np.ascontiguousarray(_offsets.astype(np.int32))
            else:
                _offsets = np.frombuffer(_bufs[1], dtype=np.int32)
                _offsets = _offsets[_arr.offset:_arr.offset + len(_arr) + 1]
            _lens_s = np.diff(_offsets.astype(np.int64))
            _total_s = int(np.sum(np.maximum(_lens_s, 1)))
            if _total_s < type(self)._PARALLEL_MIN_ELEMENTS:
                return None
            _cbufs = _child.buffers()
            _coffsets = np.frombuffer(_cbufs[1], dtype=np.int32)
            if _cbufs[0] is None:
                _cval = np.empty(0, dtype=np.uint8)
                _chas = False
            else:
                _cval = np.frombuffer(_cbufs[0], dtype=np.uint8)
                _chas = True
            if _bufs[0] is None:
                _pval = np.empty(0, dtype=np.uint8)
                _phas = False
            else:
                _pval = np.frombuffer(_bufs[0], dtype=np.uint8)
                _phas = True
            try:
                _row_raw, _oob, _odb, _vraw = _core.parallel_explode_strings(
                    np.ascontiguousarray(_offsets),
                    np.frombuffer(_bufs[2], dtype=np.uint8) if len(_bufs) > 2 and _bufs[2] is not None else np.empty(0, dtype=np.uint8),
                    _pval,
                    _phas,
                    int(_arr.offset),
                    np.ascontiguousarray(_coffsets),
                    np.frombuffer(_cbufs[2], dtype=np.uint8),
                    _cval,
                    _chas,
                    int(_child.offset),
                )
            except Exception:
                return None
            _row_idx = np.frombuffer(_row_raw, dtype=np.int64)
            _valid = np.frombuffer(_vraw, dtype=np.uint8)
            _validity = None if bool(_valid.all()) else pa.py_buffer(np.packbits(_valid, bitorder="little").tobytes())
            _exploded = pa.Array.from_buffers(
                pa.string(), len(_row_idx),
                [_validity, pa.py_buffer(_oob), pa.py_buffer(_odb)],
            )
            _data = {}
            for _c in self._df.columns:
                if _c == column:
                    _data[_c] = _exploded
                else:
                    _data[_c] = self._df[_c].take(_row_idx)._values
            _index = None if ignore_index else self._df.index.take(_row_idx)
            return pd.DataFrame(_data, index=_index)
        if _child.null_count:
            return None
        if not (pa.types.is_integer(_child.type) or pa.types.is_floating(_child.type)):
            return None
        _bufs = _arr.buffers()
        if pa.types.is_large_list(_arr.type):
            _off64 = np.frombuffer(_bufs[1], dtype=np.int64)
            _off64 = _off64[_arr.offset:_arr.offset + len(_arr) + 1]
            if len(_off64) and int(_off64[-1]) > np.iinfo(np.int32).max:
                return None
            _offsets = np.ascontiguousarray(_off64.astype(np.int32))
        else:
            _offsets = np.frombuffer(_bufs[1], dtype=np.int32)
            _offsets = _offsets[_arr.offset:_arr.offset + len(_arr) + 1]
        _child_series = pd.Series(pd.array(_child))
        try:
            _child_np = _numeric_numpy_view(_child_series)
        except Exception:
            return None
        if not isinstance(_child_np, np.ndarray) or _child_np.dtype.kind not in "iuf":
            return None
        _lens = np.diff(_offsets.astype(np.int64))
        _total = int(np.sum(np.maximum(_lens, 1)))
        if _total < type(self)._PARALLEL_MIN_ELEMENTS:
            return None
        _out_i64 = _child_np.dtype.kind in "iu"
        if _out_i64 and _child_np.dtype.kind == "u" and len(_child_np) and bool((_child_np > np.iinfo(np.int64).max).any()):
            return None
        if not _out_i64 and _child_np.dtype.kind in "iu" and len(_child_np) and int(np.max(np.abs(_child_np.astype(np.float64)))) > 2**53:
            return None
        if _bufs[0] is None:
            _val = np.empty(0, dtype=np.uint8)
            _has = False
            _voff = 0
        else:
            _val = np.frombuffer(_bufs[0], dtype=np.uint8)
            _has = True
            _voff = int(_arr.offset)
        try:
            _row_raw, _val_raw, _valid_raw, _tag = _core.parallel_explode(
                np.ascontiguousarray(_offsets), _child_np, _val, _has, _voff, _out_i64
            )
        except Exception:
            return None
        _row_idx = np.frombuffer(_row_raw, dtype=np.int64)
        _values = np.frombuffer(_val_raw, dtype=np.int64 if _out_i64 else np.float64)
        _valid = np.frombuffer(_valid_raw, dtype=np.uint8)
        _ptype = pa.int64() if _out_i64 else pa.float64()
        _validity = None if bool(_valid.all()) else pa.py_buffer(np.packbits(_valid, bitorder="little").tobytes())
        _exploded = pa.Array.from_buffers(
            _ptype, len(_values), [_validity, pa.py_buffer(_val_raw)]
        )
        _data = {}
        for _c in self._df.columns:
            if _c == column:
                _data[_c] = _exploded
            else:
                _data[_c] = self._df[_c].take(_row_idx)._values
        _index = None if ignore_index else self._df.index.take(_row_idx)
        return pd.DataFrame(_data, index=_index)

    def melt(self, id_vars=None, value_vars=None, var_name=None, value_name: str = "value", col_level=None, ignore_index: bool = True, **kwargs) -> "HybridFrame":
        _native = self._try_native_melt(
            id_vars, value_vars, var_name, value_name, col_level, ignore_index, kwargs
        )
        if _native is not None:
            self._df = _native
            self._rows_hint = len(_native)
            return self
        return self.reshape(
            "melt", id_vars=id_vars, value_vars=value_vars, var_name=var_name,
            value_name=value_name, col_level=col_level,
            ignore_index=ignore_index, **kwargs,
        )

    def _try_native_melt(self, id_vars, value_vars, var_name, value_name, col_level, ignore_index, kwargs):
        """Rust-gather melt for numeric value columns; None -> pandas."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1 or kwargs or col_level is not None:
            return None
        self._to_pandas()
        if self._df is None or isinstance(self._df.columns, pd.MultiIndex):
            return None
        _cols = list(self._df.columns)
        if len(set(_cols)) != len(_cols):
            return None

        def _as_list(v):
            return [v] if isinstance(v, str) else list(v)

        _id_vars = None if id_vars is None else _as_list(id_vars)
        _value_vars = None if value_vars is None else _as_list(value_vars)
        if _id_vars is None and _value_vars is None:
            _id_vars = []
            _value_vars = list(_cols)
        elif _value_vars is None:
            _value_vars = [c for c in _cols if c not in _id_vars]
        elif _id_vars is None:
            _id_vars = []
        if any(c not in _cols for c in _id_vars + _value_vars):
            return None
        if len(set(_id_vars)) != len(_id_vars) or len(set(_value_vars)) != len(_value_vars):
            return None
        if set(_id_vars) & set(_value_vars):
            return None
        _var_name = "variable" if var_name is None else var_name
        if _var_name == value_name or _var_name in _id_vars or value_name in _id_vars:
            return None
        if not all(isinstance(c, str) for c in _cols):
            return None
        _n = len(self._df)
        if _n * len(_value_vars) < type(self)._PARALLEL_MIN_ELEMENTS:
            return None
        if _value_vars and _n:
            _native_str = self._try_native_melt_strings(
                _id_vars, _value_vars, _var_name, value_name, ignore_index
            )
            if _native_str is not None:
                return _native_str
        _views = []
        _all_int = True
        for _c in _value_vars:
            _s = self._df[_c]
            try:
                _v = _numeric_numpy_view(_s)
            except Exception:
                return None
            if not isinstance(_v, np.ndarray) or _v.dtype.kind not in "iuf":
                return None
            if _v.dtype.kind == "f":
                _all_int = False
            elif _v.dtype.kind == "u" and _v.dtype.itemsize == 8 and bool((_v > np.iinfo(np.int64).max).any()):
                return None
            _views.append(_v)
        _out_i64 = _all_int
        if not _out_i64:
            for _v in _views:
                if _v.dtype.kind in "iu" and len(_v) and int(np.max(np.abs(_v.astype(np.float64)))) > 2**53:
                    return None
        try:
            _raw, _tag = _core.parallel_melt_values(_views, _out_i64)
        except Exception:
            return None
        _values = np.frombuffer(_raw, dtype=np.int64 if _out_i64 else np.float64)
        _row_idx = np.tile(np.arange(_n), len(_value_vars))
        _data = {}
        for _c in _id_vars:
            _data[_c] = self._df[_c].take(_row_idx)._values
        _data[_var_name] = np.repeat(np.array(_value_vars, dtype=object), _n)
        _data[value_name] = _values
        _index = None if ignore_index else self._df.index.take(_row_idx)
        return pd.DataFrame(_data, index=_index)

    def _try_native_melt_strings(self, _id_vars, _value_vars, _var_name, value_name, ignore_index):
        """Block-major melt for all-string value columns: Rust
        gather for Arrow-resident, direct object-pointer assembly
        for object dtype (factorize+Arrow conversion measured
        slower than pandas melt for object strings)."""
        _n = len(self._df)
        _col_objs = [self._df[_c] for _c in _value_vars]
        if _col_objs and all(_s.dtype.kind == "O" for _s in _col_objs):
            _values = np.concatenate(
                [_s.to_numpy(copy=False) for _s in _col_objs]
            )
            _row_idx = np.tile(np.arange(_n), len(_value_vars))
            _data = {}
            for _c in _id_vars:
                _data[_c] = self._df[_c].take(_row_idx)._values
            _data[_var_name] = np.repeat(np.array(_value_vars, dtype=object), _n)
            _data[value_name] = _values
            _index = None if ignore_index else self._df.index.take(_row_idx)
            return pd.DataFrame(_data, index=_index)
        _offs, _datas, _vals, _has, _voffs = [], [], [], [], []
        _total_bytes = 0
        _any_object = False
        for _c in _value_vars:
            _s = self._df[_c]
            # Object-string conversion measured slower than pandas
            # melt (34ms vs 19ms @200k); Arrow-resident only.
            if not _is_arrow_string_dtype(_s.dtype):
                return None
            _as = _native_arrow_string_series(_s)
            if _as is None:
                return None
            _o, _d, _v, _hv, _vo = _arrow_string_buffers(_as)
            _o = np.ascontiguousarray(_o)
            if len(_o):
                _total_bytes += int(_o[-1] - _o[0])
            _offs.append(_o)
            _datas.append(np.ascontiguousarray(_d))
            _vals.append(np.ascontiguousarray(_v))
            _has.append(bool(_hv))
            _voffs.append(int(_vo))
        if _total_bytes > 2**31 - 1:
            return None
        try:
            _ob, _db, _vb = _core.parallel_stack_strings(
                _offs, _datas, _vals, _has, _voffs, _n, True
            )
        except Exception:
            return None
        _total = _n * len(_value_vars)
        _validity = np.frombuffer(_vb, dtype=np.uint8)
        _null_count = (
            int((np.unpackbits(_validity, count=_total, bitorder="little") == 0).sum())
            if _total
            else 0
        )
        _pa_arr = pa.Array.from_buffers(
            pa.string(), _total,
            [pa.py_buffer(_vb), pa.py_buffer(_ob), pa.py_buffer(_db)],
            null_count=_null_count,
        )
        _row_idx = np.tile(np.arange(_n), len(_value_vars))
        _data = {}
        for _c in _id_vars:
            _data[_c] = self._df[_c].take(_row_idx)._values
        _data[_var_name] = np.repeat(np.array(_value_vars, dtype=object), _n)
        if _any_object:
            _data[value_name] = _pa_arr.to_numpy(zero_copy_only=False)
        else:
            _data[value_name] = pd.arrays.ArrowExtensionArray(_pa_arr)
        _index = None if ignore_index else self._df.index.take(_row_idx)
        return pd.DataFrame(_data, index=_index)

    def _try_native_pivot(self, index, columns, values, aggfunc, fill_value, dropna, sort, is_table, margins=False, margins_name="All", observed=False):
        """pivot/pivot_table via factorized codes -> Rust groupby
        stats/median -> Rust unstack scatter (optional margins).
        None -> pandas route."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1 or self._df is None:
            return None
        _df = self._df
        if isinstance(_df.columns, pd.MultiIndex):
            return None
        if margins and not is_table:
            return None

        def _as_name_list(v):
            return [v] if isinstance(v, str) else list(v)

        try:
            _idx_names = _as_name_list(index)
            _col_names = _as_name_list(columns)
        except Exception:
            return None
        if any(c not in _df.columns for c in _idx_names + _col_names):
            return None
        if values is None:
            if not is_table:
                return None
            _value_names = [
                c for c in _df.columns
                if c not in _idx_names and c not in _col_names
                and _df[c].dtype.kind in "iuf"
            ]
            if any(_df[c].dtype.kind == "b" for c in _df.columns if c not in _idx_names and c not in _col_names):
                return None
        else:
            _value_names = _as_name_list(values)
        if not _value_names or any(c not in _df.columns for c in _value_names):
            return None
        if not is_table and len(_value_names) != 1:
            return None
        _values_was_list = isinstance(values, (list, tuple, np.ndarray, pd.Index))
        if is_table:
            if isinstance(aggfunc, str):
                _aggfuncs = [aggfunc]
            else:
                try:
                    _aggfuncs = list(aggfunc)
                except Exception:
                    return None
            if not _aggfuncs or any(
                _f not in ("mean", "sum", "min", "max", "count", "std", "var", "median")
                for _f in _aggfuncs
            ):
                return None
            _multi_agg = len(_aggfuncs) > 1
        else:
            _aggfuncs = [aggfunc]
            _multi_agg = False
        _views_all = {}
        for _c in _value_names:
            try:
                _v = _numeric_numpy_view(_df[_c])
            except Exception:
                return None
            if not isinstance(_v, np.ndarray) or _v.dtype.kind not in "iuf":
                return None
            _views_all[_c] = _v

        def _factorize_keys(names):
            _codes_list = []
            _uniques_list = []
            for _c in names:
                _s = _df[_c]
                if isinstance(_s.dtype, pd.CategoricalDtype):
                    _codes = _s.cat.codes.to_numpy(dtype=np.int64, copy=False)
                    _uniq = _s.cat.categories
                    if observed:
                        _present_codes = np.unique(_codes[_codes >= 0])
                        _remap_full = np.full(len(_uniq), -1, dtype=np.int64)
                        _remap_full[_present_codes] = np.arange(len(_present_codes))
                        _codes = np.where(_codes < 0, -1, _remap_full[np.maximum(_codes, 0)])
                        _uniq = _uniq.take(_present_codes)
                    if sort and len(_uniq):
                        _order = np.argsort(np.asarray(_uniq))
                        _remap = np.empty(len(_uniq), dtype=np.int64)
                        _remap[_order] = np.arange(len(_uniq))
                        _codes = np.where(_codes < 0, -1, _remap[np.maximum(_codes, 0)])
                        _uniq = _uniq.take(_order)
                    _codes_list.append(_codes.astype(np.int64, copy=False))
                    _uniques_list.append(pd.Index(_uniq))
                    continue
                if _is_arrow_string_dtype(_s.dtype):
                    import pyarrow.compute as _pc

                    _enc = _pc.dictionary_encode(_s.array.__arrow_array__())
                    _chunk = _enc.combine_chunks()
                    _codes = np.frombuffer(
                        _chunk.buffers()[1], dtype=np.int32
                    ).astype(np.int64, copy=False)
                    _valid = _chunk.buffers()[0]
                    if _valid is not None:
                        _vb = np.frombuffer(_valid, dtype=np.uint8)
                        _bits = np.unpackbits(_vb, count=len(_s), bitorder="little")
                        _codes = np.where(_bits > 0, _codes, -1)
                    _uniq_arr = _chunk.type.dictionary
                    if sort:
                        _order = np.argsort(_uniq_arr.to_numpy(zero_copy_only=False))
                        _remap = np.empty(len(_uniq_arr), dtype=np.int64)
                        _remap[_order] = np.arange(len(_uniq_arr))
                        _codes = np.where(_codes < 0, -1, _remap[np.maximum(_codes, 0)])
                        _uniq_arr = _uniq_arr.take(_order)
                    _codes_list.append(_codes)
                    _uniques_list.append(pd.Index(_uniq_arr))
                    continue
                try:
                    _v = _numeric_numpy_view(_s)
                except Exception:
                    _v = None
                _codes, _uniq = pd.factorize(
                    _v if isinstance(_v, np.ndarray) and _v.dtype.kind in "iuf" else _s,
                    sort=False,
                )
                if sort and len(_uniq):
                    _order = np.argsort(np.asarray(_uniq))
                    _remap = np.empty(len(_uniq), dtype=np.int64)
                    _remap[_order] = np.arange(len(_uniq))
                    _codes = np.where(_codes < 0, -1, _remap[np.maximum(_codes, 0)])
                    _uniq = _uniq.take(_order)
                _codes_list.append(_codes)
                _uniques_list.append(pd.Index(_uniq))
            return _codes_list, _uniques_list

        try:
            _row_codes_list, _row_uniq_list = _factorize_keys(_idx_names)
            _col_codes_list, _col_uniq_list = _factorize_keys(_col_names)
        except Exception:
            return None
        _mask = np.ones(len(_df), dtype=bool)
        for _codes in _row_codes_list + _col_codes_list:
            _mask &= _codes >= 0
        _row_extra = any(bool((_c < 0).any()) for _c in _row_codes_list) if not dropna else False
        _col_extra = any(bool((_c < 0).any()) for _c in _col_codes_list) if not dropna else False

        def _combine(codes_list, uniques_list):
            _combined = np.zeros(len(_df), dtype=np.int64)
            _stride = 1
            _counts = []
            for _ui, _u in enumerate(uniques_list):
                _extra = (not dropna) and bool((codes_list[_ui] < 0).any())
                _counts.append(len(_u) + (1 if _extra else 0))
            for _ci in range(len(codes_list) - 1, -1, -1):
                _cc = codes_list[_ci].astype(np.int64)
                _cc = np.where(_cc < 0, len(uniques_list[_ci]), _cc)
                _combined += _cc * _stride
                _stride *= max(1, _counts[_ci])
            return _combined, _stride

        _row_combined, _row_prod = _combine(_row_codes_list, _row_uniq_list)
        _col_combined, _col_prod = _combine(_col_codes_list, _col_uniq_list)
        _n_groups_total = _row_prod * _col_prod
        if _n_groups_total > max(4 * max(1, len(_df)), 1 << 20):
            return None
        _group_codes = (_row_combined[_mask] * _col_prod + _col_combined[_mask]).astype(np.int64)
        _present = np.flatnonzero(np.bincount(_group_codes, minlength=_n_groups_total))
        _present_rows = (_present // _col_prod).astype(np.int32)
        _present_cols = (_present % _col_prod).astype(np.int32)
        _masked_views = {
            _c: np.ascontiguousarray(_views_all[_c][_mask]) for _c in _value_names
        }

        def _agg_from_stats(_cnt, _sum, _minv, _maxv, _sumsq, _func):
            _cntf = _cnt.astype(np.float64)
            if _func == "count":
                return _cntf
            if _func == "sum":
                return _sum
            if _func == "mean":
                return np.divide(_sum, _cntf, out=np.full(len(_cntf), np.nan), where=_cntf > 0)
            if _func == "min":
                return np.where(_cntf > 0, _minv, np.nan)
            if _func == "max":
                return np.where(_cntf > 0, _maxv, np.nan)
            _var = np.where(
                _cntf > 1,
                (_sumsq - _sum ** 2 / np.where(_cntf > 0, _cntf, 1.0))
                / np.where(_cntf > 1, _cntf - 1.0, 1.0),
                np.nan,
            )
            _var = np.maximum(_var, 0.0)
            return np.sqrt(_var) if _func == "std" else _var

        def _agg_for_codes(_codes_arr, _ngroups, _func):
            """Full-length agg arrays (len _ngroups) per value col."""
            _codes_c = np.ascontiguousarray(_codes_arr)
            if _func == "median":
                _raws = _core.parallel_groupby_median(
                    _codes_c, int(_ngroups), [_masked_views[_c] for _c in _value_names]
                )
                return [np.frombuffer(_r, dtype=np.float64) for _r in _raws]
            _raw = _core.parallel_groupby(
                _codes_c, int(_ngroups), [_masked_views[_c] for _c in _value_names]
            )
            _out = []
            for _vi in range(len(_value_names)):
                _base = _vi * 5
                _out.append(_agg_from_stats(
                    np.frombuffer(_raw[_base], dtype=np.int64),
                    np.frombuffer(_raw[_base + 1], dtype=np.float64),
                    np.frombuffer(_raw[_base + 2], dtype=np.float64),
                    np.frombuffer(_raw[_base + 3], dtype=np.float64),
                    np.frombuffer(_raw[_base + 4], dtype=np.float64),
                    _func,
                ))
            return _out

        _cat_unobserved = any(
            isinstance(_df[_c].dtype, pd.CategoricalDtype)
            for _c in _idx_names + _col_names
        ) and not observed
        if is_table:
            _agg_arrays_by_func = []
            for _f in _aggfuncs:
                try:
                    _agg_full = _agg_for_codes(_group_codes, _n_groups_total, _f)
                except Exception:
                    return None
                if _cat_unobserved:
                    _present = np.arange(_n_groups_total)
                    _present_rows = (_present // _col_prod).astype(np.int32)
                    _present_cols = (_present % _col_prod).astype(np.int32)
                    _agg_arrays_by_func.append(
                        [np.ascontiguousarray(_a) for _a in _agg_full]
                    )
                else:
                    _agg_arrays_by_func.append(
                        [np.ascontiguousarray(_a[_present]) for _a in _agg_full]
                    )
        else:
            if len(_present) != len(_group_codes):
                return None
            _vals = _views_all[_value_names[0]][_mask]
            _agg_arrays_by_func = [
                [np.ascontiguousarray(_vals.astype(np.float64))]
            ]
            _present_rows = _row_combined[_mask].astype(np.int32)
            _present_cols = _col_combined[_mask].astype(np.int32)
            _present = _group_codes
        if margins:
            # pandas' margin aggregation diverges for present groups
            # whose values are all NaN (e.g. sum corner); delegate.
            for _c in _value_names:
                _mv = _masked_views[_c]
                if _mv.dtype.kind == "f":
                    _vc = np.bincount(
                        _group_codes[~np.isnan(_mv)],
                        minlength=_n_groups_total,
                    )
                    if bool((_vc[_present] == 0).any()):
                        return None
        _blocks_by_func = []
        for _agg_arrays in _agg_arrays_by_func:
            try:
                _raws, _dup = _core.parallel_unstack(
                    np.ascontiguousarray(_present_rows),
                    np.ascontiguousarray(_present_cols),
                    _agg_arrays,
                    int(_row_prod),
                    int(_col_prod),
                    0.0,
                    False,
                )
            except Exception:
                return None
            if _dup:
                return None
            _mats = []
            for _vi, _c in enumerate(_value_names):
                _mat = np.frombuffer(_raws[_vi], dtype=np.float64).reshape(_row_prod, _col_prod)
                if not is_table and len(_df) == _row_prod * _col_prod:
                    _orig = _views_all[_c]
                    if _orig.dtype.kind in "iu":
                        _mat = _mat.astype(_orig.dtype)
                _mats.append(_mat)
            _blocks_by_func.append(_mats)
        def _build_index(uniques_list, names, extra_any):
            if len(uniques_list) == 1:
                _idx = pd.Index(uniques_list[0], name=names[0])
                if extra_any:
                    _idx = _idx.append(pd.Index([np.nan], name=names[0]))
                return _idx
            _arrays = []
            for _ui, _u in enumerate(uniques_list):
                _arr = np.asarray(_u)
                _has_extra = (not dropna) and bool((_row_codes_list[_ui] < 0).any()) if uniques_list is _row_uniq_list else (not dropna) and bool((_col_codes_list[_ui] < 0).any())
                if _has_extra:
                    _arr = np.append(_arr, np.nan)
                _arrays.append(_arr)
            import itertools as _itertools

            return pd.MultiIndex.from_tuples(
                list(_itertools.product(*_arrays)), names=names
            )

        _row_index = _build_index(_row_uniq_list, list(_idx_names), _row_extra)
        _col_index_single = _build_index(_col_uniq_list, list(_col_names), _col_extra)
        _nr = _row_prod
        _nc = _col_prod
        _nr = _row_prod
        _nc = _col_prod

        def _append_margin_label(_idx):
            if isinstance(_idx, pd.MultiIndex):
                _tup = (margins_name,) + ("",) * (_idx.nlevels - 1)
                return _idx.append(
                    pd.MultiIndex.from_tuples([_tup], names=_idx.names)
                )
            return _idx.append(pd.Index([margins_name], name=_idx.name))

        _all_blocks = []
        for _fi, _f in enumerate(_aggfuncs if is_table else [aggfunc]):
            _blocks = _blocks_by_func[_fi]
            if margins:
                try:
                    _row_mask_codes = np.ascontiguousarray(_row_combined[_mask])
                    _col_mask_codes = np.ascontiguousarray(_col_combined[_mask])
                    _zeros = np.zeros(int(_mask.sum()), dtype=np.int64)
                    _marg_col = _agg_for_codes(_row_mask_codes, _row_prod, _f)
                    _marg_row = _agg_for_codes(_col_mask_codes, _col_prod, _f)
                    _corner = _agg_for_codes(_zeros, 1, _f)
                except Exception:
                    return None
                _row_presence = np.bincount(
                    _row_combined[_mask], minlength=_row_prod
                ) > 0
                _col_presence = np.bincount(
                    _col_combined[_mask], minlength=_col_prod
                ) > 0
                _ext_blocks = []
                for _vi in range(len(_value_names)):
                    _ext = np.empty((_nr + 1, _nc + 1), dtype=np.float64)
                    _ext[:_nr, :_nc] = _blocks[_vi]
                    _ext[:_nr, _nc] = np.where(_row_presence, _marg_col[_vi], np.nan)
                    _ext[_nr, :_nc] = np.where(_col_presence, _marg_row[_vi], np.nan)
                    _ext[_nr, _nc] = _corner[_vi][0] if int(_mask.sum()) > 0 else np.nan
                    _ext_blocks.append(_ext)
                _all_blocks.extend(_ext_blocks)
            else:
                _all_blocks.extend(_blocks)
        if margins:
            _row_index = _append_margin_label(_row_index)
            _col_index_single = _append_margin_label(_col_index_single)
        if _multi_agg:
            _levels = [list(_aggfuncs)]
            _names = [None]
            if len(_value_names) > 1 or _values_was_list:
                _levels.append(list(_value_names))
                _names.append(None)
            _levels.append(list(_col_index_single))
            _names += list(_col_index_single.names)
            _cols_mi = pd.MultiIndex.from_product(_levels, names=_names)
            _result = pd.DataFrame(
                np.hstack(_all_blocks), index=_row_index, columns=_cols_mi
            )
        elif len(_value_names) == 1:
            _result = pd.DataFrame(_all_blocks[0], index=_row_index, columns=_col_index_single)
        else:
            _cols_mi = pd.MultiIndex.from_product(
                [list(_value_names), list(_col_index_single)],
                names=[None] + list(_col_names),
            )
            _result = pd.DataFrame(
                np.hstack(_all_blocks), index=_row_index, columns=_cols_mi
            )
        if dropna and is_table:
            _result = _result.dropna(axis=0, how="all").dropna(axis=1, how="all")
        if fill_value is not None:
            _result = _result.fillna(fill_value)
        return _result

    def pivot(self, index=None, columns=None, values=None, **kwargs) -> "HybridFrame":
        if not kwargs and index is not None and columns is not None and values is not None:
            self._to_pandas()
            _native = self._try_native_pivot(
                index, columns, values, None, None, True, True, False
            )
            if _native is not None:
                self._df = _native
                self._rows_hint = len(_native)
                return self
        return self.reshape("pivot", index=index, columns=columns, values=values, **kwargs)

    def pivot_table(self, values=None, index=None, columns=None, aggfunc="mean", fill_value=None, margins: bool = False, dropna: bool = True, margins_name="All", observed=False, sort: bool = True, **kwargs) -> "HybridFrame":
        if not kwargs:
            self._to_pandas()
            _native = self._try_native_pivot(
                index, columns, values, aggfunc, fill_value, dropna, sort, True,
                margins=margins, margins_name=margins_name, observed=observed,
            )
            if _native is not None:
                self._df = _native
                self._rows_hint = len(_native)
                return self
        return self.reshape(
            "pivot_table", values=values, index=index, columns=columns,
            aggfunc=aggfunc, fill_value=fill_value, margins=margins,
            dropna=dropna, margins_name=margins_name, observed=observed,
            sort=sort, **kwargs,
        )

    def merge(self, other, on=None, how: str = "inner", left_on=None, right_on=None, **kwargs) -> "HybridFrame":
        """pandas-style merge. ``on`` and composed ``left_on``/
        ``right_on`` (temp-renamed keys) use the native/DuckDB join
        paths; other forms use the pandas route."""
        if left_on is not None or right_on is not None:
            if self._try_merge_left_on(other, left_on, right_on, how, kwargs):
                return self
            self._to_pandas()
            other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
            self._df = self._df.merge(
                other_df, left_on=left_on, right_on=right_on, how=how, **kwargs
            )
            return self
        if on is None:
            self._to_pandas()
            other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
            common = [c for c in self._df.columns if c in other_df.columns]
            self._df = self._df.merge(other_df, on=common, how=how, **kwargs)
            return self
        if kwargs:
            self._to_pandas()
            other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
            self._df = self._df.merge(other_df, on=on, how=how, **kwargs)
            return self
        return self.join(other, on=on, how=how)

    def _try_merge_left_on(self, other, left_on, right_on, how, kwargs) -> bool:
        """left_on/right_on merge composed from the native join:
        rename key pairs to shared temp names, join, rename back
        positionally. False -> pandas route."""
        if kwargs or left_on is None or right_on is None:
            return False
        if isinstance(other, pd.DataFrame):
            other = HybridFrame.from_pandas(other, copy=False)
        if not isinstance(other, HybridFrame):
            return False
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return False
        if other._engine is not Engine.PANDAS_DATAFRAME or other._df is None:
            return False
        try:
            _lk = [left_on] if isinstance(left_on, str) else list(left_on)
            _rk = [right_on] if isinstance(right_on, str) else list(right_on)
        except Exception:
            return False
        if (
            not _lk
            or len(_lk) != len(_rk)
            or len(set(_lk)) != len(_lk)
            or len(set(_rk)) != len(_rk)
        ):
            return False
        if any(_k not in self._df.columns for _k in _lk):
            return False
        if any(_k not in other._df.columns for _k in _rk):
            return False
        if list(_lk) == list(_rk):
            # pandas coalesces same-name keys (drops the right key);
            # the SQL-style join retains both - delegate.
            return False
        _how_norm = " ".join(str(how).upper().split())
        if _how_norm in ("OUTER", "FULL"):
            _how_norm = "FULL OUTER"
        if _how_norm not in ("INNER", "LEFT", "RIGHT", "FULL OUTER"):
            return False

        # pandas merge matches NaN keys; the SQL-style join does
        # not - delegate NaN-key merges to pandas for exactness.
        try:
            if any(
                bool(self._df[_a].isna().any()) or bool(other._df[_b].isna().any())
                for _a, _b in zip(_lk, _rk)
            ):
                return False
        except Exception:
            return False
        _lcols = list(self._df.columns)
        _rcols = list(other._df.columns)
        if len(set(_lcols)) != len(_lcols) or len(set(_rcols)) != len(_rcols):
            return False
        if set(_lcols) & set(_rcols):
            return False
        _temps = []
        for _i in range(len(_lk)):
            _t = f"__hf_mk{_i}"
            while _t in _lcols or _t in _rcols or _t in _temps:
                _t += "_"
            _temps.append(_t)
        _ldf = self._df.rename(columns=dict(zip(_lk, _temps)))
        _rdf = other._df.rename(columns=dict(zip(_rk, _temps)))
        try:
            _res = HybridFrame.from_pandas(_ldf, copy=False).join(
                HybridFrame.from_pandas(_rdf, copy=False), on=_temps, how=_how_norm,
                outer_sort=(_how_norm == "FULL OUTER"),
                _keep_both_keys=True,
            )
        except Exception:
            return False
        if _res._df is None:
            return False
        _cols = list(_res._df.columns)
        _seen = set()
        for _pos, _c in enumerate(_cols):
            if _c in _temps:
                _ti = _temps.index(_c)
                _cols[_pos] = _lk[_ti] if _c not in _seen else _rk[_ti]
                _seen.add(_c)
        _res._df.columns = _cols
        self._df = _res._df
        self._rows_hint = _res._rows_hint
        self._skip_next_estimate = False
        return True

    def _try_native_asof(self, right, on, by, direction, tolerance):
        """Native asof join via the Rust asof_indices kernel; returns a
        DataFrame or None (pandas merge_asof fallback, which also
        raises the proper errors for invalid inputs)."""
        if not HAS_RUST:
            return None
        left = self._df
        _by_cols = [] if by is None else ([by] if isinstance(by, str) else list(by))
        if on not in left.columns or on not in right.columns:
            return None
        if any(c not in left.columns or c not in right.columns for c in _by_cols):
            return None
        _lk = left[on]
        _rk = right[on]
        _dir_code = {"backward": 0, "forward": 1, "nearest": 2}[direction]
        _has_tol = tolerance is not None
        _tol_i = 0
        _tol_f = 0.0
        if _lk.dtype.kind == "M" or _rk.dtype.kind == "M":
            if _lk.dtype.kind != "M" or _rk.dtype.kind != "M":
                return None
            if str(getattr(_lk.dtype, "tz", None)) != str(getattr(_rk.dtype, "tz", None)):
                return None
            try:
                _lp = _lk.to_numpy(dtype="datetime64[ns]").view("int64")
                _rp = _rk.to_numpy(dtype="datetime64[ns]").view("int64")
            except Exception:
                return None
            _nat = np.iinfo(np.int64).min
            if bool((_lp == _nat).any()) or bool((_rp == _nat).any()):
                return None
            if _has_tol:
                try:
                    _tol_i = int(pd.to_timedelta(tolerance).value)
                except Exception:
                    return None
                if _tol_i < 0:
                    return None
            _probe = np.ascontiguousarray(_lp)
            _byarr = np.ascontiguousarray(_rp)
        elif _lk.dtype.kind in "fiu" and _rk.dtype.kind in "fiu":
            if bool(_lk.isna().any()) or bool(_rk.isna().any()):
                return None
            if (_lk.dtype.kind == "f") != (_rk.dtype.kind == "f"):
                return None
            if _lk.dtype.kind == "f":
                _probe = np.ascontiguousarray(_lk.to_numpy(dtype=np.float64))
                _byarr = np.ascontiguousarray(_rk.to_numpy(dtype=np.float64))
                if _has_tol:
                    if isinstance(tolerance, pd.Timedelta):
                        return None
                    try:
                        _tol_f = float(tolerance)
                    except Exception:
                        return None
            else:
                _probe = np.ascontiguousarray(_lk.to_numpy(dtype=np.int64))
                _byarr = np.ascontiguousarray(_rk.to_numpy(dtype=np.int64))
                if _has_tol:
                    if isinstance(tolerance, pd.Timedelta):
                        return None
                    try:
                        _tol_i = int(tolerance)
                    except Exception:
                        return None
                    if _tol_i < 0:
                        return None
        else:
            return None

        def _sorted_ok(_codes, _keys):
            if len(_keys) < 2:
                return True
            _kdiff = np.diff(_keys.astype(np.float64)) if _keys.dtype.kind == "f" else np.diff(_keys)
            if len(_codes):
                if bool((np.diff(_codes.astype(np.int64)) < 0).any()):
                    return False
                _same = np.diff(_codes) == 0
                return not bool((_kdiff[_same] < 0).any())
            return not bool((_kdiff < 0).any())

        if _by_cols:
            if len(_by_cols) == 1:
                _combined = pd.concat(
                    [left[_by_cols[0]], right[_by_cols[0]]], ignore_index=True
                )
                _codes, _ = pd.factorize(_combined, sort=True)
            else:
                _combined = pd.concat(
                    [left[_by_cols], right[_by_cols]], ignore_index=True
                )
                _codes, _ = pd.factorize(
                    pd.MultiIndex.from_frame(_combined), sort=True
                )
            _lc = _codes[: len(left)].astype(np.int32)
            _rc = _codes[len(left) :].astype(np.int32)
            if not _sorted_ok(_lc, _probe) or not _sorted_ok(_rc, _byarr):
                return None
        else:
            _lc = np.empty(0, dtype=np.int32)
            _rc = np.empty(0, dtype=np.int32)
            if not _sorted_ok(_lc, _probe) or not _sorted_ok(_rc, _byarr):
                return None
        try:
            _raw = _core.asof_indices(
                _probe, _byarr, np.ascontiguousarray(_lc), np.ascontiguousarray(_rc),
                _dir_code, _has_tol, _tol_i, _tol_f,
            )
        except Exception:
            return None
        _idx = np.frombuffer(_raw, dtype=np.int64)
        _right_cols = [c for c in right.columns if c != on and c not in _by_cols]
        _left_part = left.copy()
        _right_part = right[_right_cols]
        _overlap = [c for c in _right_cols if c in left.columns]
        if _overlap:
            _left_part = _left_part.rename(
                columns={c: f"{c}_x" for c in _overlap}
            )
            _right_part = _right_part.rename(
                columns={c: f"{c}_y" for c in _overlap}
            )
        if bool((_idx < 0).any()) and HAS_PYARROW:
            import pyarrow.compute as _pc

            _rt = pa.Table.from_pandas(_right_part, preserve_index=False)
            _unmatched = _idx < 0
            _clipped = np.where(_unmatched, 0, _idx)
            if len(_rt) == 0:
                _taken = _right_part.iloc[0:0].copy()
                _taken = pd.concat(
                    [_left_part.reset_index(drop=True), _taken.reset_index(drop=True)],
                    axis=1,
                )
                return _taken
            _taken_t = _rt.take(pa.array(_clipped, type=pa.int64()))
            _cols = [
                _pc.if_else(pa.array(_unmatched), pa.scalar(None, type=_c.type), _c)
                for _c in _taken_t.columns
            ]
            _taken = pa.Table.from_arrays(
                _cols, names=_right_part.columns.tolist()
            ).to_pandas(types_mapper=_arrow_dtype_for)
        else:
            _taken = _right_part.take(np.where(_idx < 0, 0, _idx)).reset_index(drop=True)
            if bool((_idx < 0).any()):
                _taken = _taken.mask(pd.Series(_idx < 0))
        return pd.concat(
            [_left_part.reset_index(drop=True), _taken.reset_index(drop=True)], axis=1
        )

    def merge_asof(self, other, on, by=None, direction: str = "backward", tolerance=None, **kwargs) -> "HybridFrame":
        """pandas merge_asof (new frame): nearest-key join on sorted
        keys via the Rust asof kernel, pandas route otherwise."""
        self._to_pandas()
        _right = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
        if not kwargs and direction in ("backward", "forward", "nearest"):
            _res = self._try_native_asof(_right, on, by, direction, tolerance)
            if _res is not None:
                return HybridFrame.from_pandas(_res, copy=False)
        _result = pd.merge_asof(
            self._df, _right, on=on, by=by, direction=direction,
            tolerance=tolerance, **kwargs,
        )
        return HybridFrame.from_pandas(_result, copy=False)

    def asof(self, where, by=None):
        """pandas DataFrame.asof (scalar where): nearest row at or
        before where on a monotonic DatetimeIndex via the Rust
        kernel; other forms delegate to pandas."""
        self._to_pandas()
        if by is None and isinstance(self._df.index, pd.DatetimeIndex):
            try:
                _mono = bool(self._df.index.is_monotonic_increasing)
            except Exception:
                _mono = False
            if _mono and not isinstance(where, (slice, tuple, list)):
                try:
                    _w_ns = int(pd.Timestamp(where).value)
                    _idx_ns = np.ascontiguousarray(
                        self._df.index.to_numpy(dtype="datetime64[ns]").view("int64")
                    )
                    _raw = _core.asof_indices(
                        np.array([_w_ns], dtype=np.int64), _idx_ns,
                        np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32),
                        0, False, 0, 0.0,
                    )
                    _i = int(np.frombuffer(_raw, dtype=np.int64)[0])
                except Exception:
                    _i = -2
                if _i >= 0:
                    return self._df.iloc[_i]
                if _i == -1:
                    return pd.Series(np.nan, index=self._df.columns)
        _result = self._df.asof(where, by=by)
        if isinstance(_result, pd.DataFrame):
            return HybridFrame.from_pandas(_result, copy=False)
        return _result

    def items(self):
        self._to_pandas()
        return self._df.items()

    def iterrows(self):
        self._to_pandas()
        return self._df.iterrows()

    def itertuples(self, *args, **kwargs):
        self._to_pandas()
        return self._df.itertuples(*args, **kwargs)

    def set_flags(self, allows_duplicate_labels=None) -> "HybridFrame":
        # pandas semantics: returns a new frame with flags set.
        self._to_pandas()
        _new = self._df.set_flags(allows_duplicate_labels=allows_duplicate_labels)
        return HybridFrame.from_pandas(_new, copy=False)

    def first(self, period=None, axis: int = 0) -> "HybridFrame":
        # pandas first() is deprecated; semantics: rows with
        # index < first_index + period (all rows when period is None).
        if axis not in (0, "index"):
            raise HybridFrameError("first axis=1 unsupported")
        self._to_pandas()
        if period is None or len(self._df) == 0:
            return HybridFrame.from_pandas(self._df.copy(), copy=False)
        if not isinstance(self._df.index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
            return HybridFrame.from_pandas(self._df.first(period), copy=False)
        _off = pd.tseries.frequencies.to_offset(period)
        _mask = self._df.index < (self._df.index[0] + _off)
        return HybridFrame.from_pandas(self._df.loc[_mask], copy=False)

    def last(self, period=None, axis: int = 0) -> "HybridFrame":
        # pandas last() is deprecated; semantics: rows with
        # index > last_index - period (all rows when period is None).
        if axis not in (0, "index"):
            raise HybridFrameError("last axis=1 unsupported")
        self._to_pandas()
        if period is None or len(self._df) == 0:
            return HybridFrame.from_pandas(self._df.copy(), copy=False)
        if not isinstance(self._df.index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
            return HybridFrame.from_pandas(self._df.last(period), copy=False)
        _off = pd.tseries.frequencies.to_offset(period)
        _mask = self._df.index > (self._df.index[-1] - _off)
        return HybridFrame.from_pandas(self._df.loc[_mask], copy=False)

    def transform(self, func, axis=0, *args, **kwargs) -> "HybridFrame":
        # pandas semantics: returns a new frame.
        self._to_pandas()
        _result = self._df.transform(func, axis=axis, *args, **kwargs)
        return HybridFrame.from_pandas(_result, copy=False)

    def rdiv(self, other, fill_value=None) -> "HybridFrame":
        if fill_value is not None:
            self._to_pandas()
            _odf = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
            self._df = self._df.rdiv(_odf, fill_value=fill_value)
            return self
        return self._binary_op(other, "truediv", reflected=True)

    def apply(self, func, axis: int = 0) -> "HybridFrame":
        """Apply a function (axis=1 delegates to apply_row_logic)."""
        if axis == 1:
            return self.apply_row_logic(func)
        self._to_pandas()
        result = self._df.apply(func, axis=axis)
        if isinstance(result, pd.DataFrame):
            self._df = result
        elif isinstance(result, pd.Series):
            self._df[result.name if result.name is not None else "apply_result"] = result
        else:
            self._df["apply_result"] = result
        return self

    def map(self, func) -> "HybridFrame":
        """Element-wise map (pandas DataFrame.map semantics)."""
        self._to_pandas()
        self._df = self._df.map(func)
        return self

    def applymap(self, func) -> "HybridFrame":
        return self.map(func)

    def pipe(self, func, *args, **kwargs):
        """Apply func(self, *args, **kwargs) and return its result."""
        return func(self, *args, **kwargs)

    def query(self, expr, **kwargs) -> "HybridFrame":
        """pandas query syntax (distinct from filter()'s SQL condition)."""
        self._to_pandas()
        self._df = self._df.query(expr, **kwargs)
        return self

    def eval(self, expr, **kwargs):
        """pandas eval. Assignment form mutates and returns self;
        expression form returns the evaluated Series/scalar."""
        self._to_pandas()
        result = self._df.eval(expr, **kwargs)
        if isinstance(result, pd.DataFrame):
            self._df = result
            return self
        if isinstance(result, pd.Series) and "=" in expr:
            target = expr.split("=")[0].strip()
            if target.isidentifier():
                self._df[target] = result
                return self
        return result

    def nlargest(self, n: int, column) -> "HybridFrame":
        """First n rows by descending column (new frame)."""
        hf = self.copy()
        hf.sort_values(column, ascending=False)
        hf.limit(n)
        return hf

    def nsmallest(self, n: int, column) -> "HybridFrame":
        """First n rows by ascending column (new frame)."""
        hf = self.copy()
        hf.sort_values(column, ascending=True)
        hf.limit(n)
        return hf

    def cut(self, column, bins, labels=None, right: bool = True, include_lowest: bool = False, precision: int = 3) -> pd.Series:
        """Bin values of a column (pandas cut semantics)."""
        _native = self._try_native_cut(column, bins, labels, right, include_lowest, precision)
        if _native is not None:
            return _native
        return pd.cut(
            self.to_pandas(copy=False)[column], bins=bins, labels=labels,
            right=right, include_lowest=include_lowest, precision=precision,
        )

    def _try_native_cut(self, column, bins, labels, right, include_lowest, precision=3):
        """Rust searchsorted cut codes; None -> pandas route."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return None
        _df = self.to_pandas(copy=False)
        if column not in _df.columns:
            return None
        _s = _df[column]
        try:
            _v = _numeric_numpy_view(_s)
        except Exception:
            return None
        if not isinstance(_v, np.ndarray) or _v.dtype.kind not in "iuf":
            return None
        if len(_v) < type(self)._PARALLEL_MIN_ELEMENTS:
            return None
        _cat_edges_index = None
        # Resolve bin edges (pandas _nbins_to_bins logic for int bins).
        if isinstance(bins, (int, np.integer)) and not isinstance(bins, bool):
            if int(bins) < 1:
                return None
            _fvals = _v[~np.isnan(_v)] if _v.dtype.kind == "f" else _v
            if len(_fvals) == 0:
                return None
            _mn = float(np.min(_fvals))
            _mx = float(np.max(_fvals))
            if not (np.isfinite(_mn) and np.isfinite(_mx)):
                return None
            if _mn == _mx:
                _mn -= 0.001 * abs(_mn) if _mn != 0 else 0.001
                _mx += 0.001 * abs(_mx) if _mx != 0 else 0.001
                _edges = np.linspace(_mn, _mx, int(bins) + 1, endpoint=True)
            else:
                _edges = np.linspace(_mn, _mx, int(bins) + 1, endpoint=True)
                _adj = (_mx - _mn) * 0.001
                if right:
                    _edges[0] -= _adj
                else:
                    _edges[-1] += _adj
        else:
            try:
                _edges = np.asarray(bins, dtype=np.float64)
            except Exception:
                return None
            if _edges.ndim != 1 or len(_edges) < 2 or bool((np.diff(_edges) <= 0).any()):
                return None
            try:
                _cat_edges_index = pd.Index(bins)
            except Exception:
                _cat_edges_index = pd.Index(_edges)
        _edges = np.ascontiguousarray(_edges, dtype=np.float64)
        try:
            _raw = _core.parallel_cut_codes(
                _v, _edges.tolist(), bool(right), bool(include_lowest)
            )
        except Exception:
            return None
        _codes = np.frombuffer(_raw, dtype=np.int64)
        if labels is False:
            return np.where(_codes < 0, np.nan, _codes.astype(np.float64))
        if labels is None:
            try:
                from pandas.core.reshape.tile import _format_labels

                _cats = _format_labels(
                    _cat_edges_index if _cat_edges_index is not None else pd.Index(_edges),
                    precision, right=right, include_lowest=include_lowest,
                )
            except Exception:
                _cats = pd.IntervalIndex.from_arrays(
                    _edges[:-1], _edges[1:], closed=("right" if right else "left")
                )
        else:
            try:
                _cats = pd.Index(labels)
            except Exception:
                return None
            if len(_cats) != len(_edges) - 1:
                return None
        _cat = pd.Categorical.from_codes(_codes, categories=_cats, ordered=True)
        return pd.Series(_cat, index=_s.index, name=_s.name)

    def dot(self, other):
        """Matrix multiplication (pandas route)."""
        _native = self._try_native_dot(other)
        if _native is not None:
            return _native
        other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
        return self.to_pandas(copy=False).dot(other_df)

    # -- time-series / window ops missing from the core set --
    def _kernel_views(self, cols, kinds="fiu"):
        views = {}
        for c in cols:
            try:
                v = _numeric_numpy_view(self._df[c])
            except Exception:
                continue
            if isinstance(v, np.ndarray) and v.dtype.kind in kinds:
                views[c] = v
        return views

    def _try_kernel_ewm(self, num_cols, span, halflife, alpha, adjust, min_periods, mode, bias, ignore_na=False) -> set:
        """Native EWM kernel (both adjust modes, pandas semantics)."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return set()
        _given = [x is not None for x in (span, halflife, alpha)]
        if sum(_given) != 1:
            return set()
        try:
            if alpha is not None:
                _alpha = float(alpha)
            elif span is not None:
                _alpha = 2.0 / (float(span) + 1.0)
            else:
                import math as _math

                _alpha = 1.0 - _math.exp(-_math.log(2.0) / float(halflife))
        except Exception:
            return set()
        if not (0.0 < _alpha <= 1.0):
            return set()
        views = self._kernel_views(num_cols)
        total = sum(len(v) for v in views.values())
        if not views or total < type(self)._PARALLEL_MIN_ELEMENTS:
            return set()
        try:
            raw_list, _tags = _core.parallel_ewm(
                list(views.values()),
                _alpha,
                int(min_periods),
                int(mode),
                bool(bias),
                bool(adjust),
                bool(ignore_na),
            )
        except Exception:
            return set()
        handled = set()
        for c, raw in zip(views.keys(), raw_list):
            self._df[c] = np.frombuffer(raw, dtype=np.float64)
            handled.add(c)
        return handled

    def _times_ns_or_none(self, times):
        """Validate pandas-style times (Series/DatetimeIndex/datetime64
        ndarray, length-matched) and return int64 ns, or None."""
        try:
            if isinstance(times, pd.Series):
                if times.dtype.kind != "M":
                    return None
                _arr = times.to_numpy(dtype="datetime64[ns]")
            elif isinstance(times, pd.DatetimeIndex):
                _arr = times.to_numpy(dtype="datetime64[ns]")
            elif isinstance(times, np.ndarray) and times.dtype.kind == "M":
                _arr = times.astype("datetime64[ns]", copy=False)
            else:
                return None
        except Exception:
            return None
        if len(_arr) != len(self._df):
            return None
        return np.ascontiguousarray(_arr.view("int64"))

    def _try_kernel_ewm_times(self, num_cols, span, halflife, alpha, adjust, min_periods, ignore_na, times) -> set:
        """Native irregular-spacing EWM mean (adjust=True, halflife
        timedelta). Anything outside the validated subset returns
        set() so the pandas route raises the proper error."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1 or not adjust:
            return set()
        if halflife is None or isinstance(
            halflife, (bool, int, float, np.integer, np.floating)
        ):
            return set()
        if alpha is not None and span is not None:
            return set()
        try:
            _hl = pd.to_timedelta(halflife)
        except Exception:
            return set()
        if _hl <= pd.Timedelta(0):
            return set()
        if alpha is not None:
            try:
                _a = float(alpha)
            except Exception:
                return set()
            if not (0.0 <= _a <= 1.0):
                return set()
            _base = 1.0 - _a
        elif span is not None:
            try:
                _sp = float(span)
            except Exception:
                return set()
            if not (_sp >= 1.0):
                return set()
            _base = 1.0 - 2.0 / (_sp + 1.0)
        else:
            _base = 0.5
        _times_ns = self._times_ns_or_none(times)
        if _times_ns is None:
            return set()
        views = self._kernel_views(num_cols)
        total = sum(len(v) for v in views.values())
        if not views or total < type(self)._PARALLEL_MIN_ELEMENTS:
            return set()
        try:
            raw_list, _tags = _core.parallel_ewm_times(
                list(views.values()),
                _times_ns,
                float(_base),
                float(_hl.value),
                int(min_periods),
                bool(ignore_na),
            )
        except Exception:
            return set()
        handled = set()
        for c, raw in zip(views.keys(), raw_list):
            self._df[c] = np.frombuffer(raw, dtype=np.float64)
            handled.add(c)
        return handled

    def _try_kernel_ewm_var_times(self, num_cols, span, halflife, alpha, adjust, min_periods, mode, bias, ignore_na, times) -> set:
        """Native EWM var/std with times=: pandas ignores times for
        var/std (alpha from alpha/span/com if given, else exactly 0.5
        for a timedelta halflife). Times/halflife are still validated
        here so invalid inputs fall back to pandas' proper errors."""
        if not HAS_RUST or not adjust:
            return set()
        if halflife is None or isinstance(
            halflife, (bool, int, float, np.integer, np.floating)
        ):
            return set()
        if alpha is not None and span is not None:
            return set()
        try:
            pd.to_timedelta(halflife)
        except Exception:
            return set()
        if alpha is not None:
            try:
                _alpha = float(alpha)
            except Exception:
                return set()
        elif span is not None:
            try:
                _alpha = 2.0 / (float(span) + 1.0)
            except Exception:
                return set()
        else:
            _alpha = 0.5
        if self._times_ns_or_none(times) is None:
            return set()
        return self._try_kernel_ewm(
            num_cols, None, None, _alpha, True, min_periods, mode, bias, ignore_na
        )

    def _try_kernel_expanding(self, num_cols, min_periods, mode, float_only=False) -> set:
        """Native expanding kernel via prefix scans."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return set()
        views = self._kernel_views(num_cols, kinds="f" if float_only else "fiu")
        total = sum(len(v) for v in views.values())
        if not views or total < type(self)._PARALLEL_SCAN_MIN_ELEMENTS:
            return set()
        try:
            raw_list, _tags = _core.parallel_expanding(
                list(views.values()), int(min_periods), int(mode)
            )
        except Exception:
            return set()
        handled = set()
        for c, raw in zip(views.keys(), raw_list):
            self._df[c] = np.frombuffer(raw, dtype=np.float64)
            handled.add(c)
        return handled

    def ewm_mean(self, span=None, halflife=None, alpha=None, adjust=True, min_periods: int = 0, ignore_na: bool = False, times=None) -> "HybridFrame":
        """Exponentially weighted mean of numeric columns (pandas semantics)."""
        self._to_pandas()
        num_cols = self._get_numeric_columns()
        if times is None:
            _handled = self._try_kernel_ewm(num_cols, span, halflife, alpha, adjust, min_periods, 0, False, ignore_na)
        else:
            _handled = self._try_kernel_ewm_times(num_cols, span, halflife, alpha, adjust, min_periods, ignore_na, times)
        _rem = [c for c in num_cols if c not in _handled]
        if _rem:
            self._df[_rem] = self._df[_rem].ewm(
                span=span, halflife=halflife, alpha=alpha, adjust=adjust, min_periods=min_periods, ignore_na=ignore_na, times=times
            ).mean()
        return self

    def ewm_std(self, span=None, halflife=None, alpha=None, adjust=True, min_periods: int = 0, bias: bool = False, ignore_na: bool = False, times=None) -> "HybridFrame":
        """Exponentially weighted std of numeric columns (pandas semantics)."""
        self._to_pandas()
        num_cols = self._get_numeric_columns()
        if times is None:
            _handled = self._try_kernel_ewm(num_cols, span, halflife, alpha, adjust, min_periods, 2, bias, ignore_na)
        else:
            _handled = self._try_kernel_ewm_var_times(num_cols, span, halflife, alpha, adjust, min_periods, 2, bias, ignore_na, times)
        _rem = [c for c in num_cols if c not in _handled]
        if _rem:
            self._df[_rem] = self._df[_rem].ewm(
                span=span, halflife=halflife, alpha=alpha, adjust=adjust, min_periods=min_periods, ignore_na=ignore_na, times=times
            ).std(bias=bias)
        return self

    def ewm_var(self, span=None, halflife=None, alpha=None, adjust=True, min_periods: int = 0, bias: bool = False, ignore_na: bool = False, times=None) -> "HybridFrame":
        """Exponentially weighted variance (pandas semantics)."""
        self._to_pandas()
        num_cols = self._get_numeric_columns()
        if times is None:
            _handled = self._try_kernel_ewm(num_cols, span, halflife, alpha, adjust, min_periods, 1, bias, ignore_na)
        else:
            _handled = self._try_kernel_ewm_var_times(num_cols, span, halflife, alpha, adjust, min_periods, 1, bias, ignore_na, times)
        _rem = [c for c in num_cols if c not in _handled]
        if _rem:
            self._df[_rem] = self._df[_rem].ewm(
                span=span, halflife=halflife, alpha=alpha, adjust=adjust, min_periods=min_periods, ignore_na=ignore_na, times=times
            ).var(bias=bias)
        return self

    def _try_kernel_expanding_ext(self, num_cols, min_periods, agg_name) -> set:
        """Native expanding min/max/count/median via rolling extents
        (left=n, right=0) on the Rust rolling3 kernel."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return set()
        views = self._kernel_views(num_cols)
        total = sum(len(v) for v in views.values())
        if not views or total < type(self)._PARALLEL_SCAN_MIN_ELEMENTS:
            return set()
        _mode = {"min": 3, "max": 4, "count": 5, "median": 7}[agg_name]
        try:
            raw_list, _tags = _core.parallel_rolling3(
                list(views.values()), len(self._df), 0, int(min_periods), _mode, 1.0
            )
        except Exception:
            return set()
        handled = set()
        for c, raw in zip(views.keys(), raw_list):
            self._df[c] = np.frombuffer(raw, dtype=np.float64)
            handled.add(c)
        return handled

    def expanding_mean(self, min_periods: int = 1) -> "HybridFrame":
        """Expanding mean of numeric columns (pandas semantics)."""
        self._to_pandas()
        num_cols = self._get_numeric_columns()
        _handled = self._try_kernel_expanding(num_cols, min_periods, 0)
        _rem = [c for c in num_cols if c not in _handled]
        if _rem:
            self._df[_rem] = self._df[_rem].expanding(min_periods=min_periods).mean()
        return self

    def expanding_sum(self, min_periods: int = 1) -> "HybridFrame":
        """Expanding sum of numeric columns (pandas semantics)."""
        self._to_pandas()
        num_cols = self._get_numeric_columns()
        _handled = self._try_kernel_expanding(num_cols, min_periods, 1, float_only=True)
        _rem = [c for c in num_cols if c not in _handled]
        if _rem:
            self._df[_rem] = self._df[_rem].expanding(min_periods=min_periods).sum()
        return self

    def expanding_std(self, min_periods: int = 1, ddof: int = 1) -> "HybridFrame":
        """Expanding std of numeric columns (pandas semantics)."""
        self._to_pandas()
        num_cols = self._get_numeric_columns()
        _handled = self._try_kernel_expanding(num_cols, min_periods, 2) if ddof == 1 else set()
        _rem = [c for c in num_cols if c not in _handled]
        if _rem:
            self._df[_rem] = self._df[_rem].expanding(min_periods=min_periods).std(ddof=ddof)
        return self

    def _try_kernel_interpolate(self, num_cols, limit, direction_code, area_code) -> set:
        """Native linear interpolation (float columns; int columns have
        no NaNs in numpy-backed storage and stay on the pandas route
        so their dtype is preserved)."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return set()
        views = self._kernel_views(num_cols, kinds="f")
        total = sum(len(v) for v in views.values())
        if not views or total < type(self)._PARALLEL_MIN_ELEMENTS:
            return set()
        try:
            raw_list, _tags = _core.parallel_interpolate(
                list(views.values()), int(limit), int(direction_code), int(area_code)
            )
        except Exception:
            return set()
        handled = set()
        for c, raw in zip(views.keys(), raw_list):
            self._df[c] = np.frombuffer(raw, dtype=np.float64)
            handled.add(c)
        return handled

    def interpolate(self, method: str = "linear", limit=None, limit_direction: str = "forward", limit_area=None, **kwargs) -> "HybridFrame":
        """Interpolate missing values in numeric columns (pandas semantics)."""
        self._to_pandas()
        num_cols = self._get_numeric_columns()
        if not num_cols:
            return self
        _native_ok = (
            method == "linear"
            and not kwargs
            and limit_direction in ("forward", "backward", "both")
            and limit_area in (None, "inside", "outside")
            and (limit is None or (isinstance(limit, int) and not isinstance(limit, bool) and limit >= 1))
        )
        _handled = set()
        if _native_ok:
            _dcode = {"forward": 0, "backward": 1, "both": 2}[limit_direction]
            _acode = {None: 0, "inside": 1, "outside": 2}[limit_area]
            _handled = self._try_kernel_interpolate(
                num_cols, -1 if limit is None else int(limit), _dcode, _acode
            )
        _rem = [c for c in num_cols if c not in _handled]
        if _rem:
            self._df[_rem] = self._df[_rem].interpolate(
                method=method, limit=limit, limit_direction=limit_direction,
                limit_area=limit_area, **kwargs,
            )
        return self

    # -- resample / time-indexed (pandas route; new frames returned) --
    def expanding_var(self, min_periods: int = 1, ddof: int = 1) -> "HybridFrame":
        """Expanding variance of numeric columns (pandas semantics)."""
        self._to_pandas()
        num_cols = self._get_numeric_columns()
        _handled = self._try_kernel_expanding(num_cols, min_periods, 3) if ddof == 1 else set()
        _rem = [c for c in num_cols if c not in _handled]
        if _rem:
            self._df[_rem] = self._df[_rem].expanding(min_periods=min_periods).var(ddof=ddof)
        return self

    @staticmethod
    def _var_origin_offset_valid(origin, offset) -> bool:
        # pandas validates origin/offset in the resample
        # constructor even for variable frequencies (where they
        # are otherwise ignored). Mirror the validation; invalid
        # values delegate so pandas raises its exact errors.
        if origin is not None:
            if isinstance(origin, str):
                if origin not in ("epoch", "start", "start_day", "end", "end_day"):
                    return False
            else:
                try:
                    pd.Timestamp(origin)
                except Exception:
                    return False
        if offset is not None:
            try:
                pd.Timedelta(offset)
            except Exception:
                return False
        return True

    def _try_native_resample_var(self, rule, on, agg_name, label=None, closed=None, origin=None, offset=None):
        """Variable-width resample (ME/QE/YE/MS/QS/YS/M/Q/Y/A families) via
        pandas Period boundaries + Rust resample_agg_var. Multipliers and
        W rules fall back to the pandas route."""
        if not HAS_RUST or self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return None
        if len(self._df) == 0:
            return None
        _wm = re.fullmatch(r"(\d*)W(?:-([A-Z]{3}))?", str(rule).strip())
        if _wm:
            return self._try_native_resample_weekly(rule, on, agg_name, _wm, label=label, closed=closed, origin=origin, offset=offset)
        _m = re.fullmatch(r"(\d*)(ME|QE|YE|MS|QS|YS|M|Q|Y|A)", str(rule).strip())
        if not _m or _m.group(1):
            return None
        _pfreq = {"ME": "M", "MS": "M", "QE": "Q", "QS": "Q", "YE": "Y", "YS": "Y", "A": "Y"}.get(
            _m.group(2), _m.group(2)
        )
        _end_label = _m.group(2) in ("ME", "QE", "YE", "M", "Q", "Y", "A")
        if not self._var_origin_offset_valid(origin, offset):
            return None
        _def_lc = "right" if _end_label else "left"
        _label = _def_lc if label is None else label
        _closed = _def_lc if closed is None else closed
        if _label not in ("left", "right") or _closed not in ("left", "right"):
            return None
        if on is not None:
            if on not in self._df.columns:
                return None
            tseries = self._df[on]
        else:
            if getattr(self._df.index.dtype, "kind", None) != "M":
                return None
            tseries = pd.Series(self._df.index)
        if tseries.dtype.kind != "M":
            return None
        try:
            times = np.ascontiguousarray(
                tseries.to_numpy(dtype="datetime64[ns]").view("int64")
            )
        except Exception:
            return None
        if len(times) > 1 and bool((np.diff(times) < 0).any()):
            return None
        try:
            _per_first = pd.Period(tseries.iloc[0], freq=_pfreq)
            _per_last = pd.Period(tseries.iloc[-1], freq=_pfreq)
            _n = _per_last.ordinal - _per_first.ordinal + 1
            if _n < 1 or _n > 10_000_000:
                return None
            _pidx = pd.period_range(start=_per_first - 1, periods=_n + 3, freq=_pfreq)
        except Exception:
            return None
        _starts_all = _pidx.start_time.to_numpy(dtype="datetime64[ns]").view("int64")
        _day_ns = 86400 * 10**9
        _times_k = times
        if _end_label:
            if _closed == "right":
                starts = np.ascontiguousarray(_starts_all[1:_n + 2])
                _ends = _pidx.end_time.normalize().to_numpy(dtype="datetime64[ns]").view("int64")
                _lab = _ends[1:_n + 1] if _label == "right" else _ends[0:_n]
                labels_ns = _lab.view("datetime64[ns]")
            else:
                _edges_all = _starts_all[1:] - _day_ns
                _b_first = int(np.searchsorted(_edges_all, int(times[0]), side="right")) - 1
                _b_last = int(np.searchsorted(_edges_all, int(times[-1]), side="right")) - 1
                if _b_first < 0 or _b_last < _b_first or _b_last + 2 > len(_edges_all):
                    return None
                starts = np.ascontiguousarray(_edges_all[_b_first:_b_last + 2])
                _lab = (
                    _edges_all[_b_first:_b_last + 1]
                    if _label == "left"
                    else _edges_all[_b_first + 1:_b_last + 2]
                )
                labels_ns = _lab.view("datetime64[ns]")
        else:
            if _closed == "right":
                # Right-closed bins (S_P, S_{P+1}] assigned via
                # t-1ns. Bin range spans the calendar period of
                # (first_ts - 1day) through that of last_ts.
                if bool((times == np.int64(-2**63)).any()):
                    return None
                _times_k = np.ascontiguousarray(times - 1)
                _b_first = int(np.searchsorted(_starts_all, int(times[0]) - _day_ns, side="right")) - 1
                _b_last = int(np.searchsorted(_starts_all, int(times[-1]), side="right")) - 1
                if _b_first < 0 or _b_last < _b_first or _b_last + 2 > len(_starts_all):
                    return None
                starts = np.ascontiguousarray(_starts_all[_b_first:_b_last + 2])
                _lab = (
                    _starts_all[_b_first:_b_last + 1]
                    if _label == "left"
                    else _starts_all[_b_first + 1:_b_last + 2]
                )
                labels_ns = _lab.view("datetime64[ns]")
            else:
                _b_first = int(np.searchsorted(_starts_all, int(_times_k[0]), side="right")) - 1
                _b_last = int(np.searchsorted(_starts_all, int(_times_k[-1]), side="right")) - 1
                if _b_first < 0 or _b_last < _b_first or _b_last + 2 > len(_starts_all):
                    return None
                starts = np.ascontiguousarray(_starts_all[_b_first:_b_last + 2])
                _lab = (
                    _starts_all[_b_first:_b_last + 1]
                    if _label == "left"
                    else _starts_all[_b_first + 1:_b_last + 2]
                )
                labels_ns = _lab.view("datetime64[ns]")
        num_cols = [c for c in self._get_numeric_columns() if c != on]
        views = {}
        for c in num_cols:
            try:
                v = _numeric_numpy_view(self._df[c])
            except Exception:
                continue
            if isinstance(v, np.ndarray) and v.dtype.kind in "fiu" and v.dtype.itemsize < 8 or (
                isinstance(v, np.ndarray) and v.dtype.kind in "fi"
            ):
                views[c] = v
        if not views:
            return None
        _mode = {"sum": 0, "mean": 1, "std": 2, "min": 3, "max": 4, "count": 5, "median": 6, "first": 7, "last": 8}[agg_name]
        try:
            col_bytes, tags = _core.resample_agg_var(
                _times_k, starts, list(views.values()), _mode
            )
        except Exception:
            return None
        data = {}
        for c, raw, tag in zip(views.keys(), col_bytes, tags):
            arr = np.frombuffer(raw, dtype=_KERNEL_DTYPE_TAGS[tag])
            if _mode in (0, 3, 4, 7, 8) and self._df[c].dtype.kind in "iu" and tag == "f64":
                try:
                    arr = arr.astype(self._df[c].dtype)
                except Exception:
                    pass
            data[c] = arr
        result = pd.DataFrame(data)
        result.index = pd.DatetimeIndex(labels_ns, name=on)
        return HybridFrame.from_pandas(result.reset_index(), copy=False)

    def _try_native_resample_weekly(self, rule, on, agg_name, _wm, label=None, closed=None, origin=None, offset=None):
        """Weekly resample (W/W-SUN/W-MON/... with optional multiplier)
        via Rust resample_agg_var over +1ns-shifted right-edge bounds
        (pandas weeks are right-closed, labeled by the right edge)."""
        if not HAS_RUST or self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return None
        _mult = int(_wm.group(1)) if _wm.group(1) else 1
        if _mult < 1:
            return None
        if not self._var_origin_offset_valid(origin, offset):
            return None
        if label is not None and label not in ("left", "right"):
            return None
        if closed is not None and closed not in ("left", "right"):
            return None
        _label = "right" if label is None else label
        _closed = "right" if closed is None else closed
        _anchor_names = {"MON": 0, "TUE": 1, "WED": 2, "THU": 3, "FRI": 4, "SAT": 5, "SUN": 6}
        _anchor = _anchor_names.get(_wm.group(2) or "SUN")
        if _anchor is None:
            return None
        if on is not None:
            if on not in self._df.columns:
                return None
            tseries = self._df[on]
        else:
            if getattr(self._df.index.dtype, "kind", None) != "M":
                return None
            tseries = pd.Series(self._df.index)
        if tseries.dtype.kind != "M":
            return None
        try:
            times = np.ascontiguousarray(
                tseries.to_numpy(dtype="datetime64[ns]").view("int64")
            )
        except Exception:
            return None
        if len(times) > 1 and bool((np.diff(times) < 0).any()):
            return None
        _day_ns = 86400 * 10**9
        _first_t = int(times[0])
        _last_t = int(times[-1])
        _first_day = _first_t // _day_ns
        _last_day = _last_t // _day_ns
        _weekday = (_first_day + 3) % 7  # Mon=0; epoch day 0 was Thursday
        _width_days = _mult * 7
        if _closed == "left":
            # Bins [anchor, anchor+width) at anchor midnights.
            # Pandas anchors these at (first right-closed anchor
            # - 7 days), i.e. the last anchor at/before the first
            # timestamp only when that anchor is the first ts day.
            _delta0 = (_anchor - _weekday) % 7
            _a0_day = _first_day + _delta0 - (7 if _delta0 else 0)
            _nbins = int((_last_day - _a0_day) // _width_days) + 1
            if _nbins < 1 or _nbins > 10_000_000:
                return None
            _edge_days = _a0_day + _width_days * np.arange(_nbins + 1, dtype=np.int64)
            _starts = np.ascontiguousarray(_edge_days * _day_ns)
            _lab_days = _edge_days[:-1] if _label == "left" else _edge_days[1:]
            _labels_ns = (_lab_days * _day_ns).astype("datetime64[ns]")
        else:
            _delta = (_anchor - _weekday) % 7
            _label_first_day = _first_day + _delta
            _start0_day = _label_first_day - (_width_days - 1)
            _span_days = _last_day - _start0_day + 1
            _nbins = int(-(-_span_days // _width_days))
            if _nbins < 1 or _nbins > 10_000_000:
                return None
            _bounds = [(_start0_day + _k * _width_days) * _day_ns for _k in range(_nbins + 1)]
            _starts = np.ascontiguousarray(np.array(_bounds, dtype=np.int64))
            _labels_ns = np.array(
                [(_label_first_day + _k * _width_days) * _day_ns for _k in range(_nbins)],
                dtype="datetime64[ns]",
            )
            if _label == "left":
                _labels_ns = (
                    _labels_ns.view("int64") - _width_days * _day_ns
                ).view("datetime64[ns]")
        num_cols = [c for c in self._get_numeric_columns() if c != on]
        views = {}
        for c in num_cols:
            try:
                v = _numeric_numpy_view(self._df[c])
            except Exception:
                continue
            if isinstance(v, np.ndarray) and v.dtype.kind in "fiu" and v.dtype.itemsize < 8 or (
                isinstance(v, np.ndarray) and v.dtype.kind in "fi"
            ):
                views[c] = v
        if not views:
            return None
        _mode = {"sum": 0, "mean": 1, "std": 2, "min": 3, "max": 4, "count": 5, "median": 6, "first": 7, "last": 8}[agg_name]
        try:
            col_bytes, tags = _core.resample_agg_var(
                times, _starts, list(views.values()), _mode
            )
        except Exception:
            return None
        data = {}
        for c, raw, tag in zip(views.keys(), col_bytes, tags):
            arr = np.frombuffer(raw, dtype=_KERNEL_DTYPE_TAGS[tag])
            if _mode in (0, 3, 4, 7, 8) and self._df[c].dtype.kind in "iu" and tag == "f64":
                try:
                    arr = arr.astype(self._df[c].dtype)
                except Exception:
                    pass
            data[c] = arr
        result = pd.DataFrame(data)
        result.index = pd.DatetimeIndex(_labels_ns, name=on)
        return HybridFrame.from_pandas(result.reset_index(), copy=False)

    def _try_native_resample(self, rule, on, agg_name, label=None, closed=None, origin=None, offset=None):
        """Native resample over sorted datetime buckets (fixed-width rules
        only: ns/us/ms/s/min/h/D with optional multiplier). Returns a new
        HybridFrame, or None to use the pandas resample route."""
        if not HAS_RUST or self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return None
        if len(self._df) == 0:
            return None
        import re as _re

        m = _re.fullmatch(r"(\d*)(ns|us|ms|s|min|h|D)", str(rule).strip())
        if not m:
            return self._try_native_resample_var(rule, on, agg_name, label=label, closed=closed, origin=origin, offset=offset)
        _mult = int(m.group(1)) if m.group(1) else 1
        _unit_ns = {"ns": 1, "us": 10**3, "ms": 10**6, "s": 10**9,
                    "min": 60 * 10**9, "h": 3600 * 10**9, "D": 86400 * 10**9}[m.group(2)]
        width = _mult * _unit_ns
        if on is not None:
            if on not in self._df.columns:
                return None
            tseries = self._df[on]
        else:
            if getattr(self._df.index.dtype, "kind", None) != "M":
                return None
            tseries = pd.Series(self._df.index)
        if tseries.dtype.kind != "M":
            return None
        try:
            times = np.ascontiguousarray(
                tseries.to_numpy(dtype="datetime64[ns]").view("int64")
            )
        except Exception:
            return None
        if len(times) > 1 and bool((np.diff(times) < 0).any()):
            return None  # unsorted: pandas route raises the proper error
        # label/closed/origin/offset (pandas edges model: bin edges
        # are origin+offset+k*width; closed='right' assigns via
        # t-1ns into left-closed bins; label picks an edge).
        if label is None:
            label = "left"
        if closed is None:
            closed = "left"
        if label not in ("left", "right") or closed not in ("left", "right"):
            return None
        try:
            _off_ns = 0 if offset is None else int(pd.Timedelta(offset).value)
        except Exception:
            return None
        _day_ns0 = 86400 * 10**9
        if origin is None or (isinstance(origin, str) and origin == "start_day"):
            _origin_ns = int(times[0]) // _day_ns0 * _day_ns0
        elif isinstance(origin, str) and origin == "epoch":
            _origin_ns = 0
        elif isinstance(origin, str) and origin == "start":
            _origin_ns = int(times[0])
        elif isinstance(origin, pd.Timestamp):
            _origin_ns = int(origin.value)
        else:
            return None
        _origin_ns += _off_ns
        _times_k = times
        if closed == "right":
            if bool((times == np.int64(-2**63)).any()):
                return None  # NaT sentinel: delegate
            _times_k = np.ascontiguousarray(times - 1)
        num_cols = [c for c in self._get_numeric_columns() if c != on]
        views = {}
        for c in num_cols:
            try:
                v = _numeric_numpy_view(self._df[c])
            except Exception:
                continue
            if isinstance(v, np.ndarray) and v.dtype.kind in "fiu" and v.dtype.itemsize < 8 or (
                isinstance(v, np.ndarray) and v.dtype.kind in "fi"
            ):
                views[c] = v
        if not views:
            return None
        _mode = {"sum": 0, "mean": 1, "std": 2, "min": 3, "max": 4, "count": 5, "median": 6, "first": 7, "last": 8}[agg_name]
        try:
            starts_b, col_bytes, tags = _core.resample_agg(
                _times_k, list(views.values()), width, _origin_ns, _mode
            )
        except Exception:
            return None
        starts = np.frombuffer(starts_b, dtype=np.int64)
        if label == "right":
            starts = starts + width
        data = {}
        for c, raw, tag in zip(views.keys(), col_bytes, tags):
            arr = np.frombuffer(raw, dtype=_KERNEL_DTYPE_TAGS[tag])
            if _mode in (0, 3, 4, 7, 8) and self._df[c].dtype.kind in "iu" and tag == "f64":
                try:
                    arr = arr.astype(self._df[c].dtype)
                except Exception:
                    pass
            data[c] = arr
        result = pd.DataFrame(data)
        result.index = pd.DatetimeIndex(
            starts.view("datetime64[ns]"), name=on
        )
        return HybridFrame.from_pandas(result.reset_index(), copy=False)

    def _resample_agg(self, rule, on, agg_name, **kwargs) -> "HybridFrame":
        if agg_name in ("mean", "sum", "std", "min", "max", "count", "median", "first", "last") and set(kwargs) <= {"label", "closed", "origin", "offset"}:
            _native = self._try_native_resample(
                rule, on, agg_name,
                label=kwargs.get("label"), closed=kwargs.get("closed"),
                origin=kwargs.get("origin"), offset=kwargs.get("offset"),
            )
            if _native is not None:
                return _native
        self._to_pandas()
        if on is None and getattr(self._df.index.dtype, "kind", None) != "M":
            # Parquet-sourced frames carry the stored index as a column;
            # resample on it like the original DatetimeIndex.
            for _cand in ("__index_level_0__", "index"):
                if _cand in self._df.columns and getattr(
                    self._df[_cand].dtype, "kind", None
                ) == "M":
                    on = _cand
                    break
        if on is not None:
            resampler = self._df.set_index(on).resample(rule, **kwargs)
        else:
            if getattr(self._df.index.dtype, "kind", None) != "M":
                raise HybridFrameError(
                    "resample requires a DatetimeIndex or on= column"
                )
            resampler = self._df.resample(rule, **kwargs)
        if agg_name in ("count", "first", "last"):
            result = getattr(resampler, agg_name)().reset_index()
        else:
            result = resampler.agg(agg_name, numeric_only=True).reset_index()
        return HybridFrame.from_pandas(result, copy=False)

    def resample_mean(self, rule, on=None, **kwargs) -> "HybridFrame":
        return self._resample_agg(rule, on, "mean", **kwargs)

    def resample_sum(self, rule, on=None, **kwargs) -> "HybridFrame":
        return self._resample_agg(rule, on, "sum", **kwargs)

    def resample_std(self, rule, on=None, **kwargs) -> "HybridFrame":
        return self._resample_agg(rule, on, "std", **kwargs)

    def resample_min(self, rule, on=None, **kwargs) -> "HybridFrame":
        return self._resample_agg(rule, on, "min", **kwargs)

    def resample_max(self, rule, on=None, **kwargs) -> "HybridFrame":
        return self._resample_agg(rule, on, "max", **kwargs)

    def resample_count(self, rule, on=None, **kwargs) -> "HybridFrame":
        return self._resample_agg(rule, on, "count", **kwargs)

    def resample_median(self, rule, on=None, **kwargs) -> "HybridFrame":
        return self._resample_agg(rule, on, "median", **kwargs)

    def resample_first(self, rule, on=None, **kwargs) -> "HybridFrame":
        return self._resample_agg(rule, on, "first", **kwargs)

    def resample_last(self, rule, on=None, **kwargs) -> "HybridFrame":
        return self._resample_agg(rule, on, "last", **kwargs)

    def asfreq(self, freq, **kwargs) -> "HybridFrame":
        """Reindex to a DatetimeIndex frequency (new frame; pandas route)."""
        _native = self._try_native_asfreq(freq, kwargs)
        if _native is not None:
            return _native
        result = self.to_pandas(copy=False).asfreq(freq, **kwargs)
        return HybridFrame.from_pandas(result, copy=False)

    def tz_localize(self, tz) -> "HybridFrame":
        """Localize a naive DatetimeIndex (mutating, pandas route)."""
        self._to_pandas()
        try:
            self._df.index = self._df.index.tz_localize(tz)
        except Exception as e:
            raise HybridFrameError(f"tz_localize failed: {e}") from e
        return self

    def tz_convert(self, tz) -> "HybridFrame":
        """Convert a tz-aware DatetimeIndex to another zone (mutating)."""
        self._to_pandas()
        try:
            self._df.index = self._df.index.tz_convert(tz)
        except Exception as e:
            raise HybridFrameError(f"tz_convert failed: {e}") from e
        return self

    def at_time(self, time):
        """Rows at a time of day (pandas semantics; new result)."""
        _native = self._try_native_at_between_time(time, None, "both", True)
        if _native is not None:
            return _native
        result = self.to_pandas(copy=False).at_time(time)
        if isinstance(result, pd.DataFrame):
            return HybridFrame.from_pandas(result, copy=False)
        return result

    def between_time(self, start_time, end_time, inclusive="both"):
        """Rows between times of day inclusive (pandas semantics)."""
        _native = self._try_native_at_between_time(
            start_time, end_time, inclusive, False
        )
        if _native is not None:
            return _native
        result = self.to_pandas(copy=False).between_time(
            start_time, end_time, inclusive=inclusive
        )
        return HybridFrame.from_pandas(result, copy=False)

    # -- reshape / index manipulation --
    def stack(self, future_stack: bool = True, level=-1):
        """Stack columns into rows (pandas semantics; returns Series/DataFrame)."""
        _native = self._try_native_stack(future_stack, level)
        if _native is not None:
            return _native
        return self.to_pandas(copy=False).stack(level=level, future_stack=future_stack)

    def _try_native_stack(self, future_stack, level=-1):
        """Rust-gather stack for numeric columns, single- and
        MultiIndex-column frames. future_stack=True keeps all
        entries (incl. NaNs / missing combos); legacy
        future_stack=False drops all-NaN stacked rows (Series:
        NaN entries) and sorts the stacked level for MultiIndex
        columns. MultiIndex-column path requires a homogeneous
        source dtype; None -> pandas route."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return None
        _df = self.to_pandas(copy=False)
        if _df is None or len(_df.columns) == 0:
            return None
        _is_multi_cols = isinstance(_df.columns, pd.MultiIndex)
        if not _is_multi_cols:
            if isinstance(level, str):
                if level != _df.columns.name:
                    return None
            else:
                try:
                    if int(level) not in (-1, 0):
                        return None
                except Exception:
                    return None
        _n = len(_df)
        _k = len(_df.columns)
        if _n * _k < type(self)._PARALLEL_MIN_ELEMENTS:
            return None
        _str_flags = [
            _is_arrow_string_dtype(_df[_c].dtype) or _df[_c].dtype.kind == "O"
            for _c in _df.columns
        ]
        if any(_str_flags):
            if not all(_str_flags):
                return None
            if _is_multi_cols:
                # Object-resident MI stack: direct pointer assembly
                # (measured faster than pandas). Arrow-resident MI
                # stack delegates (pandas pyarrow path is faster
                # than any object round-trip).
                if all(_df[_c].dtype.kind == "O" for _c in _df.columns):
                    return self._try_native_stack_strings_multi_obj(
                        _df, future_stack, level
                    )
                if all(
                    _is_arrow_string_dtype(_df[_c].dtype) for _c in _df.columns
                ):
                    return self._try_native_stack_strings_multi_arrow(
                        _df, future_stack, level
                    )
                return None
            return self._try_native_stack_strings(_df, future_stack)
        _views = []
        _all_int = True
        _all_bool = True
        for _c in _df.columns:
            _s0 = _df[_c]
            if _s0.dtype.kind == "b":
                _v = np.ascontiguousarray(_s0.to_numpy(dtype=np.uint8))
            else:
                _all_bool = False
                try:
                    _v = _numeric_numpy_view(_s0)
                except Exception:
                    return None
                if not isinstance(_v, np.ndarray) or _v.dtype.kind not in "iuf":
                    return None
            if _v.dtype.kind == "f":
                _all_int = False
            _views.append(_v)
        if _is_multi_cols:
            _src_dtype = _views[0].dtype if _views else None
            _restore_dtype = np.dtype(bool) if _all_bool else _src_dtype
            if len({str(_v.dtype) for _v in _views}) != 1:
                return None
            if _src_dtype is not None and _src_dtype.kind in "iu" and _src_dtype.itemsize == 8:
                for _v in _views:
                    if len(_v) and float(
                        np.max(np.abs(_v.astype(np.float64)))
                    ) > 2**53:
                        return None
        if not _all_int:
            for _v in _views:
                if _v.dtype.kind in "iu" and len(_v) and int(np.max(np.abs(_v.astype(np.float64)))) > 2**53:
                    return None
        try:
            _raw, _tag = _core.parallel_melt_values(_views, _all_int)
        except Exception:
            return None
        _values = np.frombuffer(_raw, dtype=np.int64 if _all_int else np.float64)
        # Gather is block-major per column; pandas stack order is
        # row-major. Both branches below convert with a pure
        # reshape/transpose (a lexsort permutation measured ~12ms
        # at 800k elements and is unnecessary).
        if _is_multi_cols:
            _nl = _df.columns.nlevels
            if isinstance(level, str):
                if level not in _df.columns.names:
                    return None
                _spos = list(_df.columns.names).index(level)
            else:
                try:
                    _spos = int(level)
                except Exception:
                    return None
                if _spos < 0:
                    _spos += _nl
                if not (0 <= _spos < _nl):
                    return None
            _rem_pos = [_i for _i in range(_nl) if _i != _spos]
            _lvl_vals = [_df.columns.get_level_values(_i) for _i in range(_nl)]
            _rem_uniques = [
                list(dict.fromkeys(_lvl_vals[_i].tolist())) for _i in _rem_pos
            ]
            _stack_uniques = list(dict.fromkeys(_lvl_vals[_spos].tolist()))
            if not future_stack:
                # Legacy stack sorts the stacked level (rem columns
                # and rows keep their order; single-level legacy
                # below preserves column order instead).
                try:
                    if any(pd.isna(_v) for _v in _stack_uniques):
                        return None
                    _stack_uniques = list(
                        pd.Index(_stack_uniques).sort_values()
                    )
                except Exception:
                    return None
            _rem_maps = [
                {v: _j for _j, v in enumerate(u)} for u in _rem_uniques
            ]
            _stack_map = {v: _j for _j, v in enumerate(_stack_uniques)}
            _enc = np.zeros(len(_df.columns), dtype=np.int64)
            _stride = 1
            _rem_code = np.zeros(len(_df.columns), dtype=np.int64)
            for _ri in range(len(_rem_pos) - 1, -1, -1):
                _lvl = _lvl_vals[_rem_pos[_ri]]
                _mp = _rem_maps[_ri]
                _rem_code += np.array([_mp[v] for v in _lvl.tolist()], dtype=np.int64) * _stride
                _stride *= len(_rem_uniques[_ri])
            _stack_code = np.array(
                [_stack_map[v] for v in _lvl_vals[_spos].tolist()], dtype=np.int64
            )
            _S = len(_stack_uniques)
            _enc = _rem_code * _S + _stack_code
            _n_rem = int(_stride)
            if len(set(_enc.tolist())) != len(_df.columns):
                return None
            _complete = _n_rem * _S == len(_df.columns)
            _mat_src = _values.reshape(len(_df.columns), _n).T
            if _complete:
                _order = np.argsort(_enc, kind="stable")
                _mat = (
                    _mat_src[:, _order]
                    .reshape(_n, _n_rem, _S)
                    .transpose(0, 2, 1)
                    .reshape(_n * _S, _n_rem)
                )
                _rem_complete = np.ones(_n_rem, dtype=bool)
            else:
                _full = np.full((_n, _n_rem, _S), np.nan, dtype=np.float64)
                _full.reshape(_n, _n_rem * _S)[:, _enc] = _mat_src.astype(
                    np.float64, copy=False
                )
                _mat = (
                    _full.transpose(0, 2, 1).reshape(_n * _S, _n_rem)
                )
                _rem_complete = (
                    np.bincount(_rem_code, minlength=_n_rem) == _S
                )
            _stack_codes = np.tile(np.arange(_S), _n)
            if isinstance(_df.index, pd.MultiIndex):
                _levels = list(_df.index.levels) + [pd.Index(_stack_uniques)]
                _codes = [
                    np.repeat(cd, _S) for cd in _df.index.codes
                ] + [_stack_codes]
                _index = pd.MultiIndex(
                    levels=_levels, codes=_codes,
                    names=list(_df.index.names) + [_df.columns.names[_spos]],
                )
            else:
                _index = pd.MultiIndex(
                    levels=[_df.index, pd.Index(_stack_uniques)],
                    codes=[
                        np.repeat(np.arange(_n), _S),
                        _stack_codes,
                    ],
                    names=[_df.index.name, _df.columns.names[_spos]],
                )
            if not future_stack and _mat.dtype.kind == "f":
                _bad = np.isnan(_mat[:, 0])
                for _ci in range(1, _n_rem):
                    if not _bad.any():
                        break
                    _bad &= np.isnan(_mat[:, _ci])
                if _bad.any():
                    _keep = ~_bad
                    _mat = _mat[_keep]
                    _index = _index[_keep]
            if len(_rem_pos) == 1:
                _cols_out = pd.Index(_rem_uniques[0], name=_df.columns.names[_rem_pos[0]])
            else:
                _cols_out = pd.MultiIndex.from_product(
                    _rem_uniques,
                    names=[_df.columns.names[_i] for _i in _rem_pos],
                )
            if _src_dtype.kind in "iu" and _mat.dtype.kind == "f":
                _data = {}
                for _ci in range(_n_rem):
                    if future_stack:
                        _cast = bool(_rem_complete[_ci]) or _n == 0
                    elif len(_mat):
                        _cast = not bool(np.isnan(_mat[:, _ci]).any())
                    else:
                        _cast = bool(_rem_complete[_ci])
                    _data[_ci] = (
                        _mat[:, _ci].astype(_restore_dtype)
                        if _cast
                        else _mat[:, _ci]
                    )
                _result = pd.DataFrame(_data)
                _result.columns = _cols_out
                _result.index = _index
                return _result
            _result = pd.DataFrame(_mat, index=_index, columns=_cols_out)
            if _mat.dtype != _restore_dtype:
                _result = _result.astype(_restore_dtype, copy=False)
            return _result
        _values = _values.reshape(_k, _n).T.reshape(-1)
        _row_idx = np.repeat(np.arange(_n), _k)
        _var_codes = np.tile(np.arange(_k), _n)
        _keep = None
        if not future_stack and not _all_int:
            _keep = ~np.isnan(_values)
            _values = _values[_keep]
            _row_idx = _row_idx[_keep]
            _var_codes = _var_codes[_keep]
        _var_index = pd.Index(list(_df.columns))
        if isinstance(_df.index, pd.MultiIndex):
            _levels = [lvl for lvl in _df.index.levels] + [_var_index]
            _row_codes = [np.repeat(cd, _k) for cd in _df.index.codes]
            if _keep is not None:
                _row_codes = [_cd[_keep] for _cd in _row_codes]
            _codes = _row_codes + [_var_codes]
            _index = pd.MultiIndex(
                levels=_levels, codes=_codes,
                names=list(_df.index.names) + [None],
            )
        else:
            _index = pd.MultiIndex(
                levels=[_df.index, _var_index],
                codes=[_row_idx, _var_codes],
                names=[_df.index.name, None],
            )
        if _all_bool:
            _values = _values.astype(bool)
        return pd.Series(_values, index=_index)

    def _try_native_stack_strings(self, _df, future_stack):
        """Rust-gather stack for all-string columns (single-level
        columns only); None -> pandas route."""
        _n = len(_df)
        _k = len(_df.columns)
        _offs, _datas, _vals, _has, _voffs = [], [], [], [], []
        _total_bytes = 0
        for _c in _df.columns:
            _s = _df[_c]
            if _is_arrow_string_dtype(_s.dtype):
                _as = _s
            else:
                from pandas._libs.lib import is_string_array as _isa

                if not _isa(_s.to_numpy(copy=False), skipna=True):
                    return None
                try:
                    _as = pd.Series(
                        pd.arrays.ArrowExtensionArray(
                            pa.chunked_array(
                                [pa.array(_s.to_numpy(copy=False), type=pa.string())]
                            )
                        ),
                        index=_s.index,
                    )
                except Exception:
                    return None
            _o, _d, _v, _hv, _vo = _arrow_string_buffers(_as)
            _o = np.ascontiguousarray(_o)
            if len(_o):
                _total_bytes += int(_o[-1] - _o[0])
            _offs.append(_o)
            _datas.append(np.ascontiguousarray(_d))
            _vals.append(np.ascontiguousarray(_v))
            _has.append(bool(_hv))
            _voffs.append(int(_vo))
        if _total_bytes > 2**31 - 1:
            return None
        try:
            _ob, _db, _vb = _core.parallel_stack_strings(
                _offs, _datas, _vals, _has, _voffs, _n, False
            )
        except Exception:
            return None
        _total = _n * _k
        _validity = np.frombuffer(_vb, dtype=np.uint8)
        _mask = (
            np.unpackbits(_validity, count=_total, bitorder="little") > 0
            if _total
            else np.empty(0, dtype=bool)
        )
        _row_idx = np.repeat(np.arange(_n), _k)
        _var_codes = np.tile(np.arange(_k), _n)
        if not future_stack:
            _row_idx = _row_idx[_mask]
            _var_codes = _var_codes[_mask]
        _var_index = pd.Index(list(_df.columns))
        if isinstance(_df.index, pd.MultiIndex):
            _levels = [lvl for lvl in _df.index.levels] + [_var_index]
            _row_codes = [np.repeat(cd, _k) for cd in _df.index.codes]
            if not future_stack:
                _row_codes = [_cd[_mask] for _cd in _row_codes]
            _index = pd.MultiIndex(
                levels=_levels, codes=_row_codes + [_var_codes],
                names=list(_df.index.names) + [None],
            )
        else:
            _index = pd.MultiIndex(
                levels=[_df.index, _var_index],
                codes=[_row_idx, _var_codes],
                names=[_df.index.name, None],
            )
        _pa_arr = pa.Array.from_buffers(
            pa.string(), _total,
            [pa.py_buffer(_vb), pa.py_buffer(_ob), pa.py_buffer(_db)],
            null_count=int((~_mask).sum()) if _total else 0,
        )
        if not future_stack:
            _pa_arr = _pa_arr.filter(pa.array(_mask))
        return pd.Series(pd.arrays.ArrowExtensionArray(_pa_arr), index=_index)

    def _try_native_stack_strings_multi_obj(self, _df, future_stack, level=-1):
        """Object-dtype assembly for MultiIndex-column all-string
        frames: column-stack + encoded reshape (mirrors the numeric
        MI stack encoding). None -> pandas route."""
        _n = len(_df)
        _k = len(_df.columns)
        if _n == 0 or _k == 0:
            return None
        if any(_df[_c].dtype.kind != "O" for _c in _df.columns):
            return None
        _nl = _df.columns.nlevels
        if isinstance(level, str):
            if level not in _df.columns.names:
                return None
            _spos = list(_df.columns.names).index(level)
        else:
            try:
                _spos = int(level)
            except Exception:
                return None
            if _spos < 0:
                _spos += _nl
            if not (0 <= _spos < _nl):
                return None
        _rem_pos = [_i for _i in range(_nl) if _i != _spos]
        _lvl_vals = [_df.columns.get_level_values(_i) for _i in range(_nl)]
        _rem_uniques = [
            list(dict.fromkeys(_lvl_vals[_i].tolist())) for _i in _rem_pos
        ]
        _stack_uniques = list(dict.fromkeys(_lvl_vals[_spos].tolist()))
        if not future_stack:
            try:
                if any(pd.isna(_v) for _v in _stack_uniques):
                    return None
                _stack_uniques = list(pd.Index(_stack_uniques).sort_values())
            except Exception:
                return None
        _rem_maps = [{v: _j for _j, v in enumerate(u)} for u in _rem_uniques]
        _stack_map = {v: _j for _j, v in enumerate(_stack_uniques)}
        _stride = 1
        _rem_code = np.zeros(_k, dtype=np.int64)
        for _ri in range(len(_rem_pos) - 1, -1, -1):
            _lvl = _lvl_vals[_rem_pos[_ri]]
            _mp = _rem_maps[_ri]
            _rem_code += np.array([_mp[v] for v in _lvl.tolist()], dtype=np.int64) * _stride
            _stride *= len(_rem_uniques[_ri])
        _stack_code = np.array(
            [_stack_map[v] for v in _lvl_vals[_spos].tolist()], dtype=np.int64
        )
        _S = len(_stack_uniques)
        _enc = _rem_code * _S + _stack_code
        _n_rem = int(_stride)
        if len(set(_enc.tolist())) != _k:
            return None
        _mat_src = np.column_stack(
            [_df.iloc[:, _j].to_numpy(copy=False) for _j in range(_k)]
        )
        if _n_rem * _S == _k:
            _order = np.argsort(_enc, kind="stable")
            _mat = (
                _mat_src[:, _order]
                .reshape(_n, _n_rem, _S)
                .transpose(0, 2, 1)
                .reshape(_n * _S, _n_rem)
            )
        else:
            _full = np.full((_n, _n_rem, _S), np.nan, dtype=object)
            _full.reshape(_n, _n_rem * _S)[:, _enc] = _mat_src
            _mat = _full.transpose(0, 2, 1).reshape(_n * _S, _n_rem)
        _stack_codes = np.tile(np.arange(_S), _n)
        if isinstance(_df.index, pd.MultiIndex):
            _levels = list(_df.index.levels) + [pd.Index(_stack_uniques)]
            _codes = [np.repeat(cd, _S) for cd in _df.index.codes] + [_stack_codes]
            _index = pd.MultiIndex(
                levels=_levels, codes=_codes,
                names=list(_df.index.names) + [_df.columns.names[_spos]],
            )
        else:
            _index = pd.MultiIndex(
                levels=[_df.index, pd.Index(_stack_uniques)],
                codes=[np.repeat(np.arange(_n), _S), _stack_codes],
                names=[_df.index.name, _df.columns.names[_spos]],
            )
        if not future_stack and _n_rem and _mat.size:
            _bad = pd.isna(_mat).all(axis=1)
            if _bad.any():
                _keep = ~_bad
                _mat = _mat[_keep]
                _index = _index[_keep]
        if len(_rem_pos) == 1:
            _cols_out = pd.Index(_rem_uniques[0], name=_df.columns.names[_rem_pos[0]])
        else:
            _cols_out = pd.MultiIndex.from_product(
                _rem_uniques, names=[_df.columns.names[_i] for _i in _rem_pos]
            )
        _result = pd.DataFrame(_mat, index=_index, columns=_cols_out)
        return _result

    def _try_native_stack_strings_multi_arrow(self, _df, future_stack, level=-1):
        """Arrow-resident MI string stack via the Rust permuted
        gather kernel (enc/perm mirroring the numeric MI stack)."""
        _n = len(_df)
        _k = len(_df.columns)
        if _n == 0 or _k == 0:
            return None
        if not all(_is_arrow_string_dtype(_df[_c].dtype) for _c in _df.columns):
            return None
        _nl = _df.columns.nlevels
        if isinstance(level, str):
            if level not in _df.columns.names:
                return None
            _spos = list(_df.columns.names).index(level)
        else:
            try:
                _spos = int(level)
            except Exception:
                return None
            if _spos < 0:
                _spos += _nl
            if not (0 <= _spos < _nl):
                return None
        _rem_pos = [_i for _i in range(_nl) if _i != _spos]
        _lvl_vals = [_df.columns.get_level_values(_i) for _i in range(_nl)]
        _rem_uniques = [
            list(dict.fromkeys(_lvl_vals[_i].tolist())) for _i in _rem_pos
        ]
        _stack_uniques = list(dict.fromkeys(_lvl_vals[_spos].tolist()))
        if not future_stack:
            try:
                if any(pd.isna(_v) for _v in _stack_uniques):
                    return None
                _stack_uniques = list(pd.Index(_stack_uniques).sort_values())
            except Exception:
                return None
        _rem_maps = [{v: _j for _j, v in enumerate(u)} for u in _rem_uniques]
        _stack_map = {v: _j for _j, v in enumerate(_stack_uniques)}
        _stride = 1
        _rem_code = np.zeros(_k, dtype=np.int64)
        for _ri in range(len(_rem_pos) - 1, -1, -1):
            _lvl = _lvl_vals[_rem_pos[_ri]]
            _mp = _rem_maps[_ri]
            _rem_code += np.array([_mp[v] for v in _lvl.tolist()], dtype=np.int64) * _stride
            _stride *= len(_rem_uniques[_ri])
        _stack_code = np.array(
            [_stack_map[v] for v in _lvl_vals[_spos].tolist()], dtype=np.int64
        )
        _S = len(_stack_uniques)
        _enc = _rem_code * _S + _stack_code
        _n_rem = int(_stride)
        if len(set(_enc.tolist())) != _k:
            return None
        _total_elems = _n * _n_rem * _S
        if _total_elems > 64_000_000:
            return None
        _perm = np.full(_n_rem * _S, -1, dtype=np.int64)
        _perm[_enc] = np.arange(_k)
        _offs, _datas, _vals, _has, _voffs = [], [], [], [], []
        _total_bytes = 0
        _large = False
        for _c in _df.columns:
            _s = _df[_c]
            if pa.types.is_large_string(_s.dtype.pyarrow_dtype):
                _large = True
            _o, _d, _v, _hv, _vo = _arrow_string_buffers(_s)
            _o = np.ascontiguousarray(_o)
            if len(_o):
                _total_bytes += int(_o[-1]) - int(_o[0])
            _offs.append(_o)
            _datas.append(np.ascontiguousarray(_d))
            _vals.append(np.ascontiguousarray(_v))
            _has.append(bool(_hv))
            _voffs.append(int(_vo))
        if _total_bytes > 2**31 - 1:
            return None
        try:
            _ob, _db, _vb = _core.parallel_stack_strings_perm(
                _offs, _datas, _vals, _has, _voffs, _n,
                _perm.astype(np.int64).tolist(), _S,
            )
        except Exception:
            return None
        _io = np.frombuffer(_ob, dtype=np.int32)
        _data_all = np.frombuffer(_db, dtype=np.uint8)
        _valid_all = (
            np.unpackbits(np.frombuffer(_vb, dtype=np.uint8), count=_total_elems, bitorder="little") > 0
            if _total_elems
            else np.empty(0, dtype=bool)
        )
        _seg = _n * _S
        _pa_type = pa.large_string() if _large else pa.string()
        _off_dtype = np.int64 if _large else np.int32
        _data = {}
        for _j in range(_n_rem):
            _seg_off = _io[_j * _seg : (_j + 1) * _seg + 1]
            _base = int(_seg_off[0])
            _rebased = np.ascontiguousarray(
                _seg_off.astype(_off_dtype, copy=False) - _base
            )
            _valid_seg = _valid_all[_j * _seg : (_j + 1) * _seg]
            _arr = pa.Array.from_buffers(
                _pa_type, _seg,
                [
                    pa.py_buffer(np.packbits(_valid_seg, bitorder="little")),
                    pa.py_buffer(_rebased),
                    pa.py_buffer(_data_all[_base : int(_seg_off[-1])]),
                ],
                null_count=int(_seg - int(_valid_seg.sum())),
            )
            _data[_j] = pd.arrays.ArrowExtensionArray(_arr)
        _stack_codes = np.tile(np.arange(_S), _n)
        if isinstance(_df.index, pd.MultiIndex):
            _levels = list(_df.index.levels) + [pd.Index(_stack_uniques)]
            _codes = [np.repeat(cd, _S) for cd in _df.index.codes] + [_stack_codes]
            _index = pd.MultiIndex(
                levels=_levels, codes=_codes,
                names=list(_df.index.names) + [_df.columns.names[_spos]],
            )
        else:
            _index = pd.MultiIndex(
                levels=[_df.index, pd.Index(_stack_uniques)],
                codes=[np.repeat(np.arange(_n), _S), _stack_codes],
                names=[_df.index.name, _df.columns.names[_spos]],
            )
        if len(_rem_pos) == 1:
            _cols_out = pd.Index(_rem_uniques[0], name=_df.columns.names[_rem_pos[0]])
        else:
            _cols_out = pd.MultiIndex.from_product(
                _rem_uniques, names=[_df.columns.names[_i] for _i in _rem_pos]
            )
        _result = pd.DataFrame(_data)
        _result.columns = _cols_out
        _result.index = _index
        if not future_stack and _n_rem and _total_elems:
            _valid_mat = (
                _valid_all.reshape(_n_rem, _n, _S)
                .transpose(1, 2, 0)
                .reshape(_n * _S, _n_rem)
            )
            _bad = ~_valid_mat.any(axis=1)
            if _bad.any():
                _result = _result[~_bad]
        return _result

    def _try_native_unstack(self, level, fill_value):
        """Rust scatter unstack for 2-level MultiIndex frames with
        numeric values; None -> pandas route."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1 or self._df is None:
            return None
        _df = self._df
        if not isinstance(_df.index, pd.MultiIndex) or _df.index.nlevels != 2:
            return None
        if len(_df) < type(self)._PARALLEL_MIN_ELEMENTS:
            return None
        _names = list(_df.index.names)
        if isinstance(level, str):
            if level not in _names:
                return None
            _lvl = _names.index(level)
        else:
            try:
                _lvl = int(level)
            except Exception:
                return None
            if _lvl < 0:
                _lvl += 2
            if _lvl not in (0, 1):
                return None
        _row_lvl = 1 - _lvl
        _row_vals = _df.index.get_level_values(_row_lvl)
        _col_vals = _df.index.get_level_values(_lvl)
        _rcodes, _row_uniq = pd.factorize(_row_vals, sort=True)
        _ccodes, _col_uniq = pd.factorize(_col_vals, sort=True)
        _nr = len(_row_uniq)
        _nc = len(_col_uniq)
        _row_index = pd.Index(_row_uniq, name=_names[_row_lvl])
        _col_index = pd.MultiIndex.from_product(
            [list(_df.columns), list(_col_uniq)], names=[None, _names[_lvl]]
        )
        _views = []
        _numeric_ok = True
        for _c in _df.columns:
            try:
                _v = _numeric_numpy_view(_df[_c])
            except Exception:
                _numeric_ok = False
                break
            if not isinstance(_v, np.ndarray) or _v.dtype.kind not in "iuf":
                _numeric_ok = False
                break
            if _v.dtype.kind in "iu" and len(_v) and int(np.max(np.abs(_v.astype(np.float64)))) > 2**53:
                _numeric_ok = False
                break
            _views.append(_v)
        if _numeric_ok:
            try:
                _raws, _dup = _core.parallel_unstack(
                    np.ascontiguousarray(_rcodes, dtype=np.int32),
                    np.ascontiguousarray(_ccodes, dtype=np.int32),
                    _views,
                    _nr,
                    _nc,
                    float(fill_value) if fill_value is not None else 0.0,
                    fill_value is not None,
                )
            except Exception:
                return None
            if _dup:
                return None
            _full = len(_df) == _nr * _nc
            _blocks = []
            for _ci, _raw in enumerate(_raws):
                _mat = np.frombuffer(_raw, dtype=np.float64).reshape(_nr, _nc)
                _orig_kind = _views[_ci].dtype.kind
                if _full and _orig_kind in "iu":
                    _mat = _mat.astype(_views[_ci].dtype)
                _blocks.append(_mat)
            _data = np.hstack(_blocks) if _blocks else np.empty((_nr, 0))
            return pd.DataFrame(_data, index=_row_index, columns=_col_index)
        # String values: object scatter over factorized codes.
        if not all(
            _is_arrow_string_dtype(_df[_c].dtype) or _df[_c].dtype.kind == "O"
            for _c in _df.columns
        ):
            return None
        for _c in _df.columns:
            if _df[_c].dtype.kind == "O":
                from pandas._libs.lib import is_string_array as _isa

                if not _isa(_df[_c].to_numpy(copy=False), skipna=True):
                    return None
        if len(_df):
            try:
                _r, _dup = _core.parallel_unstack(
                    np.ascontiguousarray(_rcodes, dtype=np.int32),
                    np.ascontiguousarray(_ccodes, dtype=np.int32),
                    [np.ones(len(_df), dtype=np.float64)],
                    _nr,
                    _nc,
                    0.0,
                    False,
                )
            except Exception:
                return None
            if _dup:
                return None
        _fill = fill_value if fill_value is not None else np.nan
        _blocks = []
        for _c in _df.columns:
            _mat = np.empty((_nr, _nc), dtype=object)
            _mat[:] = _fill
            if len(_df):
                _mat[_rcodes, _ccodes] = _df[_c].to_numpy(dtype=object)
            _blocks.append(_mat)
        _data = (
            np.hstack(_blocks)
            if _blocks
            else np.empty((_nr, 0), dtype=object)
        )
        return pd.DataFrame(_data, index=_row_index, columns=_col_index)

    def unstack(self, level=-1, fill_value=None):
        """Unstack a MultiIndex level (pandas semantics)."""
        self._to_pandas()
        _native = self._try_native_unstack(level, fill_value)
        if _native is not None:
            return HybridFrame.from_pandas(_native, copy=False)
        result = self._df.unstack(level, fill_value=fill_value)
        if isinstance(result, pd.DataFrame):
            return HybridFrame.from_pandas(result, copy=False)
        return result

    def swaplevel(self, i, j) -> "HybridFrame":
        """Swap MultiIndex levels (mutating, pandas route)."""
        self._to_pandas()
        try:
            self._df = self._df.swaplevel(i, j)
        except Exception as e:
            raise HybridFrameError(f"swaplevel failed: {e}") from e
        return self

    def swapaxes(self, axis1, axis2) -> "HybridFrame":
        """Swap axes (returns a new frame; pandas route)."""
        _axmap = {0: 0, 1: 1, "index": 0, "columns": 1, "rows": 0, "cols": 1}
        try:
            _a1 = _axmap[axis1]
            _a2 = _axmap[axis2]
        except Exception:
            _a1 = _a2 = None
        _warn_swap = (
            "'DataFrame.swapaxes' is deprecated and will be removed in a "
            "future version. Please use 'DataFrame.transpose' instead."
        )
        if _a1 is not None and _a1 == _a2 and self._df is not None:
            import warnings as _warnings

            _warnings.warn(_warn_swap, FutureWarning, stacklevel=2)
            return HybridFrame.from_pandas(self._df.copy(), copy=False)
        if _a1 is not None and _a1 != _a2:
            _native = self._try_native_transpose(preserve_ea=False)
            if _native is not None:
                import warnings as _warnings

                _warnings.warn(_warn_swap, FutureWarning, stacklevel=2)
                return _native
        result = self.to_pandas(copy=False).swapaxes(axis1, axis2)
        return HybridFrame.from_pandas(result, copy=False)

    def reorder_levels(self, order) -> "HybridFrame":
        """Reorder MultiIndex levels (mutating, pandas route)."""
        self._to_pandas()
        try:
            self._df = self._df.reorder_levels(order)
        except Exception as e:
            raise HybridFrameError(f"reorder_levels failed: {e}") from e
        return self

    def droplevel(self, level) -> "HybridFrame":
        """Drop a MultiIndex level (mutating, pandas route)."""
        self._to_pandas()
        try:
            self._df = self._df.droplevel(level)
        except Exception as e:
            raise HybridFrameError(f"droplevel failed: {e}") from e
        return self

    def rename_axis(self, mapper=None, **kwargs) -> "HybridFrame":
        """Rename index/axis names (mutating, pandas route)."""
        self._to_pandas()
        self._df = self._df.rename_axis(mapper, **kwargs)
        return self

    def set_axis(self, labels, axis: int = 0, **kwargs) -> "HybridFrame":
        """Set axis labels (mutating, pandas route)."""
        self._to_pandas()
        self._df = self._df.set_axis(labels, axis=axis, **kwargs)
        return self

    def reindex(self, index=None, columns=None, fill_value=None, method=None, limit=None, tolerance=None, **kwargs) -> "HybridFrame":
        """Reindex to new labels (returns a new frame; pandas route)."""
        if (
            not kwargs
            and (index is not None or columns is not None)
            and not (tolerance is not None and method is None)
            and not (limit is not None and method is None)
        ):
            _native = self._try_native_reindex(
                index,
                columns,
                fill_value=fill_value,
                method=method,
                limit=limit,
                tolerance=tolerance,
            )
            if _native is not None:
                return _native
        result = self.to_pandas(copy=False).reindex(
            index=index, columns=columns, fill_value=fill_value,
            method=method, limit=limit, tolerance=tolerance, **kwargs,
        )
        return HybridFrame.from_pandas(result, copy=False)

    def reindex_like(self, other, **kwargs) -> "HybridFrame":
        """Reindex to match another frame's index/columns (new frame)."""
        if not kwargs:
            _other_df = (
                other.to_pandas(copy=False)
                if isinstance(other, HybridFrame)
                else other
            )
            if isinstance(_other_df, pd.DataFrame):
                _native = self._try_native_reindex(
                    _other_df.index, _other_df.columns
                )
                if _native is not None:
                    return _native
        other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
        result = self.to_pandas(copy=False).reindex_like(other_df, **kwargs)
        return HybridFrame.from_pandas(result, copy=False)

    def align(self, other, join: str = "outer", axis=0, **kwargs):
        """Align with another frame (returns (left, right) HybridFrames)."""
        if not kwargs:
            _native = self._try_native_align(other, join, axis)
            if _native is not None:
                return _native
        other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
        left, right = self.to_pandas(copy=False).align(other_df, join=join, axis=axis, **kwargs)
        return (
            HybridFrame.from_pandas(left, copy=False),
            HybridFrame.from_pandas(right, copy=False),
        )

    def infer_objects(self, copy: bool = True) -> "HybridFrame":
        """Attempt to infer better dtypes (mutating, pandas route)."""
        self._to_pandas()
        self._df = self._df.infer_objects(copy=copy)
        return self

    def truncate(self, before=None, after=None, axis: int = 0) -> "HybridFrame":
        """Truncate by index labels (mutating, pandas route)."""
        self._to_pandas()
        self._df = self._df.truncate(before=before, after=after, axis=axis)
        return self

    def xs(self, key, axis: int = 0, level=None, drop_level: bool = True):
        """Cross-section by index label (pandas semantics)."""
        _native = self._try_native_xs(key, axis, level, drop_level)
        if _native is not None:
            return _native
        result = self.to_pandas(copy=False).xs(
            key, axis=axis, level=level, drop_level=drop_level
        )
        if isinstance(result, pd.DataFrame):
            return HybridFrame.from_pandas(result, copy=False)
        return result

    def select_dtypes(self, include=None, exclude=None) -> "HybridFrame":
        """Select columns by dtype (returns a new frame)."""
        _native = self._try_native_select_dtypes(include, exclude)
        if _native is not None:
            return _native
        result = self.to_pandas(copy=False).select_dtypes(include=include, exclude=exclude)
        return HybridFrame.from_pandas(result, copy=False)

    def mask(self, cond, other=None) -> "HybridFrame":
        """Mask values where cond is True (pandas semantics; mutating).
        Note: unlike pandas, this mutates self (library style) — use
        .where() for the complementary operation."""
        self._to_pandas()
        cond_df = cond.to_pandas(copy=False) if isinstance(cond, HybridFrame) else cond
        other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
        self._df = self._df.mask(cond_df, other_df)
        return self

    def combine(self, other, func, overwrite: bool = True, fill_value=None) -> "HybridFrame":
        """Combine with another frame using a combining function (pandas route)."""
        self._to_pandas()
        other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
        self._df = self._df.combine(
            other_df, func, overwrite=overwrite, fill_value=fill_value
        )
        return self

    def corrwith(self, other, **kwargs) -> pd.Series:
        """Correlation with another frame/series per column."""
        _native = self._try_native_corrwith(other, kwargs)
        if _native is not None:
            return _native
        other_df = other.to_pandas(copy=False) if isinstance(other, HybridFrame) else other
        return self.to_pandas(copy=False).corrwith(other_df, **kwargs)

    def _try_native_corrwith(self, other, kwargs):
        """Pearson corrwith vs a same-index Series via the Rust
        pairwise Gram kernel (other appended as extra column).
        None -> pandas route."""
        if kwargs or not HAS_RUST or type(self)._PANDAS_THREADS == 1 or self._df is None:
            return None
        if isinstance(other, HybridFrame):
            return None
        if not isinstance(other, pd.Series):
            return None
        _df = self._df
        if len(_df) == 0 or not _df.index.equals(other.index):
            return None
        _cols = []
        _views = []
        for _c in _df.columns:
            try:
                _v = _numeric_numpy_view(_df[_c])
            except Exception:
                return None
            if not isinstance(_v, np.ndarray) or _v.dtype.kind not in "iuf":
                return None
            _cols.append(_c)
            _views.append(_v)
        try:
            _ov = _numeric_numpy_view(other)
        except Exception:
            return None
        if not isinstance(_ov, np.ndarray) or _ov.dtype.kind not in "iuf":
            return None
        _k = len(_cols) + 1
        if _k > 32:
            return None
        _total = len(_df) * _k
        if _total < type(self)._PARALLEL_MIN_ELEMENTS or _total > 64_000_000:
            return None
        try:
            _raw = _core.parallel_corr_cov(_views + [_ov], 0, 0, 1.0)
        except Exception:
            return None
        _mat = np.frombuffer(_raw, dtype=np.float64).reshape(_k, _k)
        return pd.Series(
            _mat[: len(_cols), len(_cols)],
            index=pd.Index(_cols),
        )

    # -- native index/validity helpers (Rust kernels) --
    def _native_ready(self):
        self._flush_pending_sort()
        return (
            HAS_RUST
            and self._engine is Engine.PANDAS_DATAFRAME
            and self._df is not None
        )

    def _series_validity_u8(self, s):
        """(u8 validity array, True) or (None, False) for all-valid
        columns; None when packing fails (delegate)."""
        _n = len(s)
        _dt = s.dtype
        try:
            if isinstance(_dt, pd.SparseDtype):
                return None
            if isinstance(_dt, pd.CategoricalDtype):
                _codes = s.array.codes
                return (
                    np.ascontiguousarray(_codes != -1, dtype=np.uint8),
                    0,
                    True,
                )
            if HAS_PYARROW and isinstance(_dt, pd.ArrowDtype):
                _ch = s.array.__arrow_array__().combine_chunks()
                if _ch.null_count == 0:
                    return (None, 0, False)
                _vb = _ch.buffers()[0]
                if _vb is None:
                    return None
                _bits = np.unpackbits(
                    np.frombuffer(_vb, dtype=np.uint8), bitorder="little"
                )
                _off = int(_ch.offset)
                return (
                    np.ascontiguousarray(
                        _bits[_off : _off + _n], dtype=np.uint8
                    ),
                    0,
                    True,
                )
            if isinstance(_dt, np.dtype):
                _kind = _dt.kind
                if _kind in "iub":
                    return (None, 0, False)
                _arr = s.to_numpy(copy=False)
                if _kind == "f":
                    if _arr.dtype.itemsize == 8:
                        return (
                            np.ascontiguousarray(_arr, dtype=np.float64),
                            1,
                            True,
                        )
                    if _arr.dtype.itemsize == 4:
                        return (
                            np.ascontiguousarray(_arr, dtype=np.float32),
                            3,
                            True,
                        )
                    return (
                        np.ascontiguousarray(~np.isnan(_arr), dtype=np.uint8),
                        0,
                        True,
                    )
                if _kind == "c":
                    _v = ~(np.isnan(_arr.real) | np.isnan(_arr.imag))
                    return (np.ascontiguousarray(_v, dtype=np.uint8), 0, True)
                if _kind in "Mm":
                    return (
                        np.ascontiguousarray(_arr.view("int64"), dtype=np.int64),
                        2,
                        True,
                    )
                if _kind == "O":
                    _res = pd.isna(_arr)
                    if _res.dtype != np.bool_ or _res.shape != _arr.shape:
                        return None
                    return (
                        np.ascontiguousarray(~_res, dtype=np.uint8),
                        0,
                        True,
                    )
                return None
            _mask = s.array._mask if hasattr(s.array, "_mask") else None
            if _mask is not None:
                _m = np.asarray(_mask)
                if _m.shape == (_n,) and _m.dtype == np.bool_:
                    return (
                        np.ascontiguousarray(~_m, dtype=np.uint8),
                        0,
                        True,
                    )
            _res = s.isna()
            _arr2 = _res.to_numpy(dtype=bool, copy=False)
            if _arr2.shape != (_n,):
                return None
            return (np.ascontiguousarray(~_arr2, dtype=np.uint8), 0, True)
        except Exception:
            return None

    def _try_native_valid_index(self, want_first):
        if not self._native_ready() or type(self)._PANDAS_THREADS == 1:
            return False, None
        _df = self._df
        _n = len(_df)
        _k = len(_df.columns)
        if _n == 0 or _k == 0:
            return False, None
        if _n * _k < type(self)._PARALLEL_MIN_ELEMENTS:
            return False, None
        _arrs = []
        _kinds = []
        _has = []
        for _c in range(_k):
            _packed = self._series_validity_u8(_df.iloc[:, _c])
            if _packed is None:
                return False, None
            _a, _kd, _h = _packed
            if not _h:
                return True, _df.index[0 if want_first else _n - 1]
            _arrs.append(_a)
            _kinds.append(int(_kd))
            _has.append(bool(_h))
        try:
            _first, _last = _core.valid_row_range_typed(
                _arrs, _kinds, _has, int(_n)
            )
        except Exception:
            return False, None
        _pos = _first if want_first else _last
        if _pos < 0:
            return True, None
        return True, _df.index[int(_pos)]

    def _index_i64_values(self, idx):
        """int64 values of an index for Rust binary search, or None."""
        try:
            if isinstance(idx, pd.MultiIndex):
                return None
            if isinstance(idx, pd.RangeIndex):
                return np.ascontiguousarray(idx.values, dtype=np.int64)
            if isinstance(idx, (pd.DatetimeIndex, pd.TimedeltaIndex)):
                return np.ascontiguousarray(idx.asi8, dtype=np.int64)
            if isinstance(idx, pd.PeriodIndex):
                return np.ascontiguousarray(idx.asi8, dtype=np.int64)
            _dt = idx.dtype
            if isinstance(_dt, np.dtype) and _dt.kind == "i":
                return np.ascontiguousarray(np.asarray(idx), dtype=np.int64)
            if isinstance(_dt, np.dtype) and _dt.kind == "u":
                _a = np.asarray(idx)
                if len(_a) and int(_a.max()) > 9223372036854775807:
                    return None
                return np.ascontiguousarray(_a, dtype=np.int64)
            return None
        except Exception:
            return None

    def _native_reindex_positions(self, src_index, tgt_index):
        """Positions of tgt labels in src via shared union codes +
        Rust map; None to delegate (duplicates, incompatible labels,
        NaN-code anomalies)."""
        try:
            if not src_index.is_unique:
                return None
            if src_index.is_monotonic_increasing:
                _sv = self._index_i64_values(src_index)
                if _sv is not None:
                    _tv = self._index_i64_values(tgt_index)
                    if _tv is not None:
                        _raw = _core.sorted_lookup_positions(_sv, _tv)
                        return np.frombuffer(_raw, dtype=np.int64).copy()
            _union = src_index.union(tgt_index)
            _sc = _union.get_indexer(src_index)
            _tc = _union.get_indexer(tgt_index)
            if (_sc < 0).any() or (_tc < 0).any():
                return None
            _raw = _core.codes_reindex_positions(
                np.ascontiguousarray(_sc, dtype=np.int64),
                np.ascontiguousarray(_tc, dtype=np.int64),
            )
            return np.frombuffer(_raw, dtype=np.int64).copy()
        except Exception:
            return None

    def _index_f64_values(self, idx):
        """float64 values of an index for asof search, or None."""
        try:
            if isinstance(idx, pd.MultiIndex):
                return None
            _dt = idx.dtype
            if isinstance(_dt, np.dtype) and _dt.kind == "f":
                return np.ascontiguousarray(np.asarray(idx), dtype=np.float64)
            if isinstance(_dt, np.dtype) and _dt.kind in "iu":
                _a = np.asarray(idx)
                if len(_a) and (
                    int(_a.min()) < -9007199254740991
                    or int(_a.max()) > 9007199254740991
                ):
                    return None
                return np.ascontiguousarray(_a, dtype=np.float64)
            return None
        except Exception:
            return None

    def _native_reindex_positions_method(
        self, src_index, tgt_index, method, limit, tolerance
    ):
        """As-of positions (pad/ffill/backfill/bfill/nearest) via Rust
        kernels for monotonic indexes: int64 path, float64 path, and a
        bisect path for other comparable labels (e.g. strings).
        Decreasing sources are handled by reversing. None delegates."""
        try:
            if method in ("pad", "ffill"):
                _direction = 0
            elif method in ("backfill", "bfill"):
                _direction = 1
            elif method == "nearest":
                _direction = 2
            else:
                return None
            _inc = src_index.is_monotonic_increasing
            _dec = src_index.is_monotonic_decreasing
            if not (_inc or _dec):
                return None
            if not src_index.is_unique:
                return None
            if limit is not None:
                if isinstance(limit, (bool, np.bool_)) or not isinstance(
                    limit, (int, np.integer)
                ):
                    return None
                _lim = int(limit)
                if _lim < 1:
                    return None
            else:
                _lim = None
            if _lim is not None and not tgt_index.is_monotonic_increasing:
                return None
            if _dec and _lim is not None:
                return None
            if _dec and _direction in (0, 1):
                _direction = 1 - _direction
            _src_asc = src_index if _inc else src_index[::-1]
            _n = len(src_index)
            _pos = None
            _exact_vals = None
            _sv = self._index_i64_values(_src_asc)
            _tv = self._index_i64_values(tgt_index)
            if _sv is not None and _tv is not None:
                if isinstance(tolerance, (float, np.floating)):
                    return None
                _tol = -1
                if tolerance is not None:
                    if isinstance(tolerance, (bool, np.bool_)):
                        return None
                    if isinstance(tolerance, (int, np.integer)):
                        _tol = int(tolerance)
                    elif isinstance(
                        tolerance, (pd.Timedelta, np.timedelta64)
                    ):
                        _tol = int(pd.Timedelta(tolerance).value)
                    else:
                        return None
                    if _tol < 0:
                        return None
                _raw = _core.asof_positions(
                    _sv, _tv, int(_direction), int(_tol)
                )
                _pos = np.frombuffer(_raw, dtype=np.int64).copy()
                _exact_vals = (_sv, _tv)
            else:
                _svf = self._index_f64_values(_src_asc)
                _tvf = self._index_f64_values(tgt_index)
                if _svf is not None and _tvf is not None:
                    _tolf = -1.0
                    if tolerance is not None:
                        if isinstance(tolerance, (bool, np.bool_)):
                            return None
                        if isinstance(
                            tolerance, (int, float, np.integer, np.floating)
                        ):
                            _tolf = float(tolerance)
                        else:
                            return None
                        if _tolf < 0:
                            return None
                    _raw = _core.asof_positions_f64(
                        _svf, _tvf, int(_direction), float(_tolf)
                    )
                    _pos = np.frombuffer(_raw, dtype=np.int64).copy()
                    _exact_vals = (_svf, _tvf)
                else:
                    if tolerance is not None or _direction == 2:
                        return None
                    import bisect as _bisect

                    _slist = list(_src_asc)
                    _tlist = list(tgt_index)
                    _pos_list = []
                    for _tvv in _tlist:
                        if _direction == 0:
                            _ii = _bisect.bisect_right(_slist, _tvv) - 1
                        else:
                            _ii = _bisect.bisect_left(_slist, _tvv)
                            if _ii >= len(_slist):
                                _ii = -1
                        _pos_list.append(_ii)
                    _pos = np.array(_pos_list, dtype=np.int64)
                    _exact_vals = (_slist, _tlist)
            if _pos is None:
                return None
            if _dec:
                _mapped = _pos.copy()
                _ok = _mapped >= 0
                _mapped[_ok] = (_n - 1) - _mapped[_ok]
                _pos = _mapped
                if _exact_vals is not None:
                    _sv_e, _tv_e = _exact_vals
                    if isinstance(_sv_e, np.ndarray):
                        _exact_vals = (_sv_e[::-1], _tv_e)
                    else:
                        _exact_vals = (list(reversed(_sv_e)), _tv_e)
            if _lim is not None:
                _sv_e, _tv_e = _exact_vals
                _exact = np.zeros(len(_pos), dtype=bool)
                _ok = _pos >= 0
                if bool(_ok.any()):
                    if isinstance(_sv_e, np.ndarray):
                        _exact[_ok] = _sv_e[_pos[_ok]] == np.asarray(_tv_e)[_ok]
                    else:
                        for _ii in np.nonzero(_ok)[0]:
                            _exact[_ii] = _sv_e[int(_pos[_ii])] == _tv_e[int(_ii)]
                _run = 0
                _last = -2
                _order = (
                    range(len(_pos))
                    if _direction == 0
                    else range(len(_pos) - 1, -1, -1)
                )
                for _i in _order:
                    if _exact[_i]:
                        _run = 0
                        _last = int(_pos[_i])
                    elif _pos[_i] >= 0:
                        if int(_pos[_i]) == _last:
                            _run += 1
                        else:
                            _run = 1
                            _last = int(_pos[_i])
                        if _run > _lim:
                            _pos[_i] = -1
                    else:
                        _run = 0
                        _last = -2
            return _pos
        except Exception:
            return None
    def _native_take_with_fill_value(self, s, positions, target_index, fill_value):
        """take with explicit fill_value at missing positions (pandas
        putmask dtype rules); None to delegate."""
        _dt = s.dtype
        _pos = positions
        _valid = _pos >= 0
        try:
            _arr = s.to_numpy(copy=False)
            _kind = _dt.kind
            if _kind in "iu":
                if isinstance(fill_value, (float, np.floating)):
                    _out = np.full(len(_pos), float(fill_value), dtype=np.float64)
                    _out[_valid] = _arr[_pos[_valid]].astype(np.float64)
                elif isinstance(
                    fill_value, (bool, np.bool_, int, np.integer)
                ):
                    _out = np.full(len(_pos), fill_value, dtype=_dt)
                    _out[_valid] = _arr[_pos[_valid]]
                else:
                    _out = np.full(len(_pos), fill_value, dtype=object)
                    _out[_valid] = _arr[_pos[_valid]]
                return pd.Series(_out, index=target_index, name=s.name)
            if _kind == "b":
                if not isinstance(fill_value, (bool, np.bool_)):
                    return None
                _out = np.full(len(_pos), fill_value, dtype=_dt)
                _out[_valid] = _arr[_pos[_valid]]
                return pd.Series(_out, index=target_index, name=s.name)
            if _kind == "f":
                _rd = np.result_type(_dt, np.asarray(fill_value).dtype)
                _out = np.full(len(_pos), fill_value, dtype=_rd)
                _out[_valid] = _arr[_pos[_valid]].astype(_rd, copy=False)
                return pd.Series(_out, index=target_index, name=s.name)
            if _kind in "Mm":
                _out = np.full(len(_pos), fill_value, dtype=_dt)
                _out[_valid] = _arr[_pos[_valid]]
                return pd.Series(_out, index=target_index, name=s.name)
            if _kind == "c":
                _out = np.full(len(_pos), fill_value, dtype=_dt)
                _out[_valid] = _arr[_pos[_valid]]
                return pd.Series(_out, index=target_index, name=s.name)
            if _kind == "O":
                _out = np.full(len(_pos), fill_value, dtype=object)
                _out[_valid] = _arr[_pos[_valid]]
                return pd.Series(_out, index=target_index, name=s.name)
            return None
        except Exception:
            return None
    def _native_take_with_fill(
        self, s, positions, target_index, fill_value=_NO_FILL
    ):
        """Series of s taken at positions (-1 = missing) with pandas
        reindex dtype rules; None to delegate."""
        _dt = s.dtype
        if isinstance(_dt, pd.SparseDtype):
            return None
        _pos = positions
        _valid = _pos >= 0
        _has_missing = bool((~_valid).any()) if len(_pos) else False
        try:
            if not isinstance(_dt, np.dtype):
                _taken = s.array.take(_pos, allow_fill=True)
                if fill_value is not _NO_FILL and _has_missing:
                    _taken = _taken.copy()
                    _taken[~_valid] = fill_value
                return pd.Series(_taken, index=target_index, name=s.name)
            if not _has_missing:
                _taken = s.array.take(_pos)
                return pd.Series(_taken, index=target_index, name=s.name)
            if fill_value is not _NO_FILL:
                return self._native_take_with_fill_value(
                    s, _pos, target_index, fill_value
                )
            _kind = _dt.kind
            _arr = s.to_numpy(copy=False)
            if _kind in "iu":
                _out = np.full(len(_pos), np.nan, dtype=np.float64)
                _out[_valid] = _arr[_pos[_valid]].astype(np.float64)
                return pd.Series(_out, index=target_index, name=s.name)
            if _kind == "b":
                _out = np.full(len(_pos), np.nan, dtype=object)
                _out[_valid] = _arr[_pos[_valid]]
                return pd.Series(_out, index=target_index, name=s.name)
            if _kind == "f":
                _out = np.full(len(_pos), np.nan, dtype=_dt)
            elif _kind in "Mm":
                _out = np.full(len(_pos), _dt.type("NaT"), dtype=_dt)
            elif _kind == "c":
                _out = np.full(len(_pos), np.nan + 0j, dtype=_dt)
            elif _kind == "O":
                _out = np.full(len(_pos), np.nan, dtype=object)
            else:
                return None
            _out[_valid] = _arr[_pos[_valid]]
            return pd.Series(_out, index=target_index, name=s.name)
        except Exception:
            return None

    def _native_assemble(self, items, index, columns):
        _out = pd.DataFrame(index=index)
        for _lab, _arr in items:
            _out.insert(len(_out.columns), _lab, _arr, allow_duplicates=True)
        _out.columns = columns
        return _out

    def _inherit_axis_names(self, src_ax, tgt_ax):
        try:
            if len(src_ax.names) != len(tgt_ax.names):
                return tgt_ax
            _names = [
                _t if _t is not None else _s
                for _t, _s in zip(tgt_ax.names, src_ax.names)
            ]
            if _names == list(tgt_ax.names):
                return tgt_ax
            if len(_names) == 1:
                return tgt_ax.rename(_names[0])
            return tgt_ax.rename(_names)
        except Exception:
            return tgt_ax

    def _native_reindex_multi(self, df, index, columns):
        """Both-axes single-block reindex (pandas _reindex_multi rules).
        Returns DataFrame, False to fall through to per-axis path, or
        None to delegate."""
        try:
            _new_index, _row_idx = df.index.reindex(index)
            _new_columns, _col_idx = df.columns.reindex(columns)
        except Exception:
            return None
        if _row_idx is None or _col_idx is None:
            return False
        _rpos = self._native_reindex_positions(df.index, index)
        _cpos = self._native_reindex_positions(df.columns, columns)
        if _rpos is None or _cpos is None:
            return None
        try:
            from pandas.core.dtypes.cast import maybe_promote as _mp

            _vals = df.values
            _dtype, _fill = _mp(_vals.dtype, None)
            _needs = bool((_rpos < 0).any() or (_cpos < 0).any())
            if _dtype != _vals.dtype and not _needs:
                _dtype, _fill = _vals.dtype, _vals.dtype.type()
            _out = np.empty((len(_rpos), len(_cpos)), dtype=_dtype)
            _out[:] = _fill
            _rv = _rpos >= 0
            _cv = _cpos >= 0
            if _rv.any() and _cv.any():
                _sub = _vals[np.ix_(_rpos[_rv], _cpos[_cv])]
                if _sub.dtype != _dtype:
                    _sub = _sub.astype(_dtype, copy=False)
                _out[np.ix_(_rv, _cv)] = _sub
            _new_index = self._inherit_axis_names(df.index, _new_index)
            _new_columns = self._inherit_axis_names(
                df.columns, _new_columns
            )
            _result = pd.DataFrame(
                _out, index=_new_index, columns=_new_columns, copy=False
            )
            if getattr(df, "attrs", None):
                try:
                    _result.attrs.update(df.attrs)
                except Exception:
                    pass
            return _result
        except Exception:
            return None

    def _native_reindex_df(
        self, df, index, columns, method=None, limit=None, tolerance=None, fill_value=_NO_FILL
    ):
        """pandas DataFrame reindexed by row positions (Rust) and/or
        column positions; None to delegate."""
        try:
            # pandas _reindex_multi fastpath: both axes given on a
            # single-block frame goes through the 2-D values array
            # (dtype promotion via maybe_promote, NaN fill). Mirror it.
            if (
                method is None
                and index is not None
                and columns is not None
                and getattr(df, "_can_fast_transpose", False)
            ):
                _fast = self._native_reindex_multi(df, index, columns)
                if _fast is False:
                    pass
                elif _fast is not None:
                    return _fast
                else:
                    return None
            # pandas reindex: empty target keeps the source axis type
            # (src[:0]); otherwise unnamed target levels inherit the
            # source level names.
            if (
                index is not None
                and len(index) == 0
                and index.dtype == object
                and not isinstance(index, pd.MultiIndex)
            ):
                index = df.index[:0]
            if (
                columns is not None
                and len(columns) == 0
                and columns.dtype == object
                and not isinstance(columns, pd.MultiIndex)
            ):
                columns = df.columns[:0]
            elif columns is not None and len(columns) != 0:
                columns = self._inherit_axis_names(df.columns, columns)
            if index is not None and len(index) != 0:
                index = self._inherit_axis_names(df.index, index)
            _cur = df
            if columns is not None:
                if method is not None:
                    _cpos = self._native_reindex_positions_method(
                        df.columns, columns, method, limit, tolerance
                    )
                else:
                    _cpos = self._native_reindex_positions(df.columns, columns)
                if _cpos is None:
                    return None
                if bool((_cpos >= 0).all()):
                    _cur = df.take(_cpos, axis=1)
                    _cur.columns = columns
                else:
                    _series = []
                    for _j, _lab in enumerate(columns):
                        _p = int(_cpos[_j])
                        if _p >= 0:
                            _series.append(df.iloc[:, _p].rename(_lab))
                        else:
                            if fill_value is not _NO_FILL:
                                _fill_arr = np.full(len(df), fill_value)
                            else:
                                _fill_arr = np.full(
                                    len(df), np.nan, dtype=np.float64
                                )
                            _series.append(
                                pd.Series(
                                    _fill_arr,
                                    index=df.index,
                                    name=_lab,
                                )
                            )
                    _cur = (
                        pd.concat(_series, axis=1)
                        if _series
                        else pd.DataFrame(index=df.index, columns=columns)
                    )
                    _cur.columns = columns
            if index is not None:
                if method is not None:
                    _rpos = self._native_reindex_positions_method(
                        _cur.index, index, method, limit, tolerance
                    )
                else:
                    _rpos = self._native_reindex_positions(_cur.index, index)
                if _rpos is None:
                    return None
                if bool((_rpos >= 0).all()):
                    _cur = _cur.take(_rpos)
                    _cur.index = index
                else:
                    _series = []
                    for _c in range(len(_cur.columns)):
                        _taken = self._native_take_with_fill(
                            _cur.iloc[:, _c], _rpos, index, fill_value
                        )
                        if _taken is None:
                            return None
                        _series.append(_taken)
                    _cols_before = _cur.columns
                    _cur = (
                        pd.concat(_series, axis=1)
                        if _series
                        else pd.DataFrame(index=index, columns=_cols_before)
                    )
                    _cur.columns = _cols_before
            if getattr(df, "attrs", None):
                try:
                    _cur.attrs.update(df.attrs)
                except Exception:
                    pass
            return _cur
        except Exception:
            return None

    def _try_native_reindex(
        self, index, columns, fill_value=None, method=None, limit=None, tolerance=None
    ):
        if not self._native_ready():
            return None
        try:
            _tgt_index = pd.Index(index) if index is not None else None
            _tgt_cols = pd.Index(columns) if columns is not None else None
        except Exception:
            return None
        _res = self._native_reindex_df(
            self._df,
            _tgt_index,
            _tgt_cols,
            method=method,
            limit=limit,
            tolerance=tolerance,
            fill_value=fill_value if fill_value is not None else _NO_FILL,
        )
        if _res is None:
            return None
        return HybridFrame.from_pandas(_res, copy=False)

    def _try_native_align(self, other, join, axis):
        if not self._native_ready():
            return None
        if join not in ("inner", "outer", "left", "right"):
            return None
        _axmap = {
            0: 0,
            1: 1,
            "index": 0,
            "columns": 1,
            "rows": 0,
            "cols": 1,
        }
        try:
            _ax = _axmap[axis]
        except Exception:
            return None
        if isinstance(other, HybridFrame):
            _odf = other.to_pandas(copy=False)
        elif isinstance(other, pd.DataFrame):
            _odf = other
        else:
            return None
        if _odf is None:
            return None
        _li = self._df.columns if _ax == 1 else self._df.index
        _ri = _odf.columns if _ax == 1 else _odf.index
        if not _li.is_unique or not _ri.is_unique:
            return None
        try:
            _joined = _li.join(_ri, how=join)
        except Exception:
            return None
        if _ax == 0:
            _left = self._native_reindex_df(self._df, _joined, None)
            _right = self._native_reindex_df(_odf, _joined, None)
        else:
            _left = self._native_reindex_df(self._df, None, _joined)
            _right = self._native_reindex_df(_odf, None, _joined)
        if _left is None or _right is None:
            return None
        return (
            HybridFrame.from_pandas(_left, copy=False),
            HybridFrame.from_pandas(_right, copy=False),
        )

    def _try_native_asfreq(self, freq, kwargs):
        if not self._native_ready():
            return None
        if set(kwargs) - {"method", "how", "normalize", "fill_value"}:
            return None
        if kwargs.get("method", None) is not None:
            return None
        if kwargs.get("fill_value", None) is not None:
            return None
        if kwargs.get("normalize", False):
            return None
        _how = kwargs.get("how", None)
        if _how is not None and _how not in ("start", "end"):
            return None
        _index = self._df.index
        if not isinstance(_index, pd.DatetimeIndex):
            return None
        if len(_index) == 0 or not _index.is_unique:
            return None
        if not _index.is_monotonic_increasing:
            return None
        _freq = freq
        if _freq is None:
            _freq = _index.freq
            if _freq is None:
                return None
        try:
            _target = pd.date_range(
                start=_index.min(),
                end=_index.max(),
                freq=_freq,
                unit=getattr(_index, "unit", None),
            )
        except Exception:
            try:
                _target = pd.date_range(
                    start=_index.min(), end=_index.max(), freq=_freq
                )
            except Exception:
                return None
        _res = self._native_reindex_df(self._df, _target, None)
        if _res is None:
            return None
        return HybridFrame.from_pandas(_res, copy=False)

    def _tod_ns(self, t):
        import datetime as _dtmod

        def _ns(_tm):
            return (
                ((_tm.hour * 3600 + _tm.minute * 60 + _tm.second) * 10**9)
                + _tm.microsecond * 1000
            )

        try:
            if isinstance(t, _dtmod.time):
                if t.tzinfo is not None:
                    return None
                return _ns(t)
            if isinstance(t, str):
                try:
                    return _ns(_dtmod.time.fromisoformat(t))
                except Exception:
                    return _ns(pd.Timestamp(t).time())
            if isinstance(t, pd.Timestamp):
                if t.tzinfo is not None:
                    return None
                return _ns(t.time())
        except Exception:
            return None
        return None

    def _try_native_at_between_time(self, start_t, end_t, inclusive, mode_at):
        if not self._native_ready():
            return None
        _index = self._df.index
        if not isinstance(_index, pd.DatetimeIndex):
            return None
        if _index.tz is not None:
            return None
        _s_ns = self._tod_ns(start_t)
        if _s_ns is None:
            return None
        if mode_at:
            _e_ns = _s_ns
            _inc = 0
        else:
            _e_ns = self._tod_ns(end_t)
            if _e_ns is None:
                return None
            _incmap = {"both": 3, "left": 1, "right": 2, "neither": 0}
            if inclusive not in _incmap:
                return None
            _inc = _incmap[inclusive]
        try:
            _vals = np.ascontiguousarray(_index.asi8, dtype=np.int64)
            _raw = _core.tod_positions(
                _vals, int(_s_ns), int(_e_ns), int(_inc), bool(mode_at)
            )
            _pos = np.frombuffer(_raw, dtype=np.int64).copy()
        except Exception:
            return None
        return HybridFrame.from_pandas(self._df.take(_pos), copy=False)

    def _try_native_xs(self, key, axis, level, drop_level):
        if not self._native_ready():
            return None
        _axmap = {
            0: 0,
            1: 1,
            "index": 0,
            "columns": 1,
            "rows": 0,
            "cols": 1,
        }
        try:
            _ax = _axmap[axis]
        except Exception:
            return None
        _df = self._df
        _axis_index = _df.columns if _ax == 1 else _df.index
        _n_axis = len(_axis_index)
        _is_na_key = _isna_scalar_global(key)

        def _resolve_level(_lv):
            if isinstance(_lv, str):
                if _lv in _axis_index.names:
                    return _axis_index.names.index(_lv)
                return None
            if isinstance(_lv, (bool, np.bool_)):
                return None
            try:
                _i = operator.index(_lv)
            except Exception:
                return None
            _nl = _axis_index.nlevels
            if _i < 0:
                _i += _nl
            if 0 <= _i < _nl:
                return _i
            return None

        _is_multi = isinstance(_axis_index, pd.MultiIndex)
        _pos = None
        _level_codes = []
        _targets = []
        _selected = []
        try:
            if not _is_multi:
                if isinstance(key, (list, tuple, np.ndarray, pd.Index, dict, set)):
                    return None
                _lv0 = 0 if level is None else _resolve_level(level)
                if _lv0 != 0:
                    return None
                _selected = [0]
                if (
                    not _is_na_key
                    and _axis_index.is_unique
                    and _axis_index.is_monotonic_increasing
                ):
                    _sv = self._index_i64_values(_axis_index)
                    if _sv is not None:
                        _kv = self._index_i64_values(pd.Index([key]))
                        if _kv is not None and len(_kv) == 1:
                            _raw1 = _core.sorted_lookup_positions(
                                _sv,
                                np.ascontiguousarray(_kv, dtype=np.int64),
                            )
                            _hit = int(
                                np.frombuffer(_raw1, dtype=np.int64)[0]
                            )
                            _pos = (
                                np.array([_hit], dtype=np.int64)
                                if _hit >= 0
                                else np.empty(0, dtype=np.int64)
                            )
                if _pos is None:
                    try:
                        _loc = _axis_index.get_loc(key)
                    except Exception:
                        return None
                    if isinstance(_loc, (bool, np.bool_)):
                        return None
                    if isinstance(_loc, (int, np.integer)):
                        _pos = np.array([int(_loc)], dtype=np.int64)
                    elif isinstance(_loc, slice):
                        _pos = np.arange(_n_axis, dtype=np.int64)[_loc]
                    elif (
                        isinstance(_loc, np.ndarray)
                        and _loc.dtype == np.bool_
                    ):
                        _pos = np.nonzero(_loc)[0].astype(
                            np.int64, copy=False
                        )
                    else:
                        return None
            else:
                if level is None:
                    if isinstance(key, tuple):
                        _keys = list(key)
                        _selected = list(range(len(_keys)))
                        if len(_keys) == 0 or len(_keys) > _axis_index.nlevels:
                            return None
                    else:
                        _keys = [key]
                        _selected = [0]
                elif isinstance(level, (list, tuple, np.ndarray, pd.Index)):
                    _keys = list(key) if isinstance(key, tuple) else None
                    if _keys is None:
                        return None
                    _selected = []
                    for _lv in level:
                        _r = _resolve_level(_lv)
                        if _r is None:
                            return None
                        _selected.append(_r)
                    if len(_selected) != len(_keys):
                        return None
                else:
                    _r = _resolve_level(level)
                    if _r is None:
                        return None
                    if isinstance(key, tuple):
                        return None
                    _keys = [key]
                    _selected = [_r]
                if len(set(_selected)) != len(_selected):
                    return None
                for _lv, _k in zip(_selected, _keys):
                    _lvl_vals = _axis_index.levels[_lv]
                    if _isna_scalar_global(_k):
                        _targets.append(-1)
                    else:
                        _c = _lvl_vals.get_loc(_k)
                        if not isinstance(_c, (int, np.integer)) or isinstance(
                            _c, (bool, np.bool_)
                        ):
                            return None
                        _targets.append(int(_c))
                    _level_codes.append(
                        np.ascontiguousarray(
                            _axis_index.codes[_lv], dtype=np.int64
                        )
                    )
            if _pos is None:
                _raw = _core.codes_match_positions(
                    _level_codes, [int(x) for x in _targets], int(_n_axis)
                )
                _pos = np.frombuffer(_raw, dtype=np.int64).copy()
        except Exception:
            return None
        if len(_pos) == 0:
            return None
        _drop = bool(drop_level)
        _all_sel = len(_selected) == _axis_index.nlevels
        # pandas xs returns a Series only for a scalar loc: single-ax
        # unique match (axis 0 regardless of drop_level; axis 1 via
        # __getitem__ drop path), or MI full key with level=None on a
        # unique axis. Everything else is a DataFrame, keeping levels
        # when dropped-all cannot droplevel (full selection).
        if not _is_multi:
            _series_case = len(_pos) == 1 and (_drop or _ax == 0)
        else:
            _series_case = (
                _all_sel
                and len(_pos) == 1
                and level is None
                and _axis_index.is_unique
                and (_drop or _ax == 0)
            )
        if _ax == 0:
            _sub = _df.take(_pos)
            if _series_case:
                return _sub.iloc[0]
            if _drop and not _all_sel:
                _sub.index = _sub.index.droplevel(_selected)
            return HybridFrame.from_pandas(_sub, copy=False)
        _sub = _df.take(_pos, axis=1)
        if _series_case:
            return _sub.iloc[:, 0]
        if _drop and not _all_sel:
            _sub.columns = _sub.columns.droplevel(_selected)
        return HybridFrame.from_pandas(_sub, copy=False)

    def _try_native_select_dtypes(self, include, exclude):
        if not HAS_RUST or self._df is None:
            return None
        if self._engine is not Engine.PANDAS_DATAFRAME:
            return None
        try:
            from pandas.core.dtypes.cast import infer_dtype_from_object
            from pandas.core.dtypes.common import (
                invalidate_string_dtypes,
                is_bool_dtype,
                is_list_like,
            )

            _incl = include if is_list_like(include) else (
                (include,) if include is not None else ()
            )
            _excl = exclude if is_list_like(exclude) else (
                (exclude,) if exclude is not None else ()
            )
            _incl = list(_incl)
            _excl = list(_excl)
            if not _incl and not _excl:
                raise ValueError(
                    "at least one of include or exclude must be nonempty"
                )

            def _convert(_dtypes):
                _out = []
                for _dtype in _dtypes:
                    if (isinstance(_dtype, str) and _dtype == "int") or (
                        _dtype is int
                    ):
                        _out.extend([np.int32, np.int64])
                    elif _dtype == "float" or _dtype is float:
                        _out.extend([np.float64, np.float32])
                    else:
                        _out.append(infer_dtype_from_object(_dtype))
                return frozenset(_out)

            _inc_set = _convert(_incl)
            _exc_set = _convert(_excl)
            invalidate_string_dtypes(_inc_set)
            invalidate_string_dtypes(_exc_set)
            if not _inc_set.isdisjoint(_exc_set):
                raise ValueError(
                    f"include and exclude overlap on {(_inc_set & _exc_set)}"
                )

            def _pred(_dtype, _dset):
                _dt = (
                    _dtype
                    if not isinstance(_dtype, pd.ArrowDtype)
                    else _dtype.numpy_dtype
                )
                return (
                    issubclass(_dt.type, tuple(_dset))
                    or (
                        np.number in _dset
                        and getattr(_dt, "_is_numeric", False)
                        and not is_bool_dtype(_dt)
                    )
                    or (
                        isinstance(_dt, pd.StringDtype)
                        and _dt.na_value is np.nan
                        and np.object_ in _dset
                    )
                )

            _type_ids = {}
            _inc_flags = []
            _exc_flags = []
            _col_tids = np.empty(len(self._df.columns), dtype=np.int64)
            for _j in range(len(self._df.columns)):
                _dt = self._df.iloc[:, _j].dtype
                _tid = _type_ids.get(_dt)
                if _tid is None:
                    _tid = len(_inc_flags)
                    _type_ids[_dt] = _tid
                    _inc_flags.append(1 if _pred(_dt, _inc_set) else 0)
                    _exc_flags.append(1 if _pred(_dt, _exc_set) else 0)
                _col_tids[_j] = _tid
            _raw = _core.select_positions_by_flags(
                _col_tids,
                np.ascontiguousarray(_inc_flags, dtype=np.uint8),
                np.ascontiguousarray(_exc_flags, dtype=np.uint8),
                bool(_inc_set),
                bool(_exc_set),
            )
            _pos = np.frombuffer(_raw, dtype=np.int64).copy()
        except (ValueError, TypeError):
            raise
        except Exception:
            return None
        return HybridFrame.from_pandas(
            self._df.iloc[:, _pos], copy=False
        )
    def _try_native_dot(self, other):
        if (
            not HAS_RUST
            or self._engine is not Engine.PANDAS_DATAFRAME
            or self._df is None
        ):
            return None
        _df = self._df

        def _ok_dt(_dt):
            return (
                isinstance(_dt, np.dtype)
                and _dt.kind in "if"
                and _dt.itemsize == 8
            )

        if len(_df.columns) == 0:
            return None
        for _j in range(len(_df.columns)):
            if not _ok_dt(_df.iloc[:, _j].dtype):
                return None
        _k = len(_df.columns)
        _mode = None
        _B = None
        _ocols = None
        _odf = None
        if isinstance(other, HybridFrame):
            _odf = other.to_pandas(copy=False)
            _mode = "df"
        elif isinstance(other, pd.DataFrame):
            _odf = other
            _mode = "df"
        elif isinstance(other, pd.Series):
            _mode = "series"
        elif isinstance(other, np.ndarray):
            _mode = "array"
            _B = other
        elif isinstance(other, list):
            try:
                _B = np.asarray(other)
            except Exception:
                return None
            _mode = "array"
        else:
            return None
        try:
            if _mode == "df":
                if _odf is None:
                    return None
                for _j in range(len(_odf.columns)):
                    if not _ok_dt(_odf.iloc[:, _j].dtype):
                        return None
                if not _df.columns.is_unique or not _odf.index.is_unique:
                    return None
                _pos = self._native_reindex_positions(
                    _odf.index, _df.columns
                )
                if _pos is None or bool((_pos < 0).any()):
                    return None
                _B = _odf.take(_pos).to_numpy(copy=False)
                _ocols = _odf.columns
            elif _mode == "series":
                if not _ok_dt(other.dtype):
                    return None
                if not _df.columns.is_unique or not other.index.is_unique:
                    return None
                _pos = self._native_reindex_positions(
                    other.index, _df.columns
                )
                if _pos is None or bool((_pos < 0).any()):
                    return None
                _B = np.ascontiguousarray(
                    other.to_numpy(copy=False)[_pos]
                ).reshape(-1, 1)
            else:
                if _B.ndim != 2 or not _ok_dt(_B.dtype):
                    return None
                if _B.shape[0] != _k:
                    return None
                _ocols = pd.RangeIndex(_B.shape[1])
            _A = np.ascontiguousarray(_df.to_numpy(copy=False))
            _B = np.ascontiguousarray(_B)
            if _A.dtype != _B.dtype:
                _A = _A.astype(np.float64, copy=False)
                _B = _B.astype(np.float64, copy=False)
            _n, _m = _A.shape[0], _B.shape[1]
            if _A.dtype == np.dtype("int64"):
                _raw = _core.matmul_i64(_A, _B)
                _out = np.frombuffer(_raw, dtype=np.int64).reshape(
                    _n, _m
                ).copy()
            else:
                _raw = _core.matmul_f64(_A, _B)
                _out = np.frombuffer(_raw, dtype=np.float64).reshape(
                    _n, _m
                ).copy()
        except Exception:
            return None
        if _mode == "series":
            return pd.Series(_out[:, 0], index=_df.index)
        return HybridFrame.from_pandas(
            pd.DataFrame(_out, index=_df.index, columns=_ocols), copy=False
        )

    def _try_native_equals(self, other):
        self._flush_pending_sort()
        if (
            not HAS_RUST
            or self._engine is not Engine.PANDAS_DATAFRAME
            or self._df is None
        ):
            return False, None
        if isinstance(other, HybridFrame):
            _odf = other.to_pandas(copy=False)
        elif isinstance(other, pd.DataFrame):
            _odf = other
        else:
            return False, None
        if _odf is None:
            return False, None
        _df = self._df
        if _df.shape != _odf.shape:
            return True, False
        if len(_df.columns) * max(1, len(_df)) < type(self)._PARALLEL_MIN_ELEMENTS:
            return False, None
        try:
            if not _df.index.equals(_odf.index):
                return True, False
            if not _df.columns.equals(_odf.columns):
                return True, False
        except Exception:
            return False, None
        _pa = []
        _pb = []
        _kinds = []
        try:
            from pandas._libs import lib as _pdlib_eq

            for _j in range(len(_df.columns)):
                _s1 = _df.iloc[:, _j]
                _s2 = _odf.iloc[:, _j]
                _d1 = _s1.dtype
                _d2 = _s2.dtype
                if _d1 != _d2:
                    return True, False
                if isinstance(_d1, pd.SparseDtype):
                    return False, None
                if isinstance(_d1, pd.CategoricalDtype):
                    if not np.array_equal(
                        _s1.array.codes, _s2.array.codes
                    ):
                        return True, False
                    continue
                if isinstance(_d1, pd.PeriodDtype):
                    _pa.append(
                        np.ascontiguousarray(_s1.array.asi8, dtype=np.int64)
                    )
                    _pb.append(
                        np.ascontiguousarray(_s2.array.asi8, dtype=np.int64)
                    )
                    _kinds.append(1)
                    continue
                if isinstance(_d1, pd.DatetimeTZDtype):
                    _pa.append(
                        np.ascontiguousarray(_s1.array.asi8, dtype=np.int64)
                    )
                    _pb.append(
                        np.ascontiguousarray(_s2.array.asi8, dtype=np.int64)
                    )
                    _kinds.append(1)
                    continue
                if isinstance(_d1, np.dtype):
                    _a1 = _s1.to_numpy(copy=False)
                    _a2 = _s2.to_numpy(copy=False)
                    _kind = _d1.kind
                    if _kind == "f" and _d1.itemsize == 8:
                        _pa.append(np.ascontiguousarray(_a1, dtype=np.float64))
                        _pb.append(np.ascontiguousarray(_a2, dtype=np.float64))
                        _kinds.append(0)
                    elif _kind == "f" and _d1.itemsize == 4:
                        _pa.append(np.ascontiguousarray(_a1, dtype=np.float32))
                        _pb.append(np.ascontiguousarray(_a2, dtype=np.float32))
                        _kinds.append(2)
                    elif _kind == "c" and _d1.itemsize == 16:
                        _pa.append(
                            np.ascontiguousarray(
                                _a1.view(np.float64).reshape(-1), dtype=np.float64
                            )
                        )
                        _pb.append(
                            np.ascontiguousarray(
                                _a2.view(np.float64).reshape(-1), dtype=np.float64
                            )
                        )
                        _kinds.append(0)
                    elif _kind in "iu" and _d1.itemsize == 8:
                        _pa.append(
                            np.ascontiguousarray(
                                _a1.view(np.int64), dtype=np.int64
                            )
                        )
                        _pb.append(
                            np.ascontiguousarray(
                                _a2.view(np.int64), dtype=np.int64
                            )
                        )
                        _kinds.append(1)
                    elif _kind in "iu":
                        _pa.append(
                            np.ascontiguousarray(_a1, dtype=np.int64).view(
                                np.int64
                            )
                        )
                        _pb.append(
                            np.ascontiguousarray(_a2, dtype=np.int64).view(
                                np.int64
                            )
                        )
                        _kinds.append(1)
                    elif _kind == "b":
                        _pa.append(
                            np.ascontiguousarray(_a1, dtype=np.uint8)
                        )
                        _pb.append(
                            np.ascontiguousarray(_a2, dtype=np.uint8)
                        )
                        _kinds.append(3)
                    elif _kind in "Mm":
                        _pa.append(
                            np.ascontiguousarray(_a1.view("int64"))
                        )
                        _pb.append(
                            np.ascontiguousarray(_a2.view("int64"))
                        )
                        _kinds.append(1)
                    elif _kind == "O":
                        if not _pdlib_eq.array_equivalent(_a1, _a2):
                            return True, False
                    else:
                        return False, None
                    continue
                _arr1 = _s1.array
                _mask1 = getattr(_arr1, "_mask", None)
                if _mask1 is not None:
                    _arr2 = _s2.array
                    _mask2 = getattr(_arr2, "_mask", None)
                    if _mask2 is None:
                        return False, None
                    _m1 = np.asarray(_mask1)
                    _m2 = np.asarray(_mask2)
                    if not np.array_equal(_m1, _m2):
                        return True, False
                    _valid = ~_m1
                    _eq = _pdlib_eq.array_equivalent(
                        np.asarray(_arr1._data)[_valid],
                        np.asarray(_arr2._data)[_valid],
                    )
                    if not _eq:
                        return True, False
                    continue
                if not _pdlib_eq.array_equivalent(
                    np.asarray(_arr1, dtype=object),
                    np.asarray(_s2.array, dtype=object),
                ):
                    return True, False
        except Exception:
            return False, None
        try:
            _eq = _core.arrays_equal_typed(_pa, _pb, _kinds)
        except Exception:
            return False, None
        return True, bool(_eq)

    def _try_native_transpose(self, preserve_ea=True):
        if not self._native_ready():
            return None
        _df = self._df
        if len(_df) == 0 or len(_df.columns) == 0:
            return None
        try:
            _distinct = {_df.iloc[:, _j].dtype for _j in range(len(_df.columns))}
            if preserve_ea and len(_distinct) == 1:
                _only_dt = next(iter(_distinct))
                from pandas.core.dtypes.dtypes import (
                    BaseMaskedDtype as _MaskedDtT,
                )

                if isinstance(
                    _only_dt,
                    (
                        pd.CategoricalDtype,
                        _MaskedDtT,
                        pd.StringDtype,
                    ),
                ) or (
                    HAS_PYARROW and isinstance(_only_dt, pd.ArrowDtype)
                ):
                    _items = []
                    for _j in range(len(_df)):
                        _scalars = [
                            _df.iloc[:, _c].array[_j]
                            for _c in range(len(_df.columns))
                        ]
                        _items.append(
                            (_df.index[_j], pd.array(_scalars, dtype=_only_dt))
                        )
                    _result = self._native_assemble(
                        _items, _df.columns, _df.index
                    )
                    if getattr(_df, "attrs", None):
                        _result.attrs.update(_df.attrs)
                    return HybridFrame.from_pandas(_result, copy=False)
            _vals = np.asarray(_df.values, dtype=object) if _df.values.dtype == object else np.asarray(_df.values)
            _result = pd.DataFrame(
                _vals.T.copy(), index=_df.columns, columns=_df.index
            )
            if getattr(_df, "attrs", None):
                try:
                    _result.attrs.update(_df.attrs)
                except Exception:
                    pass
            return HybridFrame.from_pandas(_result, copy=False)
        except Exception:
            return None
    def _compare_where(self, s, diff):
        """s.where(diff) replicated; None to delegate."""
        _dt = s.dtype
        if isinstance(_dt, pd.SparseDtype):
            return None
        try:
            if isinstance(_dt, np.dtype):
                _arr = s.to_numpy(copy=False)
                _kind = _dt.kind
                if _kind in "iu":
                    _out = np.full(len(s), np.nan, dtype=np.float64)
                    _out[diff] = _arr[diff].astype(np.float64)
                    return pd.Series(_out, index=s.index, name=s.name)
                if _kind == "b":
                    _out = np.full(len(s), np.nan, dtype=object)
                    _out[diff] = _arr[diff]
                    return pd.Series(_out, index=s.index, name=s.name)
                if _kind == "f":
                    _out = _arr.copy()
                    _out[~diff] = np.nan
                    return pd.Series(_out, index=s.index, name=s.name)
                if _kind in "Mm":
                    _out = np.full(len(s), _dt.type("NaT"), dtype=_dt)
                    _out[diff] = _arr[diff]
                    return pd.Series(_out, index=s.index, name=s.name)
                if _kind == "c":
                    _out = np.full(len(s), np.nan + 0j, dtype=_dt)
                    _out[diff] = _arr[diff]
                    return pd.Series(_out, index=s.index, name=s.name)
                if _kind == "O":
                    _out = _arr.copy()
                    _out[~diff] = np.nan
                    return pd.Series(_out, index=s.index, name=s.name)
                return None
            _arr = s.array.copy()
            _arr[~diff] = _dt.na_value
            return pd.Series(_arr, index=s.index, name=s.name)
        except Exception:
            return None

    def _try_native_compare(self, other, kwargs):
        if not self._native_ready():
            return None
        if set(kwargs) - {"align_axis", "keep_shape", "keep_equal", "result_names"}:
            return None
        _align_axis = kwargs.get("align_axis", 1)
        _keep_shape = bool(kwargs.get("keep_shape", False))
        _keep_equal = bool(kwargs.get("keep_equal", False))
        _rn = kwargs.get("result_names", ("self", "other"))
        if not isinstance(_rn, tuple) or len(_rn) != 2:
            return None
        if _align_axis in (1, "columns"):
            _axis = 1
        elif _align_axis in (0, "index", "rows"):
            _axis = 0
        else:
            return None
        if isinstance(other, HybridFrame):
            _odf = other.to_pandas(copy=False)
        elif isinstance(other, pd.DataFrame):
            _odf = other
        else:
            return None
        if _odf is None:
            return None
        _df = self._df
        try:
            if not (_df.index.equals(_odf.index) and _df.columns.equals(_odf.columns)):
                return None
        except Exception:
            return None
        _n = len(_df)
        _k = len(_df.columns)
        if _n == 0 or _k == 0:
            return None
        _masks = [None] * _k
        _pa = []
        _pb = []
        _kinds = []
        _rust_cols = []
        _rust_complex = set()
        try:
            for _j in range(_k):
                _s1 = _df.iloc[:, _j]
                _s2 = _odf.iloc[:, _j]
                if _s1.dtype != _s2.dtype:
                    return None
                _dt = _s1.dtype
                if isinstance(_dt, pd.SparseDtype):
                    return None
                if isinstance(_dt, pd.CategoricalDtype):
                    _masks[_j] = _s1.array.codes != _s2.array.codes
                    continue
                if isinstance(_dt, (pd.PeriodDtype, pd.DatetimeTZDtype)):
                    _masks[_j] = _s1.array.asi8 != _s2.array.asi8
                    continue
                if isinstance(_dt, np.dtype):
                    _a1 = _s1.to_numpy(copy=False)
                    _a2 = _s2.to_numpy(copy=False)
                    _kind = _dt.kind
                    if _kind == "f" and _dt.itemsize == 8:
                        _pa.append(np.ascontiguousarray(_a1, dtype=np.float64))
                        _pb.append(np.ascontiguousarray(_a2, dtype=np.float64))
                        _kinds.append(0)
                        _rust_cols.append(_j)
                    elif _kind == "f" and _dt.itemsize == 4:
                        _pa.append(np.ascontiguousarray(_a1, dtype=np.float32))
                        _pb.append(np.ascontiguousarray(_a2, dtype=np.float32))
                        _kinds.append(2)
                        _rust_cols.append(_j)
                    elif _kind == "c" and _dt.itemsize == 16:
                        _pa.append(np.ascontiguousarray(_a1.view(np.float64).reshape(-1), dtype=np.float64))
                        _pb.append(np.ascontiguousarray(_a2.view(np.float64).reshape(-1), dtype=np.float64))
                        _kinds.append(0)
                        _rust_cols.append(_j)
                        _rust_complex.add(_j)
                    elif _kind in "iu" and _dt.itemsize == 8:
                        _pa.append(np.ascontiguousarray(_a1.view(np.int64), dtype=np.int64))
                        _pb.append(np.ascontiguousarray(_a2.view(np.int64), dtype=np.int64))
                        _kinds.append(1)
                        _rust_cols.append(_j)
                    elif _kind in "iu":
                        _pa.append(np.ascontiguousarray(_a1, dtype=np.int64).view(np.int64))
                        _pb.append(np.ascontiguousarray(_a2, dtype=np.int64).view(np.int64))
                        _kinds.append(1)
                        _rust_cols.append(_j)
                    elif _kind == "b":
                        _pa.append(np.ascontiguousarray(_a1, dtype=np.uint8))
                        _pb.append(np.ascontiguousarray(_a2, dtype=np.uint8))
                        _kinds.append(3)
                        _rust_cols.append(_j)
                    elif _kind in "Mm":
                        _pa.append(np.ascontiguousarray(_a1.view("int64")))
                        _pb.append(np.ascontiguousarray(_a2.view("int64")))
                        _kinds.append(1)
                        _rust_cols.append(_j)
                    elif _kind == "O":
                        _eq = _a1 == _a2
                        if not isinstance(_eq, np.ndarray) or _eq.dtype != np.bool_:
                            return None
                        _na1 = pd.isna(_a1)
                        _na2 = pd.isna(_a2)
                        if _na1.dtype != np.bool_ or _na2.dtype != np.bool_:
                            return None
                        _masks[_j] = ~(_eq | (_na1 & _na2))
                    else:
                        return None
                    continue
                _arr1 = _s1.array
                _mask1 = getattr(_arr1, "_mask", None)
                if _mask1 is not None:
                    _arr2 = _s2.array
                    _mask2 = getattr(_arr2, "_mask", None)
                    if _mask2 is None:
                        return None
                    _m1 = np.asarray(_mask1)
                    _m2 = np.asarray(_mask2)
                    _d1 = np.asarray(_arr1._data)
                    _d2 = np.asarray(_arr2._data)
                    if _d1.dtype == object or _d2.dtype == object or _d1.shape != (_n,) or _d2.shape != (_n,):
                        return None
                    _masks[_j] = (_m1 ^ _m2) | ((~_m1 & ~_m2) & (_d1 != _d2))
                    continue
                if HAS_PYARROW and isinstance(_dt, pd.ArrowDtype):
                    _t = _dt.pyarrow_dtype
                    _npdt = _ARROW_NUMPY_DTYPE.get(str(_t))
                    _is_ts = pa.types.is_timestamp(_t) and _t.tz is None
                    _is_dur = pa.types.is_duration(_t)
                    if _npdt is None and not (_is_ts or _is_dur):
                        return None
                    _ch1 = _s1.array.__arrow_array__().combine_chunks()
                    _ch2 = _s2.array.__arrow_array__().combine_chunks()
                    def _valid_mask(_ch):
                        if _ch.null_count == 0:
                            return np.ones(len(_ch), dtype=bool)
                        _vb = _ch.buffers()[0]
                        if _vb is None:
                            return np.ones(len(_ch), dtype=bool)
                        _bits = np.unpackbits(np.frombuffer(_vb, dtype=np.uint8), bitorder="little")
                        _off = int(_ch.offset)
                        return _bits[_off : _off + len(_ch)].astype(bool)
                    _npd = np.dtype("int64") if (_is_ts or _is_dur) else _npdt
                    _v1 = np.frombuffer(_ch1.buffers()[1], dtype=_npd)[int(_ch1.offset) : int(_ch1.offset) + len(_ch1)]
                    _v2 = np.frombuffer(_ch2.buffers()[1], dtype=_npd)[int(_ch2.offset) : int(_ch2.offset) + len(_ch2)]
                    _vm1 = _valid_mask(_ch1)
                    _vm2 = _valid_mask(_ch2)
                    _masks[_j] = (_vm1 ^ _vm2) | ((_vm1 & _vm2) & (_v1 != _v2))
                    continue
                return None
            if _rust_cols:
                _raw_masks = _core.arrays_diff_mask_typed(_pa, _pb, _kinds)
                for _idx, _j in enumerate(_rust_cols):
                    _mb = np.frombuffer(
                        _raw_masks[_idx], dtype=np.uint8
                    ).astype(bool)
                    if _j in _rust_complex:
                        _mb = _mb.reshape(-1, 2).any(axis=1)
                    _masks[_j] = _mb
        except Exception:
            return None
        if any(_m is None for _m in _masks):
            return None
        _diff = np.column_stack(_masks) if _k else np.zeros((_n, 0), dtype=bool)
        _colmask = _diff.any(axis=0) if _n else np.zeros(_k, dtype=bool)
        _rowmask = _diff.any(axis=1) if _k else np.zeros(_n, dtype=bool)
        _col_pos = np.nonzero(_colmask)[0] if not _keep_shape else np.arange(_k)
        _row_pos = np.nonzero(_rowmask)[0] if not _keep_shape else np.arange(_n)
        if not _keep_shape and (len(_col_pos) == 0 or len(_row_pos) == 0):
            return None
        _self_series = []
        _other_series = []
        for _j in range(_k):
            _s1 = _df.iloc[:, _j]
            _s2 = _odf.iloc[:, _j]
            if _keep_equal:
                _m1 = _s1
                _m2 = _s2
            else:
                _m1 = self._compare_where(_s1, _masks[_j])
                _m2 = self._compare_where(_s2, _masks[_j])
                if _m1 is None or _m2 is None:
                    return None
            _self_series.append(_m1.take(_row_pos))
            _other_series.append(_m2.take(_row_pos))
        try:
            if _axis == 1:
                _items = []
                for _ci, _j in enumerate(_col_pos):
                    _items.append((_j, _self_series[_j].array))
                    _items.append((_j, _other_series[_j].array))
                _col_tuples = []
                for _j in _col_pos:
                    _ct = _df.columns[_j]
                    _base = list(_ct) if isinstance(_df.columns, pd.MultiIndex) else [_ct]
                    _col_tuples.append(tuple(_base + [_rn[0]]))
                    _col_tuples.append(tuple(_base + [_rn[1]]))
                _new_cols = pd.MultiIndex.from_tuples(
                    _col_tuples, names=list(_df.columns.names) + [None]
                )
                _labels = []
                for _pos_i, _j in enumerate(_col_pos):
                    _labels.append(_df.columns[_j])
                    _labels.append(_df.columns[_j])
                _result = self._native_assemble(
                    _items, _df.index.take(_row_pos), _new_cols
                )
            else:
                _sdf = self._native_assemble(
                    [(_df.columns[_j], _self_series[_j].array) for _j in range(_k)],
                    _df.index.take(_row_pos),
                    _df.columns,
                )
                _odf2 = self._native_assemble(
                    [(_df.columns[_j], _other_series[_j].array) for _j in range(_k)],
                    _df.index.take(_row_pos),
                    _df.columns,
                )
                # restrict columns via take before stacking
                _sdf = _sdf.take(_col_pos, axis=1)
                _odf2 = _odf2.take(_col_pos, axis=1)
                _stacked = pd.concat([_sdf, _odf2], axis=0, keys=list(_rn))
                _nr = len(_row_pos)
                _inter = np.empty(2 * _nr, dtype=np.int64)
                _inter[0::2] = np.arange(_nr)
                _inter[1::2] = np.arange(_nr) + _nr
                _result = _stacked.take(_inter, axis=0)
                _idx_tuples = []
                _kept_index = _df.index.take(_row_pos)
                for _lab in list(_kept_index):
                    _base = list(_lab) if isinstance(_df.index, pd.MultiIndex) else [_lab]
                    _idx_tuples.append(tuple(_base + [_rn[0]]))
                    _idx_tuples.append(tuple(_base + [_rn[1]]))
                _result.index = pd.MultiIndex.from_tuples(
                    _idx_tuples, names=list(_df.index.names) + [None]
                )
                _result.columns = _df.columns.take(_col_pos)
            if getattr(_df, "attrs", None):
                try:
                    _result.attrs.update(_df.attrs)
                except Exception:
                    pass
            return HybridFrame.from_pandas(_result, copy=False)
        except Exception:
            return None
    def _mpl_import(self):
        import importlib.util as _ilu

        if _ilu.find_spec("matplotlib") is None:
            return None
        try:
            import matplotlib.pyplot as _plt

            return _plt
        except Exception:
            return None

    def _try_native_hist(self, kwargs):
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return None
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return None
        _plt = self._mpl_import()
        if _plt is None:
            return None
        _allowed = {
            "column", "bins", "color", "density", "histtype", "align",
            "range", "log", "cumulative", "bottom", "label", "alpha",
            "edgecolor", "linewidth", "grid", "ax", "sharex", "sharey",
            "figsize", "layout", "xlabelsize", "xrot", "ylabelsize",
            "yrot", "legend", "by", "hatch",
        }
        if set(kwargs) - _allowed:
            return None
        if kwargs.get("by", None) is not None:
            return None
        if kwargs.get("ax", None) is not None:
            return None
        if kwargs.get("log", False):
            return None
        _histtype = kwargs.get("histtype", "bar")
        if _histtype not in ("bar", "barstacked"):
            return None
        if kwargs.get("align", "mid") != "mid":
            return None
        _df = self._df
        _column = kwargs.get("column", None)
        try:
            if _column is not None:
                if not isinstance(_column, (list, tuple, np.ndarray, pd.Index)):
                    _column = [_column]
                _data = _df[list(_column)]
            else:
                _data = _df.select_dtypes(
                    include=(np.number, "datetime64", "datetimetz"),
                    exclude="timedelta",
                )
        except Exception:
            return None
        if len(_data.columns) == 0:
            return None
        _vals = []
        for _j in range(len(_data.columns)):
            _s = _data.iloc[:, _j]
            _dt = _s.dtype
            if not isinstance(_dt, np.dtype) or _dt.kind not in "iuf":
                return None
            try:
                _v = _s.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            except Exception:
                return None
            _v = _v[~np.isnan(_v)]
            if len(_v) == 0:
                return None
            _vals.append(np.ascontiguousarray(_v, dtype=np.float64))
        _bins = kwargs.get("bins", 10)
        _range = kwargs.get("range", None)
        _density = bool(kwargs.get("density", False))
        _cumulative = bool(kwargs.get("cumulative", False))
        _bottom = kwargs.get("bottom", 0)
        _bar_kw = {}
        for _k in ("color", "alpha", "edgecolor", "linewidth", "hatch"):
            if _k in kwargs:
                _bar_kw[_k] = kwargs[_k]
        _legend = bool(kwargs.get("legend", False))
        try:
            from pandas.plotting._matplotlib.tools import (
                create_subplots as _csub,
            )
            from pandas.plotting._matplotlib.tools import (
                flatten_axes as _flat,
            )
            from pandas.plotting._matplotlib.tools import (
                maybe_adjust_figure as _adj,
            )
            from pandas.plotting._matplotlib.tools import (
                set_ticks_props as _ticks,
            )

            _fig, _axes = _csub(
                naxes=len(_vals),
                ax=None,
                squeeze=False,
                sharex=bool(kwargs.get("sharex", False)),
                sharey=bool(kwargs.get("sharey", False)),
                figsize=kwargs.get("figsize", None),
                layout=kwargs.get("layout", None),
            )
            _flat_axes = _flat(_axes)
            for _i, _v in enumerate(_vals):
                _ax = _flat_axes[_i]
                _edges = np.histogram_bin_edges(
                    _v, bins=_bins, range=_range
                )
                _edges = np.ascontiguousarray(_edges, dtype=np.float64)
                _counts = np.frombuffer(
                    _core.histogram_counts(_v, _edges), dtype=np.int64
                ).astype(np.float64)
                _heights = _counts
                if _density:
                    _bw = np.diff(_edges)
                    _tot = _counts.sum()
                    if _tot > 0:
                        _heights = _counts / (_tot * _bw)
                if _cumulative:
                    _heights = np.cumsum(_heights)
                _centers = (_edges[:-1] + _edges[1:]) / 2.0
                _bkw = dict(_bar_kw)
                if _legend:
                    if "label" not in kwargs:
                        _bkw["label"] = _data.columns[_i]
                    elif _i == 0:
                        _bkw["label"] = kwargs["label"]
                _ax.bar(
                    _centers,
                    _heights,
                    width=np.diff(_edges),
                    bottom=_bottom,
                    align="center",
                    **_bkw,
                )
                _ax.set_title(_data.columns[_i])
                _ax.grid(bool(kwargs.get("grid", True)))
                if _legend:
                    _ax.legend()
            _ticks(
                _axes,
                xlabelsize=kwargs.get("xlabelsize", None),
                xrot=kwargs.get("xrot", None),
                ylabelsize=kwargs.get("ylabelsize", None),
                yrot=kwargs.get("yrot", None),
            )
            _adj(_fig, wspace=0.3, hspace=0.3)
            return _axes
        except Exception:
            return None

    def _try_native_boxplot(self, kwargs):
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return None
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return None
        _plt = self._mpl_import()
        if _plt is None:
            return None
        _allowed = {
            "column", "by", "ax", "fontsize", "rot", "grid", "figsize",
            "layout", "return_type", "vert", "whis", "patch_artist",
            "widths", "showfliers", "showcaps", "showmeans", "meanline",
            "meanprops", "medianprops", "boxprops", "capprops",
            "whiskerprops", "flierprops", "notch", "bootstrap",
            "autorange", "color", "xlabel", "ylabel", "labels",
            "tick_labels", "positions",
        }
        if set(kwargs) - _allowed:
            return None
        if kwargs.get("by", None) is not None:
            return None
        _return_type = kwargs.get("return_type", None)
        if _return_type not in (None, "axes", "dict", "both"):
            return None
        if kwargs.get("layout", None) is not None:
            return None
        if kwargs.get("bootstrap", None) is not None:
            return None
        _df = self._df
        try:
            from pandas.api.types import is_numeric_dtype as _is_num

            _num_cols = [
                _df.columns[_j]
                for _j in range(len(_df.columns))
                if _is_num(_df.iloc[:, _j].dtype)
            ]
            _column = kwargs.get("column", None)
            if _column is None:
                _cols = list(_num_cols)
            elif isinstance(_column, (list, tuple)):
                _cols = list(_column)
            else:
                _cols = [_column]
            _data = _df[_cols] if _cols else None
            if _data is None or len(_data.columns) == 0:
                return None
            _whis = kwargs.get("whis", 1.5)
            _autorange = bool(kwargs.get("autorange", False))
            if isinstance(_whis, (list, tuple, np.ndarray)):
                if len(_whis) != 2:
                    return None
                _mode, _wa, _wb = 1, float(_whis[0]), float(_whis[1])
            else:
                _mode = 2 if _autorange else 0
                _wa = _wb = float(_whis)
            _stats = []
            for _j in range(len(_data.columns)):
                _s = _data.iloc[:, _j]
                _dt = _s.dtype
                if isinstance(_dt, np.dtype):
                    if _dt.kind == "c":
                        return None
                    if _dt.kind == "u" and _dt.itemsize == 8:
                        _raw = _s.to_numpy(copy=False)
                        if len(_raw) and int(_raw.max()) > 9007199254740991:
                            return None
                try:
                    _v = _s.dropna().to_numpy(dtype=np.float64, copy=False)
                except Exception:
                    return None
                if len(_v) == 0:
                    return None
                _v = np.ascontiguousarray(_v, dtype=np.float64)
                _q1, _med, _q3, _wl, _wh, _fl = _core.boxplot_stats(
                    _v, int(_mode), float(_wa), float(_wb)
                )
                _iqr = _q3 - _q1
                _ci = 1.57 * _iqr / np.sqrt(len(_v))
                _stats.append(
                    {
                        "mean": float(np.mean(_v)),
                        "iqr": float(_iqr),
                        "cilo": float(_med - _ci),
                        "cihi": float(_med + _ci),
                        "whislo": float(_wl),
                        "whishi": float(_wh),
                        "fliers": np.frombuffer(_fl, dtype=np.float64).copy(),
                        "q1": float(_q1),
                        "med": float(_med),
                        "q3": float(_q3),
                    }
                )
            _ax = kwargs.get("ax", None)
            if _ax is None:
                _figsize = kwargs.get("figsize", None)
                _rc = {"figure.figsize": _figsize} if _figsize is not None else {}
                with _plt.rc_context(_rc):
                    _ax = _plt.gca()
            _bk = {
                _k: _v
                for _k, _v in kwargs.items()
                if _k
                in {
                    "vert", "patch_artist", "widths", "showfliers",
                    "showcaps", "showmeans", "meanline", "meanprops",
                    "medianprops", "boxprops", "capprops", "whiskerprops",
                    "flierprops", "notch", "positions", "labels",
                    "tick_labels",
                }
            }
            _xlabel = _bk.pop("xlabel", None) if "xlabel" in _bk else kwargs.get("xlabel", None)
            _ylabel = kwargs.get("ylabel", None)
            if _xlabel:
                from pandas.io.formats.printing import pprint_thing as _ppt

                _ax.set_xlabel(_ppt(_xlabel))
            if _ylabel:
                from pandas.io.formats.printing import pprint_thing as _ppt

                _ax.set_ylabel(_ppt(_ylabel))
            _bp = _ax.bxp(_stats, **_bk)
            _fontsize = kwargs.get("fontsize", None)
            if _fontsize is not None:
                _ax.tick_params(axis="both", labelsize=_fontsize)
            from pandas.io.formats.printing import pprint_thing as _ppt2
            from pandas.plotting._matplotlib.boxplot import (
                _set_ticklabels as _stl,
            )
            from pandas.plotting._matplotlib.style import (
                get_standard_colors as _gsc,
            )

            _keys = [_ppt2(_c) for _c in _cols]
            _stl(
                ax=_ax,
                labels=_keys,
                is_vertical=_bk.get("vert", True),
                rotation=kwargs.get("rot", 0),
            )
            _colors = np.take(_gsc(num_colors=3), [0, 0, 2])
            _colors = np.append(_colors, "k")
            _color_kw = kwargs.get("color", None)
            if _color_kw:
                from pandas.core.dtypes.common import is_dict_like as _idl

                if _idl(_color_kw):
                    _valid_keys = ["boxes", "whiskers", "medians", "caps"]
                    _k2i = dict(zip(_valid_keys, range(4)))
                    for _kk, _vv in _color_kw.items():
                        if _kk in _valid_keys:
                            _colors[_k2i[_kk]] = _vv
                        else:
                            raise ValueError(
                                f"color dict contains invalid key '{_kk}'. "
                                f"The key must be either {_valid_keys}"
                            )
                else:
                    _colors.fill(_color_kw)
            from pandas.plotting._matplotlib.boxplot import (
                maybe_color_bp as _mcbp,
            )

            _mcbp(_bp, color_tup=_colors, **_bk)
            _ax.grid(bool(kwargs.get("grid", True)))
            if _return_type == "dict":
                return _bp
            if _return_type == "both":
                from pandas.plotting._matplotlib.boxplot import BoxPlot as _BP

                return _BP.BP(ax=_ax, lines=_bp)
            return _ax
        except Exception:
            return None

    def _try_native_plot(self, args, kwargs):
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return None
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return None
        if args:
            return None
        _plt = self._mpl_import()
        if _plt is None:
            return None
        _kind_raw = kwargs.get("kind", None)
        _kind = {"density": "kde"}.get(_kind_raw, _kind_raw)
        if _kind not in (
            None, "line", "bar", "barh", "area", "pie", "hexbin", "scatter", "kde",
        ):
            return None
        _allowed = {
            "x", "y", "kind", "ax", "figsize", "title", "grid", "legend",
            "rot", "xlim", "ylim", "logx", "logy", "loglog", "use_index",
            "xticks", "yticks", "sort_columns", "color", "alpha", "label",
            "xlabel", "ylabel", "linewidth", "linestyle", "width",
            "bottom", "left", "align", "position", "log", "stacked",
            "sort", "c", "s", "marker", "edgecolors", "secondary_y",
            "subplots", "sharex", "sharey", "layout", "by", "fontsize",
            "colormap", "cmap", "include_bool", "table",
            "xlabelsize", "ylabelsize", "xrot", "yrot", "backend", "style",
            "autopct", "counterclock", "startangle", "pctdistance",
            "labeldistance", "wedgeprops", "textprops", "shadow",
            "radius", "normalize", "frame", "colors", "C", "colorbar",
            "gridsize", "bins", "mincnt", "linewidths", "bw_method",
            "ind", "weights",
            "reduce_C_function", "extent", "norm", "vmin", "vmax",
            "mark_right",
        }
        if set(kwargs) - _allowed:
            return None
        _by_param = kwargs.get("by", None)
        if _by_param is not None and _kind in ("pie", "kde"):
            return None
        if _by_param is not None and _kind in ("scatter", "hexbin"):
            # pandas by= for scatter/hexbin goes through
            # reconstruct_data_with_by; callable/array/empty by errors
            # (or behaves) upstream-specific ways - delegate those.
            if callable(_by_param) or isinstance(
                _by_param, (pd.Series, np.ndarray, dict, set)
            ):
                return None
            if isinstance(_by_param, (list, tuple)) and (
                len(_by_param) == 0
                or any(
                    callable(_c) or isinstance(_c, (pd.Series, np.ndarray))
                    for _c in _by_param
                )
            ):
                return None
        _secondary_early = kwargs.get("secondary_y", False)
        if _secondary_early and _kind in ("pie", "kde"):
            return None
        if kwargs.get("backend", None) is not None:
            return None
        if kwargs.get("style", None) is not None:
            return None
        if kwargs.get("table", False):
            return None
        _subplots_param = kwargs.get("subplots", False)
        _subplots_grouped = isinstance(
            _subplots_param, (list, tuple, np.ndarray)
        )
        _subplots_on = bool(_subplots_param)
        if _subplots_grouped and _by_param is not None and _kind in (
            "scatter", "hexbin"
        ):
            return None
        for _lk in ("logx", "logy", "loglog"):
            if _lk in kwargs:
                _lv = kwargs[_lk]
                if not (
                    _lv is None
                    or _lv is True
                    or _lv is False
                    or _lv == "sym"
                ):
                    return None
        if _kind == "area" and (
            kwargs.get("logy", False) or kwargs.get("loglog", False)
        ):
            raise ValueError("Log-y scales are not supported in area plot")
        if "cmap" in kwargs and kwargs.get("colormap", None) is not None:
            return None
        _df = self._df
        try:
            from pandas.api.types import (
                is_numeric_dtype as _is_num2,
            )
            from pandas.io.formats.printing import pprint_thing as _ppt_plot

            # object columns that infer to numeric/datetime delegate
            _inferred = _df.infer_objects(copy=False)
            for _j in range(len(_df.columns)):
                if _df.iloc[:, _j].dtype.kind == "O" and _inferred.iloc[
                    :, _j
                ].dtype.kind in "iufMm":
                    return None
            _include_bool = bool(kwargs.get("include_bool", False))

            def _select_cols(frame):
                _inc = [np.number, "datetime", "datetimetz", "timedelta"]
                if _include_bool:
                    _inc.append(np.bool_)
                return list(
                    frame.select_dtypes(include=_inc).columns
                )

            def _validate_groups(_raw_cols):
                # replicate _validate_subplots_kwarg (valid cases only;
                # anything else delegates so pandas raises identically)
                try:
                    from pandas.core.dtypes.inference import is_list_like as _ill

                    if isinstance(_raw_cols, pd.MultiIndex):
                        return None
                    if _raw_cols.nunique() != len(_raw_cols):
                        return None
                    _out = []
                    _seen = set()
                    for _grp in _subplots_param:
                        if not _ill(_grp):
                            return None
                        _locs = _raw_cols.get_indexer_for(list(_grp))
                        if bool((_locs == -1).any()):
                            return None
                        _uniq = set(_grp)
                        if _seen & _uniq:
                            return None
                        _seen |= _uniq
                        _out.append(tuple(int(_x) for _x in _locs))
                    for _c in _raw_cols.difference(_seen):
                        _out.append((int(_raw_cols.get_loc(_c)),))
                    return _out
                except Exception:
                    return None

            _df_pre_by = _df
            if _by_param is not None:
                if _kind not in ("scatter", "hexbin") and (
                    kwargs.get("x", None) is not None
                    or kwargs.get("y", None) is not None
                ):
                    return None
                if _kind in ("scatter", "hexbin") and (
                    kwargs.get("x", None) is None
                    or kwargs.get("y", None) is None
                ):
                    return None
                _by_cols = (
                    [_by_param]
                    if isinstance(_by_param, (str, int, float, bool))
                    or not isinstance(_by_param, (list, tuple, np.ndarray, pd.Index))
                    else list(_by_param)
                )
                if any(_c not in _df.columns for _c in _by_cols):
                    return None
                from pandas.plotting._matplotlib.groupby import (
                    reconstruct_data_with_by as _recon_by,
                )

                _recon_cols = [
                    _c
                    for _c in _df.columns
                    if _c not in _by_cols and _is_num2(_df[_c].dtype)
                ]
                if not _recon_cols:
                    return None
                _df = _recon_by(_df, by=_by_param, cols=_recon_cols)
                _subplots_on = True
                _subplots_grouped = False
            _ax_param = kwargs.get("ax", None)
            _figsize = kwargs.get("figsize", None)
            _sharex_param = kwargs.get("sharex", None)
            if _sharex_param is None:
                _sharex = _ax_param is None and _by_param is None
            elif isinstance(_sharex_param, (bool, np.bool_)):
                _sharex = bool(_sharex_param)
            else:
                return None
            _sharey = bool(kwargs.get("sharey", False))
            _layout = kwargs.get("layout", None)
            _legend_param = kwargs.get("legend", True)
            _grid_param = kwargs.get("grid", None)
            _grid_val = (
                bool(_plt.rcParams["axes.grid"])
                if _grid_param is None
                else bool(_grid_param)
            )
            _title = kwargs.get("title", None)
            _rot = kwargs.get("rot", None)
            _fontsize = kwargs.get("fontsize", None)
            _use_index = bool(kwargs.get("use_index", True))
            _stacked = bool(kwargs.get("stacked", False))
            _colormap = kwargs.get("colormap", kwargs.get("cmap", None))

            def _legend_title():
                if isinstance(_df.columns, pd.MultiIndex):
                    return ",".join(
                        _ppt_plot(_nm) for _nm in _df.columns.names
                    )
                _nm = _df.columns.name
                return None if _nm is None else _ppt_plot(_nm)

            def _index_name_plot(_barh=False):
                _custom = kwargs.get("ylabel" if _barh else "xlabel", None)
                if _custom is not None:
                    return _ppt_plot(_custom)
                if _x_lab is not None and not _barh:
                    return _ppt_plot(_x_lab)
                if not _use_index:
                    return None
                _idx = _df.index
                if isinstance(_idx, pd.MultiIndex):
                    if any(_x is not None for _x in _idx.names):
                        return ",".join(_ppt_plot(_x) for _x in _idx.names)
                    return None
                return None if _idx.name is None else _ppt_plot(_idx.name)

            def _apply_common(_ax):
                if kwargs.get("xticks") is not None:
                    _ax.set_xticks(kwargs["xticks"])
                if kwargs.get("yticks") is not None:
                    _ax.set_yticks(kwargs["yticks"])
                if kwargs.get("xlim") is not None and _kind != "bar":
                    _ax.set_xlim(kwargs["xlim"])
                if kwargs.get("ylim") is not None and _kind != "barh":
                    _ax.set_ylim(kwargs["ylim"])
                if kwargs.get("ylabel") is not None:
                    _ax.set_ylabel(_ppt_plot(kwargs["ylabel"]))
                _ax.grid(_grid_val)
                if _fontsize is not None:
                    _ax.tick_params(axis="both", labelsize=_fontsize)
                    if hasattr(_ax, "right_ax"):
                        _ax.right_ax.tick_params(
                            axis="y", labelsize=_fontsize
                        )
                if _rot is not None and _kind not in ("barh",):
                    for _lab in _ax.get_xticklabels():
                        _lab.set_rotation(_rot)
                if _rot is not None and _kind == "barh":
                    for _lab in _ax.get_yticklabels():
                        _lab.set_rotation(_rot)

            def _apply_title(_fig, _axes_list, _nseries=None):
                if _title is None:
                    return
                if _subplots_on:
                    if isinstance(_title, (list, tuple, np.ndarray)):
                        if len(_title) != (
                            len(_axes_list) if _nseries is None else _nseries
                        ):
                            raise ValueError(
                                "The length of `title` must equal the number "
                                "of columns if using `title` of type `list` "
                                "and `subplots=True`.\n"
                                f"length of title = {len(_title)}\n"
                                f"number of columns = {len(_axes_list) if _nseries is None else _nseries}"
                            )
                        for _ax_i, _t in zip(_axes_list, _title):
                            _ax_i.set_title(_t)
                    else:
                        _fig.suptitle(_title)
                else:
                    if isinstance(_title, (list, tuple, np.ndarray)):
                        raise ValueError(
                            "Using `title` of type `list` is not supported "
                            "unless `subplots=True` is passed"
                        )
                    _axes_list[0].set_title(_title)

            def _make_axes(_naxes, _layout_type):
                if _subplots_on:
                    from pandas.plotting._matplotlib.tools import (
                        create_subplots as _csub2,
                    )

                    _fig2, _axes_obj = _csub2(
                        naxes=_naxes,
                        sharex=_sharex,
                        sharey=_sharey,
                        figsize=_figsize,
                        ax=_ax_param,
                        layout=_layout,
                        layout_type=_layout_type,
                    )
                    if isinstance(_axes_obj, np.ndarray):
                        _flat = list(_axes_obj.flatten())
                    else:
                        _flat = [_axes_obj]
                    return _fig2, _flat
                if _ax_param is None:
                    _rc = (
                        {"figure.figsize": _figsize}
                        if _figsize is not None
                        else {}
                    )
                    with _plt.rc_context(_rc):
                        _ax0 = _plt.gca()
                    return _ax0.figure, [_ax0]
                if _figsize is not None:
                    try:
                        _ax_param.figure.set_size_inches(_figsize)
                    except Exception:
                        pass
                return _ax_param.figure, [_ax_param]

            def _apply_log_scales(_axes_list):
                if kwargs.get("logx") or kwargs.get("loglog"):
                    _sc = (
                        "symlog"
                        if kwargs.get("logx") == "sym"
                        or kwargs.get("loglog") == "sym"
                        else "log"
                    )
                    for _a in _axes_list:
                        _a.set_xscale(_sc)
                if kwargs.get("logy") or kwargs.get("loglog"):
                    _sc = (
                        "symlog"
                        if kwargs.get("logy") == "sym"
                        or kwargs.get("loglog") == "sym"
                        else "log"
                    )
                    for _a in _axes_list:
                        _a.set_yscale(_sc)

            _secondary = kwargs.get("secondary_y", False)

            def _on_right(_i, _col):
                if isinstance(_secondary, (bool, np.bool_)):
                    return bool(_secondary)
                if isinstance(
                    _secondary, (list, tuple, np.ndarray, pd.Index)
                ):
                    return _col in list(_secondary)
                return _col == _secondary

            def _maybe_right(_ax0, _i, _col):
                if not _on_right(_i, _col):
                    _ax0.get_yaxis().set_visible(True)
                    return _ax0
                if hasattr(_ax0, "right_ax"):
                    _axr = _ax0.right_ax
                elif hasattr(_ax0, "left_ax"):
                    _axr = _ax0.left_ax
                else:
                    _axr = _ax0.twinx()
                    try:
                        _axr._get_lines = _ax0._get_lines
                    except Exception:
                        pass
                    try:
                        _axr._get_patches_for_fill = _ax0._get_patches_for_fill
                    except Exception:
                        pass
                    _ax0.right_ax = _axr
                    _axr.left_ax = _ax0
                    if not (
                        len(_ax0.lines)
                        or len(_ax0.artists)
                        or len(_ax0.containers)
                    ):
                        _ax0.get_yaxis().set_visible(False)
                    if kwargs.get("logy") or kwargs.get("loglog"):
                        _axr.set_yscale(
                            "symlog"
                            if (
                                kwargs.get("logy") == "sym"
                                or kwargs.get("loglog") == "sym"
                            )
                            else "log"
                        )
                _axr.get_yaxis().set_visible(True)
                return _axr
            # ---------------- scatter ----------------
            if _kind == "scatter":
                if _subplots_on and _by_param is None:
                    return None
                _x_lab = kwargs.get("x", None)
                _y_lab = kwargs.get("y", None)
                if _x_lab is None or _y_lab is None:
                    return None
                if _by_param is not None:
                    # pandas resolves int x/y positionally on the
                    # ORIGINAL frame, then looks them up on the
                    # reconstructed MI frame (bug-for-bug parity).
                    if (
                        isinstance(_x_lab, (int, np.integer))
                        and not isinstance(_x_lab, (bool, np.bool_))
                        and not _df_pre_by.columns._holds_integer()
                    ):
                        _x_lab = _df_pre_by.columns[int(_x_lab)]
                    if (
                        isinstance(_y_lab, (int, np.integer))
                        and not isinstance(_y_lab, (bool, np.bool_))
                        and not _df_pre_by.columns._holds_integer()
                    ):
                        _y_lab = _df_pre_by.columns[int(_y_lab)]
                    _c_now = kwargs.get("c", None)
                    if _c_now is not None and kwargs.get("color", None) is not None:
                        return None
                    if isinstance(_c_now, tuple) and _c_now in _df.columns:
                        return None
                    _s_now = kwargs.get("s", None)
                    if isinstance(_s_now, str) and _s_now in _df_pre_by.columns:
                        return None
                    from pandas.api.types import (
                        is_extension_array_dtype as _is_ext_arr,
                    )

                    try:
                        _is_ext = _is_ext_arr(_df[_x_lab]) or _is_ext_arr(
                            _df[_y_lab]
                        )
                    except Exception:
                        return None
                    if _is_ext:
                        return None
                if _x_lab not in _df.columns or _y_lab not in _df.columns:
                    return None
                _c_kw = kwargs.get("c", None)
                if isinstance(_c_kw, (str,)) and _c_kw in _df.columns:
                    return None
                _fig, _axes_list = _make_axes(1, "box")
                _ax = _axes_list[0]
                _apply_log_scales(_axes_list)
                _skw = {
                    _k: _v
                    for _k, _v in kwargs.items()
                    if _k
                    in {"c", "s", "marker", "alpha", "color", "edgecolors", "label", "norm", "cmap"}
                }
                if "cmap" in _skw and _colormap is not None:
                    _skw.pop("cmap")
                if _colormap is not None:
                    _skw["cmap"] = _colormap
                if _by_param is not None:
                    _skw.setdefault("s", 20)
                    _skw["label"] = (
                        kwargs.get("label") if _legend_param else None
                    )
                    _coll = _ax.scatter(
                        _df[_x_lab].values, _df[_y_lab].values, **_skw
                    )
                    if _legend_param:
                        import warnings as _warnings_plot

                        with _warnings_plot.catch_warnings():
                            _warnings_plot.simplefilter("ignore")
                            _ax.legend(loc="best")
                    for _ax_i in _axes_list:
                        _ax_i.set_xlabel(
                            _ppt_plot(kwargs["xlabel"])
                            if kwargs.get("xlabel") is not None
                            else _ppt_plot(_x_lab)
                        )
                        _ax_i.set_ylabel(
                            _ppt_plot(kwargs["ylabel"])
                            if kwargs.get("ylabel") is not None
                            else _ppt_plot(_y_lab)
                        )
                        _apply_common(_ax_i)
                    _apply_title(_fig, _axes_list, _nseries=1)
                    _res = np.array(_axes_list, dtype=object)
                    if _layout is not None and not isinstance(
                        _ax_param, (list, tuple, np.ndarray, pd.Index)
                    ):
                        _res = _res.reshape(*_layout)
                    return _res
                _coll = _ax.scatter(_df[_x_lab], _df[_y_lab], **_skw)
                if kwargs.get("label") is not None and _legend_param:
                    _ax.legend([_coll], [kwargs["label"]], loc="best")
                _ax.set_xlabel(
                    _ppt_plot(kwargs["xlabel"])
                    if kwargs.get("xlabel") is not None
                    else _ppt_plot(_x_lab)
                )
                _ax.set_ylabel(
                    _ppt_plot(kwargs["ylabel"])
                    if kwargs.get("ylabel") is not None
                    else _ppt_plot(_y_lab)
                )
                _apply_common(_ax)
                _apply_title(_fig, _axes_list)
                return _ax

            # ---------------- hexbin ----------------
            if _kind == "hexbin":
                _x_lab = kwargs.get("x", None)
                _y_lab = kwargs.get("y", None)
                if _x_lab is None or _y_lab is None:
                    return None
                if _by_param is not None:
                    # pandas resolves int x/y on the ORIGINAL frame,
                    # numeric-checks there, then looks up on the
                    # reconstructed MI frame (bug-for-bug parity).
                    if (
                        isinstance(_x_lab, (int, np.integer))
                        and not isinstance(_x_lab, (bool, np.bool_))
                        and not _df_pre_by.columns._holds_integer()
                    ):
                        _x_lab = _df_pre_by.columns[int(_x_lab)]
                    if (
                        isinstance(_y_lab, (int, np.integer))
                        and not isinstance(_y_lab, (bool, np.bool_))
                        and not _df_pre_by.columns._holds_integer()
                    ):
                        _y_lab = _df_pre_by.columns[int(_y_lab)]
                    if _x_lab not in _df_pre_by.columns or _y_lab not in _df_pre_by.columns:
                        return None
                    if not _is_num2(_df_pre_by[_x_lab].dtype):
                        raise ValueError("hexbin requires x column to be numeric")
                    if not _is_num2(_df_pre_by[_y_lab].dtype):
                        raise ValueError("hexbin requires y column to be numeric")
                    if _x_lab not in _df.columns or _y_lab not in _df.columns:
                        return None
                    _C_pre = kwargs.get("C", None)
                    if isinstance(_C_pre, (int, np.integer)) and not isinstance(
                        _C_pre, (bool, np.bool_)
                    ):
                        return None
                    if _C_pre is not None and _C_pre not in _df.columns:
                        return None
                else:
                    if _x_lab not in _df.columns or _y_lab not in _df.columns:
                        return None
                    if not _is_num2(_df[_x_lab].dtype):
                        raise ValueError("hexbin requires x column to be numeric")
                    if not _is_num2(_df[_y_lab].dtype):
                        raise ValueError("hexbin requires y column to be numeric")
                _fig, _axes_list = _make_axes(1, "box")
                _ax = _axes_list[0]
                _apply_log_scales(_axes_list)
                import matplotlib as _mpl

                _cmap_obj = _mpl.colormaps.get_cmap(
                    _colormap if _colormap is not None else "BuGn"
                )
                _C = kwargs.get("C", None)
                if _by_param is not None:
                    if isinstance(_C, (int, np.integer)) and not isinstance(
                        _C, (bool, np.bool_)
                    ):
                        return None
                    if _C is not None and _C not in _df.columns:
                        return None
                    _c_values = _df[_C].values if _C is not None else None
                else:
                    if isinstance(_C, (int, np.integer)) and not _df.columns._holds_integer():
                        _C = _df.columns[int(_C)]
                    _c_values = _df[_C].to_numpy(copy=False) if _C is not None else None
                _hkw = {
                    _k: _v
                    for _k, _v in kwargs.items()
                    if _k
                    in {
                        "gridsize", "bins", "mincnt", "linewidths", "alpha",
                        "reduce_C_function", "extent", "norm", "vmin", "vmax",
                    }
                    or (_by_param is not None and _k == "label")
                }
                if _by_param is not None:
                    _ax.hexbin(
                        _df[_x_lab].values,
                        _df[_y_lab].values,
                        C=_c_values,
                        cmap=_cmap_obj,
                        **_hkw,
                    )
                else:
                    _ax.hexbin(
                        _df[_x_lab].to_numpy(copy=False),
                        _df[_y_lab].to_numpy(copy=False),
                        C=_c_values,
                        cmap=_cmap_obj,
                        **_hkw,
                    )
                if kwargs.get("colorbar", True):
                    _fig.colorbar(_ax.collections[-1], ax=_ax)
                if _by_param is not None:
                    for _ax_i in _axes_list:
                        _ax_i.set_xlabel(
                            _ppt_plot(kwargs["xlabel"])
                            if kwargs.get("xlabel") is not None
                            else _ppt_plot(_x_lab)
                        )
                        _ax_i.set_ylabel(
                            _ppt_plot(kwargs["ylabel"])
                            if kwargs.get("ylabel") is not None
                            else _ppt_plot(_y_lab)
                        )
                        _apply_common(_ax_i)
                    _apply_title(_fig, _axes_list, _nseries=1)
                    _res = np.array(_axes_list, dtype=object)
                    if _layout is not None and not isinstance(
                        _ax_param, (list, tuple, np.ndarray, pd.Index)
                    ):
                        _res = _res.reshape(*_layout)
                    return _res
                _ax.set_xlabel(
                    _ppt_plot(kwargs["xlabel"])
                    if kwargs.get("xlabel") is not None
                    else _ppt_plot(_x_lab)
                )
                _ax.set_ylabel(
                    _ppt_plot(kwargs["ylabel"])
                    if kwargs.get("ylabel") is not None
                    else _ppt_plot(_y_lab)
                )
                _apply_common(_ax)
                _apply_title(_fig, _axes_list)
                return _ax

            # ---------------- pie ----------------
            if _kind == "pie":
                _y_lab = kwargs.get("y", None)
                if _y_lab is None and not _subplots_on:
                    return None
                _sel = _select_cols(_df)
                if _y_lab is not None:
                    if isinstance(_y_lab, (list, tuple, np.ndarray)):
                        _pie_cols = list(_y_lab)
                    else:
                        _pie_cols = [_y_lab]
                else:
                    _pie_cols = list(_sel)
                if not _pie_cols:
                    return None
                from pandas.core.dtypes.base import ExtensionDtype as _ExtDtype_pc
                for _pc in _pie_cols:
                    if _pc not in _df.columns:
                        return None
                    _dt_pc = _df[_pc].dtype
                    if not (
                        isinstance(_dt_pc, np.dtype) and _dt_pc.kind in "iufb"
                    ) and not (
                        isinstance(_dt_pc, _ExtDtype_pc)
                        and _dt_pc.kind in "iufb"
                    ):
                        return None
                _pie_data = {}
                for _pc in _pie_cols:
                    _vals = _df[_pc].fillna(0)
                    if bool((_vals < 0).any()):
                        raise ValueError(
                            "pie plot doesn't allow negative values"
                        )
                    _pie_data[_pc] = _vals.to_numpy(dtype=np.float64, copy=False)
                from pandas.plotting._matplotlib.style import (
                    get_standard_colors as _gsc2,
                )

                _user_colors = kwargs.get("colors", None)
                _colors_all = _gsc2(
                    num_colors=len(_df.index),
                    colormap=_colormap,
                    color=_user_colors,
                )
                _pie_kw = {
                    _k: _v
                    for _k, _v in kwargs.items()
                    if _k
                    in {
                        "autopct", "counterclock", "startangle",
                        "pctdistance", "labeldistance", "wedgeprops",
                        "textprops", "shadow", "radius", "normalize",
                        "frame",
                    }
                }
                _pie_kw.setdefault("colors", _colors_all)
                _idx_labels = [_ppt_plot(_v) for _v in _df.index]
                _groups_pie = None
                if _subplots_grouped:
                    _groups_pie = _validate_groups(_df.columns)
                    if _groups_pie is None:
                        return None
                _naxes_pie = (
                    len(_groups_pie)
                    if _groups_pie is not None
                    else len(_pie_cols)
                    if _subplots_on
                    else 1
                )
                _fig, _axes_list = _make_axes(_naxes_pie, "horizontal")
                _apply_log_scales(_axes_list)
                _legend_handles = []
                _legend_labels = []
                _labels_kw = kwargs.get("labels", None)
                for _i, _pc in enumerate(_pie_cols):
                    if _groups_pie is not None:
                        _gi = next(
                            (
                                _g
                                for _g, _grp in enumerate(_groups_pie)
                                if _i in _grp
                            ),
                            None,
                        )
                        if _gi is None:
                            return None
                        _ax = _axes_list[_gi]
                    elif _subplots_on:
                        _ax = _axes_list[_i]
                    else:
                        _ax = _axes_list[0]
                    _ax.set_ylabel(_ppt_plot(_pc))
                    _yvals = _pie_data[_pc]
                    _labels = (
                        list(_labels_kw) if _labels_kw is not None else list(_idx_labels)
                    )
                    _blabels = [
                        "" if _v == 0 else _lab
                        for _lab, _v in zip(_labels, _yvals)
                    ]
                    _res = _ax.pie(_yvals, labels=_blabels, **_pie_kw)
                    if kwargs.get("autopct") is not None:
                        _patches, _texts, _autotexts = _res
                    else:
                        _patches, _texts = _res
                        _autotexts = []
                    if _fontsize is not None:
                        for _t in list(_texts) + list(_autotexts):
                            _t.set_fontsize(_fontsize)
                    for _patch, _leglab in zip(_patches, _labels):
                        _legend_handles.append(_patch)
                        _legend_labels.append(_leglab)
                if _subplots_on:
                    if _legend_param:
                        import warnings as _warnings2

                        for _ax in _axes_list:
                            with _warnings2.catch_warnings():
                                _warnings2.filterwarnings(
                                    "ignore",
                                    "No artists with labels found to put in legend.",
                                    UserWarning,
                                )
                                _ax.legend(loc="best")
                elif _legend_param and _legend_handles:
                    _ord = range(len(_legend_handles))
                    if _legend_param == "reverse":
                        _ord = list(reversed(list(_ord)))
                        _legend_handles = [_legend_handles[_i] for _i in _ord]
                        _legend_labels = [_legend_labels[_i] for _i in _ord]
                    _ax.legend(
                        _legend_handles,
                        _legend_labels,
                        loc="best",
                        title=_legend_title(),
                    )
                for _ax in _axes_list:
                    _apply_common(_ax)
                _apply_title(_fig, _axes_list, _nseries=len(_pie_cols))
                return (
                    np.array(_axes_list, dtype=object)
                    if _subplots_on
                    else _axes_list[0]
                )

            # ---------------- line / bar / barh / area ----------------
            _x_lab = kwargs.get("x", None)
            _y_lab = kwargs.get("y", None)
            _sel_cols = _select_cols(_df)
            if _x_lab is not None and _x_lab not in _df.columns:
                return None
            if _y_lab is not None:
                if isinstance(_y_lab, (list, tuple, np.ndarray, pd.Index)):
                    _cols = list(_y_lab)
                else:
                    _cols = [_y_lab]
                for _c in _cols:
                    if _c not in _df.columns:
                        return None
            else:
                _cols = [
                    _c for _c in _sel_cols if _x_lab is None or _c != _x_lab
                ]
            if not _cols:
                return None
            _labels = list(_cols)
            if kwargs.get("sort_columns", False):
                _order = sorted(range(len(_cols)), key=lambda _i: str(_cols[_i]))
                _cols = [_cols[_i] for _i in _order]
                _labels = [_labels[_i] for _i in _order]
            _is_area = _kind == "area"
            _eff_stacked = True if _is_area and "stacked" not in kwargs else _stacked
            if _x_lab is not None:
                _xvals = _df[_x_lab]
            elif _use_index:
                _xvals = _df.index
            else:
                _xvals = None
            _layout_type = "vertical"
            _groups = None
            if _subplots_grouped:
                _raw_cols_g = (
                    _df.columns[_df.columns != _x_lab]
                    if _x_lab is not None
                    else _df.columns
                )
                _groups = _validate_groups(_raw_cols_g)
                if _groups is None:
                    return None
            _kde_data = {}
            if _kind == "kde":
                import importlib.util as _ilu2

                if _ilu2.find_spec("scipy") is None:
                    return None
                if kwargs.get("weights", None) is not None:
                    return None
                _bw = kwargs.get("bw_method", None)
                if callable(_bw):
                    return None
                for _col in _cols:
                    _sv = _df[_col]
                    if _sv.dtype.kind in "Mm":
                        return None
                    _yv = _sv.to_numpy(dtype=np.float64, copy=False)
                    _yv = _yv[~np.isnan(_yv)]
                    if len(_yv) < 2 or bool(np.isinf(_yv).any()):
                        return None
                    _var = float(np.var(_yv, ddof=1))
                    if not np.isfinite(_var) or _var <= 0:
                        return None
                    _n_kde = len(_yv)
                    if _bw is None or _bw == "scott":
                        _factor = _n_kde ** -0.2
                    elif _bw == "silverman":
                        _factor = (_n_kde * 0.75) ** -0.2
                    elif isinstance(
                        _bw, (int, float, np.integer, np.floating)
                    ) and not isinstance(_bw, (bool, np.bool_)):
                        _factor = float(_bw)
                    else:
                        return None
                    _h = _factor * (_var**0.5)
                    if not np.isfinite(_h) or _h <= 0:
                        return None
                    _ind_kw = kwargs.get("ind", None)
                    _lo_k, _hi_k = float(_yv.min()), float(_yv.max())
                    _rng_k = _hi_k - _lo_k
                    if _ind_kw is None:
                        _ind_arr = np.linspace(
                            _lo_k - 0.5 * _rng_k, _hi_k + 0.5 * _rng_k, 1000
                        )
                    elif isinstance(_ind_kw, (int, np.integer)) and not isinstance(
                        _ind_kw, (bool, np.bool_)
                    ):
                        _ind_arr = np.linspace(
                            _lo_k - 0.5 * _rng_k,
                            _hi_k + 0.5 * _rng_k,
                            int(_ind_kw),
                        )
                    else:
                        _ind_arr = np.asarray(_ind_kw, dtype=np.float64)
                    _dens = np.frombuffer(
                        _core.kde_eval(
                            np.ascontiguousarray(_yv, dtype=np.float64),
                            np.ascontiguousarray(_ind_arr, dtype=np.float64),
                            float(_h),
                        ),
                        dtype=np.float64,
                    ).copy()
                    _kde_data[_col] = (_ind_arr, _dens)
            _fig, _axes_list = _make_axes(
                len(_groups)
                if _groups is not None
                else len(_cols)
                if _subplots_on
                else 1,
                _layout_type,
            )
            _apply_log_scales(_axes_list)
            _lkw = {
                _k: _v
                for _k, _v in kwargs.items()
                if _k in {"alpha", "linewidth", "linestyle"}
            }
            if _is_area and not _eff_stacked:
                _lkw.setdefault("alpha", 0.5)
            _has_label_kw = "label" in kwargs
            _legend_handles = []
            _legend_labels = []
            _pos_prior = np.zeros(len(_df))
            _neg_prior = np.zeros(len(_df))
            _filled_any_neg = False
            _filled_any_pos = False
            _stacks = {}
            for _ci, _col in enumerate(_cols):
                if _groups is not None:
                    _gi = next(
                        (
                            _g
                            for _g, _grp in enumerate(_groups)
                            if _ci in _grp
                        ),
                        None,
                    )
                    if _gi is None:
                        return None
                    _ax = _maybe_right(_axes_list[_gi], _ci, _col)
                    _axes_list[_gi] = _ax
                elif _subplots_on:
                    _ax = _maybe_right(_axes_list[_ci], _ci, _col)
                    _axes_list[_ci] = _ax
                else:
                    _ax = _maybe_right(_axes_list[0], _ci, _col)
                _s_raw = _df[_col]
                if _kind in ("bar", "barh"):
                    _y_arr = _s_raw.fillna(0).to_numpy(copy=False) if _eff_stacked or _subplots_on else _s_raw.to_numpy(copy=False)
                    _y_filled = _s_raw.fillna(0)
                elif _is_area or _stacked:
                    _y_filled = _s_raw.fillna(0)
                    _y_arr = _y_filled.to_numpy(copy=False)
                else:
                    _y_arr = _s_raw.to_numpy(copy=False)
                _lab_s = _ppt_plot(_col)
                if (
                    not _subplots_on
                    and kwargs.get("mark_right", True)
                    and _on_right(_ci, _col)
                ):
                    _lab_s = f"{_lab_s} (right)"
                if _kind == "kde":
                    _ind_arr, _dens = _kde_data[_col]
                    _kw2 = dict(_lkw)
                    if not _has_label_kw:
                        _kw2["label"] = _lab_s
                    if "color" not in kwargs:
                        _cyc = _plt.rcParams["axes.prop_cycle"].by_key()["color"]
                        _kw2["color"] = _cyc[_ci % len(_cyc)]
                    _lines = _ax.plot(_ind_arr, _dens, **_kw2)
                    _legend_handles.append(_lines[0])
                    _legend_labels.append(
                        _lab_s if not _has_label_kw else kwargs["label"]
                    )
                elif _kind in (None, "line", "area"):
                    if _is_area and _by_param is not None and _eff_stacked:
                        _raw_by = np.asarray(
                            _df[_col].to_numpy(copy=False), dtype=float
                        )
                        if not (
                            bool((_raw_by >= 0).all())
                            or bool((_raw_by <= 0).all())
                        ):
                            raise ValueError(
                                "When stacked is True, each column must be "
                                "either all positive or all negative. "
                                f"Column '{_lab_s}' contains both positive "
                                "and negative values"
                            )
                    _yvals = _y_arr
                    _start = None
                    if _eff_stacked:
                        _pos_prior, _neg_prior = _stacks.setdefault(
                            id(_ax),
                            (np.zeros(len(_df)), np.zeros(len(_df))),
                        )
                        _yf = np.asarray(_yvals, dtype=float)
                        if bool((_yf >= 0).all()):
                            _start = _pos_prior.copy()
                            _yvals = _pos_prior + _yf
                        elif bool((_yf <= 0).all()):
                            _start = _neg_prior.copy()
                            _yvals = _neg_prior + _yf
                        else:
                            raise ValueError(
                                "When stacked is True, each column must be "
                                "either all positive or all negative. "
                                f"Column '{_lab_s}' contains both positive "
                                "and negative values"
                            )
                    _kw2 = dict(_lkw)
                    if not _is_area and not _has_label_kw and not _subplots_on:
                        _kw2["label"] = _lab_s
                    elif not _is_area and _subplots_on and not _has_label_kw:
                        _kw2["label"] = _lab_s
                    if _xvals is None:
                        _lines = _ax.plot(_yvals, **_kw2)
                    elif _x_lab is not None:
                        _lines = _ax.plot(_xvals, _yvals, **_kw2)
                    else:
                        _lines = _ax.plot(_xvals, _yvals, **_kw2)
                    if not _is_area:
                        _legend_handles.append(_lines[0])
                        _legend_labels.append(_lab_s if not _has_label_kw else kwargs["label"])
                    if _eff_stacked:
                        _yf2 = np.asarray(_y_arr, dtype=float)
                        if bool((_yf2 >= 0).all()):
                            _pos_prior = _pos_prior + _yf2
                        elif bool((_yf2 <= 0).all()):
                            _neg_prior = _neg_prior + _yf2
                        _stacks[id(_ax)] = (_pos_prior, _neg_prior)
                    if _is_area:
                        _xdata, _ydata = _lines[0].get_data(orig=False)
                        _fkw = dict(_lkw)
                        _fkw.pop("label", None)
                        if "color" not in _fkw and "color" not in kwargs:
                            _fkw["color"] = _lines[0].get_color()
                        elif "color" in kwargs:
                            _fkw["color"] = kwargs["color"]
                        _fkw["label"] = _lab_s
                        _rect = _ax.fill_between(
                            _xdata,
                            _start if _start is not None else np.zeros(len(_xdata)),
                            _ydata,
                            **_fkw,
                        )
                        _legend_handles.append(_rect)
                        _legend_labels.append(_lab_s)
                        _filled_any_pos = _filled_any_pos or bool(
                            (np.asarray(_y_arr, dtype=float) >= 0).all()
                        )
                        _filled_any_neg = _filled_any_neg or bool(
                            (np.asarray(_y_arr, dtype=float) <= 0).all()
                        )
                elif _kind in ("bar", "barh"):
                    from pandas.plotting._matplotlib.style import (
                        get_standard_colors as _gsc3,
                    )

                    _W = float(kwargs.get("width", 0.5))
                    _P = float(kwargs.get("position", 0.5))
                    _align_b = kwargs.get("align", "center")
                    _K = len(_cols)
                    _n = len(_df)
                    _tickpos = np.arange(_n, dtype=float)
                    if _eff_stacked or _subplots_on:
                        _tickoffset = _W * _P
                    elif _align_b == "edge":
                        _tickoffset = _W * (_P - 0.5) + (_W / _K) * 0.5
                    else:
                        _tickoffset = _W * _P
                    _axpos = _tickpos - _tickoffset
                    if _eff_stacked or _subplots_on:
                        _limoff = _W / 2 if _align_b == "edge" else 0.0
                    elif _align_b == "edge":
                        _limoff = (_W / _K) * 0.5
                    else:
                        _limoff = 0.0
                    _base = kwargs.get(
                        "bottom" if _kind == "bar" else "left", 0
                    )
                    _log_bar = bool(kwargs.get("log", False))
                    _y_num = _s_raw.fillna(0).to_numpy(copy=False)
                    _start0 = (1 if _log_bar and bool((_y_num >= 1).all()) else 0) + _base
                    _user_color = kwargs.get("color", None)
                    if _user_color is not None and _K == 1 and not isinstance(
                        _user_color, (list, tuple, dict)
                    ):
                        _user_color = [_user_color]
                    _colors_b = _gsc3(
                        num_colors=_K,
                        colormap=_colormap,
                        color=_user_color,
                    )
                    _bkw = {
                        _k: _v
                        for _k, _v in kwargs.items()
                        if _k in {"alpha", "edgecolor", "linewidth", "hatch"}
                    }
                    if isinstance(_colors_b, dict):
                        _bkw["color"] = _colors_b.get(_col, None)
                    else:
                        _bkw["color"] = _colors_b[_ci % len(_colors_b)]
                    if _subplots_on:
                        _w_b = _W / 2
                        _x_b = _axpos + _w_b
                        _rect = (
                            _ax.bar(
                                _x_b, _y_num, _W, bottom=_start0,
                                log=_log_bar, align=_align_b,
                                label=_lab_s, **_bkw,
                            )
                            if _kind == "bar"
                            else _ax.barh(
                                _x_b, _y_num, _W, left=_start0,
                                log=_log_bar, align=_align_b,
                                label=_lab_s, **_bkw,
                            )
                        )
                        _ax.set_title(_lab_s)
                    elif _eff_stacked:
                        _mask_pos = np.asarray(_y_num) > 0
                        _start_arr = (
                            np.where(_mask_pos, _pos_prior, _neg_prior)
                            + _base
                        )
                        _w_b = _W
                        _x_b = _axpos + _W / 2
                        _rect = (
                            _ax.bar(
                                _x_b, _y_num, _w_b, bottom=_start_arr,
                                log=_log_bar, align=_align_b,
                                label=_lab_s, **_bkw,
                            )
                            if _kind == "bar"
                            else _ax.barh(
                                _x_b, _y_num, _w_b, left=_start_arr,
                                log=_log_bar, align=_align_b,
                                label=_lab_s, **_bkw,
                            )
                        )
                        _pos_prior = _pos_prior + np.where(_mask_pos, np.asarray(_y_num, dtype=float), 0)
                        _neg_prior = _neg_prior + np.where(_mask_pos, 0, np.asarray(_y_num, dtype=float))
                    else:
                        _w_b = _W / _K
                        _x_b = _axpos + (_ci + 0.5) * _w_b
                        _rect = (
                            _ax.bar(
                                _x_b, _y_num, _w_b, bottom=_start0,
                                log=_log_bar, align=_align_b,
                                label=_lab_s, **_bkw,
                            )
                            if _kind == "bar"
                            else _ax.barh(
                                _x_b, _y_num, _w_b, left=_start0,
                                log=_log_bar, align=_align_b,
                                label=_lab_s, **_bkw,
                            )
                        )
                    _legend_handles.append(_rect)
                    _legend_labels.append(_lab_s)
                    # _decorate_ticks geometry
                    if _kind == "bar":
                        _s_edge = float(_axpos[0] - 0.25 + _limoff) if _n else -0.25
                        _e_edge = float(_axpos[-1] + 0.25 + _W + _limoff) if _n else 0.25
                        _ax.set_xlim((_s_edge, _e_edge))
                        _str_index = [
                            _ppt_plot(k) for k in _df.index
                        ] if _use_index else [
                            _ppt_plot(_i) for _i in range(_n)
                        ]
                        if kwargs.get("xticks") is not None:
                            _ax.set_xticks(np.array(kwargs["xticks"]))
                        else:
                            _ax.set_xticks(_tickpos)
                            _ax.set_xticklabels(_str_index)
                        _lbl = _index_name_plot(False)
                        if _lbl is not None:
                            _ax.set_xlabel(_lbl)
                    else:
                        _s_edge = float(_axpos[0] - 0.25 + _limoff) if _n else -0.25
                        _e_edge = float(_axpos[-1] + 0.25 + _W + _limoff) if _n else 0.25
                        _ax.set_ylim((_s_edge, _e_edge))
                        _str_index = [
                            _ppt_plot(k) for k in _df.index
                        ] if _use_index else [
                            _ppt_plot(_i) for _i in range(_n)
                        ]
                        if kwargs.get("yticks") is not None:
                            _ax.set_yticks(np.array(kwargs["yticks"]))
                        else:
                            _ax.set_yticks(_tickpos)
                            _ax.set_yticklabels(_str_index)
                        _lbl = _index_name_plot(True)
                        if _lbl is not None:
                            _ax.set_ylabel(_lbl)
                        _ax.set_xlabel(kwargs.get("xlabel"))
            # legend
            if _subplots_on:
                if _legend_param:
                    import warnings as _warnings3

                    for _ax in _axes_list:
                        with _warnings3.catch_warnings():
                            _warnings3.simplefilter("ignore")
                            _ax.legend(loc="best")
            elif _legend_param and _legend_handles:
                if _legend_param == "reverse":
                    _legend_handles = list(reversed(_legend_handles))
                    _legend_labels = list(reversed(_legend_labels))
                _axes_list[0].legend(
                    _legend_handles,
                    _legend_labels,
                    loc="best",
                    title=_legend_title(),
                )
            # area ylim post logic
            if _is_area and kwargs.get("ylim") is None:
                _all_data = _df[_cols].fillna(0)
                try:
                    _is_shared_y = len(list(_axes_list[0].get_shared_y_axes())) > 0
                    if not _is_shared_y:
                        if bool((_all_data >= 0).all().all()):
                            _axes_list[0].set_ylim(0, None)
                        elif bool((_all_data <= 0).all().all()):
                            _axes_list[0].set_ylim(None, 0)
                except Exception:
                    pass
            for _ax in _axes_list:
                _apply_common(_ax)
                if _kind in (None, "line", "area"):
                    _lbl = _index_name_plot(False)
                    if _lbl is not None:
                        _ax.set_xlabel(_lbl)
            if _subplots_on:
                try:
                    from pandas.plotting._matplotlib.tools import (
                        handle_shared_axes as _hsa,
                    )

                    _all_sub = [
                        _a
                        for _a in _fig.get_axes()
                        if _a.get_subplotspec() is not None
                    ]
                    if len(_all_sub) > 1:
                        _xs = {
                            _a.get_position().get_points()[0][0]
                            for _a in _all_sub
                        }
                        _ys = {
                            _a.get_position().get_points()[0][1]
                            for _a in _all_sub
                        }
                        _hsa(
                            _all_sub,
                            len(_all_sub),
                            len(_all_sub),
                            len(_ys),
                            len(_xs),
                            _sharex,
                            _sharey,
                        )
                except Exception:
                    pass
            if _kind == "kde":
                for _ax in _axes_list:
                    _ax.set_ylabel("Density")
            _apply_title(_fig, _axes_list, _nseries=len(_cols))
            if _subplots_on:
                _result_axes = np.array(_axes_list, dtype=object)
                if _layout is not None:
                    try:
                        _result_axes = _result_axes.reshape(*_layout)
                    except Exception:
                        pass
                return _result_axes
            _sec_true = isinstance(_secondary, (bool, np.bool_)) and bool(
                _secondary
            )
            _all_sec = (
                isinstance(
                    _secondary, (list, tuple, np.ndarray, pd.Index)
                )
                and len(_secondary) == len(_cols)
            )
            if _sec_true or _all_sec:
                if hasattr(_axes_list[0], "right_ax"):
                    return _axes_list[0].right_ax
            return _axes_list[0]
        except ValueError:
            raise
        except Exception:
            return None
    def _try_native_to_string(self, kwargs):
        self._flush_pending_sort()
        """Rust to_string kernel. Returns (handled, result); result is
        the string (buf None) or None after writing to file-like buf."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return False, None
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return False, None
        _allowed = {
            "buf", "columns", "col_space", "header", "index", "na_rep",
            "formatters", "float_format", "sparsify", "index_names",
            "justify", "max_rows", "min_rows", "max_cols",
            "show_dimensions", "decimal", "line_width", "max_colwidth",
            "encoding",
        }
        if set(kwargs) - _allowed:
            return False, None
        _buf = kwargs.get("buf", None)
        if kwargs.get("encoding", None) is not None:
            return False, None
        if _buf is not None and not hasattr(_buf, "write"):
            return False, None
        _line_width = kwargs.get("line_width", None)
        if _line_width is not None and (
            isinstance(_line_width, (bool, np.bool_))
            or not isinstance(_line_width, (int, np.integer))
        ):
            return False, None
        try:
            if pd.get_option("display.chop_threshold") is not None:
                return False, None
            if pd.get_option("display.unicode.east_asian_width"):
                return False, None
            _digits = int(pd.get_option("display.precision"))
            _conf_max_opt = pd.get_option("display.max_colwidth")
        except Exception:
            return False, None
        _df0 = self._df
        _n0 = len(_df0)
        _k0 = len(_df0.columns)
        if _n0 * _k0 < type(self)._PARALLEL_MIN_ELEMENTS and not (
            _n0 == 0 or _k0 == 0
        ):
            return False, None
        # --- resolve options (delegate on any validation problem) ---
        try:
            _columns_param = kwargs.get("columns", None)
            if _columns_param is None:
                _df = _df0
            else:
                _df = _df0[_columns_param]
            _header_param = kwargs.get("header", True)
            _has_aliases = isinstance(
                _header_param, (list, tuple, np.ndarray, pd.Index)
            )
            _header_on = bool(_has_aliases or _header_param)
            if _has_aliases and len(_header_param) != len(_df.columns):
                return False, None
            _index_param = kwargs.get("index", True)
            _show_index = bool(_index_param)
            _index_names = bool(kwargs.get("index_names", True))
            _na_rep = kwargs.get("na_rep", "NaN")
            if not isinstance(_na_rep, str):
                return False, None
            _decimal = kwargs.get("decimal", ".")
            if not isinstance(_decimal, str):
                return False, None
            _justify_param = kwargs.get("justify", None)
            if _justify_param is None:
                _justify_param = pd.get_option("display.colheader_justify")
            _justify_mode = {"left": 1, "center": 2}.get(_justify_param, 0)
            if _justify_param == "all":
                return False, None
            _sparsify = kwargs.get("sparsify", None)
            if _sparsify is None:
                _sparsify = bool(pd.get_option("display.multi_sparse"))
            else:
                _sparsify = bool(_sparsify)
            _show_dimensions = kwargs.get("show_dimensions", False)
            _max_colwidth = kwargs.get("max_colwidth", None)
            _conf_max = -1 if _max_colwidth is None else int(_max_colwidth)
            _max_rows = kwargs.get("max_rows", None)
            _min_rows = kwargs.get("min_rows", None)
            _max_cols = kwargs.get("max_cols", None)
            for _mv in (_max_rows, _min_rows, _max_cols):
                if _mv is not None and (
                    isinstance(_mv, (bool, np.bool_))
                    or not isinstance(_mv, (int, np.integer))
                ):
                    return False, None
            pass  # max_rows/max_cols == 0 handled by terminal fitting below
            _max_rows = None if _max_rows is None else int(_max_rows)
            _min_rows = None if _min_rows is None else int(_min_rows)
            _max_cols = None if _max_cols is None else int(_max_cols)
            _formatters = kwargs.get("formatters", None)
            if _formatters is not None and not isinstance(
                _formatters, (dict, list, tuple)
            ):
                return False, None
            if isinstance(_formatters, (list, tuple)) and len(
                _formatters
            ) != len(_df.columns):
                return False, None
            _float_fmt = kwargs.get("float_format", None)
            _float_fmt_callable = False
            if _float_fmt is None:
                _float_fmt = pd.get_option("display.float_format")
            if _float_fmt is not None and not isinstance(_float_fmt, str):
                if callable(_float_fmt):
                    _float_fmt_callable = True
                else:
                    return False, None
            # col_space normalization (pandas rules; delegate on error)
            _col_space_param = kwargs.get("col_space", None)
            _col_space = {}
            if _col_space_param is not None:
                if isinstance(_col_space_param, (int, str, np.integer)):
                    _col_space = {"": _col_space_param}
                    for _c in _df.columns:
                        _col_space[_c] = _col_space_param
                elif isinstance(_col_space_param, dict):
                    for _c in _col_space_param:
                        if _c not in _df.columns and _c != "":
                            return False, None
                    _col_space = dict(_col_space_param)
                else:
                    _lst = list(_col_space_param)
                    if len(_lst) != len(_df.columns):
                        return False, None
                    _col_space = dict(zip(_df.columns, _lst))

            def _cs_int(_v):
                return int(_v)

            _col_space = {k: _cs_int(v) for k, v in _col_space.items()}
        except Exception:
            return False, None
        _n = len(_df)
        _k = len(_df.columns)

        def _finish(_text):
            if _buf is None:
                return True, _text
            _buf.write(_text)
            return True, None

        # empty frame info line (StringFormatter.empty path)
        if _df.empty:
            try:
                from pandas.io.formats.printing import pprint_thing as _ppt_e

                _text = (
                    f"Empty {type(_df).__name__}\n"
                    f"Columns: {_ppt_e(_df.columns)}\n"
                    f"Index: {_ppt_e(_df.index)}"
                )
                _is_trunc = False
                if _show_dimensions is True or (
                    _show_dimensions == "truncate" and _is_trunc
                ):
                    _text += f"\n\n[{len(_df)} rows x {len(_df.columns)} columns]"
                return _finish(_text)
            except Exception:
                return False, None
        # pandas raises TypeError for string float_format with
        # object/extension float elements; delegate those combos
        if isinstance(_float_fmt, str) or _float_fmt_callable:
            for _j in range(_k):
                _dtj = _df.iloc[:, _j].dtype
                if isinstance(_float_fmt, str) and getattr(_dtj, "kind", None) == "O":
                    return False, None
                if isinstance(
                    _dtj, pd.api.extensions.ExtensionDtype
                ) and _dtj.kind == "f":
                    return False, None
        # sparse delegate; complex delegate only with string float_format
        # and no per-column formatter (adaptive/callable paths are native)
        for _j in range(_k):
            _dtj = _df.iloc[:, _j].dtype
            if isinstance(_dtj, pd.SparseDtype):
                return False, None
            if isinstance(_dtj, np.dtype) and _dtj.kind == "c":
                if isinstance(_float_fmt, str):
                    _has_fmt = False
                    if isinstance(_formatters, dict):
                        _has_fmt = _formatters.get(_df.columns[_j]) is not None
                    elif isinstance(_formatters, (list, tuple)):
                        _has_fmt = _formatters[_j] is not None
                    if not _has_fmt:
                        return False, None
            if HAS_PYARROW and isinstance(_dtj, pd.ArrowDtype):
                if pa.types.is_decimal(_dtj.pyarrow_dtype):
                    return False, None
        # truncation plan (terminal fitting mirrors DataFrameFormatter)
        _in_terminal = _max_cols == 0 or _max_rows == 0
        _term_w = _term_h = None
        if _in_terminal:
            import shutil as _shutil_ts

            _ts = _shutil_ts.get_terminal_size()
            _term_w, _term_h = int(_ts.columns), int(_ts.lines)
        if _in_terminal and _max_cols == 0 and _k > _term_w:
            _max_cols_fit = _term_w
        else:
            _max_cols_fit = _max_cols
        if _in_terminal and _max_rows == 0:
            _aux_rows = 2 + (1 if _header_on else 0)
            if _show_dimensions:
                _aux_rows += 3
            _max_rows_fit = _term_h - _aux_rows
        else:
            _max_rows_fit = _max_rows
        if _max_rows_fit:
            if _n > _max_rows_fit and _min_rows:
                _max_rows_fit = min(_min_rows, _max_rows_fit)
        if (_max_rows_fit is not None and _max_rows_fit <= 0) or (
            _max_cols_fit is not None and _max_cols_fit < 0
        ):
            return False, None
        _is_trunc_v = bool(_max_rows_fit and _n > _max_rows_fit)
        _is_trunc_h = bool(_max_cols_fit and _k > _max_cols_fit)
        if _is_trunc_h and _has_aliases:
            return False, None
        if _is_trunc_v:
            _row_num = _max_rows_fit // 2
            if _row_num >= 1:
                _row_pos = list(range(_row_num)) + list(
                    range(_n - _row_num, _n)
                )
                _tr_row_num = _row_num
            else:
                _row_pos = list(range(_max_rows_fit))
                _tr_row_num = _max_rows_fit
        else:
            _row_pos = list(range(_n))
            _tr_row_num = 0
        if _is_trunc_h:
            _col_num = _max_cols_fit // 2
            if _col_num >= 1:
                _col_pos = list(range(_col_num)) + list(
                    range(_k - _col_num, _k)
                )
                _tr_col_num = _col_num
            else:
                _col_pos = list(range(_max_cols_fit))
                _tr_col_num = _max_cols_fit
        else:
            _col_pos = list(range(_k))
            _tr_col_num = 0
        _row_pos_arr = np.array(_row_pos, dtype=np.int64)
        _is_mi_cols = isinstance(_df.columns, pd.MultiIndex)
        _is_mi_index = isinstance(_df.index, pd.MultiIndex)
        _has_index_names = (
            any(x is not None for x in _df.index.names)
            if _is_mi_index
            else _df.index.name is not None
        )
        _has_col_names = (
            any(x is not None for x in _df.columns.names)
            if _is_mi_cols
            else _df.columns.name is not None
        )
        _show_row_idx_names = bool(
            _has_index_names and _show_index and _index_names
        )
        _show_col_idx_names = bool(
            _has_col_names and _index_names and _header_on
        )

        def _get_formatter_ts(_i):
            if isinstance(_formatters, (list, tuple)):
                return _formatters[_i] if isinstance(_i, (int, np.integer)) else None
            if isinstance(_formatters, dict):
                _key = _i
                if isinstance(_i, (int, np.integer)) and _i not in _df.columns:
                    _key = _df.columns[int(_i)]
                return _formatters.get(_key, None)
            return None

        # ---- spec packing state ----
        _col_kinds = []
        _col_fmodes = []
        _col_dt_params = []
        _num_arrays = []
        _num_validity = []
        _num_has = []
        _str_datas = []
        _box_tokens = []
        _tok2code = {}

        def _push_num(_arr, _val=None):
            _num_arrays.append(np.ascontiguousarray(_arr))
            if _val is None:
                _num_validity.append(_empty_u8_global)
                _num_has.append(False)
            else:
                _num_validity.append(np.ascontiguousarray(_val))
                _num_has.append(True)

        def _validity_u8(_s):
            _dt = _s.dtype
            _n = len(_s)
            try:
                if HAS_PYARROW and isinstance(_dt, pd.ArrowDtype):
                    _ch = _s.array.__arrow_array__().combine_chunks()
                    if _ch.null_count == 0:
                        return None
                    _vb = _ch.buffers()[0]
                    if _vb is None:
                        return None
                    _bits = np.unpackbits(
                        np.frombuffer(_vb, dtype=np.uint8), bitorder="little"
                    )
                    _off = int(_ch.offset)
                    return np.ascontiguousarray(
                        _bits[_off : _off + _n], dtype=np.uint8
                    )
                _mask = getattr(_s.array, "_mask", None)
                if _mask is not None:
                    _m = np.asarray(_mask)
                    if _m.shape == (_n,) and _m.dtype == np.bool_:
                        return np.ascontiguousarray(~_m, dtype=np.uint8)
                return None
            except Exception:
                return None

        def _append_boxed_tokens(_tokens):
            _codes = np.empty(len(_tokens), dtype=np.int64)
            for _i, _t in enumerate(_tokens):
                _g = _tok2code.get(_t)
                if _g is None:
                    _g = len(_box_tokens)
                    _tok2code[_t] = _g
                    _box_tokens.append(_t)
                _codes[_i] = _g
            _push_num(_codes)
            _col_kinds.append(6)
            _col_fmodes.append(0)
            _col_dt_params.append(0)
            return True

        def _na_token_generic(_elem):
            if _elem is None:
                return "None"
            if _elem is pd.NA:
                return "<NA>"
            if _elem is pd.NaT:
                return "NaT"
            return _na_rep

        def _append_boxed_generic(_s, _formatter):
            # _GenericArrayFormatter._format_strings replication
            try:
                from pandas._libs import lib as _pdlib_ts
                from pandas.io.formats.printing import (
                    pprint_thing as _ppt_ts,
                )

                _tokens = []
                for _elem in list(_s):
                    if _isna_scalar_global(_elem):
                        _core_tok = _na_token_generic(_elem)
                        _tokens.append(
                            (" " if _show_index else "") + _core_tok
                        )
                    elif _formatter is not None:
                        _tokens.append(
                            (" " if _show_index else "")
                            + str(_formatter(_elem))
                        )
                    elif _float_fmt_callable and _pdlib_ts.is_float(_elem):
                        _r = _float_fmt(_elem)
                        if not isinstance(_r, str):
                            return False
                        _tokens.append(_r)
                    elif _pdlib_ts.is_float(_elem):
                        _fs = f"{float(_elem): .{_digits}f}"
                        _fs = _fs.rstrip("0")
                        if _fs.endswith("."):
                            _fs += "0"
                        _tokens.append(_fs)
                    else:
                        _tokens.append(
                            (" " if _show_index else "")
                            + str(
                                _ppt_ts(
                                    _elem,
                                    escape_chars=("\t", "\r", "\n"),
                                    quote_strings=False,
                                )
                            )
                        )
                return _append_boxed_tokens(_tokens)
            except Exception:
                return False

        def _append_ts_series(_s, _formatter):
            _dt = _s.dtype
            try:
                if _formatter is not None:
                    return _append_formatted_boxed(_s, _formatter)
                if _float_fmt_callable and (
                    (isinstance(_dt, np.dtype) and _dt.kind in "fc")
                ):
                    _tokens = []
                    for _v in list(_s):
                        if _isna_scalar_global(_v):
                            _tokens.append(_na_rep)
                        else:
                            _r = _float_fmt(_v)
                            if not isinstance(_r, str):
                                return False
                            _tokens.append(_r)
                    return _append_boxed_tokens(_tokens)
                if isinstance(_dt, pd.CategoricalDtype):
                    _internal = _s.array._internal_get_values()
                    if isinstance(_internal, pd.MultiIndex):
                        return False
                    return _append_ts_series(pd.Series(_internal), None)
                if isinstance(_dt, pd.DatetimeTZDtype):
                    _tokens = []
                    for _elem in list(_s):
                        if _isna_scalar_global(_elem):
                            _tokens.append("NaT")
                        else:
                            _tokens.append(str(_elem))
                    return _append_boxed_tokens(_tokens)
                if isinstance(_dt, pd.PeriodDtype):
                    return _append_boxed_generic(_s, None)
                if HAS_PYARROW and isinstance(_dt, pd.ArrowDtype):
                    return _append_arrow_ts(_s)
                if isinstance(_dt, pd.StringDtype):
                    if _dt.storage == "pyarrow":
                        return _append_arrow_ts(_s)
                    return _append_boxed_generic(_s, None)
                from pandas.core.dtypes.dtypes import (
                    BaseMaskedDtype as _MaskedDtTS,
                )

                if isinstance(_dt, _MaskedDtTS):
                    _val = _validity_u8(_s)
                    if _val is None:
                        return False
                    if _dt.kind in "iu":
                        _data = np.asarray(_s.array._data)
                        if _data.dtype.kind == "u" and len(_data):
                            if int(_data[_val.astype(bool)].max(initial=0)) > 9223372036854775807:
                                return False
                        _push_num(_data.astype(np.int64), _val)
                        _col_kinds.append(1)
                        _col_fmodes.append(0)
                        _col_dt_params.append(0)
                        return True
                    if _dt.kind == "f":
                        _data = np.asarray(_s.array._data, dtype=np.float64)
                        _push_num(_data, _val)
                        _col_kinds.append(10)
                        _col_fmodes.append(1 if _float_fmt_str() else 3)
                        _col_dt_params.append(0)
                        return True
                    if _dt.kind == "b":
                        _data = np.asarray(_s.array._data, dtype=np.uint8)
                        _push_num(_data, _val)
                        _col_kinds.append(2)
                        _col_fmodes.append(0)
                        _col_dt_params.append(0)
                        return True
                    return False
                if isinstance(_dt, np.dtype):
                    _kind = _dt.kind
                    if _kind == "f" and _dt.itemsize == 8:
                        _push_num(_s.to_numpy(dtype=np.float64, copy=False))
                        _col_kinds.append(0)
                        _col_fmodes.append(1 if _float_fmt_str() else 0)
                        _col_dt_params.append(0)
                        return True
                    if _kind == "f" and _dt.itemsize in (4, 2):
                        _push_num(
                            _s.to_numpy(dtype=np.float32, copy=False)
                        )
                        _col_kinds.append(7)
                        _col_fmodes.append(1 if _float_fmt_str() else 0)
                        _col_dt_params.append(0)
                        return True
                    if _kind in "iu":
                        _arr = _s.to_numpy(copy=False)
                        if _kind == "u" and _dt.itemsize == 8 and len(_arr):
                            if int(_arr.max()) > 9223372036854775807:
                                return False
                        _push_num(_arr.astype(np.int64, copy=False))
                        _col_kinds.append(1)
                        _col_fmodes.append(0)
                        _col_dt_params.append(0)
                        return True
                    if _kind == "b":
                        _push_num(_s.to_numpy(dtype=np.uint8, copy=False))
                        _col_kinds.append(2)
                        _col_fmodes.append(0)
                        _col_dt_params.append(0)
                        return True
                    if _kind == "M":
                        return _append_dt_ts(_s, is_td=False)
                    if _kind == "m":
                        return _append_dt_ts(_s, is_td=True)
                    if _kind == "c":
                        _carr = _s.to_numpy(dtype=np.complex128, copy=False)
                        _push_num(
                            np.ascontiguousarray(
                                _carr.view(np.float64).reshape(-1)
                            )
                        )
                        _col_kinds.append(12)
                        _col_fmodes.append(0)
                        _col_dt_params.append(0)
                        return True
                    if _kind == "O":
                        return _append_boxed_generic(_s, None)
                    return False
                return _append_boxed_generic(_s, None)
            except Exception:
                return False

        def _float_fmt_str():
            return isinstance(_float_fmt, str)

        def _append_formatted_boxed(_s, _formatter):
            _dt = _s.dtype
            try:
                if isinstance(_dt, np.dtype) and _dt.kind in "fc":
                    _tokens = []
                    for _v in list(_s):
                        if _isna_scalar_global(_v):
                            _tokens.append(_na_rep)
                        else:
                            _r = _formatter(_v)
                            if not isinstance(_r, str):
                                return False
                            _tokens.append(_r)
                    return _append_boxed_tokens(_tokens)
                if isinstance(_dt, np.dtype) and _dt.kind in "iu":
                    _tokens = []
                    for _v in list(_s):
                        _r = _formatter(_v)
                        if not isinstance(_r, str):
                            return False
                        _tokens.append(_r)
                    return _append_boxed_tokens(_tokens)
                if isinstance(_dt, np.dtype) and _dt.kind in "Mm":
                    _tokens = []
                    for _v in list(_s):
                        _r = _formatter(_v)
                        if not isinstance(_r, str):
                            return False
                        _tokens.append(_r)
                    return _append_boxed_tokens(_tokens)
                return _append_boxed_generic(_s, _formatter)
            except Exception:
                return False

        def _append_arrow_ts(_s):
            _dt = _s.dtype
            _t = _dt.pyarrow_dtype if isinstance(_dt, pd.ArrowDtype) else None
            try:
                if _t is not None and (
                    pa.types.is_string(_t) or pa.types.is_large_string(_t)
                ):
                    _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_s)
                    _push_num(
                        np.ascontiguousarray(_o, dtype=np.int64),
                        _arrow_unpack_validity(_v2, _hv, _vo, len(_s)),
                    )
                    _str_datas.append(np.ascontiguousarray(_d))
                    _col_kinds.append(3)
                    _col_fmodes.append(0)
                    _col_dt_params.append(0)
                    return True
                if _t is not None and pa.types.is_boolean(_t):
                    _val = _validity_u8(_s)
                    _ch = _s.array.__arrow_array__().combine_chunks()
                    _packed = np.frombuffer(_ch.buffers()[1], dtype=np.uint8)
                    _data = np.unpackbits(
                        _packed, bitorder="little"
                    )[
                        _ch.offset : _ch.offset + len(_s)
                    ].astype(
                        np.uint8
                    )
                    _push_num(
                        np.ascontiguousarray(_data),
                        _val,
                    )
                    _col_kinds.append(2)
                    _col_fmodes.append(0)
                    _col_dt_params.append(0)
                    return True
                if _t is not None and pa.types.is_timestamp(_t):
                    if _t.tz is not None:
                        return _append_boxed_generic(_s, None)
                    _arr = _s.to_numpy(dtype="datetime64[ns]", copy=False)
                    _push_num(
                        np.ascontiguousarray(_arr).view("int64")
                    )
                    _col_kinds.append(4)
                    _col_fmodes.append(0)
                    _col_dt_params.append(_dt_params_ns(_arr.view("int64")))
                    return True
                if _t is not None and pa.types.is_duration(_t):
                    _arr = _s.to_numpy(dtype="timedelta64[ns]", copy=False)
                    _push_num(np.ascontiguousarray(_arr).view("int64"))
                    _col_kinds.append(5)
                    _col_fmodes.append(0)
                    _col_dt_params.append(_dt_params_ns(_arr.view("int64")))
                    return True
                if _t is not None and pa.types.is_date32(_t):
                    _val = _validity_u8(_s)
                    if _val is None and _s.array.__arrow_array__().null_count:
                        return False
                    _ch = _s.array.__arrow_array__().combine_chunks()
                    _data = np.frombuffer(
                        _ch.buffers()[1], dtype=np.int32
                    )[
                        _ch.offset : _ch.offset + len(_s)
                    ].astype(np.int64)
                    _push_num(np.ascontiguousarray(_data), _val)
                    _col_kinds.append(8)
                    _col_fmodes.append(0)
                    _col_dt_params.append(0)
                    return True
                if _t is not None:
                    _npdt = _ARROW_NUMPY_DTYPE.get(str(_t))
                    if _npdt is None:
                        return False
                    _val = _validity_u8(_s)
                    _has_nulls = bool(
                        _s.array.__arrow_array__().null_count
                    )
                    if _has_nulls and _val is None:
                        return False
                    _ch = _s.array.__arrow_array__().combine_chunks()
                    _data = np.frombuffer(_ch.buffers()[1], dtype=_npdt)[
                        _ch.offset : _ch.offset + len(_s)
                    ]
                    if _npdt.kind == "f":
                        _push_num(
                            np.ascontiguousarray(_data, dtype=np.float64),
                            _val,
                        )
                        _col_kinds.append(10)
                        _col_fmodes.append(1 if _float_fmt_str() else 3)
                        _col_dt_params.append(0)
                        return True
                    if _npdt.kind == "u" and _npdt.itemsize == 8 and len(_data):
                        if int(_data.max()) > 9223372036854775807:
                            return False
                    _push_num(
                        np.ascontiguousarray(_data, dtype=np.int64), _val
                    )
                    _col_kinds.append(1)
                    _col_fmodes.append(0)
                    _col_dt_params.append(0)
                    return True
                return False
            except Exception:
                return False

        def _arrow_unpack_validity(_packed, _hv, _vo, _n):
            if not _hv:
                return None
            _bits = np.unpackbits(
                np.frombuffer(bytes(_packed), dtype=np.uint8),
                bitorder="little",
            )
            return np.ascontiguousarray(
                _bits[_vo : _vo + _n], dtype=np.uint8
            )

        def _dt_params_ns(_ns_i64):
            _valid = _ns_i64 != np.iinfo(np.int64).min
            if not bool(_valid.any()):
                return 0
            _dates_only = bool(
                (_ns_i64[_valid] % 86_400_000_000_000 == 0).all()
            )
            _frac = (
                9
                if bool((_ns_i64[_valid] % 1_000_000_000 != 0).any())
                else 0
            )
            return _frac + (100 if _dates_only else 0)

        def _append_dt_ts(_s, is_td):
            _dt = _s.dtype
            _unit = np.datetime_data(_dt)[0]
            _reso_digits = {"ns": 9, "us": 6, "ms": 3, "s": 0}.get(_unit)
            if _reso_digits is None:
                return False
            _tdtype = "timedelta64[ns]" if is_td else "datetime64[ns]"
            try:
                _arr = _s.to_numpy(dtype=_tdtype, copy=False)
            except Exception:
                return False
            _ns = np.ascontiguousarray(_arr).view("int64")
            _valid = _ns != np.iinfo(np.int64).min
            if bool(_valid.any()):
                _dates_only = bool(
                    (_ns[_valid] % 86_400_000_000_000 == 0).all()
                )
                _frac = (
                    _reso_digits
                    if bool((_ns[_valid] % 1_000_000_000 != 0).any())
                    else 0
                )
            else:
                _dates_only = False
                _frac = 0
            _push_num(_ns)
            _col_kinds.append(5 if is_td else 4)
            _col_fmodes.append(0)
            _col_dt_params.append(_frac + (100 if _dates_only else 0))
            return True

        for _j in _col_pos:
            _s_disp = _df.iloc[_row_pos_arr, _j]
            _fmt_j = _get_formatter_ts(_j)
            if not _append_ts_series(_s_disp, _fmt_j):
                return False, None
        # ---- headers ----
        try:
            _cols_t = _df.columns.take(_col_pos)
            if not _header_on:
                _headers = [[] for _ in _col_pos]
            elif _has_aliases:
                _headers = []
                for _j in _col_pos:
                    _h = [str(_header_param[_j])]
                    if _show_row_idx_names:
                        _h.append("")
                    _headers.append(_h)
            elif _is_mi_cols:
                from pandas.api.types import is_numeric_dtype as _is_num_h
                from pandas.core.indexes.multi import sparsify_labels as _sparse_lbl

                _fmt_cols = _cols_t._format_multi(
                    sparsify=False, include_names=False
                )
                _tuples = list(zip(*_fmt_cols)) if _fmt_cols else []
                _restrict = any(
                    _lvl.is_floating for _lvl in _cols_t.levels
                )
                _need_lead = dict(
                    zip(
                        _tuples,
                        map(_is_num_h, _df.dtypes),
                    )
                )
                _per_level = []
                for _li in range(len(_tuples[0]) if _tuples else 0):
                    _lvl_out = []
                    for _tup in _tuples:
                        _y = _tup[_li]
                        if (
                            _tup not in (_formatters or ())
                            and _need_lead.get(_tup, False)
                            and not _restrict
                        ):
                            _lvl_out.append(" " + _y)
                        else:
                            _lvl_out.append(_y)
                    _per_level.append(_lvl_out)
                if _sparsify and _per_level:
                    _per_level = [list(_x) for _x in _sparse_lbl(_per_level)]
                _str_tuples = list(zip(*_per_level)) if _per_level else []
                _headers = []
                for _tup in _str_tuples:
                    _h = list(_tup)
                    if _show_row_idx_names:
                        _h.append("")
                    _headers.append(_h)
            else:
                from pandas.api.types import is_numeric_dtype as _is_num_h2

                _fmt_flat = _cols_t._format_flat(include_name=False)
                _need_lead = dict(
                    zip(_fmt_flat, map(_is_num_h2, _df.dtypes))
                )
                _headers = []
                for _i, _lab in enumerate(_fmt_flat):
                    _j = _col_pos[_i]
                    if not _get_formatter_ts(_j) and _need_lead.get(_lab, False):
                        _h = [" " + _lab]
                    else:
                        _h = [_lab]
                    if _show_row_idx_names:
                        _h.append("")
                    _headers.append(_h)
        except Exception:
            return False, None
        # ---- index strings ----
        try:
            _idx_t = _df.index.take(_row_pos_arr)
            _idx_fmt = _get_formatter_ts("__index__")
            if _is_mi_index:
                _idx_levels_raw = _idx_t._format_multi(
                    sparsify=_sparsify,
                    include_names=_show_row_idx_names,
                    formatter=_idx_fmt,
                )
                _idx_levels = [list(_lvl) for _lvl in _idx_levels_raw]
            else:
                _idx_levels = [
                    list(
                        _idx_t._format_flat(
                            include_name=_show_row_idx_names,
                            formatter=_idx_fmt,
                        )
                    )
                ]
            if _header_on:
                if _show_col_idx_names:
                    if _is_mi_cols:
                        _idx_col_header = [
                            "" if _x is None else str(_x)
                            for _x in _df.columns.names
                        ]
                    else:
                        _idx_col_header = [
                            "" if _df.columns.name is None else str(_df.columns.name)
                        ]
                else:
                    _idx_col_header = [""] * _df.columns.nlevels
            else:
                _idx_col_header = []
        except Exception:
            return False, None
        _col_mins = [
            int(_col_space.get(_df.columns[_j], 0)) for _j in _col_pos
        ]
        _idx_min = int(_col_space.get("", 0))
        try:
            _raw = _core.format_string(
                _headers,
                _idx_levels,
                _idx_col_header,
                bool(_header_on),
                bool(_show_index),
                int(_justify_mode),
                _col_mins,
                int(_idx_min),
                int(_conf_max),
                _decimal,
                _na_rep,
                _float_fmt if isinstance(_float_fmt, str) else "",
                int(_digits),
                bool(_show_index),
                _col_kinds,
                _col_fmodes,
                _col_dt_params,
                _num_arrays,
                _num_validity,
                _num_has,
                _str_datas,
                _box_tokens,
                bool(_is_trunc_v),
                int(_tr_row_num),
                bool(_is_trunc_h),
                int(_tr_col_num),
                -1 if _line_width is None else int(_line_width),
                int(_term_w)
                if (_line_width is not None and _max_cols == 0 and _term_w)
                else 0,
            )
            _text = bytes(_raw).decode("utf-8")
        except Exception:
            return False, None
        if _show_dimensions is True or (
            _show_dimensions == "truncate" and (_is_trunc_h or _is_trunc_v)
        ):
            _text += f"\n\n[{len(_df)} rows x {len(_df.columns)} columns]"
        return _finish(_text)
    @staticmethod
    def _mem_values_nbytes(_arr):
        # shallow EA/ndarray nbytes by metadata (pandas formulas)
        if isinstance(_arr, np.ndarray):
            return int(_arr.nbytes)
        if isinstance(_arr, pd.Categorical):
            return int(_arr.codes.nbytes) + HybridFrame._mem_values_nbytes(
                _arr.categories._values
            )
        if hasattr(_arr, "_pa_array"):
            return int(_arr._pa_array.nbytes)
        if hasattr(_arr, "_data") and hasattr(_arr, "_mask"):
            return int(_arr._data.nbytes) + int(_arr._mask.nbytes)
        if hasattr(_arr, "_left") and hasattr(_arr, "_right"):
            return HybridFrame._mem_values_nbytes(
                _arr._left
            ) + HybridFrame._mem_values_nbytes(_arr._right)
        if hasattr(_arr, "_ndarray"):
            return int(_arr._ndarray.nbytes)
        if getattr(_arr.dtype, "kind", None) == "O":
            return 8 * len(_arr)
        return None

    @staticmethod
    def _mem_index_bytes_plan(_idx):
        import sys as _sys_m

        if isinstance(_idx, pd.RangeIndex):
            _rng = _idx._range
            return int(_sys_m.getsizeof(_rng)) + sum(
                int(_sys_m.getsizeof(getattr(_rng, _a)))
                for _a in ("start", "stop", "step")
            )
        if isinstance(_idx, pd.MultiIndex):
            _tot = 0
            for _lvl in _idx.levels:
                _b = HybridFrame._mem_index_bytes_plan(_lvl)
                if _b is None:
                    return None
                _tot += _b
            for _codes in _idx.codes:
                _tot += int(_codes.nbytes)
            _tot += sum(
                int(_sys_m.getsizeof(_nm)) for _nm in _idx.names
            )
            return _tot
        if isinstance(_idx, pd.IntervalIndex):
            return None
        return HybridFrame._mem_values_nbytes(_idx._values)

    @staticmethod
    def _mem_is_objectish_index(_idx):
        if isinstance(_idx, pd.MultiIndex):
            return any(
                HybridFrame._mem_is_objectish_index(_l) for _l in _idx.levels
            )
        return getattr(_idx.dtype, "kind", None) == "O"

    def _memory_plan(self, _df, _deep):
        """Per-column memory accounting plan (kinds, itemsizes,
        extras, nrows, index_bytes) or None when outside the
        kernel-handled subset. Shared by info() and memory_usage()."""
        _k = len(_df.columns)
        _n = len(_df)
        _kinds = []
        _itemsizes = []
        _extras = []
        for _j in range(_k):
            _s = _df.iloc[:, _j]
            _dt = _s.dtype
            if isinstance(_dt, (pd.SparseDtype, pd.IntervalDtype)):
                return None
            if isinstance(_dt, pd.CategoricalDtype):
                if _deep and _dt.categories.dtype.kind == "O":
                    return None
                _cats_b = _dt.categories.memory_usage(deep=_deep)
                if _cats_b is None:
                    return None
                _kinds.append(3)
                _itemsizes.append(int(_s.array.codes.dtype.itemsize))
                _extras.append(int(_cats_b))
            elif HAS_PYARROW and isinstance(_dt, pd.ArrowDtype):
                _kinds.append(4)
                _itemsizes.append(0)
                _extras.append(int(_s.array._pa_array.nbytes))
            else:
                _mask_arr = getattr(_s.array, "_mask", None)
                if _mask_arr is not None and hasattr(_s.array, "_data"):
                    _kinds.append(2)
                    _itemsizes.append(int(_s.array._data.dtype.itemsize))
                    _extras.append(0)
                elif isinstance(_dt, np.dtype) and _dt.kind == "O":
                    if _deep:
                        return None
                    _kinds.append(1)
                    _itemsizes.append(0)
                    _extras.append(0)
                elif isinstance(_dt, pd.StringDtype):
                    if _deep:
                        return None
                    if _dt.storage == "pyarrow":
                        _kinds.append(4)
                        _itemsizes.append(0)
                        _extras.append(int(_s.array._pa_array.nbytes))
                    else:
                        _kinds.append(1)
                        _itemsizes.append(0)
                        _extras.append(0)
                elif isinstance(_dt, np.dtype):
                    _kinds.append(0)
                    _itemsizes.append(int(_dt.itemsize))
                    _extras.append(0)
                elif _dt.kind == "O":
                    if _deep:
                        return None
                    _kinds.append(1)
                    _itemsizes.append(0)
                    _extras.append(0)
                else:
                    _vb = self._mem_values_nbytes(_s.array)
                    if _vb is None:
                        return None
                    _kinds.append(4)
                    _itemsizes.append(0)
                    _extras.append(int(_vb))
        if _deep and self._mem_is_objectish_index(_df.index):
            return None
        _idx_b = self._mem_index_bytes_plan(_df.index)
        if _idx_b is None:
            return None
        return (_kinds, _itemsizes, _extras, int(_n), int(_idx_b))


    def _try_native_info(self, kwargs):
        """Rust info formatter. Returns True when handled (output
        already written to buf/stdout)."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return False
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return False
        if set(kwargs) - {"verbose", "buf", "max_cols", "memory_usage", "show_counts"}:
            return False
        _buf = kwargs.get("buf", None)
        if _buf is not None and not hasattr(_buf, "write"):
            return False
        _df = self._df
        _n = len(_df)
        _k = len(_df.columns)
        if _n * _k < type(self)._PARALLEL_MIN_ELEMENTS and _k > 0 and _n > 0:
            return False
        try:
            from collections import Counter as _Counter

            from pandas.core.dtypes.cast import (
                needs_i8_conversion as _needs_i8,
            )
            from pandas.io.formats.printing import pprint_thing as _ppt_info

            # memory usage resolution
            _mem = kwargs.get("memory_usage", None)
            if _mem is None:
                _mem = pd.get_option("display.memory_usage")
            _deep = _mem == "deep"
            _display_mem = bool(_mem)
            _dtype_counts = _Counter(
                _df.iloc[:, _j].dtype.name for _j in range(_k)
            )
            _dtypes_line = "dtypes: " + ", ".join(
                f"{_key}({_val:d})"
                for _key, _val in sorted(_dtype_counts.items())
            )
            def _memory_total_kernel():
                _plan = self._memory_plan(_df, _deep)
                if _plan is None:
                    return None
                return int(_core.memory_usage_total(*_plan))

            _mem_line = ""
            if _display_mem:
                _total = _memory_total_kernel()
                if _total is None:
                    return False
                _qual = ""
                if _mem != "deep" and (
                    "object" in _dtype_counts
                    or _df.index._is_memory_usage_qualified()
                ):
                    _qual = "+"
                _num = float(_total)
                _size_str = ""
                for _unit in ["bytes", "KB", "MB", "GB", "TB"]:
                    if _num < 1024.0:
                        _size_str = f"{_num:3.1f}{_qual} {_unit}"
                        break
                    _num /= 1024.0
                else:
                    _size_str = f"{_num:3.1f}{_qual} PB"
                _mem_line = f"memory usage: {_size_str}\n"

            def _summary_of(_idx, _name=None):
                if len(_idx) > 0:
                    def _fmt_v(_v):
                        if hasattr(_v, "format") and not isinstance(_v, str):
                            return _v.format()
                        if _needs_i8(_idx.dtype):
                            return _idx._formatter_func(_v).replace("'", "")
                        return _v

                    _s = f", {_fmt_v(_idx[0])} to {_fmt_v(_idx[-1])}"
                else:
                    _s = ""
                return f"{_name or type(_idx).__name__}: {len(_idx)} entries{_s}"

            _first = str(type(_df))
            _index_line = _summary_of(_df.index)
            if _k == 0:
                _text = _core.format_info(
                    _first, _index_line, 0, [], [], "", "", ""
                )
                _out = bytes(_text).decode("utf-8")
                (_buf if _buf is not None else _sys_stdout()).write(_out)
                return True
            _verbose = kwargs.get("verbose", None)
            _max_cols = kwargs.get("max_cols", None)
            if _max_cols is None:
                try:
                    _max_cols = pd.get_option("display.max_info_columns")
                except Exception:
                    _max_cols = _k + 1
            _exceeds_cols = _k > _max_cols
            try:
                _max_info_rows = pd.get_option(
                    "display.max_info_rows", _n + 1
                )
            except Exception:
                _max_info_rows = _n + 1
            _exceeds_rows = _n > _max_info_rows
            _show_counts = kwargs.get("show_counts", None)
            if _show_counts is None:
                _show_counts = not (_exceeds_cols or _exceeds_rows)
            if _verbose:
                _mode = 1
            elif _verbose is False:
                _mode = 2
            elif _exceeds_cols:
                _mode = 2
            else:
                _mode = 1
            if _mode == 2:
                _text = _core.format_info(
                    _first,
                    _index_line,
                    2,
                    [],
                    [],
                    _summary_of(_df.columns, name="Columns"),
                    _dtypes_line,
                    _mem_line,
                )
                _out = bytes(_text).decode("utf-8")
                (_buf if _buf is not None else _sys_stdout()).write(_out)
                return True
            # verbose: counts via Rust typed validity when needed
            _headers = (
                ["#", "Column", "Non-Null Count", "Dtype"]
                if _show_counts
                else ["#", "Column", "Dtype"]
            )
            _rows = []
            if _show_counts:
                _arrs = []
                _kinds = []
                _has = []
                for _j in range(_k):
                    _packed = self._series_validity_u8(_df.iloc[:, _j])
                    if _packed is None:
                        return False
                    _a, _kd, _h = _packed
                    _arrs.append(_a if _a is not None else _empty_u8_global)
                    _kinds.append(int(_kd))
                    _has.append(bool(_h))
                _counts = _core.valid_counts_typed(
                    _arrs, _kinds, _has, int(_n)
                )
            else:
                _counts = [0] * _k
            for _j in range(_k):
                _lab = _ppt_info(_df.columns[_j])
                _dt_s = _ppt_info(_df.iloc[:, _j].dtype)
                if _show_counts:
                    _rows.append(
                        [str(_j), _lab, f"{int(_counts[_j])} non-null", _dt_s]
                    )
                else:
                    _rows.append([str(_j), _lab, _dt_s])
            _text = _core.format_info(
                _first,
                _index_line,
                1,
                _headers,
                _rows,
                "",
                _dtypes_line,
                _mem_line,
            )
            _out = bytes(_text).decode("utf-8")
            (_buf if _buf is not None else _sys_stdout()).write(_out)
            return True
        except Exception:
            return False
    def _try_native_to_pickle(self, path, kwargs):
        """Native to_pickle: pickle.dump of the underlying frame with
        pandas-compatible compression handling. Returns True when
        handled (file written)."""
        if set(kwargs) - {"compression", "protocol", "storage_options"}:
            return False
        _so = kwargs.get("storage_options", None)
        if isinstance(path, (str, os.PathLike)):
            # Classify exactly like pandas (stringified path): URL and
            # fsspec targets always delegate. The previous check only
            # fired with non-empty storage_options, letting e.g.
            # "s3://bucket/x.pkl" write to a local ./s3:/bucket path.
            try:
                from pandas.io.common import is_fsspec_url as _is_fsspec_url
                from pandas.io.common import is_url as _is_url_fn

                _pstr = str(path)
                if _is_url_fn(_pstr) or _is_fsspec_url(_pstr):
                    return False
            except Exception:
                if "://" in str(path):
                    return False
        if _so:
            raise ValueError(
                "storage_options passed with file object or "
                "non-fsspec file path"
            )
        _df = self._df if self._engine is Engine.PANDAS_DATAFRAME else None
        if _df is None:
            _df = self.to_pandas(copy=False)
        if _df is None:
            return False
        _compression = kwargs.get("compression", "infer")
        _protocol = kwargs.get("protocol", None)
        import pickle as _pickle

        if _protocol is None:
            _protocol = _pickle.HIGHEST_PROTOCOL
        # resolve compression method + level (pandas get_handle semantics)
        _method = None
        _level = None
        _archive_name = None
        _zip_compression = None
        _tar_format = None
        _zstd_args = {}
        try:
            if isinstance(_compression, dict):
                _method = _compression.get("method", None)
                _level = _compression.get("compresslevel", None)
                _archive_name = _compression.get("archive_name", None)
                _zip_compression = _compression.get("compression", None)
                _tar_format = _compression.get("format", None)
                _allowed_comp_keys = {
                    "gzip": {"method", "compresslevel"},
                    "bz2": {"method", "compresslevel"},
                    "xz": {"method", "compresslevel"},
                    "zip": {"method", "archive_name", "compression", "compresslevel"},
                    "tar": {"method", "archive_name", "format"},
                    "zstd": {
                        "method", "level", "write_checksum",
                        "write_content_size", "threads",
                    },
                }
                if _method not in _allowed_comp_keys:
                    return False
                if set(_compression) - _allowed_comp_keys[_method]:
                    return False
                if _method == "zstd":
                    _zstd_args = {
                        _k: _v
                        for _k, _v in _compression.items()
                        if _k != "method"
                    }
            elif _compression == "infer":
                _method = None
                if isinstance(path, (str, os.PathLike)):
                    _pstr = str(path).lower()
                    for _ext, _cm in (
                        (".tar", "tar"),
                        (".tar.gz", "tar"),
                        (".tar.bz2", "tar"),
                        (".tar.xz", "tar"),
                        (".gz", "gzip"),
                        (".bz2", "bz2"),
                        (".zip", "zip"),
                        (".xz", "xz"),
                        (".zst", "zstd"),
                    ):
                        if _pstr.endswith(_ext):
                            _method = _cm
                            break
            elif _compression is None or _compression == "none":
                _method = None
            elif _compression in ("gzip", "bz2", "xz", "zip", "tar", "zstd"):
                _method = _compression
            else:
                return False
        except Exception:
            return False
        if _method == "zstd":
            import importlib.util as _ilu_pk

            if _ilu_pk.find_spec("zstandard") is None:
                return False
        if _protocol < 0:
            _protocol = _pickle.HIGHEST_PROTOCOL
        _is_path = isinstance(path, (str, os.PathLike))
        _fh = None
        _owned = []
        try:
            if _is_path:
                _fh = open(path, "wb")
                _owned.append(_fh)
            else:
                _fh = path
            if _method == "gzip":
                import gzip as _gzip

                _out = _gzip.GzipFile(
                    filename="",
                    mode="wb",
                    fileobj=_fh,
                    compresslevel=9 if _level is None else int(_level),
                )
                _owned.append(_out)
            elif _method == "bz2":
                import bz2 as _bz2

                _out = _bz2.BZ2File(
                    _fh, mode="wb", compresslevel=9 if _level is None else int(_level)
                )
                _owned.append(_out)
            elif _method == "xz":
                import lzma as _lzma

                _out = _lzma.LZMAFile(
                    _fh, mode="wb", preset=6 if _level is None else int(_level)
                )
                _owned.append(_out)
            elif _method == "zip":
                import io as _io_pk
                import zipfile as _zipfile_pk

                _buf = _io_pk.BytesIO()
                _pickle.dump(_df, _buf, protocol=_protocol)
                if _archive_name is None:
                    if _is_path:
                        _pn = Path(path)
                        _archive_name = (
                            _pn.with_suffix("").name
                            if _pn.suffix == ".zip"
                            else _pn.name
                        )
                    else:
                        _archive_name = "zip"
                _zfk = {}
                if _zip_compression is not None:
                    if not isinstance(_zip_compression, int):
                        return False
                    _zfk["compression"] = _zip_compression
                else:
                    _zfk["compression"] = _zipfile_pk.ZIP_DEFLATED
                if _level is not None:
                    _zfk["compresslevel"] = int(_level)
                with _zipfile_pk.ZipFile(_fh, "w", **_zfk) as _zf:
                    _zf.writestr(_archive_name, _buf.getvalue())
                if _is_path:
                    _fh.close()
                    _owned.remove(_fh)
                return True
            elif _method == "tar":
                import io as _io_pk2
                import tarfile as _tarfile_pk

                _buf = _io_pk2.BytesIO()
                _pickle.dump(_df, _buf, protocol=_protocol)
                _tmode = "w"
                if _is_path:
                    _sfx = Path(path).suffix
                    if _sfx in (".gz", ".xz", ".bz2"):
                        _tmode = f"w:{_sfx[1:]}"
                if _archive_name is None:
                    if _is_path:
                        _pn = Path(path)
                        if _pn.suffix == ".tar":
                            _archive_name = _pn.with_suffix("").name
                        elif _pn.suffix in (".tar.gz", ".tar.bz2", ".tar.xz"):
                            _archive_name = _pn.with_suffix("").with_suffix("").name
                        else:
                            _archive_name = _pn.name
                    else:
                        _archive_name = "tar"
                _tfk = {}
                if _tar_format is not None:
                    _tfk["format"] = _tar_format
                _data = _buf.getvalue()
                with _tarfile_pk.TarFile.open(
                    name=None, mode=_tmode, fileobj=_fh, **_tfk
                ) as _tf:
                    _ti = _tarfile_pk.TarInfo(name=_archive_name)
                    _ti.size = len(_data)
                    _tf.addfile(_ti, _io_pk2.BytesIO(_data))
                if _is_path:
                    _fh.close()
                    _owned.remove(_fh)
                return True
            elif _method == "zstd":
                import zstandard as _zstd_pk

                _out = _zstd_pk.open(
                    _fh,
                    mode="wb",
                    cctx=_zstd_pk.ZstdCompressor(**_zstd_args),
                )
                _owned.append(_out)
            else:
                _out = _fh
            _pickle.dump(_df, _out, protocol=_protocol)
            for _f in reversed(_owned):
                try:
                    _f.close()
                except Exception:
                    pass
            return True
        except Exception:
            return False
    def _try_native_to_parquet(self, path, kwargs):
        """Native to_parquet via pyarrow Table + write_table (same
        engine pandas uses for engine='pyarrow'). Returns True when
        handled."""
        if not HAS_PYARROW:
            return False
        _engine = kwargs.get("engine", None)
        if _engine not in (None, "auto", "pyarrow", "fastparquet"):
            return False
        _is_fastparquet = _engine == "fastparquet"
        if _is_fastparquet:
            # Narrow gate: route through the pyarrow writer only where
            # the resulting file is readback-identical to a
            # fastparquet-written file under BOTH readers. Everything
            # else delegates (preserving pandas-fast behavior/errors,
            # including the missing-fastparquet ImportError).
            import importlib.util as _ilu_fp

            if _ilu_fp.find_spec("fastparquet") is None:
                return False
            if not isinstance(path, (str, os.PathLike)):
                return False
            if kwargs.get("partition_cols", None) is not None:
                return False
            if kwargs.get("storage_options", None) is not None:
                return False
            if set(kwargs) - {"engine", "compression", "index"}:
                return False
            if kwargs.get("compression", "snappy") not in (
                None, "snappy", "gzip", "zstd", "brotli", "lz4",
            ):
                return False
        _partition_cols = kwargs.get("partition_cols", None)
        if _partition_cols is not None:
            if isinstance(_partition_cols, str):
                _partition_cols = [_partition_cols]
            elif isinstance(_partition_cols, (list, tuple)) and all(
                isinstance(_c, str) for _c in _partition_cols
            ):
                _partition_cols = list(_partition_cols)
            else:
                return False
            if not isinstance(path, (str, os.PathLike)):
                return False
        if kwargs.get("storage_options", None) is not None:
            return False
        _index_opt = kwargs.get("index", None)
        if _index_opt is not None and not isinstance(
            _index_opt, (bool, np.bool_)
        ):
            return False
        _compression = kwargs.get("compression", "snappy")
        if isinstance(_compression, dict):
            return False
        _df = self._df if self._engine is Engine.PANDAS_DATAFRAME else None
        if _df is None:
            _df = self.to_pandas(copy=False)
        if _df is None:
            return False
        if _is_fastparquet:
            if len(_df.columns) == 0 or not _df.columns.is_unique:
                return False
            if not all(isinstance(_c, str) for _c in _df.columns):
                return False
            if "__index_level_0__" in _df.columns:
                return False

            def _fp_dtype_ok(_dt):
                if isinstance(_dt, np.dtype):
                    return _dt.kind in "iufbMO"
                return (
                    isinstance(_dt, pd.DatetimeTZDtype) and _dt.unit == "ns"
                )

            def _fp_infer_ok(_series):
                from pandas.api.types import infer_dtype as _infer_dtype

                try:
                    return _infer_dtype(_series, skipna=True) in (
                        "string", "bytes", "datetime",
                    )
                except Exception:
                    return False

            for _c in _df.columns:
                _dt = _df[_c].dtype
                if not _fp_dtype_ok(_dt):
                    return False
                if _dt.kind == "O" and not _fp_infer_ok(_df[_c]):
                    return False
            if _index_opt is None or bool(_index_opt):
                _ix = _df.index
                if isinstance(_ix, pd.MultiIndex):
                    for _nm, _lev in zip(_ix.names, _ix.levels):
                        if not isinstance(_nm, str) or _nm in _df.columns:
                            return False
                        if not _fp_dtype_ok(_lev.dtype):
                            return False
                        if _lev.dtype.kind == "O" and not _fp_infer_ok(
                            pd.Series(_lev)
                        ):
                            return False
                elif isinstance(_ix, pd.RangeIndex):
                    if _ix.name is not None and (
                        not isinstance(_ix.name, str) or _ix.name in _df.columns
                    ):
                        return False
                else:
                    if not isinstance(_ix.name, str) or _ix.name in _df.columns:
                        return False
                    if not _fp_dtype_ok(_ix.dtype):
                        return False
                    if _ix.dtype.kind == "O" and not _fp_infer_ok(pd.Series(_ix)):
                        return False
        if (
            not _is_fastparquet
            and _partition_cols is None
            and _compression
            in (None, "uncompressed", "UNCOMPRESSED", "gzip", "GZIP", "snappy", "SNAPPY", "zstd", "ZSTD", "brotli", "BROTLI", "lz4", "LZ4")
            and not _df.attrs
            and len(_df.columns) > 0
            and len(_df) > 0
            and HAS_RUST
            and isinstance(path, (str, os.PathLike))
            and not (set(kwargs) - {"engine", "compression", "index", "schema"})
            and (kwargs.get("schema", None) is None or _index_opt is False)
            and _df.columns.is_unique
            and all(isinstance(_c, str) for _c in _df.columns)
        ):
            # Rust PLAIN/uncompressed writer subset: primitive
            # columns, index=False. Any prep/kernel failure falls
            # through to the pyarrow writer below.
            try:
                _schema_rpq = kwargs.get("schema", None)
                if _schema_rpq is not None:
                    # Casted-buffer path: values come from the
                    # pyarrow-cast table (errors delegate to pandas
                    # to_parquet verbatim via return False); pandas
                    # metadata numpy_type follows the ORIGINAL dtypes
                    # exactly as parquet-cpp emits it.
                    try:
                        if not isinstance(_schema_rpq, pa.Schema):
                            raise ValueError("schema kwarg gate")
                        if list(_schema_rpq.names) != list(_df.columns):
                            raise ValueError("schema names gate")
                        _tbl_cast_rpq = pa.Table.from_pandas(
                            _df, schema=_schema_rpq, preserve_index=False
                        )
                        _codec_rpq = {
                            None: 0,
                            "uncompressed": 0,
                            "UNCOMPRESSED": 0,
                            "gzip": 2,
                            "GZIP": 2,
                            "snappy": 1,
                            "SNAPPY": 1,
                            "zstd": 6,
                            "ZSTD": 6,
                            "brotli": 4,
                            "BROTLI": 4,
                            "lz4": 7,
                            "LZ4": 7,
                        }[_compression]

                        def _nt_of_rpq(_odt):
                            if isinstance(_odt, pd.DatetimeTZDtype):
                                return "datetime64[ns]"
                            if HAS_PYARROW and isinstance(_odt, pd.ArrowDtype):
                                _ptype_rpq = _odt.pyarrow_dtype
                                if pa.types.is_string(
                                    _ptype_rpq
                                ) or pa.types.is_large_string(_ptype_rpq):
                                    return "string"
                                return f"{_ptype_rpq}[pyarrow]"
                            if isinstance(_odt, pd.StringDtype):
                                return "string"
                            from pandas.core.dtypes.base import (
                                ExtensionDtype as _ExtDtype_rpq,
                            )

                            if isinstance(_odt, _ExtDtype_rpq):
                                return str(_odt)
                            if _odt.kind == "O":
                                return "object"
                            return str(_odt)

                        _names_cpq = []
                        _kinds_cpq = []
                        _datas_cpq = []
                        _offs_cpq = []
                        _valids_cpq = []
                        _auxs_cpq = []
                        _codes_cpq = []
                        _meta_cols_cpq = []
                        for _f_cpq, _arr_cpq in zip(
                            _schema_rpq, _tbl_cast_rpq.columns
                        ):
                            _comb_cpq = _arr_cpq.combine_chunks()
                            _bufs_cpq = _comb_cpq.buffers()
                            _n_cpq = len(_df)
                            if _bufs_cpq[0] is not None:
                                _valid_cpq = np.unpackbits(
                                    np.frombuffer(_bufs_cpq[0], dtype=np.uint8),
                                    bitorder="little",
                                )[:_n_cpq].astype(np.uint8)
                            else:
                                _valid_cpq = np.ones(_n_cpq, dtype=np.uint8)
                            _ty_cpq = _f_cpq.type
                            _odt_cpq = _df[_f_cpq.name].dtype
                            _aux_cpq = 0
                            _code_cpq = b""
                            _off_cpq = b""
                            _extra_cpq = None
                            if pa.types.is_integer(_ty_cpq):
                                if _ty_cpq.bit_width not in (32, 64) or (
                                    pa.types.is_unsigned_integer(_ty_cpq)
                                    and _ty_cpq.bit_width == 64
                                ):
                                    raise ValueError("int width schema gate")
                                _kind_cpq = 1 if _ty_cpq.bit_width == 64 else 4
                                if pa.types.is_unsigned_integer(_ty_cpq):
                                    _kind_cpq = 5 if _ty_cpq.bit_width == 32 else 1
                                _dtbuf_cpq = (
                                    np.int64
                                    if _ty_cpq.bit_width == 64
                                    else np.int32
                                    if _ty_cpq.bit_width == 32
                                    else np.int16
                                    if _ty_cpq.bit_width == 16
                                    else np.int8
                                )
                                _vals_cpq = np.frombuffer(
                                    _bufs_cpq[1], dtype=_dtbuf_cpq
                                )[:_n_cpq]
                                _pt_cpq = str(_ty_cpq)
                                if _kind_cpq == 1:
                                    _data_cpq = np.where(
                                        _valid_cpq == 1,
                                        _vals_cpq.astype(np.int64, copy=False),
                                        0,
                                    ).tobytes()
                                elif _kind_cpq == 5:
                                    _data_cpq = np.where(
                                        _valid_cpq == 1,
                                        _vals_cpq.astype(np.uint32, copy=False),
                                        0,
                                    ).tobytes()
                                else:
                                    _data_cpq = np.where(
                                        _valid_cpq == 1,
                                        _vals_cpq.astype(np.int32, copy=False),
                                        0,
                                    ).tobytes()
                            elif pa.types.is_floating(_ty_cpq):
                                _kind_cpq = 2 if _ty_cpq.bit_width == 64 else 6
                                _dtbuf_cpq = (
                                    np.float64
                                    if _ty_cpq.bit_width == 64
                                    else np.float32
                                )
                                _vals_cpq = np.frombuffer(
                                    _bufs_cpq[1], dtype=_dtbuf_cpq
                                )[:_n_cpq]
                                _data_cpq = np.where(
                                    _valid_cpq == 1, _vals_cpq, 0
                                ).tobytes()
                                _pt_cpq = (
                                    "float64" if _kind_cpq == 2 else "float32"
                                )
                            elif pa.types.is_boolean(_ty_cpq):
                                _kind_cpq = 0
                                _bits_cpq = np.unpackbits(
                                    np.frombuffer(_bufs_cpq[2], dtype=np.uint8),
                                    bitorder="little",
                                )[:_n_cpq]
                                _data_cpq = np.where(
                                    _valid_cpq == 1, _bits_cpq, 0
                                ).astype(np.uint8).tobytes()
                                _pt_cpq = "bool"
                            elif pa.types.is_string(
                                _ty_cpq
                            ) or pa.types.is_large_string(_ty_cpq):
                                from pandas.core.arrays.arrow.array import (
                                    ArrowExtensionArray as _AEA_cast_cpq,
                                )

                                _s_cast_cpq = pd.Series(
                                    _AEA_cast_cpq(_arr_cpq)
                                )
                                _codes64_cpq, _uniques_cpq = pd.factorize(
                                    _s_cast_cpq, use_na_sentinel=True
                                )
                                _o_cpq, _d_cpq, _v_cpq, _hv_cpq, _vo_cpq = (
                                    _arrow_string_buffers(_s_cast_cpq)
                                )
                                _offs64_cpq = np.ascontiguousarray(
                                    _o_cpq, dtype=np.int64
                                )
                                _base_cpq = (
                                    int(_offs64_cpq[0]) if len(_offs64_cpq) else 0
                                )
                                if (
                                    1 <= len(_uniques_cpq) <= 4096
                                    and len(_uniques_cpq) < _n_cpq
                                ):
                                    _uniq_s_cpq = pd.Series(_uniques_cpq)
                                    _ou_cpq, _du_cpq = _arrow_string_buffers(
                                        _uniq_s_cpq
                                    )[:2]
                                    _offs64u_cpq = np.ascontiguousarray(
                                        _ou_cpq, dtype=np.int64
                                    )
                                    _baseu_cpq = (
                                        int(_offs64u_cpq[0])
                                        if len(_offs64u_cpq)
                                        else 0
                                    )
                                    _kind_cpq = 8
                                    _data_cpq = bytes(
                                        np.asarray(_du_cpq, dtype=np.uint8)[
                                            _baseu_cpq:
                                        ]
                                    )
                                    _off_cpq = (
                                        _offs64u_cpq - _baseu_cpq
                                    ).tobytes()
                                    _code_cpq = np.ascontiguousarray(
                                        np.where(
                                            _codes64_cpq >= 0, _codes64_cpq, 0
                                        ),
                                        dtype=np.int64,
                                    ).tobytes()
                                else:
                                    _kind_cpq = 3
                                    _data_cpq = bytes(
                                        np.asarray(_d_cpq, dtype=np.uint8)[
                                            _base_cpq:
                                        ]
                                    )
                                    _off_cpq = (_offs64_cpq - _base_cpq).tobytes()
                                _pt_cpq = (
                                    "object"
                                    if (
                                        isinstance(_odt_cpq, pd.ArrowDtype)
                                        or (
                                            isinstance(_odt_cpq, pd.StringDtype)
                                            and _odt_cpq.storage == "pyarrow"
                                        )
                                    )
                                    else "unicode"
                                )
                            elif pa.types.is_timestamp(_ty_cpq):
                                _unit_cpq = _ty_cpq.unit
                                _tz_cpq = _ty_cpq.tz
                                _vals_cpq = np.frombuffer(
                                    _bufs_cpq[1], dtype=np.int64
                                )[:_n_cpq]
                                if _unit_cpq == "s":
                                    _vv_cpq = _vals_cpq[_valid_cpq == 1]
                                    _lim_cpq = (2**63 - 1) // 1000
                                    if len(_vv_cpq) and (
                                        int(_vv_cpq.min()) < -_lim_cpq
                                        or int(_vv_cpq.max()) > _lim_cpq
                                    ):
                                        raise ValueError("s-unit overflow gate")
                                    _vals_cpq = _vals_cpq * 1000
                                    _aux_cpq = 1
                                elif _unit_cpq == "ms":
                                    _aux_cpq = 1
                                elif _unit_cpq == "us":
                                    _aux_cpq = 2
                                else:
                                    _aux_cpq = 3
                                if _tz_cpq is not None:
                                    _aux_cpq |= 1 << 8
                                    _extra_cpq = {"timezone": str(_tz_cpq)}
                                    _pt_cpq = "datetimetz"
                                else:
                                    _pt_cpq = "datetime"
                                _kind_cpq = 7
                                _data_cpq = np.where(
                                    _valid_cpq == 1, _vals_cpq, 0
                                ).tobytes()
                                _off_cpq = b""
                            elif pa.types.is_date(_ty_cpq):
                                _kind_cpq = 10
                                _data_cpq = np.where(
                                    _valid_cpq == 1,
                                    np.frombuffer(_bufs_cpq[1], dtype=np.int32)[
                                        :_n_cpq
                                    ],
                                    0,
                                ).tobytes()
                                _off_cpq = b""
                                _pt_cpq = "date"
                            elif pa.types.is_decimal128(_ty_cpq):
                                _prec_cpq = _ty_cpq.precision
                                _scale_cpq = _ty_cpq.scale
                                _width_cpq = max(
                                    1,
                                    int(
                                        __import__("math").ceil(
                                            (
                                                _prec_cpq
                                                * __import__("math").log2(10)
                                                + 1
                                            )
                                            / 8
                                        )
                                    ),
                                )
                                _buf_dec_cpq = bytearray()
                                for _v_cpq, _ok_cpq in zip(
                                    _arr_cpq.to_pylist(), _valid_cpq
                                ):
                                    if not _ok_cpq:
                                        _buf_dec_cpq += b"\x00" * _width_cpq
                                        continue
                                    _unscaled_cpq = _v_cpq.scaleb(_scale_cpq)
                                    if _unscaled_cpq != int(_unscaled_cpq):
                                        raise ValueError(
                                            "decimal cast not exact gate"
                                        )
                                    _buf_dec_cpq += int(
                                        _unscaled_cpq
                                    ).to_bytes(
                                        _width_cpq, "big", signed=True
                                    )
                                _kind_cpq = 9
                                _data_cpq = bytes(_buf_dec_cpq)
                                _off_cpq = b""
                                _aux_cpq = _prec_cpq + (_scale_cpq << 32)
                                _pt_cpq = "decimal"
                                _extra_cpq = {
                                    "precision": _prec_cpq,
                                    "scale": _scale_cpq,
                                }
                            elif pa.types.is_duration(_ty_cpq):
                                _kind_cpq = 11
                                _data_cpq = np.where(
                                    _valid_cpq == 1,
                                    np.frombuffer(_bufs_cpq[1], dtype=np.int64)[
                                        :_n_cpq
                                    ],
                                    0,
                                ).tobytes()
                                _off_cpq = b""
                                _pt_cpq = "object"
                            else:
                                raise ValueError("schema type gate")
                            _names_cpq.append(_f_cpq.name)
                            _kinds_cpq.append(_kind_cpq)
                            _datas_cpq.append(_data_cpq)
                            _offs_cpq.append(_off_cpq)
                            _valids_cpq.append(
                                np.ascontiguousarray(_valid_cpq)
                            )
                            _auxs_cpq.append(int(_aux_cpq))
                            _codes_cpq.append(_code_cpq)
                            _meta_cols_cpq.append(
                                {
                                    "name": _f_cpq.name,
                                    "field_name": _f_cpq.name,
                                    "pandas_type": _pt_cpq,
                                    "numpy_type": _nt_of_rpq(_odt_cpq),
                                    "metadata": _extra_cpq,
                                }
                            )
                        import base64 as _b64_cast_rpq
                        import json as _json_cast_rpq

                        _pmeta_cast_rpq = _json_cast_rpq.dumps(
                            {
                                "index_columns": [],
                                "column_indexes": [],
                                "columns": _meta_cols_cpq,
                                "creator": {
                                    "library": "hybrid-frame-rust",
                                    "version": "0.4.0",
                                },
                                "pandas_version": pd.__version__,
                            },
                            ensure_ascii=False,
                        ).encode("utf-8")
                        _core.write_parquet_rust(
                            str(path),
                            _names_cpq,
                            _kinds_cpq,
                            _datas_cpq,
                            _offs_cpq,
                            _valids_cpq,
                            int(len(_df)),
                            int(_codec_rpq),
                            _auxs_cpq,
                            _codes_cpq,
                            _kinds_cpq,
                            [1] * len(_names_cpq),
                            list(_names_cpq),
                            _b64_cast_rpq.b64encode(
                                _tbl_cast_rpq.schema.serialize()
                            ),
                            _pmeta_cast_rpq,
                        )
                        return True
                    except Exception:
                        return False
                _is_date_ix_rpq = False
                _names_rpq = []
                _kinds_rpq = []
                _datas_rpq = []
                _offs_rpq = []
                _valids_rpq = []
                _auxs_rpq = []
                _codes_list_rpq = []
                _meta_cols_rpq = []
                _struct_spans_rpq = {}
                for _c in _df.columns:
                    _s = _df[_c]
                    _dt = _s.dtype
                    _valid_rpq = np.ascontiguousarray(
                        (~_s.isna()).to_numpy(dtype=np.uint8)
                    )
                    _aux_rpq = 0
                    _code_rpq = b""
                    _meta_extra_rpq = None
                    _is_struct_rpq = False
                    if HAS_PYARROW:
                        if isinstance(_dt, pd.ArrowDtype) and pa.types.is_struct(
                            _dt.pyarrow_dtype
                        ):
                            _is_struct_rpq = True
                        elif _dt.kind == "O":
                            _vals_tmp_rpq = _s.tolist()
                            _nonnull_tmp_rpq = [
                                _v
                                for _v, _ok in zip(_vals_tmp_rpq, _valid_rpq)
                                if _ok
                            ]
                            if _nonnull_tmp_rpq and all(
                                isinstance(_v, dict) for _v in _nonnull_tmp_rpq
                            ):
                                _is_struct_rpq = True
                    if _is_struct_rpq:
                        _top_idx_st_rpq = len(_names_rpq)
                        _tbl_st_rpq = pa.Table.from_pandas(
                            _df[[_c]], preserve_index=False
                        )
                        _arr_st_rpq = _tbl_st_rpq.column(0).combine_chunks()
                        if not pa.types.is_struct(_arr_st_rpq.type) or len(
                            _arr_st_rpq.type
                        ) == 0:
                            raise ValueError("struct type gate")
                        _n_st_rpq = len(_df)
                        _struct_valid_st_rpq = np.ones(
                            _n_st_rpq, dtype=np.uint8
                        )
                        _bm_st_rpq = _arr_st_rpq.buffers()[0]
                        if _bm_st_rpq is not None:
                            _bits_st_rpq = np.unpackbits(
                                np.frombuffer(_bm_st_rpq, dtype=np.uint8),
                                bitorder="little",
                            )
                            _struct_valid_st_rpq = np.ascontiguousarray(
                                _bits_st_rpq[
                                    _arr_st_rpq.offset : _arr_st_rpq.offset
                                    + _n_st_rpq
                                ]
                            ).astype(np.uint8, copy=False)
                        _names_rpq.append(_c)
                        _leaf_names_st_rpq = []
                        for _fi_st_rpq, _field_st_rpq in enumerate(
                            _arr_st_rpq.type
                        ):
                            _ft_st_rpq = _field_st_rpq.type
                            _leaf_names_st_rpq.append(_field_st_rpq.name)
                            _child_st_rpq = _arr_st_rpq.field(_fi_st_rpq)
                            if _child_st_rpq.offset != 0:
                                _child_st_rpq = pa.array(
                                    _child_st_rpq.to_pylist(), type=_ft_st_rpq
                                )
                            _leaf_valid_st_rpq = np.ones(
                                _n_st_rpq, dtype=np.uint8
                            )
                            _cbufs_st_rpq = _child_st_rpq.buffers()
                            if _cbufs_st_rpq and _cbufs_st_rpq[0] is not None:
                                _lbits_st_rpq = np.unpackbits(
                                    np.frombuffer(
                                        _cbufs_st_rpq[0], dtype=np.uint8
                                    ),
                                    bitorder="little",
                                )
                                _leaf_valid_st_rpq = np.ascontiguousarray(
                                    _lbits_st_rpq[:_n_st_rpq]
                                ).astype(np.uint8, copy=False)
                            _combined_st_rpq = np.ascontiguousarray(
                                (_struct_valid_st_rpq & _leaf_valid_st_rpq).astype(
                                    np.uint8
                                )
                            )
                            _aux_st_rpq = 0
                            _off_st_rpq = b""
                            if pa.types.is_boolean(_ft_st_rpq):
                                _kind_st_rpq = 0
                                if (
                                    len(_cbufs_st_rpq) > 1
                                    and _cbufs_st_rpq[1] is not None
                                ):
                                    _data_st_rpq = np.ascontiguousarray(
                                        np.unpackbits(
                                            np.frombuffer(
                                                _cbufs_st_rpq[1], dtype=np.uint8
                                            ),
                                            bitorder="little",
                                        )[:_n_st_rpq]
                                    ).tobytes()
                                else:
                                    _data_st_rpq = b"\x00" * _n_st_rpq
                            elif (
                                pa.types.is_int64(_ft_st_rpq)
                                or pa.types.is_int32(_ft_st_rpq)
                                or pa.types.is_uint32(_ft_st_rpq)
                                or pa.types.is_float32(_ft_st_rpq)
                                or pa.types.is_float64(_ft_st_rpq)
                            ):
                                if pa.types.is_int64(_ft_st_rpq):
                                    _npdt_st_rpq, _kind_st_rpq = np.int64, 1
                                elif pa.types.is_int32(_ft_st_rpq):
                                    _npdt_st_rpq, _kind_st_rpq = np.int32, 4
                                elif pa.types.is_uint32(_ft_st_rpq):
                                    _npdt_st_rpq, _kind_st_rpq = np.uint32, 5
                                elif pa.types.is_float32(_ft_st_rpq):
                                    _npdt_st_rpq, _kind_st_rpq = np.float32, 6
                                else:
                                    _npdt_st_rpq, _kind_st_rpq = np.float64, 2
                                if _cbufs_st_rpq[1] is None:
                                    _data_st_rpq = b"\x00" * (
                                        _n_st_rpq * np.dtype(_npdt_st_rpq).itemsize
                                    )
                                else:
                                    _data_st_rpq = np.ascontiguousarray(
                                        np.frombuffer(
                                            _cbufs_st_rpq[1], dtype=_npdt_st_rpq
                                        )[:_n_st_rpq]
                                    ).tobytes()
                            elif pa.types.is_string(
                                _ft_st_rpq
                            ) or pa.types.is_large_string(_ft_st_rpq):
                                _kind_st_rpq = 3
                                _odt_st_rpq = (
                                    np.int32
                                    if pa.types.is_string(_ft_st_rpq)
                                    else np.int64
                                )
                                _offs_arr_st_rpq = np.frombuffer(
                                    _cbufs_st_rpq[1], dtype=_odt_st_rpq
                                )[: _n_st_rpq + 1].astype(np.int64)
                                _base_st_rpq = int(_offs_arr_st_rpq[0])
                                _db_st_rpq = _cbufs_st_rpq[2]
                                _data_st_rpq = (
                                    bytes(
                                        _db_st_rpq[
                                            _base_st_rpq : int(_offs_arr_st_rpq[-1])
                                        ]
                                    )
                                    if _db_st_rpq is not None
                                    else b""
                                )
                                _off_st_rpq = (
                                    _offs_arr_st_rpq - _base_st_rpq
                                ).tobytes()
                            elif pa.types.is_timestamp(_ft_st_rpq):
                                _kind_st_rpq = 7
                                _unit_st_rpq = _ft_st_rpq.unit
                                if _unit_st_rpq not in ("ns", "us", "ms", "s"):
                                    raise ValueError("struct ts unit gate")
                                _vals_st_rpq = np.frombuffer(
                                    _cbufs_st_rpq[1], dtype=np.int64
                                )[:_n_st_rpq].astype(np.int64, copy=True)
                                _vals_st_rpq = np.where(
                                    _combined_st_rpq == 1, _vals_st_rpq, 0
                                )
                                if _unit_st_rpq == "s":
                                    _vdef_st_rpq = _vals_st_rpq[
                                        _combined_st_rpq == 1
                                    ]
                                    _lim_st_rpq = (2**63 - 1) // 1000
                                    if len(_vdef_st_rpq) and (
                                        int(_vdef_st_rpq.min()) < -_lim_st_rpq
                                        or int(_vdef_st_rpq.max()) > _lim_st_rpq
                                    ):
                                        raise ValueError(
                                            "struct s-unit overflow gate"
                                        )
                                    _vals_st_rpq = _vals_st_rpq * 1000
                                _data_st_rpq = np.ascontiguousarray(
                                    _vals_st_rpq
                                ).tobytes()
                                _aux_st_rpq = {
                                    "ms": 1,
                                    "s": 1,
                                    "us": 2,
                                    "ns": 3,
                                }[_unit_st_rpq] | (
                                    (1 << 8)
                                    if getattr(_ft_st_rpq, "tz", None) is not None
                                    else 0
                                )
                            elif pa.types.is_date32(_ft_st_rpq):
                                _kind_st_rpq = 10
                                if _cbufs_st_rpq[1] is None:
                                    _data_st_rpq = b"\x00" * (_n_st_rpq * 4)
                                else:
                                    _data_st_rpq = np.ascontiguousarray(
                                        np.frombuffer(
                                            _cbufs_st_rpq[1], dtype=np.int32
                                        )[:_n_st_rpq]
                                    ).tobytes()
                            elif pa.types.is_date64(_ft_st_rpq):
                                _kind_st_rpq = 10
                                _vals_st_rpq = np.frombuffer(
                                    _cbufs_st_rpq[1], dtype=np.int64
                                )[:_n_st_rpq].astype(np.int64, copy=True)
                                _data_st_rpq = np.ascontiguousarray(
                                    np.where(
                                        _combined_st_rpq == 1,
                                        _vals_st_rpq // 86400000,
                                        0,
                                    ).astype(np.int32)
                                ).tobytes()
                            elif pa.types.is_duration(_ft_st_rpq):
                                _kind_st_rpq = 11
                                if _ft_st_rpq.unit not in ("ns", "us", "ms", "s"):
                                    raise ValueError("struct duration unit gate")
                                _vals_st_rpq = np.frombuffer(
                                    _cbufs_st_rpq[1], dtype=np.int64
                                )[:_n_st_rpq].astype(np.int64, copy=True)
                                _data_st_rpq = np.ascontiguousarray(
                                    np.where(
                                        _combined_st_rpq == 1, _vals_st_rpq, 0
                                    )
                                ).tobytes()
                            elif pa.types.is_decimal128(_ft_st_rpq):
                                _kind_st_rpq = 9
                                _prec_st_rpq = int(_ft_st_rpq.precision)
                                _scale_st_rpq = int(_ft_st_rpq.scale)
                                if _scale_st_rpq < 0 or _prec_st_rpq > 38:
                                    raise ValueError("struct decimal gate")
                                import math as _math_st_rpq

                                _width_st_rpq = max(
                                    1,
                                    _math_st_rpq.ceil(
                                        (_prec_st_rpq * _math_st_rpq.log2(10) + 1)
                                        / 8
                                    ),
                                )
                                _buf_st_rpq = bytearray()
                                for _v_st_rpq, _ok_st_rpq in zip(
                                    _child_st_rpq.to_pylist(), _combined_st_rpq
                                ):
                                    if not _ok_st_rpq or _v_st_rpq is None:
                                        _buf_st_rpq += b"\x00" * _width_st_rpq
                                    else:
                                        _buf_st_rpq += int(
                                            _v_st_rpq.scaleb(_scale_st_rpq)
                                        ).to_bytes(
                                            _width_st_rpq, "big", signed=True
                                        )
                                _data_st_rpq = bytes(_buf_st_rpq)
                                _aux_st_rpq = _prec_st_rpq + (
                                    _scale_st_rpq << 32
                                )
                            else:
                                raise ValueError("struct leaf type gate")
                            _kinds_rpq.append(int(_kind_st_rpq))
                            _datas_rpq.append(_data_st_rpq)
                            _offs_rpq.append(_off_st_rpq)
                            _valids_rpq.append(_combined_st_rpq)
                            _auxs_rpq.append(int(_aux_st_rpq))
                            _codes_list_rpq.append(
                                np.ascontiguousarray(
                                    _struct_valid_st_rpq
                                ).tobytes()
                            )
                        _struct_spans_rpq[_top_idx_st_rpq] = list(
                            _leaf_names_st_rpq
                        )
                        if isinstance(_dt, pd.ArrowDtype):
                            _pt_st_rpq, _nt_st_rpq = "object", str(_dt)
                        else:
                            _pt_st_rpq, _nt_st_rpq = "object", "object"
                        _meta_cols_rpq.append(
                            {
                                "name": _c,
                                "field_name": _c,
                                "pandas_type": _pt_st_rpq,
                                "numpy_type": _nt_st_rpq,
                                "metadata": None,
                            }
                        )
                        continue
                    if _dt.kind == "b" or (
                        HAS_PYARROW
                        and isinstance(_dt, pd.ArrowDtype)
                        and pa.types.is_boolean(_dt.pyarrow_dtype)
                    ):
                        if (
                            HAS_PYARROW
                            and isinstance(_dt, pd.ArrowDtype)
                            and not bool(_valid_rpq.all())
                        ):
                            raise ValueError("masked arrow bool gate")
                        _vals_rpq = np.ascontiguousarray(
                            _s.to_numpy(dtype=np.uint8, na_value=0)
                        )
                        if _vals_rpq.dtype != np.uint8:
                            _vals_rpq = _vals_rpq.astype(np.uint8)
                        _kind_rpq = 0
                        _data_rpq = _vals_rpq.tobytes()
                        _off_rpq = b""
                        _pt_rpq = "bool"
                        _nt_rpq = (
                            "bool[pyarrow]"
                            if isinstance(_dt, pd.ArrowDtype)
                            else str(_dt)
                            if isinstance(_dt, pd.BooleanDtype)
                            else "bool"
                        )
                    elif _dt.kind == "i" and getattr(_dt, "itemsize", 8) == 8:
                        if (
                            HAS_PYARROW
                            and isinstance(_dt, pd.ArrowDtype)
                            and not bool(_valid_rpq.all())
                        ):
                            raise ValueError("masked arrow int gate")
                        _vals_rpq = np.ascontiguousarray(
                            _s.to_numpy(dtype=np.int64, na_value=0)
                        )
                        _kind_rpq = 1
                        _data_rpq = _vals_rpq.tobytes()
                        _off_rpq = b""
                        _pt_rpq = "int64"
                        _nt_rpq = (
                            "int64[pyarrow]"
                            if isinstance(_dt, pd.ArrowDtype)
                            else str(_dt)
                            if isinstance(_dt, pd.Int64Dtype)
                            else "int64"
                        )
                    elif _dt.kind == "i" and getattr(_dt, "itemsize", None) == 4:
                        if (
                            HAS_PYARROW
                            and isinstance(_dt, pd.ArrowDtype)
                            and not bool(_valid_rpq.all())
                        ):
                            raise ValueError("masked arrow int gate")
                        _vals_rpq = np.ascontiguousarray(
                            _s.to_numpy(dtype=np.int32, na_value=0)
                        )
                        _kind_rpq = 4
                        _data_rpq = _vals_rpq.tobytes()
                        _off_rpq = b""
                        _pt_rpq = "int32"
                        _nt_rpq = (
                            "int32[pyarrow]"
                            if isinstance(_dt, pd.ArrowDtype)
                            else str(_dt)
                            if isinstance(_dt, pd.Int32Dtype)
                            else "int32"
                        )
                    elif _dt.kind == "u" and getattr(_dt, "itemsize", None) == 4:
                        if (
                            HAS_PYARROW
                            and isinstance(_dt, pd.ArrowDtype)
                            and not bool(_valid_rpq.all())
                        ):
                            raise ValueError("masked arrow int gate")
                        _vals_rpq = np.ascontiguousarray(
                            _s.to_numpy(dtype=np.uint32, na_value=0)
                        )
                        _kind_rpq = 5
                        _data_rpq = _vals_rpq.tobytes()
                        _off_rpq = b""
                        _pt_rpq = "uint32"
                        _nt_rpq = (
                            "uint32[pyarrow]"
                            if isinstance(_dt, pd.ArrowDtype)
                            else str(_dt)
                            if isinstance(_dt, pd.UInt32Dtype)
                            else "uint32"
                        )
                    elif _dt.kind == "f" and getattr(_dt, "itemsize", None) == 4:
                        _vals_rpq = np.ascontiguousarray(
                            _s.to_numpy(dtype=np.float32, na_value=0.0)
                        )
                        _kind_rpq = 6
                        _data_rpq = _vals_rpq.tobytes()
                        _off_rpq = b""
                        _pt_rpq = "float32"
                        _nt_rpq = (
                            "float32[pyarrow]"
                            if isinstance(_dt, pd.ArrowDtype)
                            else str(_dt)
                            if isinstance(_dt, pd.Float32Dtype)
                            else "float32"
                        )
                    elif isinstance(_dt, pd.PeriodDtype):
                        _vals_rpq = np.ascontiguousarray(
                            np.where(_valid_rpq == 1, _s.array.asi8, 0).astype(
                                np.int64, copy=False)
                        )
                        _kind_rpq = 1
                        _data_rpq = _vals_rpq.tobytes()
                        _off_rpq = b""
                        _freq_rpq = _s.array.freq.freqstr
                        if _freq_rpq.startswith("QE-"):
                            _freq_rpq = "Q-" + _freq_rpq[3:]
                        elif _freq_rpq.startswith("YE-"):
                            _freq_rpq = "Y-" + _freq_rpq[3:]
                        elif _freq_rpq == "ME":
                            _freq_rpq = "M"
                        elif _freq_rpq.startswith(("QS", "YS")):
                            raise ValueError("period anchor freq gate")
                        _pt_rpq, _nt_rpq = "object", f"period[{_freq_rpq}]"
                    elif (
                        isinstance(_dt, pd.DatetimeTZDtype)
                        or (
                            HAS_PYARROW
                            and isinstance(_dt, pd.ArrowDtype)
                            and pa.types.is_timestamp(_dt.pyarrow_dtype)
                        )
                        or _dt.kind == "M"
                    ):
                        if HAS_PYARROW and isinstance(_dt, pd.ArrowDtype):
                            raise ValueError("arrow timestamp outside rust gate")
                        if isinstance(_dt, pd.DatetimeTZDtype):
                            _unit_rpq = _dt.unit
                            _tz_rpq = str(_dt.tz)
                        else:
                            _unit_rpq = np.datetime_data(_dt)[0]
                            _tz_rpq = None
                        if _unit_rpq not in ("ns", "us", "ms", "s"):
                            raise ValueError("timestamp unit gate")
                        _vals_rpq = np.ascontiguousarray(
                            _s.to_numpy(dtype=f"datetime64[{_unit_rpq}]").view("int64")
                        )
                        if _unit_rpq == "s":
                            # parquet-cpp stores s-unit timestamps as
                            # MILLIS logical values scaled by 1000.
                            _vvalid_rpq = _vals_rpq[_valid_rpq == 1]
                            _lim_rpq = (2**63 - 1) // 1000
                            if len(_vvalid_rpq) and (
                                int(_vvalid_rpq.min()) < -_lim_rpq
                                or int(_vvalid_rpq.max()) > _lim_rpq
                            ):
                                raise ValueError("s-unit overflow gate")
                            _vals_rpq = _vals_rpq * 1000
                        _vals_rpq = np.where(
                            _valid_rpq == 1, _vals_rpq, 0
                        ).astype(np.int64, copy=False)
                        _kind_rpq = 7
                        _data_rpq = _vals_rpq.tobytes()
                        _off_rpq = b""
                        _unit_member_rpq = {"ms": 1, "s": 1, "us": 2, "ns": 3}[_unit_rpq]
                        _aux_rpq = _unit_member_rpq | (
                            (1 << 8) if _tz_rpq is not None else 0
                        )
                        if _tz_rpq is not None:
                            _pt_rpq, _nt_rpq = (
                                "datetimetz",
                                "datetime64[ns]",
                            )
                            _meta_extra_rpq = {"timezone": _tz_rpq}
                        else:
                            _pt_rpq, _nt_rpq = (
                                "datetime",
                                f"datetime64[{_unit_rpq}]",
                            )
                    elif _dt.kind == "f" and getattr(_dt, "itemsize", 8) == 8:
                        _vals_rpq = np.ascontiguousarray(
                            _s.to_numpy(dtype=np.float64, na_value=0.0)
                        )
                        _kind_rpq = 2
                        _data_rpq = _vals_rpq.tobytes()
                        _off_rpq = b""
                        _pt_rpq = "float64"
                        _nt_rpq = (
                            "double[pyarrow]"
                            if isinstance(_dt, pd.ArrowDtype)
                            else str(_dt)
                            if isinstance(_dt, pd.Float64Dtype)
                            else "float64"
                        )
                    elif _dt.kind == "m":
                        _unit_rpq = np.datetime_data(_dt)[0]
                        _vals_rpq = np.ascontiguousarray(
                            _s.to_numpy(dtype=f"timedelta64[{_unit_rpq}]").view(
                                "int64"
                            )
                        )
                        _vals_rpq = np.where(
                            _valid_rpq == 1, _vals_rpq, 0
                        ).astype(np.int64, copy=False)
                        _kind_rpq = 11
                        _data_rpq = _vals_rpq.tobytes()
                        _off_rpq = b""
                        _pt_rpq, _nt_rpq = "object", f"timedelta64[{_unit_rpq}]"
                    elif _dt.kind == "O":
                        from datetime import date as _date_cls_rpq
                        from datetime import datetime as _datetime_cls_rpq
                        from decimal import Decimal as _Decimal_rpq

                        _vals_list_rpq = _s.tolist()
                        _nonnull_rpq = [
                            _v for _v, _ok in zip(_vals_list_rpq, _valid_rpq) if _ok
                        ]
                        if _nonnull_rpq and all(
                            isinstance(_v, (list, tuple)) for _v in _nonnull_rpq
                        ):
                            _elem_kind_rpq = None
                            _flat_rpq = []
                            _slot_count_rpq = 0
                            _elem_valid_rpq = bytearray()
                            _offs12_rpq = [0]
                            for _v, _ok in zip(_vals_list_rpq, _valid_rpq):
                                if not _ok:
                                    _offs12_rpq.append(_slot_count_rpq)
                                    continue
                                for _e in _v:
                                    _slot_count_rpq += 1
                                    if (
                                        _e is None
                                        or _e is pd.NA
                                        or _e is pd.NaT
                                    ):
                                        _elem_valid_rpq.append(0)
                                        continue
                                    _elem_valid_rpq.append(1)
                                    if isinstance(_e, (bool, np.bool_)):
                                        _ek_rpq = 0
                                    elif isinstance(_e, (int, np.integer)):
                                        _ek_rpq = 1
                                    elif isinstance(_e, (float, np.floating)):
                                        _ek_rpq = 2
                                    elif isinstance(_e, str):
                                        _ek_rpq = 3
                                    else:
                                        raise ValueError("list element type gate")
                                    if _elem_kind_rpq is None:
                                        _elem_kind_rpq = _ek_rpq
                                    elif _elem_kind_rpq != _ek_rpq:
                                        if {_elem_kind_rpq, _ek_rpq} == {1, 2}:
                                            _elem_kind_rpq = 2
                                        else:
                                            raise ValueError(
                                                "mixed list element gate"
                                            )
                                    _flat_rpq.append(_e)
                                _offs12_rpq.append(_slot_count_rpq)
                            _code_rpq = bytes(_elem_valid_rpq)
                            if _elem_kind_rpq is None:
                                _elem_kind_rpq = 1
                            if _elem_kind_rpq == 0:
                                _data_rpq = np.packbits(
                                    np.array(_flat_rpq, dtype=np.uint8),
                                    bitorder="little",
                                ).tobytes()
                                _elem_pt_rpq = "bool"
                            elif _elem_kind_rpq == 1:
                                _data_rpq = np.array(
                                    _flat_rpq, dtype=np.int64
                                ).tobytes()
                                _elem_pt_rpq = "int64"
                            elif _elem_kind_rpq == 2:
                                _data_rpq = np.array(
                                    [float(_e) for _e in _flat_rpq],
                                    dtype=np.float64,
                                ).tobytes()
                                _elem_pt_rpq = "double"
                            else:
                                _buf12_rpq = bytearray()
                                for _e in _flat_rpq:
                                    _b12_rpq = _e.encode("utf-8")
                                    _buf12_rpq += len(_b12_rpq).to_bytes(
                                        4, "little", signed=True
                                    )
                                    _buf12_rpq += _b12_rpq
                                _data_rpq = bytes(_buf12_rpq)
                                _elem_pt_rpq = "unicode"
                            _kind_rpq = 12
                            _off_rpq = np.array(
                                _offs12_rpq, dtype=np.int64
                            ).tobytes()
                            _aux_rpq = int(_elem_kind_rpq)
                            _pt_rpq, _nt_rpq = f"list[{_elem_pt_rpq}]", "object"
                        elif _nonnull_rpq and all(
                            isinstance(_v, _Decimal_rpq) for _v in _nonnull_rpq
                        ):
                            _scale_rpq = 0
                            for _v in _nonnull_rpq:
                                if not _v.is_finite():
                                    raise ValueError("non-finite decimal gate")
                                _e_rpq = _v.as_tuple().exponent
                                if _e_rpq < 0 and -_e_rpq > _scale_rpq:
                                    _scale_rpq = -_e_rpq
                            _prec_rpq = 1
                            for _v in _nonnull_rpq:
                                _prec_rpq = max(
                                    _prec_rpq,
                                    len(str(abs(int(_v.scaleb(_scale_rpq))))),
                                )
                            if _prec_rpq > 38:
                                raise ValueError("decimal precision gate")
                            import math as _math_rpq

                            _dec_width_rpq = max(
                                1,
                                _math_rpq.ceil((_prec_rpq * _math_rpq.log2(10) + 1) / 8),
                            )
                            _buf_dec_rpq = bytearray()
                            for _v, _ok in zip(_vals_list_rpq, _valid_rpq):
                                if not _ok:
                                    _buf_dec_rpq += b"\x00" * _dec_width_rpq
                                    continue
                                _buf_dec_rpq += int(_v.scaleb(_scale_rpq)).to_bytes(
                                    _dec_width_rpq, "big", signed=True
                                )
                            _kind_rpq = 9
                            _data_rpq = bytes(_buf_dec_rpq)
                            _off_rpq = b""
                            _aux_rpq = _prec_rpq + (_scale_rpq << 32)
                            _pt_rpq, _nt_rpq = "decimal", "object"
                            _meta_extra_rpq = {
                                "precision": _prec_rpq,
                                "scale": _scale_rpq,
                            }
                        elif _nonnull_rpq and all(
                            isinstance(_v, _date_cls_rpq)
                            and not isinstance(_v, _datetime_cls_rpq)
                            for _v in _nonnull_rpq
                        ):
                            _epoch_rpq = _date_cls_rpq(1970, 1, 1)
                            _buf_date_rpq = bytearray()
                            for _v, _ok in zip(_vals_list_rpq, _valid_rpq):
                                if not _ok:
                                    _buf_date_rpq += b"\x00" * 4
                                else:
                                    _buf_date_rpq += (_v - _epoch_rpq).days.to_bytes(
                                        4, "little", signed=True
                                    )
                            _kind_rpq = 10
                            _data_rpq = bytes(_buf_date_rpq)
                            _off_rpq = b""
                            _pt_rpq, _nt_rpq = "date", "object"
                        else:
                            _codes64_rpq, _uniques_rpq = pd.factorize(
                                _s, use_na_sentinel=True
                            )
                            if 1 <= len(_uniques_rpq) <= 4096 and len(_uniques_rpq) < len(_s):
                                _uniq_s_rpq = pd.Series(_uniques_rpq)
                                if _is_arrow_string_dtype(_uniq_s_rpq.dtype):
                                    _o_rpq, _d_rpq, _v_rpq, _hv_rpq, _vo_rpq = (
                                        _arrow_string_buffers(_uniq_s_rpq)
                                    )
                                else:
                                    _chunked_u = pa.chunked_array(
                                        [pa.array(_uniq_s_rpq.tolist())]
                                    )
                                    if not (
                                        pa.types.is_string(_chunked_u.type)
                                        or pa.types.is_large_string(_chunked_u.type)
                                    ):
                                        raise ValueError("non-string object column gate")
                                    from pandas.core.arrays.arrow.array import (
                                        ArrowExtensionArray as _AEA_u,
                                    )

                                    _o_rpq, _d_rpq, _v_rpq, _hv_rpq, _vo_rpq = (
                                        _arrow_string_buffers(
                                            pd.Series(_AEA_u(_chunked_u))
                                        )
                                    )
                                _offs64_rpq = np.ascontiguousarray(_o_rpq, dtype=np.int64)
                                _base_rpq = int(_offs64_rpq[0]) if len(_offs64_rpq) else 0
                                _kind_rpq = 8
                                _data_rpq = bytes(np.asarray(_d_rpq, dtype=np.uint8)[_base_rpq:])
                                _off_rpq = (_offs64_rpq - _base_rpq).tobytes()
                                _code_rpq = np.ascontiguousarray(
                                    np.where(_codes64_rpq >= 0, _codes64_rpq, 0),
                                    dtype=np.int64,
                                ).tobytes()
                                _pt_rpq, _nt_rpq = "unicode", "object"
                            else:
                                if _is_arrow_string_dtype(_dt):
                                    _o_rpq, _d_rpq, _v_rpq, _hv_rpq, _vo_rpq = (
                                        _arrow_string_buffers(_s)
                                    )
                                else:
                                    _chunked_rpq = pa.chunked_array([pa.array(_s.tolist())])
                                    if not (
                                        pa.types.is_string(_chunked_rpq.type)
                                        or pa.types.is_large_string(_chunked_rpq.type)
                                    ):
                                        raise ValueError("non-string object column gate")
                                    from pandas.core.arrays.arrow.array import (
                                        ArrowExtensionArray as _AEA_rpq,
                                    )

                                    _o_rpq, _d_rpq, _v_rpq, _hv_rpq, _vo_rpq = (
                                        _arrow_string_buffers(
                                            pd.Series(_AEA_rpq(_chunked_rpq))
                                        )
                                    )
                                _offs64_rpq = np.ascontiguousarray(_o_rpq, dtype=np.int64)
                                _base_rpq = int(_offs64_rpq[0]) if len(_offs64_rpq) else 0
                                _kind_rpq = 3
                                _data_rpq = bytes(np.asarray(_d_rpq, dtype=np.uint8)[_base_rpq:])
                                _off_rpq = (_offs64_rpq - _base_rpq).tobytes()
                                _pt_rpq, _nt_rpq = "unicode", "object"
                    else:
                        raise ValueError(f"dtype {_dt} outside rust parquet gate")
                    if isinstance(_dt, pd.StringDtype):
                        if _dt.storage == "pyarrow":
                            _pt_rpq, _nt_rpq = "object", "string"
                        else:
                            _pt_rpq, _nt_rpq = "unicode", "string"
                    elif (
                        HAS_PYARROW
                        and isinstance(_dt, pd.ArrowDtype)
                        and _kind_rpq in (3, 8)
                    ):
                        _pt_rpq, _nt_rpq = "object", "string"
                    _names_rpq.append(_c)
                    _kinds_rpq.append(_kind_rpq)
                    _datas_rpq.append(_data_rpq)
                    _offs_rpq.append(_off_rpq)
                    _valids_rpq.append(_valid_rpq)
                    _auxs_rpq.append(int(_aux_rpq))
                    _codes_list_rpq.append(_code_rpq)
                    _meta_cols_rpq.append(
                        {
                            "name": _c,
                            "field_name": _c,
                            "pandas_type": _pt_rpq,
                            "numpy_type": _nt_rpq,
                            "metadata": _meta_extra_rpq,
                        }
                    )
                _index_columns_rpq = []
                if _index_opt is not False:
                    _ix_rpq = _df.index
                    _mi_handled_rpq = False
                    if isinstance(_ix_rpq, pd.MultiIndex):
                        for _lvl_i in range(len(_ix_rpq.levels)):
                            _lvl_name = _ix_rpq.names[_lvl_i]
                            if _lvl_name is not None and not isinstance(_lvl_name, str):
                                raise ValueError("non-str MI level name gate")
                            _phys_lvl = (
                                _lvl_name
                                if isinstance(_lvl_name, str)
                                else f"__index_level_{_lvl_i}__"
                            )
                            if _phys_lvl in _names_rpq:
                                raise ValueError("MI level name collision gate")
                            _lvl_s = pd.Series(_ix_rpq.get_level_values(_lvl_i))
                            _lvl_dt = _lvl_s.dtype
                            if HAS_PYARROW and isinstance(_lvl_dt, pd.ArrowDtype):
                                raise ValueError("arrow MI level gate")
                            _lvl_valid = np.ascontiguousarray(
                                (~_lvl_s.isna()).to_numpy(dtype=np.uint8)
                            )
                            _lvl_aux = 0
                            _lvl_meta_extra = None
                            if _lvl_dt.kind == "i" and getattr(_lvl_dt, "itemsize", 8) == 8:
                                _names_rpq.append(_phys_lvl)
                                _kinds_rpq.append(1)
                                _datas_rpq.append(
                                    np.ascontiguousarray(
                                        _lvl_s.to_numpy(dtype=np.int64, na_value=0)
                                    ).tobytes()
                                )
                                _offs_rpq.append(b"")
                                _valids_rpq.append(_lvl_valid)
                                _auxs_rpq.append(0)
                                _codes_list_rpq.append(b"")
                                _meta_cols_rpq.append(
                                    {
                                        "name": _lvl_name,
                                        "field_name": _phys_lvl,
                                        "pandas_type": "int64",
                                        "numpy_type": str(_lvl_dt)
                                        if isinstance(_lvl_dt, pd.Int64Dtype)
                                        else "int64",
                                        "metadata": None,
                                    }
                                )
                            elif _lvl_dt.kind == "M":
                                if isinstance(_lvl_dt, pd.DatetimeTZDtype):
                                    _unit_lvl = _lvl_dt.unit
                                    _tz_lvl = str(_lvl_dt.tz)
                                else:
                                    _unit_lvl = np.datetime_data(_lvl_dt)[0]
                                    _tz_lvl = None
                                _lvl_aux = {"ms": 1, "s": 1, "us": 2, "ns": 3}[
                                    _unit_lvl
                                ] | (
                                    (1 << 8) if _tz_lvl is not None else 0
                                )
                                if _tz_lvl is not None:
                                    _lvl_meta_extra = {"timezone": _tz_lvl}
                                _names_rpq.append(_phys_lvl)
                                _kinds_rpq.append(7)
                                _vals_lvl = np.ascontiguousarray(
                                    _lvl_s.to_numpy(
                                        dtype=f"datetime64[{_unit_lvl}]"
                                    ).view("int64")
                                )
                                if _unit_lvl == "s":
                                    _vvalid_lvl = _vals_lvl[_lvl_valid == 1]
                                    _lim_lvl = (2**63 - 1) // 1000
                                    if len(_vvalid_lvl) and (
                                        int(_vvalid_lvl.min()) < -_lim_lvl
                                        or int(_vvalid_lvl.max()) > _lim_lvl
                                    ):
                                        raise ValueError(
                                            "s-unit MI level overflow gate"
                                        )
                                    _vals_lvl = _vals_lvl * 1000
                                _datas_rpq.append(
                                    np.where(_lvl_valid == 1, _vals_lvl, 0)
                                    .astype(np.int64, copy=False)
                                    .tobytes()
                                )
                                _offs_rpq.append(b"")
                                _valids_rpq.append(_lvl_valid)
                                _auxs_rpq.append(int(_lvl_aux))
                                _codes_list_rpq.append(b"")
                                _meta_cols_rpq.append(
                                    {
                                        "name": _lvl_name,
                                        "field_name": _phys_lvl,
                                        "pandas_type": "datetimetz"
                                        if _tz_lvl is not None
                                        else "datetime",
                                        "numpy_type": "datetime64[ns]"
                                        if _tz_lvl is not None
                                        else f"datetime64[{_unit_lvl}]",
                                        "metadata": _lvl_meta_extra,
                                    }
                                )
                            elif _lvl_dt.kind == "O" and not isinstance(
                                _lvl_dt, (pd.StringDtype, pd.ArrowDtype)
                            ):
                                _chunked_lvl = pa.chunked_array(
                                    [pa.array(_lvl_s.tolist())]
                                )
                                if not (
                                    pa.types.is_string(_chunked_lvl.type)
                                    or pa.types.is_large_string(_chunked_lvl.type)
                                ):
                                    raise ValueError("non-string MI level gate")
                                from pandas.core.arrays.arrow.array import (
                                    ArrowExtensionArray as _AEA_lvl,
                                )

                                _o_lvl, _d_lvl, _v_lvl, _hv_lvl, _vo_lvl = (
                                    _arrow_string_buffers(
                                        pd.Series(_AEA_lvl(_chunked_lvl))
                                    )
                                )
                                _offs64_lvl = np.ascontiguousarray(
                                    _o_lvl, dtype=np.int64
                                )
                                _base_lvl = (
                                    int(_offs64_lvl[0]) if len(_offs64_lvl) else 0
                                )
                                _names_rpq.append(_phys_lvl)
                                _kinds_rpq.append(3)
                                _datas_rpq.append(
                                    bytes(
                                        np.asarray(_d_lvl, dtype=np.uint8)[
                                            _base_lvl:
                                        ]
                                    )
                                )
                                _offs_rpq.append((_offs64_lvl - _base_lvl).tobytes())
                                _valids_rpq.append(_lvl_valid)
                                _auxs_rpq.append(0)
                                _codes_list_rpq.append(b"")
                                _meta_cols_rpq.append(
                                    {
                                        "name": _lvl_name,
                                        "field_name": _phys_lvl,
                                        "pandas_type": "unicode",
                                        "numpy_type": "object",
                                        "metadata": None,
                                    }
                                )
                            else:
                                raise ValueError("MI level dtype outside rust gate")
                            _index_columns_rpq.append(_phys_lvl)
                        _mi_handled_rpq = True
                    if not _mi_handled_rpq:
                        if _ix_rpq.name is not None and not isinstance(_ix_rpq.name, str):
                            raise ValueError("non-str index name gate")
                        _phys_rpq = (
                            _ix_rpq.name
                            if isinstance(_ix_rpq.name, str)
                            else "__index_level_0__"
                        )
                        if _phys_rpq in _names_rpq:
                            raise ValueError("index name collision gate")
                        if _ix_rpq.name is None and not isinstance(
                            _ix_rpq, pd.RangeIndex
                        ):
                            # unnamed physical index columns: fastparquet
                            # infers a float index - delegate to pyarrow
                            raise ValueError("unnamed index outside rust parquet gate")
                        _is_date_ix_rpq = False
                        if _ix_rpq.dtype.kind == "O" and not isinstance(
                            _ix_rpq.dtype, (pd.StringDtype, pd.ArrowDtype)
                        ):
                            from datetime import date as _date_cls_ix
                            from datetime import datetime as _datetime_cls_ix

                            _ix_vals_rpq = _ix_rpq.tolist()
                            _ix_nonnull_rpq = [
                                _v
                                for _v in _ix_vals_rpq
                                if _v is not None and _v is not pd.NaT
                            ]
                            _is_date_ix_rpq = bool(_ix_nonnull_rpq) and all(
                                isinstance(_v, _date_cls_ix)
                                and not isinstance(_v, _datetime_cls_ix)
                                for _v in _ix_nonnull_rpq
                            )
                        _virtual_range_rpq = False
                        if isinstance(_ix_rpq, pd.RangeIndex) and _ix_rpq.name is None:
                            # pyarrow writes unnamed RangeIndex as range
                            # metadata only (no physical column).
                            _virtual_range_rpq = True
                            _index_columns_rpq.append(
                                {
                                    "kind": "range",
                                    "name": None,
                                    "start": int(_ix_rpq.start),
                                    "stop": int(_ix_rpq.stop),
                                    "step": int(_ix_rpq.step),
                                }
                            )
                        elif isinstance(_ix_rpq, pd.RangeIndex):
                            _names_rpq.append(_phys_rpq)
                            _kinds_rpq.append(1)
                            _datas_rpq.append(
                                np.arange(len(_df), dtype=np.int64).tobytes()
                            )
                            _offs_rpq.append(b"")
                            _valids_rpq.append(np.ones(len(_df), dtype=np.uint8))
                            _auxs_rpq.append(0)
                            _codes_list_rpq.append(b"")
                            _meta_cols_rpq.append(
                                {
                                    "name": _ix_rpq.name,
                                    "field_name": _phys_rpq,
                                    "pandas_type": "int64",
                                    "numpy_type": "int64",
                                    "metadata": None,
                                }
                            )
                        elif _ix_rpq.dtype.kind == "i" and getattr(
                            _ix_rpq.dtype, "itemsize", 8
                        ) == 8:
                            if bool(pd.isna(_ix_rpq).any()):
                                raise ValueError("masked index outside rust gate")
                            _names_rpq.append(_phys_rpq)
                            _kinds_rpq.append(1)
                            _datas_rpq.append(
                                np.ascontiguousarray(
                                    _ix_rpq.to_numpy(dtype=np.int64)
                                ).tobytes()
                            )
                            _offs_rpq.append(b"")
                            _valids_rpq.append(np.ones(len(_df), dtype=np.uint8))
                            _auxs_rpq.append(0)
                            _codes_list_rpq.append(b"")
                            _meta_cols_rpq.append(
                                {
                                    "name": _ix_rpq.name,
                                    "field_name": _phys_rpq,
                                    "pandas_type": "int64",
                                    "numpy_type": "int64",
                                    "metadata": None,
                                }
                            )
                        elif _ix_rpq.dtype.kind == "M":
                            _ix_dt = _ix_rpq.dtype
                            if HAS_PYARROW and isinstance(_ix_dt, pd.ArrowDtype):
                                raise ValueError("arrow timestamp index gate")
                            if isinstance(_ix_dt, pd.DatetimeTZDtype):
                                _unit_ix = _ix_dt.unit
                                _tz_ix = str(_ix_dt.tz)
                            else:
                                _unit_ix = np.datetime_data(_ix_dt)[0]
                                _tz_ix = None
                            _ix_s = pd.Series(_ix_rpq)
                            _valid_ix = (~_ix_s.isna()).to_numpy(dtype=np.uint8)
                            _vals_ix = np.ascontiguousarray(
                                _ix_s.to_numpy(dtype=f"datetime64[{_unit_ix}]").view("int64")
                            )
                            if _unit_ix == "s":
                                _vvalid_ix = _vals_ix[_valid_ix == 1]
                                _lim_ix = (2**63 - 1) // 1000
                                if len(_vvalid_ix) and (
                                    int(_vvalid_ix.min()) < -_lim_ix
                                    or int(_vvalid_ix.max()) > _lim_ix
                                ):
                                    raise ValueError("s-unit index overflow gate")
                                _vals_ix = _vals_ix * 1000
                            _vals_ix = np.where(_valid_ix == 1, _vals_ix, 0).astype(
                                np.int64, copy=False
                            )
                            _aux_ix = {"ms": 1, "s": 1, "us": 2, "ns": 3}[
                                _unit_ix
                            ] | (
                                (1 << 8) if _tz_ix is not None else 0
                            )
                            _names_rpq.append(_phys_rpq)
                            _kinds_rpq.append(7)
                            _datas_rpq.append(_vals_ix.tobytes())
                            _offs_rpq.append(b"")
                            _valids_rpq.append(np.ascontiguousarray(_valid_ix))
                            _auxs_rpq.append(int(_aux_ix))
                            _codes_list_rpq.append(b"")
                            _meta_cols_rpq.append(
                                {
                                    "name": _ix_rpq.name,
                                    "field_name": _phys_rpq,
                                    "pandas_type": "datetimetz"
                                    if _tz_ix is not None
                                    else "datetime",
                                    "numpy_type": "datetime64[ns]"
                                    if _tz_ix is not None
                                    else f"datetime64[{_unit_ix}]",
                                    "metadata": {"timezone": _tz_ix}
                                    if _tz_ix is not None
                                    else None,
                                }
                            )
                        elif isinstance(_ix_rpq.dtype, pd.PeriodDtype):
                            _freq_ix_rpq = _ix_rpq.freq.freqstr
                            if _freq_ix_rpq.startswith("QE-"):
                                _freq_ix_rpq = "Q-" + _freq_ix_rpq[3:]
                            elif _freq_ix_rpq.startswith("YE-"):
                                _freq_ix_rpq = "Y-" + _freq_ix_rpq[3:]
                            elif _freq_ix_rpq == "ME":
                                _freq_ix_rpq = "M"
                            elif _freq_ix_rpq.startswith(("QS", "YS")):
                                raise ValueError("period anchor index gate")
                            _ix_s = pd.Series(_ix_rpq)
                            _valid_ix = (~_ix_s.isna()).to_numpy(dtype=np.uint8)
                            _vals_ix = np.where(
                                _valid_ix == 1, _ix_rpq.asi8, 0
                            ).astype(np.int64, copy=False)
                            _names_rpq.append(_phys_rpq)
                            _kinds_rpq.append(1)
                            _datas_rpq.append(_vals_ix.tobytes())
                            _offs_rpq.append(b"")
                            _valids_rpq.append(np.ascontiguousarray(_valid_ix))
                            _auxs_rpq.append(0)
                            _codes_list_rpq.append(b"")
                            _meta_cols_rpq.append(
                                {
                                    "name": _ix_rpq.name,
                                    "field_name": _phys_rpq,
                                    "pandas_type": "object",
                                    "numpy_type": f"period[{_freq_ix_rpq}]",
                                    "metadata": None,
                                }
                            )
                        elif _ix_rpq.dtype.kind == "m":
                            _unit_ix = np.datetime_data(_ix_rpq.dtype)[0]
                            _ix_s = pd.Series(_ix_rpq)
                            _valid_ix = (~_ix_s.isna()).to_numpy(dtype=np.uint8)
                            _vals_ix = np.ascontiguousarray(
                                _ix_s.to_numpy(dtype=f"timedelta64[{_unit_ix}]").view("int64")
                            )
                            _vals_ix = np.where(_valid_ix == 1, _vals_ix, 0).astype(np.int64, copy=False)
                            _names_rpq.append(_phys_rpq)
                            _kinds_rpq.append(11)
                            _datas_rpq.append(_vals_ix.tobytes())
                            _offs_rpq.append(b"")
                            _valids_rpq.append(np.ascontiguousarray(_valid_ix))
                            _auxs_rpq.append(0)
                            _codes_list_rpq.append(b"")
                            _meta_cols_rpq.append(
                                {
                                    "name": _ix_rpq.name,
                                    "field_name": _phys_rpq,
                                    "pandas_type": "object",
                                    "numpy_type": f"timedelta64[{_unit_ix}]",
                                    "metadata": None,
                                }
                            )
                        elif _is_date_ix_rpq:
                            _epoch_ix = _date_cls_ix(1970, 1, 1)
                            _ix_s = pd.Series(_ix_rpq)
                            _valid_ix = (~_ix_s.isna()).to_numpy(dtype=np.uint8)
                            _buf_date_ix = bytearray()
                            for _v, _ok in zip(_ix_vals_rpq, _valid_ix):
                                if not _ok:
                                    _buf_date_ix += b"\x00" * 4
                                else:
                                    _buf_date_ix += (_v - _epoch_ix).days.to_bytes(4, "little", signed=True)
                            _names_rpq.append(_phys_rpq)
                            _kinds_rpq.append(10)
                            _datas_rpq.append(bytes(_buf_date_ix))
                            _offs_rpq.append(b"")
                            _valids_rpq.append(np.ascontiguousarray(_valid_ix))
                            _auxs_rpq.append(0)
                            _codes_list_rpq.append(b"")
                            _meta_cols_rpq.append(
                                {
                                    "name": _ix_rpq.name,
                                    "field_name": _phys_rpq,
                                    "pandas_type": "date",
                                    "numpy_type": "object",
                                    "metadata": None,
                                }
                            )
                        elif _ix_rpq.dtype.kind == "O" or _is_arrow_string_dtype(
                            _ix_rpq.dtype
                        ):
                            _ix_s = pd.Series(_ix_rpq)
                            if _is_arrow_string_dtype(_ix_rpq.dtype):
                                _o_rpq, _d_rpq, _v_rpq, _hv_rpq, _vo_rpq = (
                                    _arrow_string_buffers(_ix_s)
                                )
                            else:
                                _chunked_ix = pa.chunked_array(
                                    [pa.array(_ix_rpq.tolist())]
                                )
                                if not (
                                    pa.types.is_string(_chunked_ix.type)
                                    or pa.types.is_large_string(_chunked_ix.type)
                                ):
                                    raise ValueError("non-string index gate")
                                from pandas.core.arrays.arrow.array import (
                                    ArrowExtensionArray as _AEA_ix,
                                )

                                _o_rpq, _d_rpq, _v_rpq, _hv_rpq, _vo_rpq = (
                                    _arrow_string_buffers(
                                        pd.Series(_AEA_ix(_chunked_ix))
                                    )
                                )
                            _offs64_ix = np.ascontiguousarray(_o_rpq, dtype=np.int64)
                            _base_ix = int(_offs64_ix[0]) if len(_offs64_ix) else 0
                            _names_rpq.append(_phys_rpq)
                            _kinds_rpq.append(3)
                            _datas_rpq.append(
                                bytes(np.asarray(_d_rpq, dtype=np.uint8)[_base_ix:])
                            )
                            _offs_rpq.append((_offs64_ix - _base_ix).tobytes())
                            _valids_rpq.append(
                                np.ascontiguousarray(
                                    (~_ix_s.isna()).to_numpy(dtype=np.uint8)
                                )
                            )
                            _auxs_rpq.append(0)
                            _codes_list_rpq.append(b"")
                            _meta_cols_rpq.append(
                                {
                                    "name": _ix_rpq.name,
                                    "field_name": _phys_rpq,
                                    "pandas_type": "unicode",
                                    "numpy_type": "object",
                                    "metadata": None,
                                }
                            )
                        else:
                            raise ValueError("index dtype outside rust parquet gate")
                        if not _virtual_range_rpq:
                            _index_columns_rpq.append(_phys_rpq)
                import json as _json_rpq

                _codec_rpq = {
                    None: 0,
                    "uncompressed": 0,
                    "UNCOMPRESSED": 0,
                    "gzip": 2,
                    "GZIP": 2,
                    "snappy": 1,
                    "SNAPPY": 1,
                    "zstd": 6,
                    "ZSTD": 6,
                    "brotli": 4,
                    "BROTLI": 4,
                    "lz4": 7,
                    "LZ4": 7,
                }[_compression]
                _col_indexes_rpq = (
                    [
                        {
                            "name": None,
                            "field_name": None,
                            "pandas_type": "unicode",
                            "numpy_type": "object",
                            "metadata": {"encoding": "UTF-8"},
                        }
                    ]
                    if _index_columns_rpq
                    else []
                )
                _pmeta_rpq = _json_rpq.dumps(
                    {
                        "index_columns": _index_columns_rpq,
                        "column_indexes": _col_indexes_rpq,
                        "columns": _meta_cols_rpq,
                        "creator": {
                            "library": "hybrid-frame-rust",
                            "version": "0.4.0",
                        },
                        "pandas_version": pd.__version__,
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                _arrow_schema_rpq = b""
                if (
                    any(
                        isinstance(
                            _dt2,
                            (
                                pd.ArrowDtype,
                                pd.StringDtype,
                                pd.DatetimeTZDtype,
                                pd.PeriodDtype,
                            ),
                        )
                        or _dt2.kind == "m"
                        or isinstance(
                        _df.index.dtype, (pd.DatetimeTZDtype, pd.PeriodDtype)
                    )
                        for _dt2 in _df.dtypes
                    )
                    or 12 in _kinds_rpq
                    or _struct_spans_rpq
                    or _is_date_ix_rpq
                    or _df.index.dtype.kind == "m"
                ):
                    import base64 as _b64_rpq
                    _tbl_rpq = pa.Table.from_pandas(
                        _df,
                        preserve_index=(
                            _index_opt is not False
                            and not isinstance(_df.index, pd.RangeIndex)
                        ),
                    )
                    _arrow_schema_rpq = _b64_rpq.b64encode(
                        _tbl_rpq.schema.serialize()
                    )
                _top_kinds_rpq = []
                _groups_rpq = []
                _leaf_names_rpq = []
                _leaf_cursor_rpq = 0
                for _ti_rpq, _tn_rpq in enumerate(_names_rpq):
                    if _ti_rpq in _struct_spans_rpq:
                        _top_kinds_rpq.append(13)
                        _groups_rpq.append(len(_struct_spans_rpq[_ti_rpq]))
                        _leaf_names_rpq.extend(_struct_spans_rpq[_ti_rpq])
                        _leaf_cursor_rpq += len(_struct_spans_rpq[_ti_rpq])
                    else:
                        _top_kinds_rpq.append(
                            int(_kinds_rpq[_leaf_cursor_rpq])
                        )
                        _groups_rpq.append(1)
                        _leaf_names_rpq.append(_tn_rpq)
                        _leaf_cursor_rpq += 1
                _core.write_parquet_rust(
                    str(path),
                    _names_rpq,
                    _kinds_rpq,
                    _datas_rpq,
                    _offs_rpq,
                    _valids_rpq,
                    int(len(_df)),
                    int(_codec_rpq),
                    _auxs_rpq,
                    _codes_list_rpq,
                    _top_kinds_rpq,
                    _groups_rpq,
                    _leaf_names_rpq,
                    _arrow_schema_rpq,
                    _pmeta_rpq,
                )
                return True
            except Exception:
                pass  # fall through to the pyarrow writer
        if (
            not _is_fastparquet
            and _partition_cols is not None
            and _index_opt is False
            and _compression
            in (None, "uncompressed", "UNCOMPRESSED", "gzip", "GZIP", "snappy", "SNAPPY", "zstd", "ZSTD", "brotli", "BROTLI", "lz4", "LZ4")
            and not _df.attrs
            and len(_df) > 0
            and isinstance(path, (str, os.PathLike))
            and not (
                set(kwargs) - {"engine", "compression", "index", "partition_cols"}
            )
            and all(_c in _df.columns for _c in _partition_cols)
        ):
            # Hive-partitioned write: one Rust-written file per
            # partition directory (partition columns excluded from
            # the files, encoded in the path like pyarrow).
            _made_dirs_ppq = []
            try:
                import urllib.parse as _urlparse_ppq
                from datetime import date as _date_cls_ppq
                from datetime import datetime as _datetime_cls_ppq

                def _hive_val_ppq(_v):
                    try:
                        _isna = _v is None or bool(pd.isna(_v))
                    except (TypeError, ValueError):
                        _isna = False
                    if _isna:
                        return "__HIVE_DEFAULT_PARTITION__"
                    if isinstance(_v, (bool, np.bool_)):
                        return "true" if _v else "false"
                    if isinstance(_v, _datetime_cls_ppq):
                        raise ValueError("datetime partition gate")
                    if isinstance(_v, _date_cls_ppq):
                        return _v.isoformat()
                    if isinstance(_v, (int, np.integer)):
                        return str(int(_v))
                    if isinstance(_v, str):
                        return _urlparse_ppq.quote(_v, safe="._-")
                    raise ValueError("partition value gate")

                for _pc in _partition_cols:
                    _pdt = _df[_pc].dtype
                    if _pdt.kind == "f" or (
                        HAS_PYARROW and isinstance(_pdt, pd.ArrowDtype)
                    ):
                        raise ValueError("partition dtype gate")
                _base_ppq = Path(path)
                _base_ppq.mkdir(parents=True, exist_ok=True)
                _sub_kw_ppq = {
                    _k: _v for _k, _v in kwargs.items() if _k != "partition_cols"
                }
                _grouped_ppq = _df.groupby(
                    _partition_cols, dropna=False, sort=True
                )
                for _key_ppq, _grp_ppq in _grouped_ppq:
                    _keys_ppq = (
                        _key_ppq if isinstance(_key_ppq, tuple) else (_key_ppq,)
                    )
                    _rel_ppq = [
                        f"{_col}={_hive_val_ppq(_val)}"
                        for _col, _val in zip(_partition_cols, _keys_ppq)
                    ]
                    _dest_dir_ppq = _base_ppq.joinpath(*_rel_ppq)
                    _dest_dir_ppq.mkdir(parents=True, exist_ok=True)
                    _made_dirs_ppq.append(_dest_dir_ppq)
                    _sub_hf_ppq = HybridFrame.from_pandas(
                        _grp_ppq.drop(columns=_partition_cols), copy=False
                    )
                    if not _sub_hf_ppq._try_native_to_parquet(
                        _dest_dir_ppq / "part-0.parquet", dict(_sub_kw_ppq)
                    ):
                        raise ValueError("partition rust write failed")
                return True
            except Exception:
                import shutil as _shutil_ppq

                for _d_ppq in _made_dirs_ppq:
                    _shutil_ppq.rmtree(_d_ppq, ignore_errors=True)
                # fall through to the pyarrow dataset writer
        _write_kw = {
            _k: _v
            for _k, _v in kwargs.items()
            if _k not in ("engine", "compression", "index", "partition_cols", "storage_options")
        }
        try:
            import pyarrow.parquet as _pq

            _fpk = {}
            if "schema" in _write_kw:
                _fpk["schema"] = _write_kw.pop("schema")
            _table = pa.Table.from_pandas(
                _df,
                preserve_index=(None if _index_opt is None else bool(_index_opt)),
                **_fpk,
            )
            if _is_fastparquet:
                for _f in _table.schema:
                    _ty = _f.type
                    if (
                        pa.types.is_date(_ty)
                        or pa.types.is_time(_ty)
                        or pa.types.is_decimal(_ty)
                        or pa.types.is_duration(_ty)
                        or pa.types.is_list(_ty)
                        or pa.types.is_large_list(_ty)
                        or pa.types.is_struct(_ty)
                        or pa.types.is_map(_ty)
                        or pa.types.is_dictionary(_ty)
                        or (
                            pa.types.is_timestamp(_ty)
                            and _ty.tz is not None
                            and _ty.unit != "ns"
                        )
                    ):
                        return False
            if _df.attrs:
                import json as _json_pq

                _merged = {
                    **(_table.schema.metadata or {}),
                    "PANDAS_ATTRS": _json_pq.dumps(_df.attrs),
                }
                _table = _table.replace_schema_metadata(_merged)
            if _partition_cols is not None:
                _pq.write_to_dataset(
                    _table,
                    path,
                    compression=_compression,
                    partition_cols=_partition_cols,
                    **_write_kw,
                )
            else:
                _pq.write_table(
                    _table,
                    path,
                    compression=_compression,
                    **_write_kw,
                )
            return True
        except Exception:
            return False
    def first_valid_index(self):
        _handled, _val = self._try_native_valid_index(True)
        if _handled:
            return _val
        return self.to_pandas(copy=False).first_valid_index()

    def last_valid_index(self):
        _handled, _val = self._try_native_valid_index(False)
        if _handled:
            return _val
        return self.to_pandas(copy=False).last_valid_index()

    # -- metadata / sparse / flags --
    @property
    def attrs(self) -> Dict[str, Any]:
        if not hasattr(self, "_attrs"):
            self._attrs = {}
        return self._attrs

    @attrs.setter
    def attrs(self, value):
        if not isinstance(value, dict):
            raise HybridFrameError("attrs must be a dict")
        self._attrs = value

    @property
    def sparse(self):
        from pandas.core.arrays.sparse.accessor import (
            SparseFrameAccessor as _SparseFrame,
        )

        return _SparseFrame(self.to_pandas(copy=False))

    @property
    def flags(self):
        return self.to_pandas(copy=False)._flags

    @property
    def style(self):
        from pandas.io.formats.style import Styler as _Styler

        return _Styler(self.to_pandas(copy=False))

    def info(self, **kwargs) -> None:
        """Print summary info (pandas DataFrame.info semantics)."""
        if self._try_native_info(kwargs):
            return None
        return self.to_pandas(copy=False).info(**kwargs)

    # -- plotting / extra IO (delegate to pandas; optional deps) --
    def hist(self, **kwargs):
        _native = self._try_native_hist(kwargs)
        if _native is not None:
            return _native
        return self.to_pandas(copy=False).hist(**kwargs)

    def _plot_impl(self, *args, **kwargs):
        _native = self._try_native_plot(args, kwargs)
        if _native is not None:
            return _native
        return self.to_pandas(copy=False).plot(*args, **kwargs)

    plot = _PlotDescriptor()

    def boxplot(self, **kwargs):
        _native = self._try_native_boxplot(kwargs)
        if _native is not None:
            return _native
        return self.to_pandas(copy=False).boxplot(**kwargs)

    def to_pickle(self, path, **kwargs) -> None:
        if self._try_native_to_pickle(path, kwargs):
            return None
        return self.to_pandas(copy=False).to_pickle(path, **kwargs)

    def _try_native_to_excel(self, buf, kwargs):
        """Rust Excel writer (format_excel kernel) for the pandas
        to_excel openpyxl subset: single worksheet, default
        formatting, MI merges, freeze panes. Returns (handled,
        result); result is None after writing the file (to_excel
        never returns a string). Anything outside the subset
        delegates to pandas. Parity is cell-level read-back via
        openpyxl (xlsx containers carry timestamps)."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return False, None
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return False, None
        if set(kwargs) - {
            "sheet_name", "startrow", "startcol", "transformer",
            "columns", "index", "index_label", "mode", "engine", "header",
            "merge_cells", "inf_rep", "freeze_panes", "storage_options",
            "engine_kwargs", "float_format", "na_rep",
        }:
            return False, None
        import os as _os
        from pathlib import Path as _Path

        if not isinstance(buf, (str, _Path, _os.PathLike)):
            return False, None
        if kwargs.get("transformer", None) is not None:
            return False, None
        if kwargs.get("storage_options", None) is not None:
            return False, None
        _ek = kwargs.get("engine_kwargs", None)
        if _ek:
            return False, None
        _engine = kwargs.get("engine", None)
        if _engine not in (None, "openpyxl"):
            return False, None
        import importlib.util as _ilu

        if _ilu.find_spec("openpyxl") is None:
            return False, None
        if kwargs.get("mode", "w") != "w":
            return False, None
        _sheet_name = kwargs.get("sheet_name", "Sheet1")
        if (
            not isinstance(_sheet_name, str)
            or not (1 <= len(_sheet_name) <= 31)
            or any(c in "[]:*?/\\" for c in _sheet_name)
            or any(ord(c) < 0x20 for c in _sheet_name)
        ):
            return False, None
        _startrow = kwargs.get("startrow", 0)
        _startcol = kwargs.get("startcol", 0)
        for _sv in (_startrow, _startcol):
            if isinstance(_sv, (bool, np.bool_)) or not isinstance(
                _sv, (int, np.integer)
            ):
                return False, None
            if int(_sv) < 0:
                return False, None
        _startrow = int(_startrow)
        _startcol = int(_startcol)
        _index_param = kwargs.get("index", True)
        if _index_param is not None and not isinstance(
            _index_param, (bool, np.bool_)
        ):
            return False, None
        _show_index = bool(_index_param)
        _merge_cells = kwargs.get("merge_cells", True)
        if not isinstance(_merge_cells, (bool, np.bool_)):
            return False, None
        _merge_cells = bool(_merge_cells)
        _inf_rep = kwargs.get("inf_rep", "inf")
        if not isinstance(_inf_rep, str):
            return False, None
        _na_rep = kwargs.get("na_rep", "")
        if not isinstance(_na_rep, str):
            return False, None
        _ff = kwargs.get("float_format", None)
        _ff_str = _ff if isinstance(_ff, str) else None
        if _ff is not None and _ff_str is None:
            return False, None
        _freeze = kwargs.get("freeze_panes", None)
        if _freeze is not None:
            if (
                not isinstance(_freeze, (tuple, list))
                or len(_freeze) != 2
                or not all(isinstance(x, int) for x in _freeze)
            ):
                return False, None
            _freeze = (int(_freeze[0]), int(_freeze[1]))
        _df = self._df
        _n = len(_df)
        if _n > 2**20 or len(_df.columns) > 2**14:
            return False, None
        _columns_param = kwargs.get("columns", None)
        if _columns_param is None:
            _sel_positions = list(range(len(_df.columns)))
        else:
            if isinstance(_columns_param, (str, bytes)):
                return False, None
            try:
                _sel_list = list(_columns_param)
            except Exception:
                return False, None
            _sel_positions = []
            for _lab in _sel_list:
                try:
                    _loc = _df.columns.get_loc(_lab)
                except Exception:
                    return False, None
                if not isinstance(_loc, (int, np.integer)) or isinstance(
                    _loc, (bool, np.bool_)
                ):
                    return False, None
                _sel_positions.append(int(_loc))
        _nsel = len(_sel_positions)
        _sel_columns = _df.columns[_sel_positions]
        _is_mi_cols = isinstance(_sel_columns, pd.MultiIndex)
        _is_mi_index = isinstance(_df.index, pd.MultiIndex)
        _header_param = kwargs.get("header", True)
        _has_aliases = isinstance(_header_param, (list, tuple, np.ndarray, pd.Index))
        if _has_aliases and len(_header_param) != _nsel:
            return False, None
        _header_on = bool(_has_aliases or _header_param)
        if _is_mi_cols and not _show_index:
            return False, None
        from pandas._libs import lib as _pdlib_xl

        def _isna_scalar(_x):
            try:
                _r = pd.isna(_x)
            except Exception:
                return False
            return _r is True or (isinstance(_r, np.bool_) and bool(_r))

        def _excel_token(_x):
            # _format_value + _value_with_fmt combined; returns
            # (typechar, text). Raises TypeError to delegate.
            if _isna_scalar(_x):
                return ("s", _na_rep) if _na_rep != "" else ("e", "")
            if getattr(_x, "tzinfo", None) is not None:
                raise TypeError("tz-aware delegates")
            if _pdlib_xl.is_float(_x):
                _fv = float(_x)
                if np.isinf(_fv):
                    return ("s", _inf_rep if _fv > 0 else "-" + _inf_rep)
                if _ff_str is not None:
                    return ("n", repr(float(_ff_str % _fv)))
                return ("n", repr(_fv))
            if _pdlib_xl.is_complex(_x):
                return ("s", str(_x))
            if _pdlib_xl.is_integer(_x):
                return ("n", str(int(_x)))
            if isinstance(_x, (bool, np.bool_)):
                return ("b", "1" if _x else "0")
            import datetime as _dtmod

            if isinstance(_x, _dtmod.datetime):
                from openpyxl.utils.datetime import to_excel as _oxl_ts

                return ("d", repr(_oxl_ts(_x)))
            if isinstance(_x, _dtmod.date):
                from openpyxl.utils.datetime import to_excel as _oxl_ts

                return ("a", repr(_oxl_ts(_dtmod.datetime(_x.year, _x.month, _x.day))))
            if isinstance(_x, _dtmod.timedelta):
                return ("t", repr(_x.total_seconds() / 86400))
            _t = str(_x)
            if any((ord(c) < 0x20 and c not in "\t\n\r") for c in _t):
                raise TypeError("control char delegates")
            return ("s", _t)

        _col_kinds = []
        _num_arrays = []
        _num_validity = []
        _num_has = []
        _num_voffs = []
        _str_offs = []
        _str_datas = []
        _str_vals = []
        _str_has = []
        _str_voffs = []
        _box_tokens = []
        _tok2code = {}
        _empty_u8 = np.empty(0, dtype=np.uint8)

        def _push_num(_arr, _val=None):
            _num_arrays.append(np.ascontiguousarray(_arr))
            if _val is None:
                _num_validity.append(_empty_u8)
                _num_has.append(False)
                _num_voffs.append(0)
            else:
                _num_validity.append(np.ascontiguousarray(_val[0]))
                _num_has.append(bool(_val[1]))
                _num_voffs.append(int(_val[2]))

        def _arrow_validity2(_s):
            try:
                _ch = _s.array.__arrow_array__().combine_chunks()
                _bufs = _ch.buffers()
                if _bufs[0] is None:
                    return (_empty_u8, False, 0)
                return (
                    np.frombuffer(_bufs[0], dtype=np.uint8),
                    True,
                    int(_ch.offset),
                )
            except Exception:
                return None

        def _arrow_data2(_s, _npdt):
            try:
                _ch = _s.array.__arrow_array__().combine_chunks()
                _bufs = _ch.buffers()
                if _bufs[1] is None:
                    return None
                _off = int(_ch.offset)
                return np.frombuffer(_bufs[1], dtype=_npdt)[_off : _off + len(_ch)]
            except Exception:
                return None

        def _append_boxed_xl(_vals):
            try:
                _codes = np.empty(len(_vals), dtype=np.int64)
                _local = {}
                for _i, _x in enumerate(_vals):
                    if isinstance(_x, (list, tuple, np.ndarray)):
                        return False
                    if _isna_scalar(_x):
                        _k = (99,)
                    elif isinstance(_x, (bytes, bytearray)):
                        _k = (4, type(_x), bytes(_x))
                    else:
                        _k = (4, type(_x), _x)
                    _tok = _local.get(_k)
                    if _tok is None:
                        _tc, _txt = _excel_token(_x)
                        _tok = f"{_tc}{_txt}"
                        _local[_k] = _tok
                    _g = _tok2code.get(_tok)
                    if _g is None:
                        _g = len(_box_tokens)
                        _tok2code[_tok] = _g
                        _box_tokens.append(_tok)
                    _codes[_i] = _g
                _push_num(_codes)
                _col_kinds.append(7)
                return True
            except Exception:
                return False

        def _str_buffers_ok(_s):
            try:
                _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_s)
                _arr = np.frombuffer(bytes(_d), dtype=np.uint8)
                if bool(
                    ((_arr < 0x20) & (_arr != 9) & (_arr != 10) & (_arr != 13)).any()
                ):
                    return None
                return (_o, _d, _v2, _hv, _vo)
            except Exception:
                return None

        def _append_xl_series(_s):
            _dt = _s.dtype
            try:
                if isinstance(_dt, pd.CategoricalDtype):
                    _internal = _s.array._internal_get_values()
                    if isinstance(_internal, pd.MultiIndex):
                        return False
                    return _append_xl_series(pd.Series(_internal))
                if isinstance(_dt, pd.DatetimeTZDtype):
                    return False
                if HAS_PYARROW and isinstance(_dt, pd.ArrowDtype):
                    _t = _dt.pyarrow_dtype
                    _chunked = _s.array.__arrow_array__()
                    if pa.types.is_string(_t) or pa.types.is_large_string(_t):
                        if _chunked.null_count:
                            return _append_boxed_xl(
                                list(np.asarray(_s.array, dtype=object))
                            )
                        _sb = _str_buffers_ok(_s)
                        if _sb is None:
                            return False
                        _o, _d, _v2, _hv, _vo = _sb
                        _str_offs.append(np.ascontiguousarray(_o))
                        _str_datas.append(np.ascontiguousarray(_d))
                        _str_vals.append(np.ascontiguousarray(_v2))
                        _str_has.append(bool(_hv))
                        _str_voffs.append(int(_vo))
                        _col_kinds.append(3)
                        return True
                    if pa.types.is_boolean(_t):
                        if _chunked.null_count:
                            return _append_boxed_xl(
                                list(np.asarray(_s.array, dtype=object))
                            )
                        _ch = _chunked.combine_chunks()
                        _packed = np.frombuffer(_ch.buffers()[1], dtype=np.uint8)
                        _data = np.unpackbits(_packed, bitorder="little")[
                            _ch.offset : _ch.offset + len(_ch)
                        ].astype(np.uint8)
                        _push_num(_data)
                        _col_kinds.append(2)
                        return True
                    if pa.types.is_timestamp(_t):
                        if _t.tz is not None:
                            return False
                        _arr = _s.to_numpy(dtype="datetime64[ns]", copy=False)
                        if getattr(_arr.dtype, "kind", None) != "M":
                            return False
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _col_kinds.append(4)
                        return True
                    if pa.types.is_duration(_t):
                        _arr = _s.to_numpy(dtype="timedelta64[ns]", copy=False)
                        if getattr(_arr.dtype, "kind", None) != "m":
                            return False
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _col_kinds.append(5)
                        return True
                    if pa.types.is_date32(_t):
                        _val = _arrow_validity2(_s)
                        if _val is None:
                            return False
                        _data = _arrow_data2(_s, np.dtype("int32"))
                        if _data is None:
                            return False
                        if _val[1]:
                            _bits = np.unpackbits(_val[0])[
                                _val[2] : _val[2] + len(_s)
                            ].astype(bool)
                            _validv = _data[_bits]
                        else:
                            _validv = _data
                        if len(_validv) and (
                            int(_validv.min()) < -719162
                            or int(_validv.max()) > 2932896
                        ):
                            return False
                        _push_num(_data, _val)
                        _col_kinds.append(8)
                        return True
                    _npdt = _ARROW_NUMPY_DTYPE.get(str(_t))
                    if _npdt is None:
                        return False
                    if _chunked.null_count or _ff_str is not None:
                        return _append_boxed_xl(
                            list(np.asarray(_s.array, dtype=object))
                        )
                    _data = _arrow_data2(_s, _npdt)
                    if _data is None:
                        return False
                    _push_num(_data)
                    _col_kinds.append(0 if _npdt.kind == "f" else 1)
                    return True
                if isinstance(_dt, pd.StringDtype):
                    if _dt.storage == "pyarrow":
                        if bool(_s.isna().any()):
                            return _append_boxed_xl(
                                list(np.asarray(_s.array, dtype=object))
                            )
                        _sb = _str_buffers_ok(_s)
                        if _sb is None:
                            return False
                        _o, _d, _v2, _hv, _vo = _sb
                        _str_offs.append(np.ascontiguousarray(_o))
                        _str_datas.append(np.ascontiguousarray(_d))
                        _str_vals.append(np.ascontiguousarray(_v2))
                        _str_has.append(bool(_hv))
                        _str_voffs.append(int(_vo))
                        _col_kinds.append(3)
                        return True
                    return _append_boxed_xl(
                        list(np.asarray(_s.array, dtype=object))
                    )
                from pandas.core.dtypes.dtypes import BaseMaskedDtype as _MaskedDtXL

                if isinstance(_dt, _MaskedDtXL):
                    if bool(_s.isna().any()):
                        return _append_boxed_xl(
                            list(np.asarray(_s.array, dtype=object))
                        )
                    if _dt.kind in "iu":
                        _push_num(_s.to_numpy(dtype=np.int64, copy=False))
                        _col_kinds.append(1)
                        return True
                    if _dt.kind == "f" and _dt.itemsize == 8 and _ff_str is None:
                        _push_num(_s.to_numpy(dtype=np.float64, copy=False))
                        _col_kinds.append(0)
                        return True
                    if _dt.kind == "b":
                        _push_num(_s.to_numpy(dtype=np.uint8, copy=False))
                        _col_kinds.append(2)
                        return True
                    return _append_boxed_xl(
                        list(np.asarray(_s.array, dtype=object))
                    )
                if isinstance(_dt, np.dtype):
                    if _dt.kind in "iu":
                        _push_num(_s.to_numpy(copy=False))
                        _col_kinds.append(1)
                        return True
                    if _dt.kind == "f" and _dt.itemsize == 8 and _ff_str is None:
                        _push_num(_s.to_numpy(copy=False))
                        _col_kinds.append(0)
                        return True
                    if _dt.kind == "b":
                        _push_num(_s.to_numpy(dtype=np.uint8, copy=False))
                        _col_kinds.append(2)
                        return True
                    if _dt.kind == "M":
                        _arr = _s.to_numpy(dtype="datetime64[ns]", copy=False)
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _col_kinds.append(4)
                        return True
                    if _dt.kind == "m":
                        _arr = _s.to_numpy(dtype="timedelta64[ns]", copy=False)
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _col_kinds.append(5)
                        return True
                    return _append_boxed_xl(list(_s))
                return _append_boxed_xl(list(np.asarray(_s.array, dtype=object)))
            except Exception:
                return False

        _data_spec_pos = []
        for _pos in _sel_positions:
            _data_spec_pos.append(len(_col_kinds))
            if not _append_xl_series(_df.iloc[:, _pos]):
                return False, None
        _idx_spec_for_level = []
        _index_values_series = None
        if _show_index:
            if _is_mi_index:
                for _lvl in range(_df.index.nlevels):
                    _idx_spec_for_level.append(len(_col_kinds))
                    if not _append_xl_series(
                        pd.Series(_df.index.get_level_values(_lvl))
                    ):
                        return False, None
            else:
                _idx_spec_for_level.append(len(_col_kinds))
                _is_period = isinstance(_df.index, pd.PeriodIndex)
                _index_values_series = pd.Series(
                    _df.index.to_timestamp() if _is_period else _df.index
                )
                if not _append_xl_series(_index_values_series):
                    return False, None
        # ---- cell plan (mirrors ExcelFormatter._format_*) ----
        try:
            from pandas.io.formats.format import get_level_lengths as _gll_xl
            from pandas.io.formats.printing import pprint_thing as _ppt_xl

            _cells = []

            def _lit(_val):
                _tc, _txt = _excel_token(_val)
                return f"{_tc}{_txt}"

            def _add_cell(_row, _col, _spec, _drow, _litstr, _style, _merge=None):
                _cells.append(
                    (
                        int(_row) + _startrow + 1,
                        int(_col) + _startcol + 1,
                        int(_spec),
                        int(_drow),
                        _litstr,
                        int(_style),
                        int(_merge[0]) + _startrow + 1 if _merge else -1,
                        int(_merge[1]) + _startcol + 1 if _merge else -1,
                    )
                )

            _rowcounter = 0
            if _is_mi_cols:
                if _header_on:
                    _level_strs = _sel_columns._format_multi(
                        sparsify=_merge_cells, include_names=False
                    )
                    _level_lengths = _gll_xl(_level_strs)
                    _coloffset = (
                        len(_df.index[0]) - 1 if _is_mi_index else 0
                    )
                    if _merge_cells:
                        for _lnum, _nm in enumerate(_sel_columns.names):
                            _add_cell(_lnum, _coloffset, -1, -1, _lit(_nm), 1)
                        for _lnum, (_spans, _levels, _codes) in enumerate(
                            zip(_level_lengths, _sel_columns.levels, _sel_columns.codes)
                        ):
                            _values = _levels.take(_codes)
                            for _i, _span in _spans.items():
                                _merge = (
                                    (_lnum, _coloffset + _i + _span)
                                    if _span > 1
                                    else None
                                )
                                _add_cell(
                                    _lnum,
                                    _coloffset + _i + 1,
                                    -1,
                                    -1,
                                    _lit(_values[_i]),
                                    1,
                                    _merge,
                                )
                        _rowcounter = _lnum
                    else:
                        for _i, _vals in enumerate(zip(*_level_strs)):
                            _add_cell(
                                0,
                                _coloffset + _i + 1,
                                -1,
                                -1,
                                _lit(".".join(map(_ppt_xl, _vals))),
                                1,
                            )
                        _rowcounter = 0
            elif _header_on:
                _coloffset = len(_df.index.names) if _show_index else 0
                _labels = (
                    list(_header_param)
                    if _has_aliases
                    else [_df.columns[_p] for _p in _sel_positions]
                )
                for _ci, _lab in enumerate(_labels):
                    _add_cell(_rowcounter, _ci + _coloffset, -1, -1, _lit(_lab), 1)
            # index names row (gen2)
            _names_row_vals = [
                x if x is not None else "" for x in _df.index.names
            ] + [""] * _nsel
            if _names_row_vals and all(x != "" for x in _names_row_vals):
                for _ci, _v in enumerate(_names_row_vals):
                    _add_cell(_rowcounter, _ci, -1, -1, _lit(_v), 1)
                _rowcounter += 1
            if _header_on:
                _rowcounter += 1
            if _is_mi_index:
                _il = kwargs.get("index_label", None)
                if _il and isinstance(_il, (list, tuple, np.ndarray, pd.Index)):
                    _index_labels = list(_il)
                else:
                    _index_labels = list(_df.index.names)
                if _is_mi_cols and _merge_cells:
                    _rowcounter += 1
                if _show_index and any(
                    x is not None for x in _index_labels
                ) and _header_param is not False:
                    for _cidx, _nm in enumerate(_index_labels):
                        _add_cell(_rowcounter - 1, _cidx, -1, -1, _lit(_nm), 1)
                _coloffset_body = 0
                if _show_index:
                    if _merge_cells:
                        _level_strs_i = _df.index._format_multi(
                            sparsify=True, include_names=False
                        )
                        _level_lengths_i = _gll_xl(_level_strs_i)
                        for _lvl, (_spans, _levels, _codes) in enumerate(
                            zip(_level_lengths_i, _df.index.levels, _df.index.codes)
                        ):
                            _values = _levels.take(
                                _codes,
                                allow_fill=_levels._can_hold_na,
                                fill_value=_levels._na_value,
                            )
                            for _i, _span in _spans.items():
                                _merge = (
                                    (_rowcounter + _i + _span - 1, _coloffset_body)
                                    if _span > 1
                                    else None
                                )
                                _add_cell(
                                    _rowcounter + _i,
                                    _coloffset_body,
                                    _idx_spec_for_level[_lvl],
                                    _i,
                                    "",
                                    1,
                                    _merge,
                                )
                            _coloffset_body += 1
                    else:
                        for _lvl, _colvals in enumerate(zip(*_df.index)):
                            for _idx2, _v in enumerate(_colvals):
                                _add_cell(
                                    _rowcounter + _idx2,
                                    _coloffset_body,
                                    _idx_spec_for_level[_lvl],
                                    _idx2,
                                    "",
                                    1,
                                )
                            _coloffset_body += 1
            else:
                _coloffset_body = 0
                if _show_index:
                    _il = kwargs.get("index_label", None)
                    if _il and isinstance(_il, (list, tuple, np.ndarray, pd.Index)):
                        _index_label = list(_il)[0]
                    elif _il and isinstance(_il, str):
                        _index_label = _il
                    else:
                        _index_label = _df.index.names[0]
                    if _is_mi_cols:
                        _rowcounter += 1
                    if _index_label and _header_param is not False:
                        _add_cell(_rowcounter - 1, 0, -1, -1, _lit(_index_label), 1)
                    for _idx2 in range(_n):
                        _add_cell(
                            _rowcounter + _idx2,
                            0,
                            _idx_spec_for_level[0],
                            _idx2,
                            "",
                            1,
                        )
                    _coloffset_body = 1
            for _ci, _spec in enumerate(_data_spec_pos):
                _style = {4: 2, 5: 3, 8: 4}.get(_col_kinds[_spec], 0)
                for _i in range(_n):
                    _add_cell(
                        _rowcounter + _i,
                        _ci + _coloffset_body,
                        _spec,
                        _i,
                        "",
                        _style,
                    )
        except Exception:
            return False, None
        _freeze_row, _freeze_col = (_freeze if _freeze else (0, 0))
        try:
            _xl_bytes = _core.format_excel(
                _sheet_name,
                int(_freeze_row),
                int(_freeze_col),
                _cells,
                _col_kinds,
                _num_arrays,
                _num_validity,
                _num_has,
                _num_voffs,
                _str_offs,
                _str_datas,
                _str_vals,
                _str_has,
                _str_voffs,
                _box_tokens,
                _na_rep,
                int(_n),
            )
        except Exception:
            return False, None
        try:
            with open(buf, "wb") as _f:
                _f.write(_xl_bytes)
        except Exception:
            return False, None
        return True, None
    def to_excel(self, path_or_buf=None, **kwargs):
        _handled, _ret = self._try_native_to_excel(path_or_buf, kwargs)
        if _handled:
            return _ret
        return self.to_pandas(copy=False).to_excel(path_or_buf, **kwargs)

    def _try_native_to_html(self, buf, kwargs):
        """Rust HTML writer (format_html kernel) for the pandas
        to_html subset: single- and MultiIndex index/columns
        (sparsify/rowspan/colspan markup), categorical columns via
        their internal values, tz-aware datetimes (wall-clock +
        UTC-offset formatting); no formatters, notebook or
        render_links. Returns (handled, result); result
        is the HTML string when buf is None, else None after writing
        the file. Anything outside the subset delegates to pandas
        (which also reproduces pandas' own errors)."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return False, None
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return False, None
        if set(kwargs) - {
            "columns", "col_space", "header", "index", "na_rep",
            "formatters", "float_format", "sparsify", "index_names",
            "justify", "max_rows", "max_cols", "show_dimensions",
            "decimal", "bold_rows", "classes", "escape", "notebook",
            "border", "table_id", "render_links", "encoding",
        }:
            return False, None
        _formatters = kwargs.get("formatters", None)
        if kwargs.get("encoding", None) is not None:
            return False, None
        import os as _os
        from pathlib import Path as _Path

        if buf is not None and not isinstance(buf, (str, _Path, _os.PathLike)):
            return False, None
        _notebook = kwargs.get("notebook", False)
        if _notebook is not None and not isinstance(
            _notebook, (bool, np.bool_)
        ):
            return False, None
        _notebook = bool(_notebook)
        _render_links = kwargs.get("render_links", False)
        if _render_links is not None and not isinstance(
            _render_links, (bool, np.bool_)
        ):
            return False, None
        _render_links = bool(_render_links)
        _header = kwargs.get("header", True)
        if isinstance(_header, (list, tuple)):
            _header_truthy = len(_header) > 0
        elif isinstance(_header, (bool, np.bool_)):
            _header_truthy = bool(_header)
        else:
            return False, None
        for _flag, _deflt in (
            ("index", True), ("index_names", True),
            ("escape", True), ("bold_rows", True),
        ):
            _v = kwargs.get(_flag, _deflt)
            if not isinstance(_v, (bool, np.bool_)):
                return False, None
        _index_param = bool(kwargs.get("index", True))
        _index_names = bool(kwargs.get("index_names", True))
        _escape = bool(kwargs.get("escape", True))
        _bold_rows = bool(kwargs.get("bold_rows", True))
        _sparsify = kwargs.get("sparsify", None)
        if _sparsify is not None and not isinstance(_sparsify, (bool, np.bool_)):
            return False, None
        _na_rep = kwargs.get("na_rep", "NaN")
        if not isinstance(_na_rep, str):
            return False, None
        _decimal = kwargs.get("decimal", ".")
        if (
            not isinstance(_decimal, str)
            or len(_decimal) != 1
            or _decimal.isalnum()
            or _decimal in ("_", "\\")
            or ord(_decimal) < 32
        ):
            return False, None
        _justify_arg = kwargs.get("justify", None)
        if _justify_arg is not None and _justify_arg not in ("left", "center", "right"):
            return False, None
        _max_rows = kwargs.get("max_rows", None)
        _max_cols = kwargs.get("max_cols", None)
        for _mv in (_max_rows, _max_cols):
            if _mv is not None:
                if isinstance(_mv, (bool, np.bool_)) or not isinstance(
                    _mv, (int, np.integer)
                ):
                    return False, None
                if int(_mv) < 0:
                    return False, None
        _max_rows = None if _max_rows is None else int(_max_rows)
        _max_cols = None if _max_cols is None else int(_max_cols)
        _show_dims_param = kwargs.get("show_dimensions", False)
        if not isinstance(_show_dims_param, (bool, str, int, np.bool_, np.integer)):
            return False, None
        try:
            _digits = pd.get_option("display.precision")
            _chop = pd.get_option("display.chop_threshold")
            _justify_res = (
                _justify_arg
                if _justify_arg is not None
                else pd.get_option("display.colheader_justify")
            )
            _use_mathjax = pd.get_option("display.html.use_mathjax")
            _opt_ff = pd.get_option("display.float_format")
        except Exception:
            return False, None
        if isinstance(_digits, (bool, np.bool_)) or not isinstance(
            _digits, (int, np.integer)
        ):
            return False, None
        _digits = int(_digits)
        if _digits < 0 or _digits > 15:
            return False, None
        _chop_on = _chop is not None
        _chop_val = 0.0
        if _chop_on:
            if isinstance(_chop, (bool, np.bool_)) or not isinstance(
                _chop, (int, float, np.integer, np.floating)
            ):
                return False, None
            _chop_val = float(_chop)
            if not np.isfinite(_chop_val):
                return False, None
        if _justify_res is not None and not isinstance(_justify_res, str):
            return False, None
        _border = kwargs.get("border", None)
        try:
            if _border is None or _border is True:
                _border_res = pd.get_option("display.html.border")
                _border_text = None if _border_res is None else str(_border_res)
            elif not _border:
                _border_text = None
            else:
                _border_text = str(_border)
        except Exception:
            return False, None
        _classes_param = kwargs.get("classes", None)
        _class_parts = ["dataframe"]
        if not _use_mathjax:
            _class_parts.append("tex2jax_ignore")
        if _classes_param is not None:
            if isinstance(_classes_param, str):
                _class_parts.extend(_classes_param.split())
            elif isinstance(_classes_param, (list, tuple)) and all(
                isinstance(_c, str) for _c in _classes_param
            ):
                _class_parts.extend(_classes_param)
            else:
                return False, None
        _classes_text = " ".join(_class_parts)
        _table_id = kwargs.get("table_id", None)
        if _table_id is not None and not isinstance(_table_id, str):
            return False, None

        def _pct_ok(_p):
            _seen = False
            _i = 0
            while _i < len(_p):
                if _p[_i] != "%":
                    _i += 1
                    continue
                if _i + 1 < len(_p) and _p[_i + 1] == "%":
                    _i += 2
                    continue
                if _seen:
                    return False
                _seen = True
                _i += 1
                while _i < len(_p) and _p[_i] in "-+ 0#":
                    _i += 1
                _w = 0
                while _i < len(_p) and _p[_i].isdigit():
                    _w = _w * 10 + int(_p[_i])
                    _i += 1
                if _w > 100000:
                    return False
                if _i < len(_p) and _p[_i] == ".":
                    _i += 1
                    while _i < len(_p) and _p[_i].isdigit():
                        _i += 1
                while _i < len(_p) and _p[_i] in "hlL":
                    _i += 1
                if _i >= len(_p) or _p[_i] not in "fFeEgGdsciu":
                    return False
                _i += 1
            return _seen

        _float_fmt = kwargs.get("float_format", None)
        if _float_fmt is None:
            _float_fmt = _opt_ff
        _pct_mode = False
        _pct_pat = None
        if _float_fmt is not None:
            if callable(_float_fmt) or not isinstance(_float_fmt, str):
                return False, None
            if not _pct_ok(_float_fmt):
                return False, None
            _pct_mode = True
            _pct_pat = _float_fmt
        _idx_pct_pat = None
        _idx_ff_bad = False
        if isinstance(_opt_ff, str):
            if _pct_ok(_opt_ff):
                _idx_pct_pat = _opt_ff
            else:
                _idx_ff_bad = True
        elif _opt_ff is not None:
            _idx_ff_bad = True
        _df = self._df
        if _df.columns.duplicated().any():
            return False, None
        _columns_param = kwargs.get("columns", None)
        if _columns_param is None:
            _sel_labels = list(_df.columns)
            _sel_positions = list(range(len(_sel_labels)))
            _sel_columns = _df.columns
        else:
            if isinstance(_columns_param, pd.Index):
                _sel_index = _columns_param
            elif isinstance(_columns_param, (list, tuple, range)):
                _sel_index = pd.Index(list(_columns_param))
            else:
                return False, None
            _sel_labels = list(_sel_index)
            if len(set(_sel_labels)) != len(_sel_labels):
                return False, None
            _sel_positions = []
            for _lab in _sel_labels:
                try:
                    _loc = _df.columns.get_loc(_lab)
                except Exception:
                    return False, None
                if not isinstance(_loc, (int, np.integer)) or isinstance(
                    _loc, (bool, np.bool_)
                ):
                    return False, None
                _sel_positions.append(int(_loc))
            _sel_columns = _sel_index
        _labels = _sel_labels
        if _formatters is not None:
            if isinstance(_formatters, dict):
                pass
            elif isinstance(_formatters, (list, tuple)):
                if len(_formatters) != len(_labels):
                    return False, None
            else:
                return False, None
            if _pct_mode:
                return False, None
        _sel_col_set = set(_labels)

        def _formatter_for(_ord, _label):
            if _formatters is None:
                return None
            if isinstance(_formatters, (list, tuple)):
                return _formatters[_ord]
            _key = _ord if _ord in _sel_col_set else _label
            return _formatters.get(_key)

        _n = len(_df)
        _nsel = len(_labels)
        # -- fitted truncation (mirrors DataFrameFormatter; min_rows is
        #    always None for to_html, so _adjust_max_rows is a no-op) --
        _terminal = (_max_rows == 0) or (_max_cols == 0)
        if _terminal:
            try:
                from shutil import get_terminal_size as _gts

                _win_w, _win_h = _gts().columns, _gts().lines
            except Exception:
                return False, None
        if _terminal and _max_rows == 0:
            _aux = 2
            if _show_dims_param:
                _aux += len(f"\n\n[{_n} rows x {_nsel} columns]".splitlines())
            if _header_truthy:
                _aux += 1
            _fit_rows = _win_h - _aux
        elif _terminal:
            _fit_rows = _max_rows
        else:
            _fit_rows = _max_rows
        if _terminal and _max_cols == 0 and _nsel > _win_w:
            _fit_cols = _win_w
        else:
            _fit_cols = _max_cols
        _trunc_v = bool(_fit_rows) and _n > _fit_rows
        _trunc_h = bool(_fit_cols) and _nsel > _fit_cols
        _is_trunc = _trunc_v or _trunc_h
        _show_dims = (_show_dims_param is True) or (
            _show_dims_param == "truncate" and _is_trunc
        )
        _is_mi_cols = isinstance(_sel_columns, pd.MultiIndex)
        _is_mi_index = isinstance(_df.index, pd.MultiIndex)
        _sparsify_param = kwargs.get("sparsify", None)
        try:
            _sparsify_eff = (
                bool(pd.get_option("display.multi_sparse"))
                if _sparsify_param is None
                else bool(_sparsify_param)
            )
        except Exception:
            return False, None
        if _is_mi_cols and _nsel == 0:
            return False, None
        if _is_mi_index and _index_param and len(_df) == 0:
            return False, None
        _row_sel = list(range(_n))
        _sep_pos = -1
        _tr_row_num_val = -1
        _tr_col_val = -1
        if _trunc_v:
            _rn = _fit_rows // 2
            if _rn >= 1:
                _row_sel = list(range(_rn)) + list(range(_n - _rn, _n))
                _tr_row = _rn
            else:
                _tr_row = int(_max_rows) if _max_rows is not None else 0
                _row_sel = list(range(min(_tr_row, _n)))
            _tr_row_num_val = _tr_row
            if _tr_row == 0:
                return False, None
            if 0 <= _tr_row < len(_row_sel):
                _sep_pos = _tr_row
        _col_sel = list(range(_nsel))
        if _trunc_h:
            _cn = _fit_cols // 2
            if _cn >= 1:
                _col_sel = list(range(_cn)) + list(range(_nsel - _cn, _nsel))
                _tr_col = _cn
            else:
                _tr_col = int(_max_cols) if _max_cols is not None else 0
                _col_sel = list(range(min(_tr_col, _nsel)))
            _tr_col_val = _tr_col
            _col_sel.insert(_tr_col, -1)
        # -- col_space (DataFrameFormatter + HTMLFormatter semantics) --
        def _css(_v):
            return f"{_v}px" if isinstance(_v, int) else str(_v)

        _col_space_param = kwargs.get("col_space", None)
        _css_map = {}
        try:
            if _col_space_param is None:
                _css_map = {}
            elif isinstance(_col_space_param, (int, str)):
                _css_map = {"": _css(_col_space_param)}
                for _lab in _labels:
                    _css_map[_lab] = _css(_col_space_param)
            elif isinstance(_col_space_param, dict):
                for _k in _col_space_param:
                    if _k != "" and _k not in _sel_columns:
                        return False, None
                _css_map = {_k: _css(_v) for _k, _v in _col_space_param.items()}
            elif isinstance(_col_space_param, (list, tuple)):
                if len(_col_space_param) != _nsel:
                    return False, None
                _css_map = {
                    _lab: _css(_v)
                    for _lab, _v in zip(_labels, _col_space_param)
                }
            else:
                return False, None
        except Exception:
            return False, None
        _has_col_names = any(_nm is not None for _nm in _sel_columns.names)
        _has_idx_names = any(_nm is not None for _nm in _df.index.names)
        _show_col_names = bool(_has_col_names and _index_names and _header_truthy)
        _show_row_names = bool(_has_idx_names and _index_param and _index_names)
        _col_kinds = []
        _col_na = []
        _aux_a = []
        _aux_b = []
        _num_arrays = []
        _num_validity = []
        _num_has = []
        _num_voffs = []
        _str_offs = []
        _str_datas = []
        _str_vals = []
        _str_has = []
        _str_voffs = []
        _num_lens = []
        _str_lens = []
        _target_lens = []
        _box_tokens = []
        _tok2code = {}
        _empty_u8 = np.empty(0, dtype=np.uint8)

        def _commit(_kind, _na, _a=0, _b=0, _tlen=0):
            _col_kinds.append(int(_kind))
            _col_na.append(_na)
            _aux_a.append(int(_a))
            _aux_b.append(int(_b))
            _target_lens.append(int(_tlen))

        def _push_num(_arr, _val=None):
            _num_lens.append(len(_arr))
            _num_arrays.append(np.ascontiguousarray(_arr))
            if _val is None:
                _num_validity.append(_empty_u8)
                _num_has.append(False)
                _num_voffs.append(0)
            else:
                _num_validity.append(np.ascontiguousarray(_val[0]))
                _num_has.append(bool(_val[1]))
                _num_voffs.append(int(_val[2]))

        def _arrow_validity(_s):
            try:
                _ch = _s.array.__arrow_array__().combine_chunks()
                _bufs = _ch.buffers()
                if _bufs[0] is None:
                    return (_empty_u8, False, 0)
                return (
                    np.frombuffer(_bufs[0], dtype=np.uint8),
                    True,
                    int(_ch.offset),
                )
            except Exception:
                return None

        def _arrow_data(_s, _npdt):
            try:
                _ch = _s.array.__arrow_array__().combine_chunks()
                _bufs = _ch.buffers()
                if _bufs[1] is None:
                    return None
                _off = int(_ch.offset)
                return np.frombuffer(_bufs[1], dtype=_npdt)[_off : _off + len(_ch)]
            except Exception:
                return None

        def _append_boxed(_vals, _na, _is_index=False):
            if _pct_mode or (_is_index and _idx_ff_bad):
                return False
            try:
                from decimal import Decimal as _Decimal

                from pandas.io.formats.printing import pprint_thing as _pprint
            except Exception:
                return False
            _vals = np.asarray(_vals, dtype=object)
            if _vals.ndim != 1:
                return False

            def _key(_x):
                if _x is None:
                    return (0,)
                if _x is pd.NA:
                    return (1,)
                if _x is pd.NaT:
                    return (2,)
                if isinstance(_x, (np.datetime64, np.timedelta64)) and bool(
                    np.isnat(_x)
                ):
                    return (2,)
                if isinstance(_x, (float, np.floating)) and float(_x) != float(_x):
                    return (3,)
                return (4, type(_x), _x)

            def _token(_x):
                if _x is None:
                    return "None"
                if _x is pd.NA:
                    return "<NA>"
                if _x is pd.NaT:
                    return "NaT"
                if isinstance(_x, (np.datetime64, np.timedelta64)):
                    if bool(np.isnat(_x)):
                        return "NaT"
                    return _pprint(_x, escape_chars=("\t", "\r", "\n"))
                if isinstance(_x, (float, np.floating)) and not isinstance(
                    _x, (bool, np.bool_)
                ):
                    _fv = float(_x)
                    if _fv != _fv:
                        return _na
                    _s = f"{_fv: .{_digits}f}"
                    _s = _s.rstrip("0")
                    if _s.endswith("."):
                        _s += "0"
                    return _s
                if isinstance(_x, _Decimal):
                    return _pprint(_x, escape_chars=("\t", "\r", "\n"))
                return _pprint(_x, escape_chars=("\t", "\r", "\n"))

            _codes = np.empty(len(_vals), dtype=np.int64)
            _local = {}
            try:
                for _i, _x in enumerate(_vals):
                    _k = _key(_x)
                    _tok = _local.get(_k)
                    if _tok is None:
                        _tok = _token(_x)
                        _local[_k] = _tok
                    _g = _tok2code.get(_tok)
                    if _g is None:
                        _g = len(_box_tokens)
                        _tok2code[_tok] = _g
                        _box_tokens.append(_tok)
                    _codes[_i] = _g
            except Exception:
                return False
            _push_num(_codes)
            _commit(7, _na)
            return True

        def _append_tz_series(_s, _na):
            try:
                _val = None
                if HAS_PYARROW and isinstance(_s.dtype, pd.ArrowDtype):
                    _val = _arrow_validity(_s)
                    if _val is None:
                        return False
                    _t = _s.dtype.pyarrow_dtype
                    _s = _s.astype(
                        pd.DatetimeTZDtype(unit=_t.unit, tz=_t.tz)
                    )
                _wall = _s.dt.tz_localize(None)
                _wall_ns = np.ascontiguousarray(
                    _wall.to_numpy(dtype="datetime64[ns]", copy=False).view(
                        "int64"
                    )
                )
                _utc_arr = _s.to_numpy(dtype="datetime64[ns]", copy=False)
                if getattr(_utc_arr.dtype, "kind", None) != "M":
                    return False
                _utc_ns = np.ascontiguousarray(_utc_arr.view("int64"))
                _valid = _wall_ns != np.iinfo(np.int64).min
                _diff = np.zeros(len(_s), dtype=np.int64)
                if _valid.any():
                    _diff[_valid] = _wall_ns[_valid] - _utc_ns[_valid]
                    if bool(((_diff[_valid] % 1_000_000_000) != 0).any()):
                        return False
                _off = _diff // 1_000_000_000
                _push_num(_wall_ns, _val)
                _push_num(np.ascontiguousarray(_off))
                _commit(15, _na)
                return True
            except Exception:
                return False
        def _append_formatted(_s, _fmt, _na):
            try:
                _dt = _s.dtype
                if isinstance(_dt, pd.CategoricalDtype):
                    _internal = _s.array._internal_get_values()
                    if isinstance(_internal, pd.MultiIndex):
                        return False
                    return _append_formatted(pd.Series(_internal), _fmt, _na)
                _mode = "generic"
                if isinstance(_dt, pd.DatetimeTZDtype):
                    _boxed = list(_s.array)
                    _mode = "apply_all"
                elif isinstance(_dt, np.dtype):
                    if _dt.kind == "f" and _dt.itemsize in (4, 8):
                        _boxed = list(_s)
                        _mode = "float_np"
                    elif _dt.kind in "iu":
                        _boxed = list(_s)
                        _mode = "apply_all"
                    elif _dt.kind in "Mm":
                        _boxed = list(_s.array)
                        _mode = "apply_all"
                    elif _dt.kind == "b":
                        _boxed = list(_s)
                    elif _dt.kind == "O":
                        _boxed = list(_s)
                    else:
                        return False
                else:
                    _boxed = list(np.asarray(_s.array, dtype=object))

                class _FmtDelegate(Exception):
                    pass

                def _fmt_token(_x):
                    def _apply(_v):
                        _r = _fmt(_v)
                        if not isinstance(_r, str):
                            raise _FmtDelegate()
                        return _r

                    if _mode == "float_np":
                        if isinstance(_x, (float, np.floating)) and bool(
                            np.isnan(_x)
                        ):
                            return _na
                        return _apply(_x)
                    if _mode == "apply_all":
                        return _apply(_x)
                    # generic (object / extension) path
                    if _x is None:
                        return "None"
                    if _x is pd.NA:
                        return "<NA>"
                    if _x is pd.NaT:
                        return "NaT"
                    if isinstance(
                        _x, (np.datetime64, np.timedelta64)
                    ) and bool(np.isnat(_x)):
                        return "NaT"
                    if isinstance(_x, (float, np.floating)) and not isinstance(
                        _x, (bool, np.bool_)
                    ):
                        if bool(np.isnan(_x)):
                            return _na
                        if not _index_param:
                            _fv = float(_x)
                            _sv = f"{_fv: .{_digits}f}"
                            _sv = _sv.rstrip("0")
                            if _sv.endswith("."):
                                _sv += "0"
                            return _sv
                    from pandas.core.base import PandasObject as _PO

                    if isinstance(_x, _PO):
                        return str(_x)
                    return _apply(_x)

                def _fmt_key(_x):
                    if _x is None:
                        return (0,)
                    if _x is pd.NA:
                        return (1,)
                    if _x is pd.NaT:
                        return (2,)
                    if isinstance(
                        _x, (np.datetime64, np.timedelta64)
                    ) and bool(np.isnat(_x)):
                        return (2,)
                    if isinstance(_x, (float, np.floating)) and bool(
                        np.isnan(_x)
                    ):
                        return (3,)
                    return (4, type(_x), _x)

                _codes = np.empty(len(_boxed), dtype=np.int64)
                _local = {}
                for _i, _x in enumerate(_boxed):
                    _k = _fmt_key(_x)
                    _tok = _local.get(_k)
                    if _tok is None:
                        _tok = _fmt_token(_x)
                        _local[_k] = _tok
                    _g = _tok2code.get(_tok)
                    if _g is None:
                        _g = len(_box_tokens)
                        _tok2code[_tok] = _g
                        _box_tokens.append(_tok)
                    _codes[_i] = _g
                _push_num(_codes)
                _commit(7, _na)
                return True
            except Exception:
                return False
        def _append_series(_s, _is_index, _fmt=None):
            _na = "NaN" if _is_index else _na_rep
            if _fmt is not None:
                return _append_formatted(_s, _fmt, _na)
            _dt = _s.dtype
            try:
                if isinstance(_dt, pd.DatetimeTZDtype):
                    return _append_tz_series(_s, _na)
                if isinstance(_dt, pd.CategoricalDtype):
                    _internal = _s.array._internal_get_values()
                    if isinstance(_internal, pd.MultiIndex):
                        return False
                    return _append_series(pd.Series(_internal), _is_index)
                if isinstance(
                    _dt, (pd.SparseDtype, pd.PeriodDtype, pd.IntervalDtype)
                ):
                    return False
                if HAS_PYARROW and isinstance(_dt, pd.ArrowDtype):
                    _t = _dt.pyarrow_dtype
                    if pa.types.is_string(_t) or pa.types.is_large_string(_t):
                        _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_s)
                        _str_offs.append(np.ascontiguousarray(_o))
                        _str_datas.append(np.ascontiguousarray(_d))
                        _str_vals.append(np.ascontiguousarray(_v2))
                        _str_has.append(bool(_hv))
                        _str_voffs.append(int(_vo))
                        _str_lens.append(len(_o) - 1)
                        _commit(6, _na)
                        return True
                    if pa.types.is_boolean(_t):
                        _val = _arrow_validity(_s)
                        if _val is None:
                            return False
                        _ch = _s.array.__arrow_array__().combine_chunks()
                        _packed = np.frombuffer(_ch.buffers()[1], dtype=np.uint8)
                        _data = np.unpackbits(_packed, bitorder="little")[
                            _ch.offset : _ch.offset + len(_ch)
                        ].astype(np.uint8)
                        _push_num(_data, _val)
                        _commit(5, _na)
                        return True
                    if pa.types.is_timestamp(_t):
                        if _t.tz is not None:
                            return _append_tz_series(_s, _na)
                        _val = _arrow_validity(_s)
                        if _val is None:
                            return False
                        _arr = _s.to_numpy(dtype="datetime64[ns]", copy=False)
                        if getattr(_arr.dtype, "kind", None) != "M":
                            return False
                        _push_num(
                            np.ascontiguousarray(_arr).view("int64"), _val
                        )
                        _commit(10, _na)
                        return True
                    if pa.types.is_duration(_t):
                        _val = _arrow_validity(_s)
                        if _val is None:
                            return False
                        _arr = _s.to_numpy(dtype="timedelta64[ns]", copy=False)
                        if getattr(_arr.dtype, "kind", None) != "m":
                            return False
                        _push_num(
                            np.ascontiguousarray(_arr).view("int64"), _val
                        )
                        _commit(11, _na)
                        return True
                    if pa.types.is_date32(_t):
                        _val = _arrow_validity(_s)
                        if _val is None:
                            return False
                        _data = _arrow_data(_s, np.dtype("int32"))
                        if _data is None:
                            return False
                        if _val[1]:
                            _bits = np.unpackbits(_val[0])[
                                _val[2] : _val[2] + len(_s)
                            ].astype(bool)
                            _valid = _data[_bits]
                        else:
                            _valid = _data
                        if len(_valid) and (
                            int(_valid.min()) < -719162
                            or int(_valid.max()) > 2932896
                        ):
                            return False
                        _push_num(_data, _val)
                        _commit(12, _na)
                        return True
                    _npdt = _ARROW_NUMPY_DTYPE.get(str(_t))
                    if _npdt is None:
                        return False
                    _val = _arrow_validity(_s)
                    if _val is None:
                        return False
                    _data = _arrow_data(_s, _npdt)
                    if _data is None:
                        return False
                    if _npdt.kind == "f":
                        if _pct_mode or (_is_index and _idx_ff_bad):
                            return False
                        _push_num(_data, _val)
                        _commit(1, _na)
                        return True
                    _push_num(_data, _val)
                    _commit(3, _na)
                    return True
                if isinstance(_dt, np.dtype):
                    if _dt.kind == "b":
                        _push_num(_s.to_numpy(dtype=np.uint8, copy=False))
                        _commit(4, _na)
                        return True
                    if _dt.kind in "iu":
                        _push_num(_s.to_numpy(copy=False))
                        _commit(2, _na)
                        return True
                    if _dt.kind == "f" and _dt.itemsize in (4, 8):
                        if _is_index and _idx_ff_bad:
                            return False
                        _push_num(_s.to_numpy(copy=False))
                        _commit(0, _na)
                        return True
                    if _dt.kind == "M":
                        _arr = _s.to_numpy(dtype="datetime64[ns]", copy=False)
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _commit(8, _na)
                        return True
                    if _dt.kind == "m":
                        _arr = _s.to_numpy(dtype="timedelta64[ns]", copy=False)
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _commit(9, _na)
                        return True
                    if _dt.kind == "O":
                        return _append_boxed(_s.to_numpy(copy=False), _na, _is_index)
                    return False
                if isinstance(_dt, pd.StringDtype):
                    if _dt.storage == "pyarrow_numpy":
                        return False
                    if _is_arrow_string_dtype(_dt):
                        _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_s)
                        _str_offs.append(np.ascontiguousarray(_o))
                        _str_datas.append(np.ascontiguousarray(_d))
                        _str_vals.append(np.ascontiguousarray(_v2))
                        _str_has.append(bool(_hv))
                        _str_voffs.append(int(_vo))
                        _str_lens.append(len(_o) - 1)
                        _commit(6, _na)
                        return True
                    return _append_boxed(
                        np.asarray(_s.array, dtype=object), _na, _is_index
                    )
                from pandas.core.dtypes.dtypes import BaseMaskedDtype as _MaskedDt

                if isinstance(_dt, _MaskedDt):
                    return _append_boxed(
                        np.asarray(_s.array, dtype=object), _na, _is_index
                    )
                return False
            except Exception:
                return False

        for _sel_ord, _pos in enumerate(_sel_positions):
            if not _append_series(
                _df.iloc[:, _pos],
                False,
                _formatter_for(_sel_ord, _labels[_sel_ord]),
            ):
                return False, None
        _idx_spec_pos = -1
        _idx_spec_positions = []
        _index_levels = 0
        if _index_param:
            _idx_spec_pos = len(_col_kinds)
            _idx_fmt = (
                _formatters.get("__index__")
                if isinstance(_formatters, dict)
                else None
            )
            if _idx_fmt is not None and not isinstance(
                _df.index, pd.MultiIndex
            ):
                try:
                    _labs = [str(_idx_fmt(x)) for x in _df.index]
                except Exception:
                    return False, None
                _codes = np.empty(len(_labs), dtype=np.int64)
                for _i, _tok in enumerate(_labs):
                    _g = _tok2code.get(_tok)
                    if _g is None:
                        _g = len(_box_tokens)
                        _tok2code[_tok] = _g
                        _box_tokens.append(_tok)
                    _codes[_i] = _g
                _push_num(_codes)
                _commit(7, "NaN")
                _index_levels = 1
                _idx_spec_positions.append(_idx_spec_pos)
            elif isinstance(_df.index, pd.MultiIndex):
                _index_levels = int(_df.index.nlevels)
                for _lvl in range(_index_levels):
                    _lev = _df.index.levels[_lvl]
                    _codes = _df.index.codes[_lvl]
                    if len(_lev) == 0:
                        return False, None
                    _used = np.unique(_codes[_codes >= 0])
                    _remap = np.full(len(_lev), -1, dtype=np.int64)
                    _remap[_used] = np.arange(len(_used))
                    _new_codes = np.where(
                        _codes >= 0, _remap[np.maximum(_codes, 0)], -1
                    ).astype(np.int32)
                    _tgt_spec = len(_col_kinds)
                    if not _append_series(pd.Series(_lev.take(_used)), True):
                        return False, None
                    _target_lens[_tgt_spec] = int(len(_used))
                    _na_tok = "NaT" if _lev.dtype.kind in "Mm" else "NaN"
                    _na_code = _tok2code.get(_na_tok)
                    if _na_code is None:
                        _na_code = len(_box_tokens)
                        _tok2code[_na_tok] = _na_code
                        _box_tokens.append(_na_tok)
                    _push_num(np.ascontiguousarray(_new_codes))
                    _commit(14, "NaN", _tgt_spec, _na_code)
                    _idx_spec_positions.append(len(_col_kinds) - 1)
            elif isinstance(_df.index, pd.RangeIndex):
                _index_levels = 1
                _commit(
                    13,
                    "NaN",
                    int(_df.index.start),
                    int(_df.index.step),
                )
                _idx_spec_positions.append(_idx_spec_pos)
            elif not _append_series(pd.Series(_df.index), True):
                return False, None
            else:
                _index_levels = 1
                _idx_spec_positions.append(_idx_spec_pos)
        _row_levels_py = _index_levels if _index_param else (1 if _show_col_names else 0)
        _hdr_prefix_blanks = max(_row_levels_py - 1, 0)
        _mi_col_rows = []
        if _is_mi_cols and _header_truthy:
            try:
                from pandas._libs import lib as _pdlib
                from pandas.io.formats.format import (
                    get_level_lengths as _gll,
                )

                _sentinel = _pdlib.no_default if _sparsify_eff else False
                _src_cols = (
                    _sel_columns.take([_c for _c in _col_sel if _c >= 0])
                    if _trunc_h
                    else _sel_columns
                )
                _levels_fmt = _src_cols._format_multi(
                    sparsify=_sentinel, include_names=False
                )
                _level_lengths = _gll(_levels_fmt, _sentinel)
                if _trunc_h:
                    _ins_col = _tr_col_val
                    _inner_lvl = len(_level_lengths) - 1
                    for _lnum in range(len(_level_lengths)):
                        _records = _level_lengths[_lnum]
                        _values = _levels_fmt[_lnum]
                        if _sparsify_eff:
                            _rec_new = {}
                            for _tag, _span in list(_records.items()):
                                if _tag >= _ins_col:
                                    _rec_new[_tag + 1] = _span
                                elif _tag + _span > _ins_col:
                                    _rec_new[_tag] = _span + 1
                                    if _lnum == _inner_lvl:
                                        _values = (
                                            _values[:_ins_col]
                                            + ("...",)
                                            + _values[_ins_col:]
                                        )
                                    else:
                                        _values = (
                                            _values[:_ins_col]
                                            + (_values[_ins_col - 1],)
                                            + _values[_ins_col:]
                                        )
                                else:
                                    _rec_new[_tag] = _span
                                if _tag + _span == _ins_col:
                                    _rec_new[_ins_col] = 1
                                    _values = (
                                        _values[:_ins_col]
                                        + ("...",)
                                        + _values[_ins_col:]
                                    )
                            _records = _rec_new
                            if _lnum == _inner_lvl:
                                _records[_ins_col] = 1
                        else:
                            _rec_new = {}
                            for _tag, _span in _records.items():
                                if _tag >= _ins_col:
                                    _rec_new[_tag + 1] = _span
                                else:
                                    _rec_new[_tag] = _span
                            _rec_new[_ins_col] = 1
                            _records = _rec_new
                            _values = (
                                _values[:_ins_col]
                                + ["..."]
                                + _values[_ins_col:]
                            )
                        _level_lengths[_lnum] = _records
                        _levels_fmt[_lnum] = _values
                _html_cs = dict(_css_map)
                for _k, _v in list(_css_map.items()):
                    if isinstance(_k, tuple):
                        for _el in _k:
                            _html_cs[str(_el)] = _v
                for _lnum, (_records, _values) in enumerate(
                    zip(_level_lengths, _levels_fmt)
                ):
                    _row = []
                    for _ in range(_hdr_prefix_blanks):
                        _row.append(("", 1, _html_cs.get("") or ""))
                    if _index_param or _show_col_names:
                        _nm = (
                            (_sel_columns.names[_lnum] or "")
                            if _index_names
                            else ""
                        )
                        _row.append((str(_nm), 1, _html_cs.get(_nm) or ""))
                    for _i, _v in enumerate(_values):
                        if _i in _records:
                            _row.append(
                                (
                                    str(_v),
                                    int(_records[_i])
                                    if _records[_i] > 1
                                    else 1,
                                    _html_cs.get(_v) or "",
                                )
                            )
                    _mi_col_rows.append(_row)
            except Exception:
                return False, None
        if _notebook and not _is_mi_cols:
            try:
                _col_labels = list(
                    _sel_columns._format_flat(include_name=False)
                )
            except Exception:
                return False, None
        else:
            _col_labels = [x if isinstance(x, str) else str(x) for x in _labels]
        _col_styles = [_css_map.get(_lab) for _lab in _labels]
        if _index_names:
            _first_key = _sel_columns.name or ""
            _first_text = str(_sel_columns.name) if _sel_columns.name else ""
        else:
            _first_key = ""
            _first_text = ""
        try:
            _first_style = _css_map.get(_first_key)
            _ellipsis_style = _css_map.get("...")
            _names_rest_style = _css_map.get("")
        except Exception:
            return False, None
        _names_row = []
        _names_first_style = None
        _names_styles = []
        _names_styles_has = []
        if _show_row_names:
            _names_row = [
                "" if _nm is None else str(_nm) for _nm in _df.index.names
            ]
            try:
                _nm0 = _df.index.names[0]
                _names_first_style = _css_map.get("" if _nm0 is None else _nm0)
                for _nm in _df.index.names:
                    _st = _css_map.get("" if _nm is None else _nm)
                    _names_styles.append(_st or "")
                    _names_styles_has.append(_st is not None)
            except Exception:
                return False, None
        _mi_ins_row = (
            int(_tr_row_num_val)
            if (_is_mi_index and _index_param and _trunc_v and _sparsify_eff)
            else -1
        )
        try:
            _html_bytes = _core.format_html(
                _border_text is not None,
                _border_text or "",
                _classes_text,
                _table_id is not None,
                _table_id or "",
                _justify_res is not None,
                _justify_res or "",
                _header_truthy,
                _show_row_names,
                _show_col_names,
                _index_param,
                _bold_rows,
                _escape,
                bool(_show_dims),
                int(_n),
                int(_nsel),
                _col_labels,
                _col_styles,
                _first_text,
                _first_style is not None,
                _first_style or "",
                _ellipsis_style is not None,
                _ellipsis_style or "",
                _names_row,
                _names_first_style is not None,
                _names_first_style or "",
                _names_rest_style is not None,
                _names_rest_style or "",
                [int(_r) for _r in _row_sel],
                int(_sep_pos),
                [int(_c) for _c in _col_sel],
                int(_digits),
                _decimal,
                _pct_pat is not None,
                _pct_pat or "",
                ".",
                _idx_pct_pat is not None,
                _idx_pct_pat or "",
                bool(_chop_on),
                float(_chop_val),
                bool(_index_param),
                _col_kinds,
                _col_na,
                _num_arrays,
                _num_validity,
                _num_has,
                _num_voffs,
                _str_offs,
                _str_datas,
                _str_vals,
                _str_has,
                _str_voffs,
                _box_tokens,
                _aux_a,
                _aux_b,
                int(_idx_spec_pos),
                int(_n),
                int(_index_levels),
                bool(_sparsify_eff),
                [int(_x) for _x in _idx_spec_positions],
                _num_lens,
                _str_lens,
                _target_lens,
                int(_hdr_prefix_blanks),
                _names_rest_style is not None,
                _names_rest_style or "",
                _mi_col_rows,
                int(_mi_ins_row),
                _names_styles,
                _names_styles_has,
                bool(_notebook),
                bool(_render_links),
                bool(_is_mi_cols),
            )
        except Exception:
            return False, None
        if buf is None:
            try:
                return True, _html_bytes.decode("utf-8")
            except Exception:
                return False, None
        try:
            with open(buf, "wb") as _f:
                _f.write(_html_bytes)
        except Exception:
            return False, None
        return True, None

    def to_html(self, buf=None, **kwargs):
        _handled, _ret = self._try_native_to_html(buf, kwargs)
        if _handled:
            return _ret
        return self.to_pandas(copy=False).to_html(buf, **kwargs)

    def _try_native_to_latex(self, buf, kwargs):
        """Rust LaTeX writer (format_latex kernel) for the pandas
        to_latex tabular/longtable subset via Styler semantics:
        default display formatting, caption/label/position,
        generated or custom column_format, MI multicolumn/
        multirow sparsification with clines. Returns (handled,
        result); result is the LaTeX string when buf is None, else
        None after writing the file. Anything outside the subset
        delegates to pandas."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return False, None
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return False, None
        if set(kwargs) - {
            "columns", "header", "index", "na_rep", "formatters",
            "float_format", "sparsify", "index_names", "bold_rows",
            "column_format", "longtable", "escape", "encoding",
            "decimal", "multicolumn", "multicolumn_format", "multirow",
            "caption", "label", "position",
        }:
            return False, None
        if kwargs.get("encoding", None) is not None:
            return False, None
        import os as _os
        from pathlib import Path as _Path

        if buf is not None and not isinstance(buf, (str, _Path, _os.PathLike)):
            return False, None
        _na_rep = kwargs.get("na_rep", "NaN")
        if not isinstance(_na_rep, str):
            return False, None
        _decimal = kwargs.get("decimal", ".")
        if not isinstance(_decimal, str) or len(_decimal) != 1:
            return False, None
        _bold_rows = bool(kwargs.get("bold_rows", False))
        _caption = kwargs.get("caption", None)
        _caption_kind = 0
        _caption_long = ""
        _caption_short = ""
        if _caption is not None:
            if isinstance(_caption, str):
                _caption_kind = 1
                _caption_long = _caption
            elif isinstance(_caption, (list, tuple)) and len(_caption) == 2 and all(
                isinstance(x, str) for x in _caption
            ):
                _caption_kind = 2
                _caption_long = _caption[0]
                _caption_short = _caption[1]
            else:
                return False, None
        _label = kwargs.get("label", None)
        if _label is not None and not isinstance(_label, str):
            return False, None
        _position = kwargs.get("position", None)
        if _position is not None and not isinstance(_position, str):
            return False, None
        _column_format_param = kwargs.get("column_format", None)
        if _column_format_param is not None and not isinstance(
            _column_format_param, str
        ):
            return False, None
        _index_param = kwargs.get("index", True)
        _show_index = _index_param is not False
        _header_param = kwargs.get("header", True)
        _index_names_param = kwargs.get("index_names", True)
        _hide_index_names = _index_names_param is False
        _sparsify_param = kwargs.get("sparsify", None)
        if _sparsify_param is not None and not isinstance(
            _sparsify_param, (bool, np.bool_)
        ):
            return False, None
        _longtable_param = kwargs.get("longtable", None)
        _escape_param = kwargs.get("escape", None)
        _multicolumn_param = kwargs.get("multicolumn", None)
        _multirow_param = kwargs.get("multirow", None)
        _multicol_fmt_param = kwargs.get("multicolumn_format", None)
        for _bp in (
            _longtable_param,
            _escape_param,
            _multicolumn_param,
            _multirow_param,
        ):
            if _bp is not None and not isinstance(_bp, (bool, np.bool_)):
                return False, None
        if _multicol_fmt_param is not None and not isinstance(
            _multicol_fmt_param, str
        ):
            return False, None
        try:
            _prec = pd.get_option("styler.format.precision")
            _max_elem = pd.get_option("styler.render.max_elements")
            _max_rows_opt = pd.get_option("styler.render.max_rows")
            _max_cols_opt = pd.get_option("styler.render.max_columns")
            _env_opt = pd.get_option("styler.latex.environment")
            _escape_opt = pd.get_option("styler.format.escape")
            _sparse_idx_opt = pd.get_option("styler.sparse.index")
            _sparse_cols_opt = pd.get_option("styler.sparse.columns")
            _multicol_align_opt = pd.get_option("styler.latex.multicol_align")
        except Exception:
            return False, None
        if isinstance(_prec, (bool, np.bool_)) or not isinstance(
            _prec, (int, np.integer)
        ):
            return False, None
        _prec = int(_prec)
        if _prec < 0 or _prec > 15:
            return False, None
        _longtable = (
            bool(_longtable_param)
            if _longtable_param is not None
            else _env_opt == "longtable"
        )
        _escape_eff = (
            bool(_escape_param)
            if _escape_param is not None
            else _escape_opt == "latex"
        )
        _sparse_index = (
            bool(_sparsify_param)
            if _sparsify_param is not None
            else bool(_sparse_idx_opt)
        )
        _sparse_columns = (
            bool(_sparsify_param)
            if _sparsify_param is not None
            else bool(_sparse_cols_opt)
        )
        _multicolumn = (
            bool(_multicolumn_param)
            if _multicolumn_param is not None
            else bool(_sparse_cols_opt)
        )
        _multirow = (
            bool(_multirow_param)
            if _multirow_param is not None
            else bool(_sparse_idx_opt)
        )
        _multicol_fmt = (
            _multicol_fmt_param
            if _multicol_fmt_param is not None
            else _multicol_align_opt
        )
        if not isinstance(_multicol_fmt, str):
            return False, None
        _df = self._df
        _n = len(_df)
        _columns_param = kwargs.get("columns", None)
        if _columns_param is None:
            _sel_positions = list(range(len(_df.columns)))
            _sel_columns = _df.columns
        else:
            if isinstance(_columns_param, (str, bytes)):
                return False, None
            try:
                _sel_index = pd.Index(list(_columns_param))
            except Exception:
                return False, None
            _sel_positions = []
            for _lab in _sel_index:
                try:
                    _loc = _df.columns.get_loc(_lab)
                except Exception:
                    return False, None
                if not isinstance(_loc, (int, np.integer)) or isinstance(
                    _loc, (bool, np.bool_)
                ):
                    return False, None
                _sel_positions.append(int(_loc))
            _sel_columns = _sel_index
            _sel_positions = sorted(_sel_positions)
            _sel_columns = _df.columns[_sel_positions]
        _nsel = len(_sel_positions)
        if _nsel == 0:
            return False, None
        if _max_elem is not None and _n * _nsel > int(_max_elem):
            return False, None
        if _max_rows_opt is not None and _n > int(_max_rows_opt):
            return False, None
        if _max_cols_opt is not None and _nsel > int(_max_cols_opt):
            return False, None
        _header_list = None
        if isinstance(_header_param, (list, tuple)):
            if len(_header_param) != _nsel:
                return False, None
            if isinstance(_sel_columns, pd.MultiIndex):
                return False, None
            _header_list = list(_header_param)
        _is_mi_cols = isinstance(_sel_columns, pd.MultiIndex)
        _is_mi_index = isinstance(_df.index, pd.MultiIndex)
        # float_format / formatters resolution (styler semantics)
        _ff = kwargs.get("float_format", None)
        _ff_func = None
        if isinstance(_ff, str):

            def _ff_func(x, _fmt=_ff):
                return _fmt % x
        elif callable(_ff):
            _ff_func = _ff
        elif _ff is not None:
            return False, None
        _formatters = kwargs.get("formatters", None)
        _idx_user_fmt = None
        _cols_user_fmt = None
        _col_user_fmts = {}

        def _mk_wrap(_alt):
            def _w(x):
                if isinstance(x, (float, complex)) and _ff_func is not None:
                    return _ff_func(x)
                return _alt(x)

            return _w

        if _formatters is None:
            if _ff_func is not None:
                _all_col_fmt = _mk_wrap(lambda v: v)
            else:
                _all_col_fmt = None
            for _i in range(_nsel):
                _col_user_fmts[_i] = _all_col_fmt
        elif isinstance(_formatters, dict):
            _fm = dict(_formatters)
            _idx_user_fmt = _fm.pop("__index__", None)
            _cols_user_fmt = _fm.pop("__columns__", None)
            _float_cols = set()
            for _pos in _sel_positions:
                _dt = _df.iloc[:, _pos].dtype
                if _dt.kind == "f":
                    _float_cols.add(_df.columns[_pos])
            for _i, _pos in enumerate(_sel_positions):
                _lab = _df.columns[_pos]
                if _lab in _fm:
                    _col_user_fmts[_i] = _fm[_lab]
                elif _lab in _float_cols and _ff_func is not None:
                    _col_user_fmts[_i] = _ff_func
                else:
                    _col_user_fmts[_i] = None
        elif isinstance(_formatters, (list, tuple)):
            if len(_formatters) != len(_df.columns):
                return False, None
            for _i, _pos in enumerate(_sel_positions):
                _col_user_fmts[_i] = _mk_wrap(_formatters[_pos])
        else:
            return False, None
        _is_float_col = []
        for _pos in _sel_positions:
            _is_float_col.append(_df.iloc[:, _pos].dtype.kind == "f")

        def _escape_latex_py(_s):
            return (
                _s.replace("\\", "ab2§=§8yz")
                .replace("ab2§=§8yz ", "ab2§=§8yz\\space ")
                .replace("&", "\\&")
                .replace("%", "\\%")
                .replace("$", "\\$")
                .replace("#", "\\#")
                .replace("_", "\\_")
                .replace("{", "\\{")
                .replace("}", "\\}")
                .replace("~ ", "~\\space ")
                .replace("~", "\\textasciitilde ")
                .replace("^ ", "^\\space ")
                .replace("^", "\\textasciicircum ")
                .replace("ab2§=§8yz", "\\textbackslash ")
            )

        from pandas._libs import lib as _pdlib_lx

        def _isna_scalar(_x):
            try:
                _r = pd.isna(_x)
            except Exception:
                return False
            return _r is True or (isinstance(_r, np.bool_) and bool(_r))

        def _styler_format(_x, _ufmt):
            if _isna_scalar(_x):
                return _na_rep
            _xin = _escape_latex_py(_x) if (_escape_eff and isinstance(_x, str)) else _x
            if _ufmt is None:
                if _pdlib_lx.is_float(_xin) or _pdlib_lx.is_complex(_xin):
                    _base = f"{_xin:.{_prec}f}"
                elif _pdlib_lx.is_integer(_xin):
                    _base = str(_xin)
                else:
                    _base = _xin
            elif isinstance(_ufmt, str):
                _base = _ufmt.format(_xin)
            else:
                _base = _ufmt(_xin)
            if _decimal != "." and (
                _pdlib_lx.is_float(_x)
                or _pdlib_lx.is_integer(_x)
                or _pdlib_lx.is_complex(_x)
            ):
                if not isinstance(_base, str):
                    raise TypeError("decimal wrap on non-str")
                _base = _base.replace(".", _decimal)
            return _base if isinstance(_base, str) else str(_base)

        _col_kinds = []
        _num_arrays = []
        _num_validity = []
        _num_has = []
        _num_voffs = []
        _str_offs = []
        _str_datas = []
        _str_vals = []
        _str_has = []
        _str_voffs = []
        _box_tokens = []
        _tok2code = {}
        _empty_u8 = np.empty(0, dtype=np.uint8)

        def _push_num(_arr, _val=None):
            _num_arrays.append(np.ascontiguousarray(_arr))
            if _val is None:
                _num_validity.append(_empty_u8)
                _num_has.append(False)
                _num_voffs.append(0)
            else:
                _num_validity.append(np.ascontiguousarray(_val[0]))
                _num_has.append(bool(_val[1]))
                _num_voffs.append(int(_val[2]))

        def _arrow_validity2(_s):
            try:
                _ch = _s.array.__arrow_array__().combine_chunks()
                _bufs = _ch.buffers()
                if _bufs[0] is None:
                    return (_empty_u8, False, 0)
                return (
                    np.frombuffer(_bufs[0], dtype=np.uint8),
                    True,
                    int(_ch.offset),
                )
            except Exception:
                return None

        def _arrow_data2(_s, _npdt):
            try:
                _ch = _s.array.__arrow_array__().combine_chunks()
                _bufs = _ch.buffers()
                if _bufs[1] is None:
                    return None
                _off = int(_ch.offset)
                return np.frombuffer(_bufs[1], dtype=_npdt)[_off : _off + len(_ch)]
            except Exception:
                return None

        def _append_boxed_lx(_vals, _ufmt):
            try:
                _codes = np.empty(len(_vals), dtype=np.int64)
                _local = {}
                for _i, _x in enumerate(_vals):
                    if _isna_scalar(_x):
                        _k = (99,)
                    elif isinstance(_x, (bytes, bytearray)):
                        _k = (4, type(_x), bytes(_x))
                    else:
                        _k = (4, type(_x), _x)
                    _tok = _local.get(_k)
                    if _tok is None:
                        _tok = _styler_format(_x, _ufmt)
                        if "\x1b" in _tok:
                            return False
                        _local[_k] = _tok
                    _g = _tok2code.get(_tok)
                    if _g is None:
                        _g = len(_box_tokens)
                        _tok2code[_tok] = _g
                        _box_tokens.append(_tok)
                    _codes[_i] = _g
                _push_num(_codes)
                _col_kinds.append(7)
                return True
            except Exception:
                return False

        def _append_lx_series(_s, _ufmt):
            _dt = _s.dtype
            try:
                if isinstance(_dt, pd.CategoricalDtype):
                    _internal = _s.array._internal_get_values()
                    if isinstance(_internal, pd.MultiIndex):
                        return False
                    return _append_lx_series(pd.Series(_internal), _ufmt)
                if _ufmt is not None:
                    if isinstance(_dt, pd.DatetimeTZDtype):
                        _vals = list(_s.array)
                    elif HAS_PYARROW and isinstance(_dt, pd.ArrowDtype):
                        _vals = list(np.asarray(_s.array, dtype=object))
                    elif isinstance(_dt, np.dtype):
                        _vals = list(_s.array) if _dt.kind in "Mm" else list(_s)
                    else:
                        _vals = list(np.asarray(_s.array, dtype=object))
                    return _append_boxed_lx(_vals, _ufmt)
                if isinstance(_dt, pd.DatetimeTZDtype):
                    _wall = _s.dt.tz_localize(None)
                    _wall_ns = np.ascontiguousarray(
                        _wall.to_numpy(dtype="datetime64[ns]", copy=False).view("int64")
                    )
                    _utc_arr = _s.to_numpy(dtype="datetime64[ns]", copy=False)
                    if getattr(_utc_arr.dtype, "kind", None) != "M":
                        return False
                    _utc_ns = np.ascontiguousarray(_utc_arr.view("int64"))
                    _valid = _wall_ns != np.iinfo(np.int64).min
                    _diff = np.zeros(len(_s), dtype=np.int64)
                    if _valid.any():
                        _diff[_valid] = _wall_ns[_valid] - _utc_ns[_valid]
                        if bool(((_diff[_valid] % 1_000_000_000) != 0).any()):
                            return False
                    _push_num(_wall_ns)
                    _push_num(np.ascontiguousarray(_diff // 1_000_000_000))
                    _col_kinds.append(6)
                    return True
                if HAS_PYARROW and isinstance(_dt, pd.ArrowDtype):
                    _t = _dt.pyarrow_dtype
                    _chunked = _s.array.__arrow_array__()
                    if _chunked.null_count:
                        return _append_boxed_lx(
                            list(np.asarray(_s.array, dtype=object)), None
                        )
                    if pa.types.is_string(_t) or pa.types.is_large_string(_t):
                        _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_s)
                        _str_offs.append(np.ascontiguousarray(_o))
                        _str_datas.append(np.ascontiguousarray(_d))
                        _str_vals.append(np.ascontiguousarray(_v2))
                        _str_has.append(bool(_hv))
                        _str_voffs.append(int(_vo))
                        _col_kinds.append(3)
                        return True
                    if pa.types.is_boolean(_t):
                        _ch = _chunked.combine_chunks()
                        _packed = np.frombuffer(_ch.buffers()[1], dtype=np.uint8)
                        _data = np.unpackbits(_packed, bitorder="little")[
                            _ch.offset : _ch.offset + len(_ch)
                        ].astype(np.uint8)
                        _push_num(_data)
                        _col_kinds.append(2)
                        return True
                    if pa.types.is_timestamp(_t):
                        if _t.tz is not None:
                            return _append_lx_series(
                                _s.astype(pd.DatetimeTZDtype(unit=_t.unit, tz=_t.tz)),
                                None,
                            )
                        _arr = _s.to_numpy(dtype="datetime64[ns]", copy=False)
                        if getattr(_arr.dtype, "kind", None) != "M":
                            return False
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _col_kinds.append(4)
                        return True
                    if pa.types.is_duration(_t):
                        _arr = _s.to_numpy(dtype="timedelta64[ns]", copy=False)
                        if getattr(_arr.dtype, "kind", None) != "m":
                            return False
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _col_kinds.append(5)
                        return True
                    if pa.types.is_date32(_t):
                        _val = _arrow_validity2(_s)
                        if _val is None:
                            return False
                        _data = _arrow_data2(_s, np.dtype("int32"))
                        if _data is None:
                            return False
                        if _val[1]:
                            _bits = np.unpackbits(_val[0])[
                                _val[2] : _val[2] + len(_s)
                            ].astype(bool)
                            _validv = _data[_bits]
                        else:
                            _validv = _data
                        if len(_validv) and (
                            int(_validv.min()) < -719162
                            or int(_validv.max()) > 2932896
                        ):
                            return False
                        _push_num(_data, _val)
                        _col_kinds.append(8)
                        return True
                    _npdt = _ARROW_NUMPY_DTYPE.get(str(_t))
                    if _npdt is None:
                        return False
                    _data = _arrow_data2(_s, _npdt)
                    if _data is None:
                        return False
                    _push_num(_data)
                    _col_kinds.append(0 if _npdt.kind == "f" else 1)
                    return True
                if isinstance(_dt, pd.StringDtype):
                    if _dt.storage == "pyarrow":
                        if bool(_s.isna().any()):
                            return _append_boxed_lx(
                                list(np.asarray(_s.array, dtype=object)), None
                            )
                        _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_s)
                        _str_offs.append(np.ascontiguousarray(_o))
                        _str_datas.append(np.ascontiguousarray(_d))
                        _str_vals.append(np.ascontiguousarray(_v2))
                        _str_has.append(bool(_hv))
                        _str_voffs.append(int(_vo))
                        _col_kinds.append(3)
                        return True
                    if _dt.storage == "pyarrow_numpy":
                        return False
                    return _append_boxed_lx(
                        list(np.asarray(_s.array, dtype=object)), None
                    )
                from pandas.core.dtypes.dtypes import BaseMaskedDtype as _MaskedDtLX

                if isinstance(_dt, _MaskedDtLX):
                    if bool(_s.isna().any()):
                        return _append_boxed_lx(
                            list(np.asarray(_s.array, dtype=object)), None
                        )
                    if _dt.kind in "iu":
                        _push_num(_s.to_numpy(dtype=np.int64, copy=False))
                        _col_kinds.append(1)
                        return True
                    if _dt.kind == "f" and _dt.itemsize == 8:
                        _push_num(_s.to_numpy(dtype=np.float64, copy=False))
                        _col_kinds.append(0)
                        return True
                    if _dt.kind == "b":
                        _push_num(_s.to_numpy(dtype=np.uint8, copy=False))
                        _col_kinds.append(2)
                        return True
                    return _append_boxed_lx(
                        list(np.asarray(_s.array, dtype=object)), None
                    )
                if isinstance(_dt, np.dtype):
                    if _dt.kind in "iu":
                        _push_num(_s.to_numpy(copy=False))
                        _col_kinds.append(1)
                        return True
                    if _dt.kind == "f" and _dt.itemsize == 8:
                        _push_num(_s.to_numpy(copy=False))
                        _col_kinds.append(0)
                        return True
                    if _dt.kind == "b":
                        _push_num(_s.to_numpy(dtype=np.uint8, copy=False))
                        _col_kinds.append(2)
                        return True
                    if _dt.kind == "M":
                        _arr = _s.to_numpy(dtype="datetime64[ns]", copy=False)
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _col_kinds.append(4)
                        return True
                    if _dt.kind == "m":
                        _arr = _s.to_numpy(dtype="timedelta64[ns]", copy=False)
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _col_kinds.append(5)
                        return True
                    if _dt.kind == "O":
                        return _append_boxed_lx(list(_s), None)
                    if _dt.kind == "f":
                        return _append_boxed_lx(list(_s), None)
                    if _dt.kind == "c":
                        return _append_boxed_lx(list(_s), None)
                    return False
                return _append_boxed_lx(
                    list(np.asarray(_s.array, dtype=object)), None
                )
            except Exception:
                return False

        _data_spec_pos = []
        for _i, _pos in enumerate(_sel_positions):
            _data_spec_pos.append(len(_col_kinds))
            if not _append_lx_series(
                _df.iloc[:, _pos], _col_user_fmts.get(_i)
            ):
                return False, None
        # index specs
        _idx_spec_for_level = []
        if _show_index:
            if _is_mi_index:
                for _lvl in range(_df.index.nlevels):
                    _idx_spec_for_level.append(len(_col_kinds))
                    _lev_series = pd.Series(_df.index.get_level_values(_lvl))
                    if not _append_lx_series(_lev_series, _idx_user_fmt):
                        return False, None
            elif isinstance(_df.index, pd.RangeIndex):
                _idx_spec_for_level.append(len(_col_kinds))
                _r = _df.index
                _push_num(
                    np.arange(
                        int(_r.start),
                        int(_r.start) + int(_r.step) * _n,
                        int(_r.step),
                        dtype=np.int64,
                    )
                )
                _col_kinds.append(1)
                if _idx_user_fmt is not None:
                    # formatted labels need boxed path; redo via boxed
                    _col_kinds.pop()
                    _num_arrays.pop()
                    _num_validity.pop()
                    _num_has.pop()
                    _num_voffs.pop()
                    _vals = list(_df.index)
                    if not _append_boxed_lx(_vals, _idx_user_fmt):
                        return False, None
            else:
                _idx_spec_for_level.append(len(_col_kinds))
                if not _append_lx_series(pd.Series(_df.index), _idx_user_fmt):
                    return False, None
        # level lengths for sparsify structure
        try:
            from pandas.io.formats.style_render import (
                _get_level_lengths as _gll_lx,
            )

            _col_lengths = _gll_lx(_sel_columns, _sparse_columns, _nsel, [])
            _idx_lengths = _gll_lx(_df.index, _sparse_index, _n, [])
        except Exception:
            return False, None
        _n_index_levels = int(_df.index.nlevels)
        _visible_index_levels = (
            list(range(_n_index_levels)) if _show_index else []
        )
        # head rows
        _head_rows = []
        _hide_columns = _header_param is False
        if not _hide_columns:
            _clabels_by_level = [
                list(_sel_columns.get_level_values(_lvl))
                for _lvl in range(_sel_columns.nlevels)
            ]
            if _header_list is not None:
                _clabels_by_level = [_header_list]
            for _r in range(_sel_columns.nlevels):
                _row = []
                for _ in range(max(len(_visible_index_levels) - 1, 0)):
                    _row.append((1, -1, 0, 0, "", False))
                if _visible_index_levels:
                    _nm = _sel_columns.names[_r]
                    _row.append(
                        (1, -1, 0, 0, "" if _nm is None else str(_nm), False)
                    )
                for _c in range(_nsel):
                    if (_r, _c) in _col_lengths:
                        _lab = _clabels_by_level[_r][_c]
                        _txt = _styler_format(_lab, _cols_user_fmt)
                        _row.append(
                            (1, -1, int(_col_lengths.get((_r, _c), 1)), 0, _txt, False)
                        )
                _head_rows.append(_row)
        _show_names_row = (
            _show_index
            and not _hide_index_names
            and _df.index.names
            and any(_nm is not None for _nm in _df.index.names)
        )
        if _show_names_row:
            _row = [
                (1, -1, 0, 0, "" if _nm is None else str(_nm), False)
                for _nm in _df.index.names
            ]
            _row.extend([(1, -1, 0, 0, "", False)] * _nsel)
            _head_rows.append(_row)
        # body rows
        _body_rows = []
        for _r in range(_n):
            _row = []
            if _show_index:
                for _lvl in _visible_index_levels:
                    _sp = _idx_lengths.get((_lvl, _r))
                    if _sp is not None:
                        _row.append(
                            (
                                0,
                                _idx_spec_for_level[_lvl],
                                0,
                                int(_sp),
                                "",
                                bool(_bold_rows),
                            )
                        )
                    else:
                        _row.append((1, -1, 0, 0, "", bool(_bold_rows)))
            for _ci in range(_nsel):
                _row.append((0, _data_spec_pos[_ci], 0, 0, "", False))
            _body_rows.append(_row)
        # clines (skip-last;data when multirow and MI index)
        _clines = []
        if _multirow and _is_mi_index and _show_index and _n > 0:
            _cdict = {}
            for _rn in range(_n):
                for _lvln, _lvl in enumerate(_visible_index_levels):
                    if _lvl == _n_index_levels - 1:
                        continue
                    _il = _idx_lengths.get((_lvl, _rn))
                    if _il is not None:
                        _key = _rn + int(_il)
                        _cdict.setdefault(_key, []).append(
                            f"\\cline{{{_lvln + 1}-{len(_visible_index_levels) + _nsel}}}"
                        )
            _clines = [(int(_k), list(_v)) for _k, _v in _cdict.items()]
        # column format
        if _column_format_param is not None:
            _colspec = _column_format_param
        else:
            _colspec = "l" * len(_visible_index_levels)

            def _is_numeric_col(_s):
                _dt = _s.dtype
                if isinstance(_dt, np.dtype):
                    return _dt.kind in "iufbc"
                if HAS_PYARROW and isinstance(_dt, pd.ArrowDtype):
                    _t = _dt.pyarrow_dtype
                    return (
                        pa.types.is_integer(_t)
                        or pa.types.is_unsigned_integer(_t)
                        or pa.types.is_floating(_t)
                        or pa.types.is_boolean(_t)
                    )
                from pandas.core.dtypes.dtypes import (
                    BaseMaskedDtype as _MaskedDtLX2,
                )

                if isinstance(_dt, _MaskedDtLX2):
                    return _dt.kind in "iufb"
                return False

            for _pos in _sel_positions:
                _colspec += "r" if _is_numeric_col(_df.iloc[:, _pos]) else "l"
        _multicol_naive = not _multicolumn
        _naive_left = _multicol_naive and _multicol_fmt == "l"
        try:
            _lx_bytes = _core.format_latex(
                bool(_longtable),
                int(_caption_kind),
                _caption_long,
                _caption_short,
                _label is not None and _label != "",
                _label or "",
                _position is not None and _position != "",
                _position or "",
                _colspec,
                bool(_escape_eff),
                _na_rep,
                _decimal,
                bool(_bold_rows),
                bool(_multirow),
                bool(_multicol_naive),
                bool(_naive_left),
                _multicol_fmt,
                _head_rows,
                _body_rows,
                _clines,
                _col_kinds,
                _num_arrays,
                _num_validity,
                _num_has,
                _num_voffs,
                _str_offs,
                _str_datas,
                _str_vals,
                _str_has,
                _str_voffs,
                _box_tokens,
                int(_n),
                int(_prec),
            )
        except Exception:
            return False, None
        if buf is None:
            try:
                return True, _lx_bytes.decode("utf-8")
            except Exception:
                return False, None
        try:
            with open(buf, "wb") as _f:
                _f.write(_lx_bytes)
        except Exception:
            return False, None
        return True, None
    def to_latex(self, buf=None, **kwargs):
        _handled, _ret = self._try_native_to_latex(buf, kwargs)
        if _handled:
            return _ret
        return self.to_pandas(copy=False).to_latex(buf, **kwargs)

    def to_markdown(self, buf=None, **kwargs):
        _handled, _ret = self._try_native_to_markdown(buf, kwargs)
        if _handled:
            return _ret
        return self.to_pandas(copy=False).to_markdown(buf, **kwargs)

    def _try_native_to_markdown(self, buf, kwargs):
        """Rust markdown writer (format_markdown kernel) for the
        tabulate pipe/github subset of pandas to_markdown: default
        numalign=decimal/stralign=left, floatfmt specs, headers
        keys/list/None. Returns (handled, result); result is the
        markdown string when buf is None, else None after writing
        the file. Anything outside the subset delegates to pandas
        (which also reproduces tabulate errors)."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return False, None
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return False, None
        if set(kwargs) - {
            "mode", "index", "storage_options", "tablefmt", "headers",
            "floatfmt", "intfmt", "missingval", "numalign", "stralign",
            "colalign", "maxcolwidths", "maxheadercolwidths",
            "disable_numparse", "rowalign", "showindex",
        }:
            return False, None
        if "showindex" in kwargs:
            return False, None
        _mode = kwargs.get("mode", "wt")
        if _mode not in ("wt", "w"):
            return False, None
        if kwargs.get("storage_options", None) is not None:
            return False, None
        _index_param = kwargs.get("index", True)
        if _index_param is not None and not isinstance(
            _index_param, (bool, np.bool_)
        ):
            return False, None
        _show_index = bool(_index_param)
        _tablefmt = kwargs.get("tablefmt", "pipe")
        if _tablefmt not in ("pipe", "github"):
            return False, None
        _ff = kwargs.get("floatfmt", None)
        _ff_spec = "g"
        if _ff is not None:
            import re as _re

            if not isinstance(_ff, str) or not _re.fullmatch(
                r"([+\- ])?(#)?(0)?(\d*)([, _])?(?:\.(\d+))?([fFeEgG%])?",
                _ff,
            ):
                return False, None
            _ff_spec = _ff
        if "intfmt" in kwargs and kwargs["intfmt"] != "":
            return False, None
        if "missingval" in kwargs and kwargs["missingval"] != "":
            return False, None
        _numalign = kwargs.get("numalign", None)
        if _numalign not in (None, "decimal", "right"):
            return False, None
        _decimal = _numalign != "right"
        if kwargs.get("stralign", None) not in (None, "left"):
            return False, None
        if any(
            k in kwargs
            for k in ("colalign", "maxcolwidths", "maxheadercolwidths", "rowalign")
        ):
            return False, None
        if kwargs.get("disable_numparse", False):
            return False, None
        import os as _os
        from pathlib import Path as _Path

        if buf is not None and not isinstance(buf, (str, _Path, _os.PathLike)):
            return False, None
        _df = self._df
        _n = len(_df)
        if _n == 0:
            return False, None
        _ncols = len(_df.columns)
        if _ncols == 0 and not _show_index:
            return False, None
        _headers_kw = kwargs.get("headers", "keys")
        _has_headers = _headers_kw is not None
        if isinstance(_headers_kw, str) and _headers_kw == "keys":
            if not (
                _ncols > 0
                or (_show_index and _df.index.name is not None)
            ):
                _has_headers = False
        _idx_header = ""
        if isinstance(_headers_kw, str):
            if _headers_kw != "keys":
                return False, None
            _headers_list = [str(c) for c in _df.columns]
            if _show_index and _df.index.name is not None:
                _idx_header = str(_df.index.name)
        elif isinstance(_headers_kw, (list, tuple)):
            if any(not isinstance(h, str) for h in _headers_kw):
                return False, None
            if len(_headers_kw) != _ncols + (1 if _show_index else 0):
                return False, None
            if _show_index:
                _idx_header = _headers_kw[0]
                _headers_list = list(_headers_kw[1:])
            else:
                _headers_list = list(_headers_kw)
        else:
            return False, None
        if any(
            ("\n" in h or "\r" in h or "\x1b" in h)
            for h in [*_headers_list, _idx_header]
        ):
            return False, None
        _col_kinds = []
        _col_aligns = []
        _num_arrays = []
        _num_validity = []
        _num_has = []
        _num_voffs = []
        _str_offs = []
        _str_datas = []
        _str_vals = []
        _str_has = []
        _str_voffs = []
        _box_tokens = []
        _tok2code = {}
        _empty_u8 = np.empty(0, dtype=np.uint8)

        def _push_num(_arr, _val=None):
            _num_arrays.append(np.ascontiguousarray(_arr))
            if _val is None:
                _num_validity.append(_empty_u8)
                _num_has.append(False)
                _num_voffs.append(0)
            else:
                _num_validity.append(np.ascontiguousarray(_val[0]))
                _num_has.append(bool(_val[1]))
                _num_voffs.append(int(_val[2]))

        def _arrow_validity(_s):
            try:
                _ch = _s.array.__arrow_array__().combine_chunks()
                _bufs = _ch.buffers()
                if _bufs[0] is None:
                    return (_empty_u8, False, 0)
                return (
                    np.frombuffer(_bufs[0], dtype=np.uint8),
                    True,
                    int(_ch.offset),
                )
            except Exception:
                return None

        def _arrow_data(_s, _npdt):
            try:
                _ch = _s.array.__arrow_array__().combine_chunks()
                _bufs = _ch.buffers()
                if _bufs[1] is None:
                    return None
                _off = int(_ch.offset)
                return np.frombuffer(_bufs[1], dtype=_npdt)[_off : _off + len(_ch)]
            except Exception:
                return None

        def _isint_py(_x):
            if type(_x) is int:
                return True
            if isinstance(_x, np.integer):
                return True
            if isinstance(_x, (str, bytes)):
                try:
                    int(_x)
                    return True
                except Exception:
                    return False
            return False

        def _isnumber_py(_x):
            if isinstance(_x, (bool, np.bool_)):
                return False
            if isinstance(_x, (int, float, np.integer, np.floating)):
                return True
            if isinstance(_x, (str, bytes)):
                _sx = _x.decode("ascii", "ignore") if isinstance(_x, bytes) else _x
                try:
                    _v = float(_sx)
                except Exception:
                    return False
                if np.isinf(_v) or np.isnan(_v):
                    return _sx.lower() in ("inf", "-inf", "nan")
                return True
            return False

        def _tab_rank(_x):
            if _x is None:
                return 0
            if hasattr(_x, "isoformat"):
                return 5
            if isinstance(_x, (bool, np.bool_)):
                return 1
            if _isint_py(_x):
                return 2
            if _isnumber_py(_x):
                return 3
            if isinstance(_x, (bytes, bytearray)):
                return 4
            return 5

        def _append_boxed_md(_vals):
            try:
                _uniques = {}
                _order = []
                for _x in _vals:
                    if _x is None:
                        _k = (0,)
                    elif _x is pd.NA:
                        _k = (1,)
                    elif _x is pd.NaT:
                        _k = (2,)
                    elif isinstance(_x, (float, np.floating)) and bool(
                        np.isnan(_x)
                    ):
                        _k = (3,)
                    else:
                        _k = (4, type(_x), _x)
                    if _k not in _uniques:
                        _uniques[_k] = _x
                        _order.append(_k)
                _rank = 1
                for _x in _uniques.values():
                    _r = _tab_rank(_x)
                    if _r > _rank:
                        _rank = _r
                _coltype = {1: "bool", 2: "int", 3: "float", 4: "bytes"}.get(
                    _rank, "str"
                )

                def _md_token(_x):
                    if _x is None:
                        return ""
                    if _coltype == "float":
                        return format(float(_x), _ff_spec)
                    if _coltype == "int":
                        return format(_x, "")
                    if _coltype == "bytes":
                        try:
                            return str(_x, "ascii")
                        except Exception:
                            return str(_x)
                    return str(_x)

                _tokmap = {}
                for _k in _order:
                    _tok = _md_token(_uniques[_k])
                    if "\x1b" in _tok:
                        return None
                    _tokmap[_k] = _tok
                _codes = np.empty(len(_vals), dtype=np.int64)
                for _i, _x in enumerate(_vals):
                    if _x is None:
                        _k = (0,)
                    elif _x is pd.NA:
                        _k = (1,)
                    elif _x is pd.NaT:
                        _k = (2,)
                    elif isinstance(_x, (float, np.floating)) and bool(
                        np.isnan(_x)
                    ):
                        _k = (3,)
                    else:
                        _k = (4, type(_x), _x)
                    _tok = _tokmap[_k]
                    _g = _tok2code.get(_tok)
                    if _g is None:
                        _g = len(_box_tokens)
                        _tok2code[_tok] = _g
                        _box_tokens.append(_tok)
                    _codes[_i] = _g
                _push_num(_codes)
                _col_kinds.append(7)
                return _coltype
            except Exception:
                return None

        def _append_md(_s):
            _dt = _s.dtype
            try:
                if isinstance(_dt, pd.CategoricalDtype):
                    _internal = _s.array._internal_get_values()
                    if isinstance(_internal, pd.MultiIndex):
                        return None
                    return _append_md(pd.Series(_internal))
                if isinstance(_dt, pd.DatetimeTZDtype):
                    _wall = _s.dt.tz_localize(None)
                    _wall_ns = np.ascontiguousarray(
                        _wall.to_numpy(dtype="datetime64[ns]", copy=False).view(
                            "int64"
                        )
                    )
                    _utc_arr = _s.to_numpy(dtype="datetime64[ns]", copy=False)
                    if getattr(_utc_arr.dtype, "kind", None) != "M":
                        return None
                    _utc_ns = np.ascontiguousarray(_utc_arr.view("int64"))
                    _valid = _wall_ns != np.iinfo(np.int64).min
                    _diff = np.zeros(len(_s), dtype=np.int64)
                    if _valid.any():
                        _diff[_valid] = _wall_ns[_valid] - _utc_ns[_valid]
                        if bool(((_diff[_valid] % 1_000_000_000) != 0).any()):
                            return None
                    _push_num(_wall_ns)
                    _push_num(np.ascontiguousarray(_diff // 1_000_000_000))
                    _col_kinds.append(6)
                    return "str"
                if HAS_PYARROW and isinstance(_dt, pd.ArrowDtype):
                    _t = _dt.pyarrow_dtype
                    _chunked = _s.array.__arrow_array__()
                    if pa.types.is_string(_t) or pa.types.is_large_string(_t):
                        if _chunked.null_count:
                            return None
                        _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_s)
                        _str_offs.append(np.ascontiguousarray(_o))
                        _str_datas.append(np.ascontiguousarray(_d))
                        _str_vals.append(np.ascontiguousarray(_v2))
                        _str_has.append(bool(_hv))
                        _str_voffs.append(int(_vo))
                        _col_kinds.append(3)
                        return "str"
                    if pa.types.is_boolean(_t):
                        if _chunked.null_count:
                            return None
                        if _all_bool:
                            _chb = _chunked.combine_chunks()
                            _pk = np.frombuffer(_chb.buffers()[1], dtype=np.uint8)
                            _data = np.unpackbits(_pk, bitorder="little")[
                                _chb.offset : _chb.offset + len(_chb)
                            ].astype(np.float64)
                            _push_num(_data)
                            _col_kinds.append(0)
                            return "float"
                        _ch = _chunked.combine_chunks()
                        _packed = np.frombuffer(_ch.buffers()[1], dtype=np.uint8)
                        _data = np.unpackbits(_packed, bitorder="little")[
                            _ch.offset : _ch.offset + len(_ch)
                        ].astype(np.uint8)
                        _push_num(_data)
                        _col_kinds.append(2)
                        return "bool"
                    if pa.types.is_timestamp(_t):
                        if _t.tz is not None:
                            if _chunked.null_count:
                                return None
                            return _append_md(
                                _s.astype(
                                    pd.DatetimeTZDtype(unit=_t.unit, tz=_t.tz)
                                )
                            )
                        _arr = _s.to_numpy(dtype="datetime64[ns]", copy=False)
                        if getattr(_arr.dtype, "kind", None) != "M":
                            return None
                        if _ns_float_mode:
                            _iv = np.ascontiguousarray(_arr).view("int64")
                            _fv = _iv.astype(np.float64)
                            _fv[_iv == np.iinfo(np.int64).min] = np.nan
                            _push_num(_fv)
                            _col_kinds.append(0)
                            return "float"
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _col_kinds.append(4)
                        return "str"
                    if pa.types.is_duration(_t):
                        _arr = _s.to_numpy(dtype="timedelta64[ns]", copy=False)
                        if getattr(_arr.dtype, "kind", None) != "m":
                            return None
                        if _ns_float_mode:
                            _iv = np.ascontiguousarray(_arr).view("int64")
                            _fv = _iv.astype(np.float64)
                            _fv[_iv == np.iinfo(np.int64).min] = np.nan
                            _push_num(_fv)
                            _col_kinds.append(0)
                            return "float"
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _col_kinds.append(5)
                        return "str"
                    if pa.types.is_date32(_t):
                        _val = _arrow_validity(_s)
                        if _val is None:
                            return None
                        _data = _arrow_data(_s, np.dtype("int32"))
                        if _data is None:
                            return None
                        if _val[1]:
                            _bits = np.unpackbits(_val[0])[
                                _val[2] : _val[2] + len(_s)
                            ].astype(bool)
                            _validv = _data[_bits]
                        else:
                            _validv = _data
                        if len(_validv) and (
                            int(_validv.min()) < -719162
                            or int(_validv.max()) > 2932896
                        ):
                            return None
                        _push_num(_data, _val)
                        _col_kinds.append(8)
                        return "str"
                    _npdt = _ARROW_NUMPY_DTYPE.get(str(_t))
                    if _npdt is None or _chunked.null_count:
                        return None
                    _data = _arrow_data(_s, _npdt)
                    if _data is None:
                        return None
                    _push_num(_data)
                    if _npdt.kind == "f":
                        _col_kinds.append(0)
                        return "float"
                    _col_kinds.append(1)
                    return "int"
                if isinstance(_dt, pd.StringDtype):
                    if _dt.storage == "pyarrow":
                        if bool(_s.isna().any()):
                            return None
                        _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_s)
                        _str_offs.append(np.ascontiguousarray(_o))
                        _str_datas.append(np.ascontiguousarray(_d))
                        _str_vals.append(np.ascontiguousarray(_v2))
                        _str_has.append(bool(_hv))
                        _str_voffs.append(int(_vo))
                        _col_kinds.append(3)
                        return "str"
                    if _dt.storage == "pyarrow_numpy":
                        return None
                    return _append_boxed_md(
                        list(np.asarray(_s.array, dtype=object))
                    )
                from pandas.core.dtypes.dtypes import BaseMaskedDtype as _MaskedDtMD

                if isinstance(_dt, _MaskedDtMD):
                    if bool(_s.isna().any()):
                        return None
                    if _dt.kind in "iu":
                        _push_num(_s.to_numpy(dtype=np.int64, copy=False))
                        _col_kinds.append(1)
                        return "int"
                    if _dt.kind == "f":
                        _push_num(_s.to_numpy(dtype=np.float64, copy=False))
                        _col_kinds.append(0)
                        return "float"
                    if _dt.kind == "b":
                        _push_num(_s.to_numpy(dtype=np.uint8, copy=False))
                        _col_kinds.append(2)
                        return "bool"
                    return None
                if isinstance(_dt, np.dtype):
                    if _dt.kind in "iu":
                        _push_num(_s.to_numpy(copy=False))
                        _col_kinds.append(1)
                        return "int"
                    if _dt.kind == "f" and _dt.itemsize in (4, 8):
                        _push_num(_s.to_numpy(copy=False))
                        _col_kinds.append(0)
                        return "float"
                    if _dt.kind == "b":
                        if _all_bool:
                            _push_num(
                                _s.to_numpy(dtype=np.float64, copy=False)
                            )
                            _col_kinds.append(0)
                            return "float"
                        _push_num(_s.to_numpy(dtype=np.uint8, copy=False))
                        _col_kinds.append(2)
                        return "bool"
                    if _dt.kind == "M":
                        _arr = _s.to_numpy(dtype="datetime64[ns]", copy=False)
                        if _ns_float_mode:
                            _iv = np.ascontiguousarray(_arr).view("int64")
                            _fv = _iv.astype(np.float64)
                            _fv[_iv == np.iinfo(np.int64).min] = np.nan
                            _push_num(_fv)
                            _col_kinds.append(0)
                            return "float"
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _col_kinds.append(4)
                        return "str"
                    if _dt.kind == "m":
                        _arr = _s.to_numpy(dtype="timedelta64[ns]", copy=False)
                        if _ns_float_mode:
                            _iv = np.ascontiguousarray(_arr).view("int64")
                            _fv = _iv.astype(np.float64)
                            _fv[_iv == np.iinfo(np.int64).min] = np.nan
                            _push_num(_fv)
                            _col_kinds.append(0)
                            return "float"
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _col_kinds.append(5)
                        return "str"
                    if _dt.kind == "O":
                        return _append_boxed_md(list(_s))
                    return None
                return None
            except Exception:
                return None

        def _align_for(_coltype):
            if _coltype in ("int", "float"):
                return 2 if _decimal else 1
            return 0

        def _is_ns_dtlike(_s):
            _dt = _s.dtype
            if isinstance(_dt, np.dtype) and _dt.kind in "Mm":
                return _dt.str.endswith("[ns]")
            if HAS_PYARROW and isinstance(_dt, pd.ArrowDtype):
                _t = _dt.pyarrow_dtype
                if pa.types.is_timestamp(_t):
                    return _t.tz is None and _t.unit == "ns"
                if pa.types.is_duration(_t):
                    return _t.unit == "ns"
            return False

        _all_bool = _ncols > 0 and all(
            _df.iloc[:, _i].dtype.kind == "b"
            for _i in range(_ncols)
        )
        _ns_float_mode = (
            _ncols > 0
            and all(_is_ns_dtlike(_df.iloc[:, _i]) for _i in range(_ncols))
            and len({_df.iloc[:, _i].dtype.kind for _i in range(_ncols)}) == 1
        )
        for _pos in range(_ncols):
            _ct = _append_md(_df.iloc[:, _pos])
            if _ct is None:
                return False, None
            _col_aligns.append(_align_for(_ct))
        _idx_spec_pos = -1
        if _show_index:
            _idx_spec_pos = len(_col_kinds)
            if isinstance(_df.index, pd.MultiIndex):
                _ct = _append_boxed_md(list(_df.index))
            elif isinstance(_df.index, pd.RangeIndex):
                _r = _df.index
                _push_num(
                    np.arange(
                        int(_r.start),
                        int(_r.start) + int(_r.step) * _n,
                        int(_r.step),
                        dtype=np.int64,
                    )
                )
                _col_kinds.append(1)
                _ct = "int"
            else:
                _ct = _append_md(pd.Series(_df.index))
            if _ct is None:
                return False, None
            _col_aligns.append(_align_for(_ct))
        try:
            import importlib.util as _ilu

            _wide_mode = _ilu.find_spec("wcwidth") is not None
            _md_bytes = _core.format_markdown(
                _tablefmt == "github",
                bool(_has_headers),
                _ff_spec,
                bool(_decimal),
                _headers_list,
                _idx_header,
                bool(_show_index),
                int(_idx_spec_pos),
                _col_kinds,
                _col_aligns,
                _num_arrays,
                _num_validity,
                _num_has,
                _num_voffs,
                _str_offs,
                _str_datas,
                _str_vals,
                _str_has,
                _str_voffs,
                _box_tokens,
                int(_n),
                bool(_wide_mode),
            )
        except Exception:
            return False, None
        if buf is None:
            try:
                return True, _md_bytes.decode("utf-8")
            except Exception:
                return False, None
        try:
            with open(buf, "wb") as _f:
                _f.write(_md_bytes)
        except Exception:
            return False, None
        return True, None

    def _try_native_to_xml(self, path_or_buf, kwargs):
        """Rust XML writer (format_xml kernel) for the pandas
        to_xml lxml subset: pipe-like row/element structure with
        attr/elem columns, namespaces/prefix, pretty printing.
        Returns (handled, result); result is the XML string when
        path_or_buf is None, else None after writing the file.
        Anything outside the subset delegates to pandas (which
        also reproduces lxml errors)."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return False, None
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return False, None
        if set(kwargs) - {
            "index", "root_name", "row_name", "na_rep", "attr_cols",
            "elem_cols", "namespaces", "prefix", "encoding",
            "xml_declaration", "pretty_print", "parser", "stylesheet",
            "compression", "storage_options",
        }:
            return False, None
        _parser = kwargs.get("parser", "lxml")
        if _parser == "etree":
            return False, None
        if _parser != "lxml":
            return False, None
        import importlib.util as _ilu

        if _ilu.find_spec("lxml") is None:
            return False, None
        if kwargs.get("stylesheet", None) is not None:
            return False, None
        if kwargs.get("storage_options", None) is not None:
            return False, None
        _comp = kwargs.get("compression", "infer")
        if _comp not in (None, "infer"):
            return False, None
        import os as _os
        from pathlib import Path as _Path

        if path_or_buf is not None and not isinstance(
            path_or_buf, (str, _Path, _os.PathLike)
        ):
            return False, None
        if path_or_buf is not None and _comp in (None, "infer"):
            _suf = str(path_or_buf).lower()
            if _suf.endswith((".gz", ".bz2", ".xz", ".zst")):
                return False, None
        _index_param = kwargs.get("index", True)
        if _index_param is not None and not isinstance(
            _index_param, (bool, np.bool_)
        ):
            return False, None
        _show_index = bool(_index_param)
        _root_name = kwargs.get("root_name", "data")
        _row_name = kwargs.get("row_name", "row")
        if not isinstance(_root_name, (str, type(None))) or not isinstance(
            _row_name, (str, type(None))
        ):
            return False, None
        _na_rep = kwargs.get("na_rep", None)
        if _na_rep is not None and not isinstance(_na_rep, str):
            return False, None
        _encoding = kwargs.get("encoding", "utf-8")
        try:
            import codecs as _codecs

            _enc_name = _codecs.lookup(_encoding).name.lower()
        except Exception:
            return False, None
        if _enc_name not in ("utf-8", "utf8"):
            return False, None
        _decl_param = kwargs.get("xml_declaration", True)
        if _decl_param is True:
            _decl = True
        elif _decl_param is False or _decl_param is None:
            _decl = False
        else:
            return False, None
        _pp = kwargs.get("pretty_print", True)
        if _pp is None:
            _pretty = False
        elif isinstance(_pp, (bool, np.bool_)):
            _pretty = bool(_pp)
        else:
            return False, None
        _namespaces = kwargs.get("namespaces", None)
        _prefix = kwargs.get("prefix", None)
        if _prefix is not None and not isinstance(_prefix, str):
            return False, None
        if _namespaces is not None:
            if not isinstance(_namespaces, dict):
                return False, None
            if any(
                not (k is None or isinstance(k, str)) or not isinstance(v, str)
                for k, v in _namespaces.items()
            ):
                return False, None
            if _prefix and _prefix not in _namespaces:
                return False, None
        _attr_cols = kwargs.get("attr_cols", None)
        _elem_cols = kwargs.get("elem_cols", None)
        for _cc in (_attr_cols, _elem_cols):
            if _cc is not None and not isinstance(_cc, (list, tuple)):
                return False, None
        _df = self._df
        _n = len(_df)
        if _n == 0:
            return False, None
        try:
            _dfx = _df.reset_index() if _show_index else _df
        except Exception:
            return False, None
        if _dfx.columns.duplicated().any():
            return False, None

        def _flat_name(_col):
            if isinstance(_col, tuple):
                if "" in _col:
                    return "".join(str(c) for c in _col).strip()
                return "_".join(str(c) for c in _col).strip()
            return _col

        def _valid_name(_s):
            return (
                isinstance(_s, str)
                and len(_s) > 0
                and (_s[0].isalpha() or _s[0] == "_")
                and all(c.isalnum() or c in "_.-" for c in _s)
            )

        _root_local = "None" if _root_name is None else _root_name
        _row_local = "None" if _row_name is None else _row_name
        if not _valid_name(_root_local) or not _valid_name(_row_local):
            return False, None
        if _prefix and _namespaces and not _valid_name(_prefix):
            return False, None
        _flat_names = []
        for _c in _dfx.columns:
            _f = _flat_name(_c)
            if not isinstance(_f, str) or not _valid_name(_f):
                return False, None
            _flat_names.append(_f)
        _qprefix = ""
        _root_attrs = []
        if _namespaces:
            _items = [(k, v) for k, v in _namespaces.items() if k != ""]
            if "" in _namespaces:
                _items = [(k, v) for k, v in _items if k is not None] + [
                    (None, _namespaces[""])
                ]
            _root_attrs = [
                (f"xmlns:{k}" if k else "xmlns", v) for k, v in _items
            ]
            if _prefix:
                _qprefix = f"{_prefix}:"
        _root_tag = f"{_qprefix}{_root_local}"
        _row_tag = f"{_qprefix}{_row_local}"
        _orig_cols = list(_df.columns)
        _idx_cols = (
            [c for c in _dfx.columns if c not in _orig_cols]
            if _show_index
            else []
        )
        _attr_list = list(_attr_cols) if _attr_cols else []
        _elem_list = list(_elem_cols) if _elem_cols else []
        if _attr_list:
            _attr_list = _idx_cols + _attr_list
        if _elem_list:
            _elem_list = _idx_cols + _elem_list
        if not _attr_list and not _elem_list:
            _elem_list = list(_dfx.columns)
        for _c in [*_attr_list, *_elem_list]:
            if _c not in _dfx.columns:
                return False, None
        _col_kinds = []
        _num_arrays = []
        _num_validity = []
        _num_has = []
        _num_voffs = []
        _str_offs = []
        _str_datas = []
        _str_vals = []
        _str_has = []
        _str_voffs = []
        _box_tokens = []
        _tok2code = {}
        _empty_u8 = np.empty(0, dtype=np.uint8)
        _NA_MARKER = "\x00NA"

        def _push_num(_arr, _val=None):
            _num_arrays.append(np.ascontiguousarray(_arr))
            if _val is None:
                _num_validity.append(_empty_u8)
                _num_has.append(False)
                _num_voffs.append(0)
            else:
                _num_validity.append(np.ascontiguousarray(_val[0]))
                _num_has.append(bool(_val[1]))
                _num_voffs.append(int(_val[2]))

        def _isna_scalar(_x):
            try:
                _r = pd.isna(_x)
            except Exception:
                return False
            return _r is True or (isinstance(_r, np.bool_) and bool(_r))

        def _xml_token(_x):
            if isinstance(_x, (list, tuple, np.ndarray)):
                raise TypeError("list-like cell values delegate")
            if _isna_scalar(_x):
                return _na_rep if _na_rep is not None else _NA_MARKER
            _t = str(_x)
            if any((ord(c) < 0x20 and c not in "\t\n\r") for c in _t):
                raise TypeError("control char delegates")
            return _t

        def _append_boxed_xml(_vals):
            try:
                _codes = np.empty(len(_vals), dtype=np.int64)
                _local = {}
                for _i, _x in enumerate(_vals):
                    if _isna_scalar(_x):
                        _k = (99,)
                    elif isinstance(_x, (bytes, bytearray)):
                        _k = (4, type(_x), bytes(_x))
                    else:
                        _k = (4, type(_x), _x)
                    _tok = _local.get(_k)
                    if _tok is None:
                        _tok = _xml_token(_x)
                        _local[_k] = _tok
                    _g = _tok2code.get(_tok)
                    if _g is None:
                        _g = len(_box_tokens)
                        _tok2code[_tok] = _g
                        _box_tokens.append(_tok)
                    _codes[_i] = _g
                _push_num(_codes)
                _col_kinds.append(7)
                return True
            except Exception:
                return False

        def _arrow_validity2(_s):
            try:
                _ch = _s.array.__arrow_array__().combine_chunks()
                _bufs = _ch.buffers()
                if _bufs[0] is None:
                    return (_empty_u8, False, 0)
                return (
                    np.frombuffer(_bufs[0], dtype=np.uint8),
                    True,
                    int(_ch.offset),
                )
            except Exception:
                return None

        def _arrow_data2(_s, _npdt):
            try:
                _ch = _s.array.__arrow_array__().combine_chunks()
                _bufs = _ch.buffers()
                if _bufs[1] is None:
                    return None
                _off = int(_ch.offset)
                return np.frombuffer(_bufs[1], dtype=_npdt)[_off : _off + len(_ch)]
            except Exception:
                return None

        def _str_buffers_ok(_s):
            try:
                _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_s)
                _arr = np.frombuffer(bytes(_d), dtype=np.uint8)
                if bool(
                    (
                        (_arr < 0x20) & (_arr != 9) & (_arr != 10) & (_arr != 13)
                    ).any()
                ):
                    return None
                return (_o, _d, _v2, _hv, _vo)
            except Exception:
                return None

        def _append_xml_series(_s):
            _dt = _s.dtype
            try:
                if isinstance(_dt, pd.CategoricalDtype):
                    _internal = _s.array._internal_get_values()
                    if isinstance(_internal, pd.MultiIndex):
                        return False
                    return _append_xml_series(pd.Series(_internal))
                if isinstance(_dt, pd.DatetimeTZDtype):
                    _wall = _s.dt.tz_localize(None)
                    _wall_ns = np.ascontiguousarray(
                        _wall.to_numpy(dtype="datetime64[ns]", copy=False).view("int64")
                    )
                    _utc_arr = _s.to_numpy(dtype="datetime64[ns]", copy=False)
                    if getattr(_utc_arr.dtype, "kind", None) != "M":
                        return False
                    _utc_ns = np.ascontiguousarray(_utc_arr.view("int64"))
                    _valid = _wall_ns != np.iinfo(np.int64).min
                    _diff = np.zeros(len(_s), dtype=np.int64)
                    if _valid.any():
                        _diff[_valid] = _wall_ns[_valid] - _utc_ns[_valid]
                        if bool(((_diff[_valid] % 1_000_000_000) != 0).any()):
                            return False
                    _push_num(_wall_ns)
                    _push_num(np.ascontiguousarray(_diff // 1_000_000_000))
                    _col_kinds.append(6)
                    return True
                if HAS_PYARROW and isinstance(_dt, pd.ArrowDtype):
                    _t = _dt.pyarrow_dtype
                    _chunked = _s.array.__arrow_array__()
                    if pa.types.is_string(_t) or pa.types.is_large_string(_t):
                        if _chunked.null_count:
                            return _append_boxed_xml(
                                list(np.asarray(_s.array, dtype=object))
                            )
                        _sb = _str_buffers_ok(_s)
                        if _sb is None:
                            return False
                        _o, _d, _v2, _hv, _vo = _sb
                        _str_offs.append(np.ascontiguousarray(_o))
                        _str_datas.append(np.ascontiguousarray(_d))
                        _str_vals.append(np.ascontiguousarray(_v2))
                        _str_has.append(bool(_hv))
                        _str_voffs.append(int(_vo))
                        _col_kinds.append(3)
                        return True
                    if pa.types.is_boolean(_t):
                        if _chunked.null_count:
                            return _append_boxed_xml(
                                list(np.asarray(_s.array, dtype=object))
                            )
                        _ch = _chunked.combine_chunks()
                        _packed = np.frombuffer(_ch.buffers()[1], dtype=np.uint8)
                        _data = np.unpackbits(_packed, bitorder="little")[
                            _ch.offset : _ch.offset + len(_ch)
                        ].astype(np.uint8)
                        _push_num(_data)
                        _col_kinds.append(2)
                        return True
                    if pa.types.is_timestamp(_t):
                        if _t.tz is not None:
                            return _append_xml_series(
                                _s.astype(pd.DatetimeTZDtype(unit=_t.unit, tz=_t.tz))
                            )
                        _arr = _s.to_numpy(dtype="datetime64[ns]", copy=False)
                        if getattr(_arr.dtype, "kind", None) != "M":
                            return False
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _col_kinds.append(4)
                        return True
                    if pa.types.is_duration(_t):
                        _arr = _s.to_numpy(dtype="timedelta64[ns]", copy=False)
                        if getattr(_arr.dtype, "kind", None) != "m":
                            return False
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _col_kinds.append(5)
                        return True
                    if pa.types.is_date32(_t):
                        _val = _arrow_validity2(_s)
                        if _val is None:
                            return False
                        _data = _arrow_data2(_s, np.dtype("int32"))
                        if _data is None:
                            return False
                        if _val[1]:
                            _bits = np.unpackbits(_val[0])[
                                _val[2] : _val[2] + len(_s)
                            ].astype(bool)
                            _validv = _data[_bits]
                        else:
                            _validv = _data
                        if len(_validv) and (
                            int(_validv.min()) < -719162
                            or int(_validv.max()) > 2932896
                        ):
                            return False
                        _push_num(_data, _val)
                        _col_kinds.append(8)
                        return True
                    _npdt = _ARROW_NUMPY_DTYPE.get(str(_t))
                    if _npdt is None:
                        return False
                    if _chunked.null_count:
                        return _append_boxed_xml(
                            list(np.asarray(_s.array, dtype=object))
                        )
                    _data = _arrow_data2(_s, _npdt)
                    if _data is None:
                        return False
                    _push_num(_data)
                    _col_kinds.append(0 if _npdt.kind == "f" else 1)
                    return True
                if isinstance(_dt, pd.StringDtype):
                    if _dt.storage == "pyarrow":
                        if bool(_s.isna().any()):
                            return _append_boxed_xml(
                                list(np.asarray(_s.array, dtype=object))
                            )
                        _sb = _str_buffers_ok(_s)
                        if _sb is None:
                            return False
                        _o, _d, _v2, _hv, _vo = _sb
                        _str_offs.append(np.ascontiguousarray(_o))
                        _str_datas.append(np.ascontiguousarray(_d))
                        _str_vals.append(np.ascontiguousarray(_v2))
                        _str_has.append(bool(_hv))
                        _str_voffs.append(int(_vo))
                        _col_kinds.append(3)
                        return True
                    return _append_boxed_xml(
                        list(np.asarray(_s.array, dtype=object))
                    )
                from pandas.core.dtypes.dtypes import BaseMaskedDtype as _MaskedDtXML

                if isinstance(_dt, _MaskedDtXML):
                    if bool(_s.isna().any()):
                        return _append_boxed_xml(
                            list(np.asarray(_s.array, dtype=object))
                        )
                    if _dt.kind in "iu":
                        _push_num(_s.to_numpy(dtype=np.int64, copy=False))
                        _col_kinds.append(1)
                        return True
                    if _dt.kind == "f" and _dt.itemsize == 8:
                        _push_num(_s.to_numpy(dtype=np.float64, copy=False))
                        _col_kinds.append(0)
                        return True
                    if _dt.kind == "b":
                        _push_num(_s.to_numpy(dtype=np.uint8, copy=False))
                        _col_kinds.append(2)
                        return True
                    return _append_boxed_xml(
                        list(np.asarray(_s.array, dtype=object))
                    )
                if isinstance(_dt, np.dtype):
                    if _dt.kind in "iu":
                        _push_num(_s.to_numpy(copy=False))
                        _col_kinds.append(1)
                        return True
                    if _dt.kind == "f" and _dt.itemsize == 8:
                        _push_num(_s.to_numpy(copy=False))
                        _col_kinds.append(0)
                        return True
                    if _dt.kind == "b":
                        _push_num(_s.to_numpy(dtype=np.uint8, copy=False))
                        _col_kinds.append(2)
                        return True
                    if _dt.kind == "M":
                        _arr = _s.to_numpy(dtype="datetime64[ns]", copy=False)
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _col_kinds.append(4)
                        return True
                    if _dt.kind == "m":
                        _arr = _s.to_numpy(dtype="timedelta64[ns]", copy=False)
                        _push_num(np.ascontiguousarray(_arr).view("int64"))
                        _col_kinds.append(5)
                        return True
                    return _append_boxed_xml(list(_s))
                return _append_boxed_xml(
                    list(np.asarray(_s.array, dtype=object))
                )
            except Exception:
                return False

        for _pos in range(len(_dfx.columns)):
            if not _append_xml_series(_dfx.iloc[:, _pos]):
                return False, None
        _pos_of = {}
        for _i, _c in enumerate(_dfx.columns):
            _pos_of[_c] = _i
        _cells_plan = []
        for _c in _attr_list:
            _cells_plan.append(
                (int(_pos_of[_c]), _flat_name(_c), True)
            )
        for _c in _elem_list:
            _cells_plan.append(
                (int(_pos_of[_c]), _flat_name(_c), False)
            )
        try:
            _xml_bytes = _core.format_xml(
                bool(_decl),
                bool(_pretty),
                _root_tag,
                _row_tag,
                _root_attrs,
                _qprefix,
                _cells_plan,
                _col_kinds,
                _num_arrays,
                _num_validity,
                _num_has,
                _num_voffs,
                _str_offs,
                _str_datas,
                _str_vals,
                _str_has,
                _str_voffs,
                _box_tokens,
                _na_rep or "",
                _na_rep is None,
                int(_n),
            )
        except Exception:
            return False, None
        if path_or_buf is None:
            try:
                return True, _xml_bytes.decode("utf-8")
            except Exception:
                return False, None
        try:
            with open(path_or_buf, "wb") as _f:
                _f.write(_xml_bytes + (b"\n" if _pretty else b""))
        except Exception:
            return False, None
        return True, None
    def to_xml(self, path_or_buf=None, **kwargs):
        _handled, _ret = self._try_native_to_xml(path_or_buf, kwargs)
        if _handled:
            return _ret
        return self.to_pandas(copy=False).to_xml(path_or_buf, **kwargs)

    def to_sql(self, name, con=None, schema=None, if_exists: str = "fail", index: bool = True, index_label=None, chunksize=None, dtype=None, method=None, **kwargs):
        _native = self._try_native_to_sql(
            name, con, schema, if_exists, index, index_label,
            chunksize, dtype, method, kwargs,
        )
        if _native:
            return None
        return self.to_pandas(copy=False).to_sql(
            name, con, schema=schema, if_exists=if_exists, index=index,
            index_label=index_label, chunksize=chunksize, dtype=dtype,
            method=method, **kwargs,
        )

    def _try_native_to_sql(self, name, con, schema, if_exists, index, index_label, chunksize, dtype, method, kwargs) -> bool:
        """DuckDB sqlite-attach to_sql for file-backed sqlite3
        connections. False (before any write) -> pandas route, which
        also produces the proper errors for unsupported targets."""
        if kwargs or schema is not None or chunksize is not None or dtype is not None or method is not None:
            return False
        if if_exists not in ("fail", "replace", "append"):
            return False
        import sqlite3 as _sqlite3

        if not isinstance(con, _sqlite3.Connection):
            return False
        try:
            _db_file = con.execute("PRAGMA database_list").fetchone()[2]
        except Exception:
            return False
        if not _db_file:
            return self._try_native_to_sql_inmemory(
                name, con, if_exists, index, index_label
            )
        _is_duck = (
            self._engine is Engine.DUCKDB_RELATION and self._relation is not None
        )
        _index_col = None
        _conn = None
        _rel = None
        _own_conn = False
        if _is_duck:
            if index:
                return False
            _conn = self._conn
            _rel = self._relation
        else:
            _df = self.to_pandas(copy=False)
            if index and not isinstance(_df.index, pd.RangeIndex):
                return False
            if index:
                _index_col = index_label or _df.index.name or "index"
            _conn = duckdb.connect()
            _own_conn = True
            _rel = _conn.from_df(_df)
        _exists = con.execute(
            "SELECT 1 FROM main.sqlite_master WHERE type='table' AND name=?",
            (name,),
        ).fetchone()
        if _exists and if_exists == "fail":
            if _own_conn:
                _conn.close()
            raise ValueError(f"Table '{name}' already exists.")
        _tname = _sql_identifier(str(name))

        def _select_sql(src):
            if _index_col:
                return (
                    f"SELECT CAST(ROW_NUMBER() OVER () - 1 AS BIGINT) AS "
                    f"{_sql_identifier(_index_col)}, * FROM {src}"
                )
            return f"SELECT * FROM {src}"

        def _write(src):
            _sel = _select_sql(src)
            if if_exists == "replace":
                _conn.execute(f"DROP TABLE IF EXISTS _hf_sqlite.{_tname}")
            if if_exists == "append" and _exists:
                _conn.execute(f"INSERT INTO _hf_sqlite.{_tname} {_sel}")
            else:
                _conn.execute(f"CREATE TABLE _hf_sqlite.{_tname} AS {_sel}")

        try:
            _conn.execute(
                "ATTACH '" + str(_db_file).replace(chr(39), chr(39) + chr(39)) + "' AS _hf_sqlite (TYPE sqlite)"
            )
            try:
                if _is_duck:
                    with _temp_view(_conn, _rel, "_hf_tosql") as _src:
                        _write(_src)
                else:
                    _conn.register("_hf_src", _rel)
                    try:
                        _write("_hf_src")
                    finally:
                        try:
                            _conn.unregister("_hf_src")
                        except Exception:
                            pass
            finally:
                _conn.execute("DETACH _hf_sqlite")
        except Exception as e:
            raise HybridFrameError(f"to_sql failed: {e}") from e
        finally:
            if _own_conn:
                _conn.close()
        return True

    def _try_native_to_sql_inmemory(self, name, con, if_exists, index, index_label) -> bool:
        """In-memory sqlite3 target: write via DuckDB to a temp
        sqlite file (reusing the file-backed path), then
        ATTACH-copy the table into the caller's connection.
        False -> pandas route."""
        if self._engine is Engine.DUCKDB_RELATION:
            return False
        import os as _os
        import sqlite3 as _sqlite3
        import tempfile as _tf

        _exists = con.execute(
            "SELECT 1 FROM main.sqlite_master WHERE type='table' AND name=?",
            (name,),
        ).fetchone()
        if _exists and if_exists == "fail":
            raise ValueError(f"Table '{name}' already exists.")
        _fd, _tmp = _tf.mkstemp(suffix=".db")
        _os.close(_fd)
        _tcon = None
        try:
            _tcon = _sqlite3.connect(_tmp)
            _ok = self._try_native_to_sql(
                name, _tcon, None, "fail", index, index_label,
                None, None, None, {},
            )
            if not _ok:
                return False
            _tcon.close()
            _tcon = None
            _tname = _sql_identifier(str(name))
            _esc = _tmp.replace(chr(39), chr(39) + chr(39))
            con.execute(f"ATTACH DATABASE '{_esc}' AS _hf_aux")
            try:
                if if_exists == "replace":
                    con.execute(f"DROP TABLE IF EXISTS main.{_tname}")
                if if_exists == "append" and _exists:
                    con.execute(
                        f"INSERT INTO main.{_tname} SELECT * FROM _hf_aux.{_tname}"
                    )
                else:
                    con.execute(
                        f"CREATE TABLE main.{_tname} AS SELECT * FROM _hf_aux.{_tname}"
                    )
                con.commit()
            finally:
                con.execute("DETACH DATABASE _hf_aux")
            return True
        except ValueError:
            raise
        except Exception:
            return False
        finally:
            if _tcon is not None:
                _tcon.close()
            try:
                _os.unlink(_tmp)
            except OSError:
                pass

    def to_hdf(self, path_or_buf=None, key=None, **kwargs):
        # Native Rust HDF5 subsets mirroring PyTables' fixed and
        # table layouts; everything else delegates.
        _fmt = kwargs.get("format", "table")
        if (
            HAS_RUST
            and isinstance(path_or_buf, (str, os.PathLike))
            and isinstance(key, str)
        ):
            _key = key[1:] if key.startswith("/") else key
            if _key and "/" not in _key and "\x00" not in _key:
                try:
                    _complev_kw = kwargs.get("complevel")
                    _complib_kw = kwargs.get("complib")
                    _complev = None
                    if _complev_kw is None and _complib_kw in (None, "zlib"):
                        _complev = 0
                    elif (
                        isinstance(_complev_kw, (int, np.integer))
                        and not isinstance(_complev_kw, bool)
                        and 0 <= int(_complev_kw) <= 9
                        and _complib_kw in (None, "zlib")
                    ):
                        _complev = int(_complev_kw)
                    if (
                        _fmt == "fixed"
                        and _complev is not None
                        and set(kwargs) <= {"format", "mode", "complevel", "complib"}
                        and kwargs.get("mode", "w") == "w"
                        and self._try_native_to_hdf_fixed(
                            str(path_or_buf), _key, complevel=_complev
                        )
                    ):
                        return None
                    if (
                        _fmt == "table"
                        and _complev is not None
                        and set(kwargs) <= {"format", "mode", "complevel", "complib"}
                        and kwargs.get("mode", "w") == "w"
                        and self._try_native_to_hdf_table(
                            str(path_or_buf), _key, complevel=_complev
                        )
                    ):
                        return None
                except Exception:
                    pass
        return self.to_pandas(copy=False).to_hdf(path_or_buf, key=key, **kwargs)

    def _try_native_to_hdf_fixed(self, path, group, complevel: int = 0) -> bool:
        """Rust HDF5 fixed-format write for plain numpy frames:
        unnamed RangeIndex/integer index, string column names,
        numeric/bool columns. False -> pandas route."""
        import sys as _sys

        if _sys.byteorder != "little":
            return False
        _df = self.to_pandas(copy=False)
        if _df is None or len(_df) == 0 or len(_df.columns) == 0:
            return False
        if isinstance(_df.columns, pd.MultiIndex):
            return False
        _cols_name = _df.columns.name
        if _cols_name is not None and not isinstance(_cols_name, str):
            return False
        _names = list(_df.columns)
        if any(not isinstance(c, str) for c in _names):
            return False
        if len(set(_names)) != len(_names):
            return False
        _tagmap = {
            ("i", 1): "i8", ("i", 2): "i16", ("i", 4): "i32", ("i", 8): "i64",
            ("u", 1): "u8", ("u", 2): "u16", ("u", 4): "u32", ("u", 8): "u64",
            ("f", 4): "f32", ("f", 8): "f64",
        }

        def _tag_for(_dt):
            return _tagmap.get((_dt.kind, _dt.itemsize))

        def _freq_pickle(_freq):
            # Bytes pandas/PyTables stores in the axis1 `freq` attr
            # (protocol-0 pickle spellings); False -> delegate.
            if _freq is None:
                return None
            for _cls, _nm in (
                (pd.offsets.Nano, "Nano"),
                (pd.offsets.Micro, "Micro"),
                (pd.offsets.Milli, "Milli"),
                (pd.offsets.Second, "Second"),
                (pd.offsets.Minute, "Minute"),
                (pd.offsets.Hour, "Hour"),
                (pd.offsets.Day, "Day"),
            ):
                if isinstance(_freq, _cls):
                    return (
                        "cpandas._libs.tslibs.offsets\n%s\np0\n(I%d\nI00\ntp1\nRp2\n."
                        % (_nm, _freq.n)
                    ).encode()
            if isinstance(_freq, pd.offsets.Week):
                return (
                    "cpandas._libs.tslibs.offsets\nWeek\np0\n(I%d\nI00\nI%d\ntp1\nRp2\n."
                    % (_freq.n, _freq.weekday)
                ).encode()
            return False

        _idx = _df.index
        _idx_name = _idx.name
        if _idx_name is not None and not isinstance(_idx_name, str):
            return False
        _idx_kind = None
        _idx_freq = None
        _idx_class = None
        if isinstance(_idx, pd.RangeIndex):
            _idx_arr = np.ascontiguousarray(np.asarray(_idx, dtype=np.int64))
            _idx_tag = "i64"
            _idx_kind = "integer"
        elif isinstance(_idx, pd.DatetimeIndex):
            if _idx.tz is not None or _idx.dtype != np.dtype("datetime64[ns]"):
                return False
            _idx_arr = np.ascontiguousarray(_idx.to_numpy(copy=False).view("int64"))
            _idx_tag = "i64"
            _idx_kind = "datetime64[ns]"
            _idx_class = "datetime"
            _idx_freq = _freq_pickle(_idx.freq)
            if _idx_freq is False:
                return False
        elif isinstance(_idx, pd.TimedeltaIndex):
            if _idx.dtype != np.dtype("timedelta64[ns]"):
                return False
            _idx_arr = np.ascontiguousarray(_idx.to_numpy(copy=False).view("int64"))
            _idx_tag = "i64"
            _idx_kind = "timedelta64"
            _idx_freq = _freq_pickle(_idx.freq)
            if _idx_freq is False:
                return False
        elif (
            isinstance(_idx, pd.Index)
            and not isinstance(_idx, pd.MultiIndex)
            and isinstance(_idx.dtype, np.dtype)
            and _idx.dtype.kind in "iu"
        ):
            _idx_tag = _tag_for(_idx.dtype)
            if _idx_tag is None:
                return False
            _idx_arr = np.ascontiguousarray(_idx.to_numpy(copy=False))
            _idx_kind = "integer"
        else:
            return False
        _cols = []
        _str_arrays = {}
        _total = 0
        for _j, _name in enumerate(_names):
            _s = _df.iloc[:, _j]
            _dt = _s.dtype
            if not isinstance(_dt, np.dtype):
                return False
            if _dt.kind == "O":
                from pandas._libs.lib import is_string_array as _is_string_array

                _arr_obj = _s.to_numpy(copy=False)
                if not _is_string_array(_arr_obj, skipna=False):
                    return False
                _str_arrays[_j] = _arr_obj
                _cols.append((_name, "strvals", b""))
                continue
            if _dt.kind == "b":
                _arr = np.ascontiguousarray(_s.to_numpy(dtype=np.uint8))
                _tag = "bool"
            elif _dt.kind in "iuf":
                _tag = _tag_for(_dt)
                if _tag is None:
                    return False
                _arr = np.ascontiguousarray(_s.to_numpy(copy=False))
            else:
                return False
            _bytes = _arr.tobytes()
            _total += len(_bytes)
            _cols.append((_name, _tag, _bytes))
        _str_pickle = None
        _str_js = [_j for _j, (_n, _t, _b) in enumerate(_cols) if _t == "strvals"]
        if _str_js:
            import pickle as _pickle

            _mat = np.empty((len(_df), len(_str_js)), dtype=object)
            for _k, _j in enumerate(_str_js):
                _mat[:, _k] = _str_arrays[_j]
            _str_pickle = _pickle.dumps(_mat, protocol=5)
            _total += len(_str_pickle)
        if _total > 512 * 1024 * 1024:
            return False
        _core.write_hdf5(
            path, group, _idx_tag, _idx_arr.tobytes(), _idx_kind, _cols,
            complevel,
            index_name=_idx_name, index_freq=_idx_freq,
            index_class=_idx_class, cols_name=_cols_name,
            str_pickle=_str_pickle,
        )
        return True

    def _try_native_to_hdf_table(self, path, group, complevel: int = 0) -> bool:
        """Rust HDF5 table-format write for plain frames (numeric /
        bool / all-str columns, Range/int/datetime/timedelta index).
        No _i_table index machinery is written; plain pandas reads
        do not require it. False -> pandas route."""
        import pickle as _pickle
        import sys as _sys

        if _sys.byteorder != "little":
            return False
        _df = self.to_pandas(copy=False)
        if _df is None or len(_df) == 0 or len(_df.columns) == 0:
            return False
        if isinstance(_df.columns, pd.MultiIndex):
            return False
        _cols_name = _df.columns.name
        if _cols_name is not None and not isinstance(_cols_name, str):
            return False
        _names = list(_df.columns)
        if any(not isinstance(c, str) for c in _names):
            return False
        if len(set(_names)) != len(_names):
            return False
        _tagmap = {
            ("i", 1): "i8", ("i", 2): "i16", ("i", 4): "i32", ("i", 8): "i64",
            ("u", 1): "u8", ("u", 2): "u16", ("u", 4): "u32", ("u", 8): "u64",
            ("f", 4): "f32", ("f", 8): "f64",
        }
        _idx = _df.index
        _idx_name = _idx.name
        if _idx_name is not None and not isinstance(_idx_name, str):
            return False
        _idx_freq = None
        _idx_class = None
        if isinstance(_idx, pd.RangeIndex):
            _idx_arr = np.ascontiguousarray(np.asarray(_idx, dtype=np.int64))
            _idx_tag = "i64"
            _idx_kind = "integer"
        elif isinstance(_idx, pd.DatetimeIndex):
            if _idx.tz is not None or _idx.dtype != np.dtype("datetime64[ns]"):
                return False
            _idx_arr = np.ascontiguousarray(_idx.to_numpy(copy=False).view("int64"))
            _idx_tag = "i64"
            _idx_kind = "datetime64[ns]"
            _idx_class = "datetime"
            _idx_freq = _idx.freq
        elif isinstance(_idx, pd.TimedeltaIndex):
            if _idx.dtype != np.dtype("timedelta64[ns]"):
                return False
            _idx_arr = np.ascontiguousarray(_idx.to_numpy(copy=False).view("int64"))
            _idx_tag = "i64"
            _idx_kind = "timedelta64"
            _idx_freq = _idx.freq
        elif (
            isinstance(_idx, pd.Index)
            and not isinstance(_idx, pd.MultiIndex)
            and isinstance(_idx.dtype, np.dtype)
            and _idx.dtype.kind in "iu"
        ):
            _idx_tag = _tagmap.get((_idx.dtype.kind, _idx.dtype.itemsize))
            if _idx_tag is None:
                return False
            _idx_arr = np.ascontiguousarray(_idx.to_numpy(copy=False))
            _idx_kind = "integer"
        else:
            return False
        from pandas._libs.lib import is_string_array as _is_string_array

        _cols = []
        _str_width = 0
        _str_pending = []
        _total = 0
        for _j, _name in enumerate(_names):
            _s = _df.iloc[:, _j]
            _dt = _s.dtype
            if not isinstance(_dt, np.dtype):
                return False
            if _dt.kind == "O":
                _arr_obj = _s.to_numpy(copy=False)
                if not _is_string_array(_arr_obj, skipna=False):
                    return False
                _b = np.asarray(_arr_obj, dtype="S")
                _w = int(_b.dtype.itemsize)
                _str_width = max(_str_width, _w, 1)
                _str_pending.append((_j, _b))
                _cols.append([_name, "strdata", None])
                continue
            if _dt.kind == "b":
                _arr = np.ascontiguousarray(_s.to_numpy(dtype=np.uint8))
                _tag = "bool"
            elif _dt.kind in "iuf":
                _tag = _tagmap.get((_dt.kind, _dt.itemsize))
                if _tag is None:
                    return False
                _arr = np.ascontiguousarray(_s.to_numpy(copy=False))
            else:
                return False
            _bytes = _arr.tobytes()
            _total += len(_bytes)
            _cols.append([_name, _tag, _bytes])
        for _j, _b in _str_pending:
            _w = int(_b.dtype.itemsize)
            if _w < _str_width:
                _padded = np.zeros((len(_df), _str_width), dtype=np.uint8)
                if _w:
                    _padded[:, :_w] = _b.view(np.uint8).reshape(len(_df), _w)
                _bytes = _padded.tobytes()
            else:
                _bytes = _b.tobytes()
            _total += len(_bytes)
            _cols[_j][2] = _bytes
        if _total > 512 * 1024 * 1024:
            return False
        _cols_t = [(c[0], c[1], c[2]) for c in _cols]
        # Blocks in first-appearance tag order (manager semantics).
        _blocks: list = []
        for _j, _c in enumerate(_cols_t):
            for _bt, _items in _blocks:
                if _bt == _c[1]:
                    _items.append(_j)
                    break
            else:
                _blocks.append((_c[1], [_j]))
        _dtype_names = {
            "i8": "int8", "i16": "int16", "i32": "int32", "i64": "int64",
            "u8": "uint8", "u16": "uint16", "u32": "uint32", "u64": "uint64",
            "f32": "float32", "f64": "float64", "bool": "bool",
        }
        _block_kinds = [
            _pickle.dumps([_names[_j] for _j in _items], protocol=0)
            for _t, _items in _blocks
        ]
        _block_dtypes = [
            (f"bytes{8 * _str_width}" if _t == "strdata" else _dtype_names[_t])
            for _t, _items in _blocks
        ]
        _info_index: dict = {}
        if _idx_freq is not None:
            _info_index["freq"] = _idx_freq
        if _idx_name is not None:
            _info_index["index_name"] = _idx_name
        _info: dict = {
            1: {"names": [None], "type": "Index"},
            "index": _info_index,
        }
        for _bi in range(len(_blocks)):
            _info[f"values_block_{_bi}"] = {}
        _group_pickles = [
            _pickle.dumps([], protocol=0),
            _pickle.dumps([(0, "index")], protocol=0),
            _pickle.dumps(_info, protocol=0),
            _pickle.dumps([(1, _names)], protocol=0),
            _pickle.dumps(
                [f"values_block_{_bi}" for _bi in range(len(_blocks))], protocol=0
            ),
        ]
        _core.write_hdf5_table(
            path, group, _idx_tag, _idx_arr.tobytes(), _idx_kind, _cols_t,
            _str_width, _group_pickles, _block_kinds, _block_dtypes,
            complevel,
            index_name=_idx_name, cols_name=_cols_name,
        )
        return True
    def to_orc(self, path=None, engine: str = "pyarrow", index=None, engine_kwargs=None, **kwargs) -> None:
        # Arrow-native fast path: write via pyarrow.orc directly,
        # bypassing pandas' wrapper overhead. Index semantics mirror
        # pandas (index=None writes only non-default indexes, which
        # delegate below; explicit True forces the column).
        _ek = engine_kwargs or {}
        _compression = _ek.get("compression", "snappy")
        _native_ok = (
            HAS_PYARROW
            and not kwargs
            and engine == "pyarrow"
            and path is not None
            and isinstance(path, (str, os.PathLike))
            and set(_ek) <= {"compression", "row_group_size"}
            and _compression in (None, "snappy", "zlib", "gzip", "lzo")
        )
        _df = self.to_pandas(copy=False)
        _preserve = None
        if index is True and isinstance(_df.index, pd.RangeIndex):
            _preserve = True
        elif index is False:
            _preserve = False
        elif index is None and isinstance(_df.index, pd.RangeIndex):
            _preserve = False
        if _native_ok and _preserve is not None:
            try:
                import pyarrow.orc as _orc

                _table = pa.Table.from_pandas(_df, preserve_index=_preserve)
                _kw = {"compression": _compression}
                if _ek.get("row_group_size") is not None:
                    _kw["row_group_size"] = _ek["row_group_size"]
                _orc.write_table(_table, path, **_kw)
                return None
            except Exception:
                pass
        return _df.to_orc(
            path, engine=engine, index=index, engine_kwargs=engine_kwargs, **kwargs
        )

    def to_gbq(self, destination_table, project_id=None, if_exists="fail", credentials=None, **kwargs):
        return self.to_pandas(copy=False).to_gbq(
            destination_table,
            project_id=project_id,
            if_exists=if_exists,
            credentials=credentials,
            **kwargs,
        )

    def to_stata(self, path, convert_dates=None, write_index: bool = True, byteorder=None, time_stamp=None, data_label=None, variable_labels=None, version: int = 118, compression="infer", storage_options=None, **kwargs) -> None:
        _native = self._try_native_stata(
            path, convert_dates, write_index, byteorder, time_stamp,
            data_label, variable_labels, version, compression,
            storage_options, kwargs,
        )
        if _native:
            return None
        return self.to_pandas(copy=False).to_stata(
            path, convert_dates=convert_dates, write_index=write_index,
            byteorder=byteorder, time_stamp=time_stamp,
            data_label=data_label, variable_labels=variable_labels,
            version=version, compression=compression,
            storage_options=storage_options, **kwargs,
        )

    def _try_native_stata(self, path, convert_dates, write_index, byteorder, time_stamp, data_label, variable_labels, version, compression, storage_options, kwargs) -> bool:
        """Scoped dta-118 writer in Rust (numeric/string/bool/
        datetime64 cols, little-endian, no labels/strl). False ->
        pandas route (which also produces the proper errors
        outside the subset)."""
        if not HAS_RUST or kwargs:
            return False
        if version != 118 or storage_options is not None:
            return False
        if byteorder not in (None, "little", "<"):
            return False
        import os as _os

        if not isinstance(path, (str, _os.PathLike)):
            return False
        _path_str = str(path)
        _lower = _path_str.lower()
        # Effective file compression (pandas mirrors 'infer' from
        # the extension); the Rust writer emits plain dta to a
        # temp file and stdlib compresses it to the target.
        _eff_comp = None
        if compression in (None, "infer"):
            if _lower.endswith(".gz"):
                _eff_comp = "gzip"
            elif _lower.endswith(".bz2"):
                _eff_comp = "bz2"
            elif _lower.endswith(".xz"):
                _eff_comp = "xz"
            _base = _path_str
            for _suf in (".gz", ".bz2", ".xz"):
                if _lower.endswith(_suf):
                    _base = _path_str[: -len(_suf)]
                    break
        elif compression in ("gzip", "bz2", "xz"):
            _eff_comp = compression
            _base = _path_str
        else:
            return False
        if not _base.lower().endswith(".dta"):
            return False
        import struct as _struct

        _df = self.to_pandas(copy=False)
        _cols = []  # (name, series)
        if write_index:
            _idx = _df.index
            if isinstance(_idx, pd.RangeIndex):
                _iname = _idx.name or "index"
                _iser = pd.Series(np.arange(len(_df), dtype=np.int64), name=_iname)
            elif (
                isinstance(_idx, pd.Index)
                and _idx.nlevels == 1
                and _idx.dtype.kind in "iu"
            ):
                _iser = pd.Series(
                    _idx.to_numpy(dtype=np.int64), name=_idx.name or "index"
                )
            else:
                return False
            if _iname in _df.columns:
                return False
            _cols.append((_iname, _iser))
        _cols.extend((c, _df[c]) for c in _df.columns)
        if not _cols:
            return False
        _names = [c for c, _ in _cols]
        _reserved = {"if", "else", "end", "in", "for", "while", "do", "by", "to", "using", "clear", "set", "use", "drop", "keep", "label", "gen", "replace", "sort", "merge", "append", "save", "table", "tabulate"}
        for _n in _names:
            if (
                not isinstance(_n, str)
                or len(_n) > 32
                or _n.lower() in _reserved
                or not _n.replace("_", "a").isalnum()
                or _n[0].isdigit()
            ):
                return False
        if len(set(_names)) != len(_names):
            return False
        _var_labels = [""] * len(_names)
        if variable_labels is not None:
            if not isinstance(variable_labels, dict):
                return False
            if any(
                not isinstance(_k, str)
                or not isinstance(_v, str)
                or len(_v.encode("utf-8")) > 320
                or _k not in _names
                for _k, _v in variable_labels.items()
            ):
                return False
            _var_labels = [variable_labels.get(_n, "") for _n in _names]
        _cd_map = {}
        if convert_dates is not None:
            if not isinstance(convert_dates, dict):
                return False
            for _k, _v in convert_dates.items():
                if isinstance(_k, (int, np.integer)) and not isinstance(_k, bool):
                    # pandas' int-key mapping is varlist-positional
                    # with its own quirks; delegate for exactness.
                    return False
                if not isinstance(_k, str) or _k not in _names:
                    return False
                if not isinstance(_v, str):
                    return False
                _fv = _v[1:] if _v.startswith("%") else _v
                if _fv not in ("td", "tc"):
                    return False
                _cd_map[_k] = "%" + _fv
        _f32_max = _struct.unpack("<f", b"\xff\xff\xff\x7e")[0]
        _f64_max = _struct.unpack("<d", b"\xff\xff\xff\xff\xff\xff\xdf\x7f")[0]
        _f32_missing = _struct.unpack("<f", b"\x00\x00\x00\x7f")[0]
        _f64_missing = _struct.unpack("<d", b"\x00\x00\x00\x00\x00\x00\xe0\x7f")[0]
        _codes = []
        _fmts = []
        _num_arrays = []
        _num_pos = []
        _str_offs = []
        _str_datas = []
        _str_vals = []
        _str_has = []
        _str_voffs = []
        _str_widths = []
        _str_pos = []
        _strl_blobs = []
        _strl_map = {}
        _strl_arrays = []
        _strl_pos = []
        for _pos, (_name, _s) in enumerate(_cols):
            _dt = _s.dtype
            if _name in _cd_map and _dt.kind != "M":
                return False
            if _dt.kind == "b":
                _arr = np.ascontiguousarray(_s.to_numpy(dtype=np.int8))
                _codes.append(65530)
                _fmts.append("%8.0g")
                _num_arrays.append(_arr)
                _num_pos.append(_pos)
                continue
            if isinstance(_dt, np.dtype) and _dt.kind in "iuf":
                _arr = _s.to_numpy()
                _empty = len(_arr) == 0
                if _dt.kind == "f":
                    if bool(np.isinf(_arr).any()):
                        return False
                    if _dt == np.float32:
                        if not _empty and float(np.nanmax(_arr)) > _f32_max:
                            _arr = _arr.astype(np.float64)
                        else:
                            _codes.append(65527)
                            _fmts.append("%9.0g")
                            _arr = np.where(np.isnan(_arr), _f32_missing, _arr).astype(np.float32)
                            _num_arrays.append(np.ascontiguousarray(_arr))
                            _num_pos.append(_pos)
                            continue
                    if _dt == np.float64 or _arr.dtype == np.float64:
                        if not _empty and float(np.nanmax(_arr)) > _f64_max:
                            return False
                        _codes.append(65526)
                        _fmts.append("%10.0g")
                        _arr = np.where(np.isnan(_arr), _f64_missing, _arr).astype(np.float64)
                        _num_arrays.append(np.ascontiguousarray(_arr))
                        _num_pos.append(_pos)
                        continue
                    return False
                # integer dtypes (mirror _cast_to_stata_types)
                _mn = int(np.min(_arr)) if not _empty else 0
                _mx = int(np.max(_arr)) if not _empty else 0
                _target = None
                if _dt == np.int8:
                    _target = np.int16 if (_mx > 100 or _mn < -127) else np.int8
                elif _dt == np.int16:
                    _target = np.int32 if (_mx > 32740 or _mn < -32767) else np.int16
                elif _dt == np.int32:
                    if _mx > 2147483620 or _mn < -2147483647:
                        return False
                    _target = np.int32
                elif _dt == np.int64:
                    if _mn >= -2147483647 and _mx <= 2147483620:
                        _target = np.int32
                    elif _mx >= 2**53 or _mn <= -(2**53):
                        return False
                    else:
                        _target = np.float64
                elif _dt == np.uint8:
                    _target = np.int8 if _mx <= 127 else np.int16
                elif _dt == np.uint16:
                    _target = np.int16 if _mx <= 32767 else np.int32
                elif _dt == np.uint32:
                    _target = np.int32 if _mx <= 2147483647 else np.float64
                elif _dt == np.uint64:
                    if _mx >= 2**53:
                        return False
                    _target = np.int32 if _mx <= 2147483620 else np.float64
                _code_map = {np.int8: (65530, "%8.0g"), np.int16: (65529, "%8.0g"), np.int32: (65528, "%12.0g"), np.float64: (65526, "%10.0g")}
                if _target not in _code_map:
                    return False
                _code, _fmt = _code_map[_target]
                _codes.append(_code)
                _fmts.append(_fmt)
                _num_arrays.append(np.ascontiguousarray(_arr.astype(_target)))
                _num_pos.append(_pos)
                continue
            if _dt.kind == "M":
                # datetime64 -> Stata %tc (float64 ms since
                # 1960-01-01), mirroring pandas' conversion
                # (us floor-division, then /1000; NaT -> missing).
                if _dt.itemsize != 8 or getattr(_dt, "tz", None) is not None:
                    return False
                _ns = _s.to_numpy(dtype="datetime64[ns]", copy=False).view("int64")
                if len(_ns) and int(np.max(_ns)) > 9_000_000_000_000_000_000:
                    return False
                _isnat = pd.isna(_s).to_numpy(copy=False)
                _delta_us = (_ns - np.int64(-315619200_000_000_000)) // np.int64(1000)
                _fmt = _cd_map.get(_name, "%tc")
                if _fmt == "%td":
                    _arr_dt = (_delta_us // np.int64(86400_000_000)).astype(np.float64)
                else:
                    _arr_dt = _delta_us.astype(np.float64) / 1000.0
                if bool(_isnat.any()):
                    _arr_dt[_isnat] = _f64_missing
                _codes.append(65526)
                _fmts.append(_fmt)
                _num_arrays.append(np.ascontiguousarray(_arr_dt, dtype=np.float64))
                _num_pos.append(_pos)
                continue
            if _is_arrow_string_dtype(_dt) or _dt.kind == "O":
                if _is_arrow_string_dtype(_dt):
                    _as = _s
                else:
                    _nn = _s.dropna()
                    if len(_nn) and not isinstance(_nn.iloc[0], str):
                        return False
                    try:
                        _as = pd.Series(
                            pd.array(_s, dtype=pd.ArrowDtype(pa.string())),
                            index=_s.index,
                        )
                    except Exception:
                        return False
                _o, _d, _v, _hv, _vo = _arrow_string_buffers(_as)
                _maxlen = int(np.max(np.diff(_o))) if len(_o) > 1 else 0
                if _maxlen > 2045:
                    _vals = _s.tolist()
                    _row_idx = np.empty(len(_vals), dtype=np.int32)
                    for _ri, _v in enumerate(_vals):
                        if _v is None or _v is pd.NA or (isinstance(_v, float) and _v != _v):
                            _row_idx[_ri] = 0
                            continue
                        if not isinstance(_v, str):
                            return False
                        _gi = _strl_map.get(_v)
                        if _gi is None:
                            _strl_blobs.append(_v.encode("utf-8"))
                            _gi = len(_strl_blobs)
                            _strl_map[_v] = _gi
                        _row_idx[_ri] = _gi
                    _codes.append(32768)
                    _fmts.append("%9s")
                    _strl_arrays.append(np.ascontiguousarray(_row_idx))
                    _strl_pos.append(_pos)
                    continue
                _width = max(1, _maxlen)
                _codes.append(_width)
                _fmts.append(f"%{_width}s")
                _str_offs.append(_o)
                _str_datas.append(_d)
                _str_vals.append(_v)
                _str_has.append(bool(_hv))
                _str_voffs.append(int(_vo))
                _str_widths.append(_width)
                _str_pos.append(_pos)
                continue
            return False
        _label = (data_label or "")[:80]
        if len(_label.encode("utf-8")) > 80:
            return False
        import datetime as _dtmod

        _ts = time_stamp if isinstance(time_stamp, _dtmod.datetime) else _dtmod.datetime.now()
        _months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        _ts_str = f"{_ts.day:02d} {_months[_ts.month - 1]} {_ts.year} {_ts.hour:02d}:{_ts.minute:02d}"
        _tmp_path = None
        _write_path = str(path)
        if _eff_comp:
            import tempfile as _tf

            _fd, _tmp_path = _tf.mkstemp(suffix=".dta")
            _os.close(_fd)
            _write_path = _tmp_path
        try:
            _core.write_stata(
                _write_path, _names, _codes, _fmts, _label, _ts_str,
                _num_arrays, _num_pos,
                _str_offs, _str_datas, _str_vals, _str_has, _str_voffs,
                _str_widths, _str_pos,
                _var_labels, _strl_blobs, _strl_arrays, _strl_pos,
            )
            if _eff_comp:
                import shutil as _sh

                if _eff_comp == "gzip":
                    import gzip as _gz

                    _dst = _gz.GzipFile(
                        filename="", mode="wb", compresslevel=6, mtime=0,
                        fileobj=open(str(path), "wb"),
                    )
                elif _eff_comp == "bz2":
                    import bz2 as _bz

                    _dst = _bz.BZ2File(str(path), "wb")
                else:
                    import lzma as _lz

                    _dst = _lz.LZMAFile(str(path), "wb")
                try:
                    with open(_tmp_path, "rb") as _src:
                        _sh.copyfileobj(_src, _dst)
                finally:
                    _dst.close()
        except Exception:
            return False
        finally:
            if _tmp_path is not None:
                try:
                    _os.unlink(_tmp_path)
                except OSError:
                    pass
        return True

    def to_xarray(self, **kwargs):
        _native = self._try_native_to_xarray(**kwargs)
        if _native is not None:
            return _native
        return self.to_pandas(copy=False).to_xarray(**kwargs)

    def _try_native_to_xarray(self, **kwargs):
        """Direct xarray.Dataset construction mirroring
        xr.Dataset.from_dataframe (what pandas' DataFrame.to_xarray
        calls): index coords first, then per-column assignment (name
        collisions overwrite coords exactly as in xarray), extension
        columns last on single indexes / numpy-scattered on
        MultiIndexes. MultiIndex grid positions come from the Rust
        xr_flat_indices kernel. None -> pandas route (missing-xarray
        ImportError parity, oversized grids)."""
        if kwargs:
            return None
        try:
            import xarray as xr
        except Exception:
            return None
        _df = self.to_pandas(copy=False)
        if _df is None:
            return None
        if not _df.columns.is_unique:
            raise ValueError("cannot convert DataFrame with non-unique columns")
        _idx = _df.index
        if isinstance(_idx, pd.MultiIndex):
            _idx = _idx.remove_unused_levels()
            if not _idx.is_unique:
                raise ValueError(
                    "cannot convert a DataFrame with a non-unique MultiIndex into xarray"
                )
        elif isinstance(_idx, pd.CategoricalIndex):
            _idx = _idx.remove_unused_categories()
        from pandas.core.dtypes.base import ExtensionDtype as _ExtDtype

        def _xr_promote(_dtype):
            _dt = np.dtype(_dtype)
            _k = _dt.kind
            if _k in "iu":
                return np.float64, np.nan
            if _k == "b":
                return object, np.nan
            if _k == "M":
                return _dt, np.datetime64("NaT")
            if _k == "m":
                return _dt, np.timedelta64("NaT")
            if _k in "fc":
                return _dt, np.nan
            return object, np.nan

        _np_arrays = []
        _ea_arrays = []
        for _k, _v in _df.items():
            _is_ea = isinstance(_v.dtype, _ExtDtype) and not isinstance(
                _v.array,
                (pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray),
            )
            if _is_ea:
                _ea_arrays.append((_k, _v))
            else:
                _np_arrays.append((_k, np.asarray(_v)))
        try:
            if isinstance(_idx, pd.MultiIndex):
                _dims = tuple(
                    _nm if _nm is not None else f"level_{_i}"
                    for _i, _nm in enumerate(_idx.names)
                )
                _shape = tuple(len(_lvl) for _lvl in _idx.levels)
                _prod = int(np.prod(_shape, dtype=np.int64)) if _shape else 1
                if _prod > 8_000_000:
                    return None
                _coords = {}
                for _dim, _lev in zip(_dims, _idx.levels):
                    _coords[_dim] = _lev
                _ds = xr.Dataset(coords=_coords)
                _n = len(_df)
                _flat = None
                if _n:
                    if HAS_RUST:
                        try:
                            _codes_cat = np.concatenate(
                                [
                                    np.ascontiguousarray(_c, dtype=np.int64)
                                    for _c in _idx.codes
                                ]
                            )
                            _flat = np.frombuffer(
                                _core.xr_flat_indices(
                                    _codes_cat, list(_shape), int(_n)
                                ),
                                dtype=np.int64,
                            ).copy()
                        except Exception:
                            _flat = None
                    if _flat is None:
                        _wrapped = [
                            np.mod(np.asarray(_c), _s)
                            for _c, _s in zip(_idx.codes, _shape)
                        ]
                        _flat = np.ravel_multi_index(tuple(_wrapped), _shape)
                _missing = _prod > _n
                _all_np = _np_arrays + [
                    (_k, np.asarray(_s)) for _k, _s in _ea_arrays
                ]
                for _name, _values in _all_np:
                    if _missing:
                        _dt, _fill = _xr_promote(_values.dtype)
                        _data = np.full(_shape, _fill, _dt)
                    else:
                        _data = np.zeros(_shape, _values.dtype)
                    if _n:
                        _data.reshape(-1)[_flat] = _values
                    _ds[_name] = (_dims, _data)
            else:
                _dim = _idx.name if _idx.name is not None else "index"
                _ds = xr.Dataset(coords={_dim: _idx})
                for _name, _values in _np_arrays:
                    _ds[_name] = ((_dim,), _values)
                for _name, _s in _ea_arrays:
                    _ds[_name] = ((_dim,), _s)
            return _ds[list(_df.columns)] if len(_df.columns) else _ds
        except Exception:
            return None
    def to_clipboard(self, sep: str = "\t", decimal: str = ".", encoding=None, line_terminator: str = "\n", quoting=None, index: bool = True, header: bool = True, index_label=None, **kwargs):
        _native = self._try_native_clipboard(
            sep, decimal, encoding, line_terminator, quoting, index, header, index_label, kwargs
        )
        if _native:
            return None
        return self.to_pandas(copy=False).to_clipboard(
            sep=sep, decimal=decimal, encoding=encoding,
            line_terminator=line_terminator, quoting=quoting, index=index,
            header=header, index_label=index_label, **kwargs,
        )

    def _try_native_clipboard(self, sep, decimal, encoding, line_terminator, quoting, index, header, index_label, kwargs) -> bool:
        """Rust TSV formatting + pbcopy/xclip subprocess. False ->
        pandas route (which raises/parity-errors as pandas does)."""
        if not HAS_RUST or kwargs or decimal != "." or line_terminator != "\n":
            return False
        if encoding not in (None, "utf-8", "UTF-8"):
            return False
        import csv as _csv
        import shutil as _shutil

        if quoting not in (None, _csv.QUOTE_MINIMAL):
            return False
        if not isinstance(sep, str):
            return False
        _sep_bytes = sep.encode("utf-8")
        if len(_sep_bytes) != 1:
            return False
        _clip_cmd = None
        if _shutil.which("pbcopy"):
            _clip_cmd = ["pbcopy"]
        elif _shutil.which("xclip"):
            _clip_cmd = ["xclip", "-selection", "clipboard"]
        elif _shutil.which("clip"):
            _clip_cmd = ["clip"]
        if _clip_cmd is None:
            return False
        _df = self.to_pandas(copy=False)
        _index_mode = 0
        _index_name = ""
        if index:
            if not isinstance(_df.index, pd.RangeIndex):
                return False
            _index_mode = 1
            _index_name = index_label or _df.index.name or ""
        _col_names = []
        _col_kinds = []
        _num_arrays = []
        _num_kinds = []
        _str_offs = []
        _str_datas = []
        _str_vals = []
        _str_has = []
        _str_voffs = []
        for _c in _df.columns:
            _s = _df[_c]
            _col_names.append(str(_c))
            if _s.dtype.kind == "b":
                _col_kinds.append(2)
                _num_arrays.append(np.ascontiguousarray(_s.to_numpy(dtype=np.uint8)))
                _num_kinds.append(2)
                continue
            try:
                _v = _numeric_numpy_view(_s)
            except Exception:
                _v = None
            if isinstance(_v, np.ndarray) and _v.dtype.kind in "iuf":
                if _v.dtype.kind in "iu" and len(_v) and int(np.max(np.abs(_v.astype(np.float64)))) > 2**53:
                    return False
                _col_kinds.append(0 if _v.dtype.kind == "f" else 1)
                _num_arrays.append(np.ascontiguousarray(_v))
                _num_kinds.append(0 if _v.dtype.kind == "f" else 1)
                continue
            if _is_arrow_string_dtype(_s.dtype):
                _col_kinds.append(3)
                _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_s)
                _str_offs.append(_o)
                _str_datas.append(_d)
                _str_vals.append(_v2)
                _str_has.append(bool(_hv))
                _str_voffs.append(int(_vo))
                continue
            if _s.dtype.kind == "O":
                _nn = _s.dropna()
                if len(_nn) and not isinstance(_nn.iloc[0], (str, bytes)):
                    return False
                try:
                    _as = pd.Series(
                        pd.array(_s, dtype=pd.ArrowDtype(pa.string())), index=_s.index
                    )
                except Exception:
                    return False
                _col_kinds.append(3)
                _o, _d, _v2, _hv, _vo = _arrow_string_buffers(_as)
                _str_offs.append(_o)
                _str_datas.append(_d)
                _str_vals.append(_v2)
                _str_has.append(bool(_hv))
                _str_voffs.append(int(_vo))
                continue
            return False
        try:
            _tsv = _core.format_tsv(
                _sep_bytes[0], bool(header), int(_index_mode), str(_index_name),
                _col_names, _col_kinds, _num_arrays, _num_kinds,
                _str_offs, _str_datas, _str_vals, _str_has, _str_voffs,
            )
        except Exception:
            return False
        import subprocess as _sp

        try:
            _sp.run(_clip_cmd, input=_tsv, check=True, timeout=30)
        except Exception:
            return False
        return True

    def to_period(self, freq=None, axis: int = 0, copy=None) -> "HybridFrame":
        # pandas semantics: new frame with a PeriodIndex.
        if axis not in (0, "index"):
            raise HybridFrameError("to_period axis=1 unsupported")
        self._to_pandas()
        if copy is None:
            _result = self._df.to_period(freq)
        else:
            _result = self._df.to_period(freq, axis=axis, copy=copy)
        return HybridFrame.from_pandas(_result, copy=False)

    def to_timestamp(self, freq=None, how: str = "start", axis: int = 0, copy=None) -> "HybridFrame":
        # pandas semantics: new frame with a DatetimeIndex.
        if axis not in (0, "index"):
            raise HybridFrameError("to_timestamp axis=1 unsupported")
        self._to_pandas()
        if copy is None:
            _result = self._df.to_timestamp(freq, how=how)
        else:
            _result = self._df.to_timestamp(freq, how=how, axis=axis, copy=copy)
        return HybridFrame.from_pandas(_result, copy=False)

    def isetitem(self, loc, value) -> "HybridFrame":
        # Positional column assignment (pandas returns None; this
        # library's mutating ops return self for chaining).
        self._to_pandas()
        self._df.isetitem(loc, value)
        return self

    def bool(self) -> bool:
        # pandas DataFrame.bool semantics (without the deprecated
        # pandas call): single boolean element only.
        _rows, _cols = self.shape
        if _rows * _cols != 1:
            raise ValueError(
                "The truth value of a DataFrame is ambiguous. "
                "Use a.empty, a.bool(), a.item(), a.any() or a.all()."
            )
        self._to_pandas()
        if self._df.dtypes.iloc[0].kind != "b":
            raise ValueError(
                "bool cannot act on a non-boolean single element DataFrame"
            )
        return bool(self._df.iloc[0, 0])

    def to_records(self, index: bool = True, column_dtypes=None, name=None):
        self._to_pandas()
        _kw = {"index": index, "column_dtypes": column_dtypes}
        if name is not None:
            _kw["name"] = name
        return self._df.to_records(**_kw)

    def tz_localize_column(self, column, tz) -> "HybridFrame":
        """Localize a naive datetime column to a timezone (mutating)."""
        self._to_pandas()
        if column not in self._df.columns:
            raise HybridFrameError(f"Column {column!r} not found")
        try:
            self._df[column] = self._df[column].dt.tz_localize(tz)
        except Exception as e:
            raise HybridFrameError(f"tz_localize_column failed: {e}") from e
        return self

    def tz_convert_column(self, column, tz) -> "HybridFrame":
        """Convert a tz-aware datetime column to another zone (mutating)."""
        self._to_pandas()
        if column not in self._df.columns:
            raise HybridFrameError(f"Column {column!r} not found")
        try:
            self._df[column] = self._df[column].dt.tz_convert(tz)
        except Exception as e:
            raise HybridFrameError(f"tz_convert_column failed: {e}") from e
        return self

    def assign_case(self, column, condition, then_value, else_value=None) -> "HybridFrame":
        """Assign ``column`` from a CASE WHEN condition (SQL semantics).

        Pandas route: condition must be in the supported filter grammar,
        values may be scalars or existing column names. DuckDB route:
        full SQL CASE via projection (scalar values, or existing column
        names passed as strings matching a column)."""
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            def _lit_or_col(v):
                if isinstance(v, str) and v in self.columns and v != column:
                    return _sql_identifier(v)
                return _sql_literal(v)

            cid = _sql_identifier(column)
            expr = (
                f"CASE WHEN ({condition}) THEN {_lit_or_col(then_value)} "
                f"ELSE {_lit_or_col(else_value)} END AS {cid}"
            )
            case_expr = duckdb.SQLExpression(expr)
            exprs = [
                case_expr if c == column else _sql_identifier(c)
                for c in self.columns
            ]
            if column not in self.columns:
                exprs.append(case_expr)
            try:
                self._relation = self._relation.project(*exprs)
            except duckdb.Error as e:
                raise HybridFrameError(f"assign_case failed: {e}") from e
            return self
        self._to_pandas()
        ast = _parse_sql_filter(condition) if isinstance(condition, str) else None
        mask = _eval_sql_filter(ast, self._df) if ast is not None else None
        if mask is None:
            raise HybridFrameError(
                "assign_case condition outside supported subset; "
                "transition to DuckDB (_to_duckdb()) for full SQL CASE"
            )

        def _to_series(v):
            if isinstance(v, str) and v in self._df.columns and v != column:
                return self._df[v]
            return pd.Series(v, index=self._df.index)

        _mask = np.asarray(mask, dtype=bool)
        def _scalar_of(v):
            if isinstance(v, str) and v in self._df.columns and v != column:
                return _SCALAR_MISSING
            return v

        _rust = _rust_case_select(
            _mask,
            _to_series(then_value),
            _to_series(else_value),
            then_scalar=_scalar_of(then_value),
            else_scalar=_scalar_of(else_value),
        )
        if _rust is not None:
            self._df[column] = _rust
        else:
            cond_s = pd.Series(_mask, index=self._df.index)
            self._df[column] = _to_series(then_value).where(
                cond_s, _to_series(else_value)
            )
        return self

    def nunique(self) -> pd.Series:
        if self._df is None and self._relation is None:
            return pd.Series(dtype=int)
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            try:
                result = self._relation.aggregate(
                    [
                        duckdb.SQLExpression(
                            f"COUNT(DISTINCT {_sql_identifier(c)})"
                        ).alias(c)
                        for c in self.columns
                    ]
                )
                self._materialise_safely(result, est=0.0)
                return _relation_to_pandas(result).iloc[0]
            except duckdb.Error as e:
                raise HybridFrameError(f"nunique failed: {e}") from e
        self._to_pandas()
        _native = self._try_native_nunique()
        if _native is not None:
            return _native
        return self._df.nunique()

    def _try_native_value_counts(self, column, normalize, sort, ascending, dropna):
        """Rust hash counting for one column; None -> pandas/DuckDB route."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1:
            return None
        if self._engine is not Engine.PANDAS_DATAFRAME or self._df is None:
            return None
        if column not in self._df.columns:
            return None
        _s = self._df[column]
        if len(_s) < type(self)._PARALLEL_MIN_ELEMENTS:
            return None
        # Kernel returns appearance order; ordering is delegated to
        # pandas' own Series.sort_values so tie permutations match
        # pandas exactly (quicksort argsort on the counts array).
        _sort_mode = 0
        try:
            _v = _numeric_numpy_view(_s)
        except Exception:
            _v = None
        # Float columns: pandas' hashtable path is slow there and the
        # Rust counter wins. Int columns: pandas is faster (measured),
        # so they delegate.
        if isinstance(_v, np.ndarray) and _v.dtype.kind == "f":
            try:
                _raw, _tag, _craw, _nan_count, _nan_first = _core.value_counts_numeric(
                    _v, _sort_mode
                )
            except Exception:
                return None
            _uniq = np.frombuffer(_raw, dtype=_KERNEL_DTYPE_TAGS[_tag])
            _counts_i = np.frombuffer(_craw, dtype=np.int64)
            _index = pd.Index(_uniq, name=column)
        elif _is_arrow_string_dtype(_s.dtype):
            # Object-dtype strings delegate: converting them to Arrow
            # costs more than pandas' own counting (measured).
            _as = _s
            if not dropna and bool(_s.isna().any()):
                return None
            try:
                _o, _d, _v, _hv, _vo = _arrow_string_buffers(_as)
                _ob, _db, _cb, _nan_count, _nan_first = _core.value_counts_strings(
                    _o, _d, _v, _hv, _vo, _sort_mode
                )
            except Exception:
                return None
            _uniq = pa.Array.from_buffers(
                pa.string(),
                len(_cb) // 8,
                [None, pa.py_buffer(_ob), pa.py_buffer(_db)],
            )
            _index = pd.Index(_uniq, name=column)
            _counts_i = np.frombuffer(_cb, dtype=np.int64)
            _result = pd.Series(
                _counts_i, index=_index,
                name="proportion" if normalize else "count",
            )
            if sort:
                _result = _result.sort_values(ascending=ascending)
            if normalize:
                _total = _counts_i.sum()
                if _total > 0:
                    _result = _result / _total
            return _result
        elif _s.dtype.kind == "O":
            # Object strings: factorize (Cython) + Rust counting on
            # codes beats pandas' hashtable at large n (measured);
            # ordering delegated to pandas sort_values below.
            if not dropna and bool(_s.isna().any()):
                return None
            try:
                _codes, _uniques = pd.factorize(_s, sort=False)
            except Exception:
                return None
            try:
                _raw, _tag, _craw, _nc, _nf = _core.value_counts_numeric(
                    np.ascontiguousarray(_codes.astype(np.int64)), _sort_mode
                )
            except Exception:
                return None
            _code_uniq = np.frombuffer(_raw, dtype=_KERNEL_DTYPE_TAGS[_tag])
            _counts_i = np.frombuffer(_craw, dtype=np.int64)
            _vals = [
                _uniques[int(_cv)] if _cv >= 0 else np.nan for _cv in _code_uniq
            ]
            _index = pd.Index(_vals, name=column)
            if dropna:
                _keep = np.array([_cv >= 0 for _cv in _code_uniq], dtype=bool)
                _index = _index[_keep]
                _counts_i = _counts_i[_keep]
            _result = pd.Series(
                _counts_i, index=_index,
                name="proportion" if normalize else "count",
            )
            if sort:
                _result = _result.sort_values(ascending=ascending)
            if normalize:
                _total = _counts_i.sum()
                if _total > 0:
                    _result = _result / _total
            return _result
        else:
            return None
        if not dropna and _nan_count:
            # NaN-group tie ordering is fiddly; delegate to pandas.
            return None
        _result = pd.Series(
            _counts_i, index=_index,
            name="proportion" if normalize else "count",
        )
        if sort:
            _result = _result.sort_values(ascending=ascending)
        if normalize:
            _total = _counts_i.sum()
            if _total > 0:
                _result = _result / _total
        return _result

    def value_counts(self, column: str, normalize: bool = False, sort: bool = True, ascending: bool = False, dropna: bool = True) -> pd.Series:
        _native = self._try_native_value_counts(column, normalize, sort, ascending, dropna)
        if _native is not None:
            return _native
        if (
            self._engine is Engine.DUCKDB_RELATION
            and self._relation is not None
            and not normalize
            and sort
            and not ascending
            and dropna
        ):
            try:
                _vc_rel = self._relation.filter(
                    f"{_sql_identifier(column)} IS NOT NULL"
                )
                result = _vc_rel.aggregate(
                    [
                        _column_expr(column),
                        duckdb.SQLExpression("COUNT(*)").alias("cnt"),
                    ],
                    _sql_identifier(column),
                ).order("cnt DESC")
                self._materialise_safely(result)
                pdf = _relation_to_pandas(result)
            except duckdb.Error as e:
                raise HybridFrameError(f"value_counts failed: {e}") from e
            return pdf.set_index(column)["cnt"]
        self._to_pandas()
        if column not in self._df.columns:
            raise HybridFrameError(f"Column {column!r} not found")
        return self._df[column].value_counts(
            normalize=normalize, sort=sort, ascending=ascending, dropna=dropna
        )

    def dropna(self, axis: int = 0, how: str = "any", subset: Optional[Sequence[str]] = None) -> "HybridFrame":
        if how not in ("any", "all"):
            raise HybridFrameError(f"Unknown how={how!r}; use 'any' or 'all'.")
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            rel = self._relation  # noqa: F841 (DuckDB scope resolution)
            cols = subset if subset is not None else self.columns
            if isinstance(cols, str):
                cols = [cols]
            if how == "any":
                cond = " OR ".join(f'{_sql_identifier(c)} IS NULL' for c in cols)
            else:
                cond = " AND ".join(f'{_sql_identifier(c)} IS NULL' for c in cols)
            try:
                self._relation = self._relation.filter(f"NOT ({cond})")
            except duckdb.Error as e:
                raise HybridFrameError(f"dropna failed: {e}") from e
            return self
        self._to_pandas()
        self._df = self._df.dropna(axis=axis, how=how, subset=subset)
        return self

    # ------------------------------------------------------------------
    # I/O: write to disk
    # ------------------------------------------------------------------
    def write_csv(self, path: Union[str, Path], **kwargs: Any) -> None:
        if self._df is None and self._relation is None:
            pd.DataFrame().to_csv(path, index=False, **kwargs)
            return
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None and not kwargs:
            self._relation.write_csv(str(path))
            return
        self.to_pandas().to_csv(path, index=False, **kwargs)

    def write_parquet(self, path: Union[str, Path], **kwargs: Any) -> None:
        if self._df is None and self._relation is None:
            pd.DataFrame().to_parquet(path, index=False, **kwargs)
            return
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None and not kwargs:
            self._relation.write_parquet(str(path))
            return
        self.to_pandas().to_parquet(path, index=False, **kwargs)

    # ------------------------------------------------------------------
    # Exploration & ML export
    # ------------------------------------------------------------------
    def _try_native_describe(self, percentiles=None):
        """describe() via Rust reduce + quantile kernels; None ->
        pandas route."""
        if not HAS_RUST or type(self)._PANDAS_THREADS == 1 or self._df is None:
            return None
        _cols = self._get_numeric_columns()
        if not _cols:
            return None
        _views = {}
        for _c in _cols:
            try:
                _v = _numeric_numpy_view(self._df[_c])
            except Exception:
                return None
            if not isinstance(_v, np.ndarray) or _v.dtype.kind not in "iuf":
                return None
            _views[_c] = _v
        if sum(len(_v) for _v in _views.values()) < type(self)._PARALLEL_MIN_ELEMENTS:
            return None
        _view_list = [_views[_c] for _c in _cols]
        _rows = {}
        try:
            for _code, _name in ((4, "count"), (1, "mean"), (6, "std"), (2, "min"), (3, "max")):
                _raws, _tags = _core.parallel_reduce(_view_list, _code, 0)
                _rows[_name] = [
                    float(np.frombuffer(_r, dtype=_KERNEL_DTYPE_TAGS[_t])[0])
                    for _r, _t in zip(_raws, _tags)
                ]
            if percentiles is None:
                _qs = [0.25, 0.5, 0.75]
            else:
                try:
                    _given = [float(_p) for _p in percentiles]
                except Exception:
                    return None
                if any(_q < 0.0 or _q > 1.0 for _q in _given):
                    return None
                # pandas always includes the median row alongside
                # any explicitly requested percentiles.
                _qs = sorted(set(_given) | {0.5})
            _qraws = (
                _core.parallel_quantile(_view_list, _qs, 0)
                if _qs
                else [b"" for _ in _view_list]
            )
        except Exception:
            return None
        _qvals = [np.frombuffer(_r, dtype=np.float64) for _r in _qraws]
        _qlabels = [f"{_q:.1%}".replace(".0%", "%") for _q in _qs]
        _index = ["count", "mean", "std", "min"] + _qlabels + ["max"]
        _data = {}
        for _ci, _c in enumerate(_cols):
            _data[_c] = (
                [
                    _rows["count"][_ci],
                    _rows["mean"][_ci],
                    _rows["std"][_ci],
                    _rows["min"][_ci],
                ]
                + [float(_qvals[_ci][_j]) for _j in range(len(_qs))]
                + [_rows["max"][_ci]]
            )
        return pd.DataFrame(_data, index=_index)

    def describe(self, **kwargs) -> pd.DataFrame:
        if set(kwargs) - {"percentiles"}:
            self._to_pandas()
            return self._df.describe(**kwargs)
        if kwargs and self._engine is Engine.DUCKDB_RELATION:
            self._to_pandas()
            _native = self._try_native_describe(kwargs.get("percentiles"))
            if _native is not None:
                return _native
            return self._df.describe(**kwargs)
        if self._engine is Engine.DUCKDB_RELATION:
            if self._relation is None:
                return pd.DataFrame()
            # Materialize and delegate to the pandas-shaped describe;
            # DuckDB SUMMARIZE has a different schema than pandas.
            self._to_pandas()
            _native = self._try_native_describe(kwargs.get("percentiles"))
            if _native is not None:
                return _native
            return self._df.describe(**kwargs)
        if self._df is not None:
            _native = self._try_native_describe(kwargs.get("percentiles"))
            if _native is not None:
                return _native
            return self._df.describe(**kwargs)
        return pd.DataFrame()

    def to_pandas(
        self, force: bool = False, copy: bool = True, arrow_dtype: bool = True
    ) -> pd.DataFrame:
        """Materialize to pandas. ``arrow_dtype=True`` (default) returns
        Arrow-backed dtypes (faster, less memory); pass ``False`` for
        classic numpy/object dtypes."""
        if self._df is None and self._relation is None:
            return pd.DataFrame()
        self._flush_pending_sort()
        if self._engine is Engine.PANDAS_DATAFRAME:
            if self._df is None:
                return pd.DataFrame()
            out = self._df
            if (
                not arrow_dtype
                and HAS_PYARROW
                and any(isinstance(t, pd.ArrowDtype) for t in out.dtypes)
            ):
                # Per-column mapping ArrowDtype -> classic numpy/object.
                # (convert_dtypes(dtype_backend="numpy") is not a pandas 2.x
                # option, and a pyarrow round-trip preserves ArrowDtype.)
                out = out.copy()
                for col in list(out.columns):
                    dtype = out[col].dtype
                    if not isinstance(dtype, pd.ArrowDtype):
                        continue
                    pat = dtype.pyarrow_dtype
                    try:
                        if pa.types.is_signed_integer(pat):
                            target = f"int{pat.bit_width}"
                        elif pa.types.is_unsigned_integer(pat):
                            target = f"uint{pat.bit_width}"
                        elif pa.types.is_floating(pat):
                            target = f"float{pat.bit_width}"
                        elif pa.types.is_boolean(pat):
                            target = "object" if out[col].isna().any() else "bool"
                        elif pa.types.is_timestamp(pat):
                            target = f"datetime64[{pat.unit}]"
                        else:
                            target = "object"
                        out[col] = out[col].astype(target)
                    except Exception:
                        out[col] = out[col].astype(object)
            return out.copy() if copy else out
        self._to_pandas(force=force, arrow_dtype=arrow_dtype)
        return self._df.copy() if copy else self._df

    def to_pandas_iter(self, batch_size: int = 8192):
        for chunk_hf in self.fetch_chunked(batch_size=batch_size):
            yield chunk_hf.to_pandas(copy=False)

    def to_ml_ready(
        self,
        target_column: str,
        force: bool = False,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Return ``(X, y)`` tuple ready for Scikit‑Learn / PyTorch / XGBoost.

        Parameters
        ----------
        target_column : str
            Column name to use as the label ``y``.
        force : bool
            Bypass OOM guard during materialisation.

        Returns
        -------
        X : pd.DataFrame
        y : pd.Series
        """
        df = self.to_pandas(force=force)
        X = df.drop(columns=[target_column])
        y = df[target_column]
        logger.info("ML-ready split: X %s, y %s", X.shape, y.shape)
        return X, y

    # ------------------------------------------------------------------
    # Streaming / chunked iteration
    # ------------------------------------------------------------------
    def fetch_chunked(self, batch_size: int = 8192, use_arrow: bool = False):
        if self._df is None and self._relation is None:
            return
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            if use_arrow and HAS_PYARROW:
                reader = self._relation.fetch_arrow_reader(batch_size)
                for batch in reader:
                    if len(batch) == 0:
                        break
                    yield pa.Table.from_batches([batch])
            else:
                with _temp_view(self._conn, self._relation, "_hf_chunk") as v:
                    result = self._conn.execute(f"SELECT * FROM {v}")
                    while True:
                        with MemoryTracker("fetch_chunked", f"batch={batch_size}"):
                            chunk = result.fetch_df_chunk(batch_size)
                        if len(chunk) == 0:
                            break
                        chunk_est = len(chunk) * len(self.columns) * 50 / (1024 ** 3)
                        if chunk_est > 0.1:
                            avail = _available_ram_gb()
                            if chunk_est > avail:
                                logger.warning(
                                    "Chunk memory ~%.2f GB exceeds available %.1f GB. "
                                    "Reduce batch_size.",
                                    chunk_est,
                                    avail,
                                )
                        yield HybridFrame.from_pandas(chunk, copy=False)
        else:
            self._flush_pending_sort()
            df = self._df if self._engine is Engine.PANDAS_DATAFRAME else self.to_pandas(copy=False)
            if use_arrow and HAS_PYARROW:
                for start in range(0, len(df), batch_size):
                    chunk = df.iloc[start:start + batch_size]
                    yield pa.Table.from_pandas(chunk)
            else:
                for start in range(0, len(df), batch_size):
                    yield HybridFrame.from_pandas(df.iloc[start:start + batch_size], copy=False)

    def to_arrow_reader(self, batch_size: int = 8192):
        """Return a ``pyarrow.RecordBatchReader`` for zero-copy streaming.

        Parameters
        ----------
        batch_size : int
            Number of rows per Arrow record batch (default 8192).

        Returns
        -------
        pyarrow.RecordBatchReader
        """
        if not HAS_PYARROW:
            raise HybridFrameError("pyarrow is required for to_arrow_reader(). Install with: pip install pyarrow")
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            return self._relation.fetch_arrow_reader(batch_size)
        df = self._df if self._engine is Engine.PANDAS_DATAFRAME else self.to_pandas(copy=False)
        schema = pa.Schema.from_pandas(df)

        def _gen():
            for start in range(0, len(df), batch_size):
                yield pa.RecordBatch.from_pandas(df.iloc[start:start + batch_size])
        return pa.RecordBatchReader.from_batches(schema, _gen())

    def to_torch_dataloader(
        self,
        target_column: str,
        batch_size: int = 32,
        shuffle: bool = False,
        **kwargs: Any,
    ):
        """Return a PyTorch ``DataLoader`` that streams batches from disk.

        Each yielded element is a ``(X, y)`` tuple of tensors where
        ``y`` is the column named by *target_column* and ``X`` is every
        other *numeric* column (non-numeric features are excluded; a
        non-numeric target raises ``HybridFrameError``).

        Parameters
        ----------
        target_column : str
            Column to use as the label ``y``.
        batch_size : int
            Rows per batch (default 32).
        shuffle : bool
            Ignored (data is always sequential over an immutable relation).
        **kwargs
            Extra arguments forwarded to ``torch.utils.data.DataLoader``.

        Returns
        -------
        torch.utils.data.DataLoader
        """
        if not HAS_TORCH:
            raise HybridFrameError(
                "torch is required for to_torch_dataloader(). Install with: pip install torch"
            )

        class _HybridIterableDataset(IterableDataset):
            def __init__(self, hf: "HybridFrame", target: str, bs: int):
                super().__init__()
                self._hf = hf
                self._target = target
                self._bs = bs

            def __iter__(self):
                for chunk in self._hf.fetch_chunked(batch_size=self._bs):
                    pdf = chunk.to_pandas(copy=False)
                    if self._target not in pdf.columns:
                        raise HybridFrameError(
                            f"Target column {self._target!r} not found"
                        )
                    feature_cols = [
                        c
                        for c in pdf.columns
                        if c != self._target
                        and pd.api.types.is_numeric_dtype(pdf[c].dtype)
                        and not pd.api.types.is_bool_dtype(pdf[c].dtype)
                    ]
                    target_dtype = pdf[self._target].dtype
                    if not pd.api.types.is_numeric_dtype(
                        target_dtype
                    ) or pd.api.types.is_bool_dtype(target_dtype):
                        raise HybridFrameError(
                            "to_torch_dataloader requires a numeric target "
                            f"column; {self._target!r} has dtype {target_dtype}"
                        )
                    X = _pack_numeric_matrix(pdf, feature_cols)
                    y = np.ascontiguousarray(
                        pdf[self._target].to_numpy(copy=False)
                    )
                    yield torch.from_numpy(X), torch.from_numpy(y)

        dataset = _HybridIterableDataset(self, target_column, batch_size)
        return DataLoader(dataset, batch_size=None, **kwargs)

    def memory_usage(
        self, deep: bool = False, index: bool = True
    ) -> pd.Series:
        if self._engine is Engine.PANDAS_DATAFRAME and self._df is not None:
            if HAS_RUST:
                _plan = self._memory_plan(self._df, deep)
                if _plan is not None:
                    _kinds, _itemsizes, _extras, _n, _idx_b = _plan
                    _vals = [
                        int(
                            _core.memory_usage_total(
                                [_k1], [_i1], [_e1], _n, 0
                            )
                        )
                        for _k1, _i1, _e1 in zip(
                            _kinds, _itemsizes, _extras
                        )
                    ]
                    if index:
                        _vals = [int(_idx_b)] + _vals
                        _labels = ["Index"] + list(self._df.columns)
                    else:
                        _labels = list(self._df.columns)
                    return pd.Series(_vals, index=_labels, dtype=np.intp)
            return self._df.memory_usage(index=index, deep=deep)
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            est = _estimate_relation_memory(self._relation)
            total_bytes = int(est * (1024 ** 3))
            n = len(self.columns)
            if n == 0:
                return pd.Series(dtype=int)
            per_col = total_bytes // n
            return pd.Series(
                {c: per_col for c in self.columns},
                name="memory_usage",
            )
        return pd.Series(dtype=int)


    # ------------------------------------------------------------------
    # Numeric column detection helper
    # ------------------------------------------------------------------
    def _get_numeric_columns(self) -> List[str]:
        dt = self.dtypes
        return [
            c for c in dt.index
            if "int" in str(dt[c]).lower() or "float" in str(dt[c]).lower()
            or "double" in str(dt[c]).lower() or "decimal" in str(dt[c]).lower()
        ]

    # ------------------------------------------------------------------
    # isnull / notnull
    # ------------------------------------------------------------------
    def isnull(self) -> pd.DataFrame:
        return self.isna()

    def notnull(self) -> pd.DataFrame:
        return ~self.isna()

    # ------------------------------------------------------------------
    # replace
    # ------------------------------------------------------------------
    @staticmethod
    def _replace_key_compatible(mapping_keys: List[Any], dtype: Any) -> bool:
        s = str(dtype).lower()
        is_num = any(t in s for t in ["int", "float", "double", "decimal", "numeric"])
        is_str = any(t in s for t in ["varchar", "text", "string"]) or s == "object"
        is_bool = "bool" in s
        for k in mapping_keys:
            if isinstance(k, bool) and is_bool:
                return True
            if isinstance(k, str) and is_str:
                return True
            if isinstance(k, (int, float, np.integer, np.floating)) and is_num:
                return True
        return False

    def _try_native_replace(self, to_replace) -> set:
        """Native Rust replace for eligible columns (Arrow strings with
        str->str mappings, numeric columns with numeric mappings).
        Returns handled columns; the rest use the pandas fallback with
        simultaneous (non-chained) replace semantics preserved."""
        if not HAS_RUST or self._df is None or len(self._df) < 1000:
            return set()
        is_per_col = bool(to_replace) and all(
            isinstance(v, dict) for v in to_replace.values()
        )
        handled = set()
        for c in self.columns:
            mapping = to_replace.get(c, {}) if is_per_col else to_replace
            if not mapping or not self._replace_key_compatible(
                list(mapping.keys()), self._df[c].dtype
            ):
                continue
            if any(k is None for k in mapping):
                continue
            if any(isinstance(k, float) and k != k for k in mapping):
                continue
            s = self._df[c]
            try:
                if _is_arrow_string_dtype(s.dtype) and all(
                    isinstance(k, str) and isinstance(v, str)
                    for k, v in mapping.items()
                ):
                    o, d, v, hv, vo = _arrow_string_buffers(s)
                    off_b, data_b, val_b = _core.replace_arrow_strings(
                        o, d, v, hv, vo,
                        [str(k) for k in mapping],
                        [str(v) for v in mapping.values()],
                    )
                    arr = pa.Array.from_buffers(
                        pa.string(),
                        len(s),
                        [
                            pa.py_buffer(val_b),
                            pa.py_buffer(np.frombuffer(off_b, dtype=np.int32)),
                            pa.py_buffer(data_b),
                        ],
                    )
                    if isinstance(s.dtype, pd.StringDtype):
                        try:
                            new_col = pd.array(arr, dtype=s.dtype)
                        except Exception:
                            new_col = pd.array(arr)
                    else:
                        new_col = pd.array(arr)
                    self._df[c] = new_col
                    handled.add(c)
                elif s.dtype.kind in "fiu" and all(
                    isinstance(k, (int, float))
                    and not isinstance(k, bool)
                    and isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    for k, v in mapping.items()
                ):
                    view = _numeric_numpy_view(s)
                    if not isinstance(view, np.ndarray) or view.dtype.kind not in "fiu":
                        continue
                    raw_list, tags = _core.parallel_replace(
                        [view],
                        [float(k) for k in mapping],
                        [float(v) for v in mapping.values()],
                    )
                    self._assign_kernel_column(c, raw_list[0], tags[0])
                    handled.add(c)
            except Exception:
                continue
        return handled

    def replace(self, to_replace: Union[Dict[Any, Any], Dict[str, Dict[Any, Any]]]) -> "HybridFrame":
        if isinstance(to_replace, pd.DataFrame):
            if bool(to_replace.index.duplicated().any()):
                self._to_pandas()
                self._df = self._df.replace(to_replace)
                return self
            to_replace = {
                _c: dict(zip(to_replace.index, to_replace[_c]))
                for _c in to_replace.columns
                if _c in self.columns
            }
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            rel = self._relation  # noqa: F841 (DuckDB scope resolution)
            is_per_col = to_replace and all(isinstance(v, dict) for v in to_replace.values())
            exprs = []
            _dtypes = self.dtypes
            for c in self.columns:
                mapping = to_replace.get(c, {}) if is_per_col else to_replace
                if mapping and self._replace_key_compatible(list(mapping.keys()), _dtypes[c]):
                    _cid = _sql_identifier(c)
                    parts = " ".join(
                        f"WHEN {_cid} = {_sql_literal(k)} THEN {_sql_literal(v)}"
                        for k, v in mapping.items()
                    )
                    exprs.append(f"CASE {parts} ELSE {_cid} END AS {_cid}")
                else:
                    exprs.append(_sql_identifier(c))
            sql = f"SELECT {', '.join(exprs)} FROM rel"
            try:
                self._relation = self._conn.sql(sql)
            except duckdb.Error as e:
                raise HybridFrameError(f"replace failed: {e}") from e
            return self
        self._to_pandas()
        _handled = self._try_native_replace(to_replace)
        _rem = [c for c in self.columns if c not in _handled]
        if _rem:
            _is_per_col = bool(to_replace) and all(
                isinstance(v, dict) for v in to_replace.values()
            )
            _sub = (
                {c: to_replace[c] for c in _rem if c in to_replace}
                if _is_per_col
                else to_replace
            )
            if not (isinstance(_sub, dict) and not _sub):
                self._df[_rem] = self._df[_rem].replace(_sub)
        return self

    # ------------------------------------------------------------------
    # where
    # ------------------------------------------------------------------
    def where(self, cond: str, other: Any = None) -> "HybridFrame":
        """Keep values where the trusted SQL condition ``cond`` holds
        (evaluated by DuckDB as-is — only pass trusted input)."""
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            rel = self._relation  # noqa: F841 (DuckDB scope resolution)
            is_dict = isinstance(other, dict)
            num = set(self._get_numeric_columns())
            exprs = []
            for c in self.columns:
                val = other.get(c, None) if is_dict else other
                _cid = _sql_identifier(c)
                if val is not None and c in num:
                    exprs.append(
                        f"CASE WHEN ({cond}) THEN {_cid} ELSE {_sql_literal(val)} END AS {_cid}"
                    )
                elif val is None and c in num:
                    exprs.append(
                        f"CASE WHEN ({cond}) THEN {_cid} ELSE NULL END AS {_cid}"
                    )
                else:
                    exprs.append(_cid)
            sql = f"SELECT {', '.join(exprs)} FROM rel"
            try:
                self._relation = self._conn.sql(sql)
            except duckdb.Error as e:
                raise HybridFrameError(f"where failed: {e}") from e
            return self
        self._to_duckdb()
        return self.where(cond, other=other)

    # ------------------------------------------------------------------
    # between
    # ------------------------------------------------------------------
    def between(self, column: str, low: Any, high: Any) -> "HybridFrame":
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            try:
                self._relation = self._relation.filter(
                    _column_expr(column).between(
                        duckdb.ConstantExpression(low),
                        duckdb.ConstantExpression(high),
                    )
                )
            except Exception:
                rel = self._relation  # noqa: F841 (DuckDB scope resolution)
                try:
                    self._relation = self._conn.sql(
                        f"SELECT * FROM rel WHERE {_sql_identifier(column)} "
                        f"BETWEEN {_sql_literal(low)} AND {_sql_literal(high)}"
                    )
                except duckdb.Error as e:
                    raise HybridFrameError(f"between failed: {e}") from e
            return self
        self._to_pandas()
        try:
            self._df = self._df[self._df[column].between(low, high)]
        except KeyError as e:
            raise HybridFrameError(f"Column not found: {e}") from e
        return self

    # ------------------------------------------------------------------
    # idxmin / idxmax
    # ------------------------------------------------------------------
    def idxmin(self, column: str) -> int:
        self._to_pandas()
        try:
            return int(self._df[column].to_numpy().argmin())
        except Exception as e:
            raise HybridFrameError(f"idxmin failed: {e}") from e

    def idxmax(self, column: str) -> int:
        self._to_pandas()
        try:
            return int(self._df[column].to_numpy().argmax())
        except Exception as e:
            raise HybridFrameError(f"idxmax failed: {e}") from e

    # ------------------------------------------------------------------
    # abs / round
    # ------------------------------------------------------------------
    def abs(self) -> "HybridFrame":
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            num = set(self._get_numeric_columns())
            try:
                self._relation = self._relation.project(
                    *[
                        duckdb.FunctionExpression(
                            "abs", _column_expr(c)
                        ).alias(c)
                        if c in num
                        else _column_expr(c)
                        for c in self.columns
                    ]
                )
            except duckdb.Error as e:
                raise HybridFrameError(f"abs failed: {e}") from e
            return self
        self._to_pandas()
        _all = list(self.columns)
        _handled = set()
        try:
            _kinds = {self._df[c].dtype.kind for c in _all}
        except Exception:
            _kinds = set()
        if _kinds and _kinds <= set("fiub"):
            _handled = self._try_parallel_columnar(_K_ABS, _all, params={})
        _rem = [c for c in _all if c not in _handled]
        if _rem:
            self._df[_rem] = self._df[_rem].abs()
        elif not _handled:
            self._df = self._df.abs()
        return self

    def round(self, decimals: int = 0) -> "HybridFrame":
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            num = set(self._get_numeric_columns())
            try:
                self._relation = self._relation.project(
                    *[
                        duckdb.FunctionExpression(
                            "round",
                            _column_expr(c),
                            duckdb.ConstantExpression(decimals),
                        ).alias(c)
                        if c in num
                        else _column_expr(c)
                        for c in self.columns
                    ]
                )
            except duckdb.Error as e:
                raise HybridFrameError(f"round failed: {e}") from e
            return self
        self._to_pandas()
        _float_cols = [
            c for c in self.columns if self._df[c].dtype.kind == "f"
        ]
        _handled = (
            self._try_parallel_columnar(
                _K_ROUND, _float_cols,
                params={c: (float(decimals), float("nan")) for c in _float_cols},
            )
            if _float_cols
            else set()
        )
        _rem = [c for c in self.columns if c not in _handled]
        if _rem:
            self._df[_rem] = self._df[_rem].round(decimals)
        return self

    # ------------------------------------------------------------------
    # diff
    # ------------------------------------------------------------------
    def diff(self, order_by: Optional[str] = None) -> "HybridFrame":
        if self._df is None and self._relation is None:
            return HybridFrame()
        if (
            order_by is not None
            and self._engine is Engine.DUCKDB_RELATION
            and self._relation is not None
        ):
            _rows = self._rows_known_upper()
            if _rows is None or _rows >= 1_000_000:
                rel = self._relation  # noqa: F841 (DuckDB scope resolution)
                num = set(self._get_numeric_columns())
                order_expr = f"ORDER BY {_sql_identifier(order_by)}"
                exprs = [
                    (
                        f"({_sql_identifier(c)} - LAG({_sql_identifier(c)}) "
                        f"OVER ({order_expr})) AS {_sql_identifier(c)}"
                    )
                    if c in num else _sql_identifier(c)
                    for c in self.columns
                ]
                sql = f"SELECT {', '.join(exprs)} FROM rel"
                try:
                    self._relation = self._conn.sql(sql)
                except duckdb.Error as e:
                    raise HybridFrameError(f"diff failed: {e}") from e
                return self
        self._to_pandas()
        numeric_cols = self._get_numeric_columns()
        _handled = self._try_parallel_columnar(_K_DIFF, numeric_cols, params={})
        _rem = [c for c in numeric_cols if c not in _handled]
        if _rem:
            self._df[_rem] = self._df[_rem].diff()
        return self

    # ------------------------------------------------------------------
    # Cumulative operations
    # ------------------------------------------------------------------
    def cumsum(self, order_by: Optional[str] = None) -> "HybridFrame":
        return self._cum_op("SUM", order_by)

    def cumprod(self, order_by: Optional[str] = None) -> "HybridFrame":
        return self._cum_op("PRODUCT", order_by)

    def cummin(self, order_by: Optional[str] = None) -> "HybridFrame":
        return self._cum_op("MIN", order_by)

    def cummax(self, order_by: Optional[str] = None) -> "HybridFrame":
        return self._cum_op("MAX", order_by)

    def _rows_known_upper(self) -> Optional[int]:
        """Best-known upper bound on relation rows (cache/hint/shape)."""
        if self._relation is None:
            return None
        if (
            getattr(self, "_shape_rel", None) is self._relation
            and getattr(self, "_cached_shape", None) is not None
        ):
            return int(self._cached_shape[0])
        if getattr(self, "_rows_hint", None) is not None:
            return int(self._rows_hint)
        try:
            return int(self._relation.shape[0])
        except Exception:
            return None

    def rolling_std(
        self, window: int, min_periods: Optional[int] = None, ddof: int = 1, center: bool = False
    ) -> "HybridFrame":
        """Rolling std (pandas semantics)."""
        return self._rolling_op(window, min_periods, agg="std", ddof=ddof, center=center)

    def rolling_var(
        self, window: int, min_periods: Optional[int] = None, ddof: int = 1, center: bool = False
    ) -> "HybridFrame":
        """Rolling variance (pandas semantics)."""
        return self._rolling_op(window, min_periods, agg="var", ddof=ddof, center=center)

    def rolling_count(
        self, window: int, min_periods: Optional[int] = None, center: bool = False
    ) -> "HybridFrame":
        """Rolling non-NaN count (pandas semantics: masked on window rows)."""
        return self._rolling_op(window, min_periods, agg="count", center=center)

    def rolling_median(
        self, window: int, min_periods: Optional[int] = None, center: bool = False
    ) -> "HybridFrame":
        """Rolling median (pandas semantics)."""
        return self._rolling_op(window, min_periods, agg="median", center=center)

    def rolling_min(
        self, window: int, min_periods: Optional[int] = None, center: bool = False
    ) -> "HybridFrame":
        """Rolling min (pandas semantics)."""
        return self._rolling_op(window, min_periods, agg="min", center=center)

    def rolling_max(
        self, window: int, min_periods: Optional[int] = None, center: bool = False
    ) -> "HybridFrame":
        """Rolling max (pandas semantics)."""
        return self._rolling_op(window, min_periods, agg="max", center=center)

    def rolling_mean(
        self, window: int, min_periods: Optional[int] = None, center: bool = False
    ) -> "HybridFrame":
        """Rolling mean over the current row order (pandas semantics:
        NaN-skipping, min_periods defaults to window, float64 output)."""
        return self._rolling_op(window, min_periods, agg="mean", center=center)

    def rolling_sum(
        self, window: int, min_periods: Optional[int] = None, center: bool = False
    ) -> "HybridFrame":
        """Rolling sum over the current row order (pandas semantics)."""
        return self._rolling_op(window, min_periods, agg="sum", center=center)

    def rolling(self, window, min_periods=None, center=False, axis=0, on=None, **kwargs) -> "_RollingWindow":
        # Pandas-style rolling window object (new frame per aggregation).
        if axis not in (0, "index"):
            raise HybridFrameError("rolling axis=1 unsupported")
        if kwargs:
            raise HybridFrameError(
                "rolling unsupported parameters: " + str(sorted(kwargs))
            )
        return _RollingWindow(self, window, min_periods=min_periods, center=center, on=on)

    def expanding(self, min_periods=1, axis=0, **kwargs) -> "_ExpandingWindow":
        # Pandas-style expanding window object (new frame per aggregation).
        if axis not in (0, "index"):
            raise HybridFrameError("expanding axis=1 unsupported")
        if kwargs:
            raise HybridFrameError(
                "expanding unsupported parameters: " + str(sorted(kwargs))
            )
        return _ExpandingWindow(self, min_periods=min_periods)

    def ewm(self, com=None, span=None, halflife=None, alpha=None, adjust=True, min_periods=0, ignore_na=False, axis=0, times=None, **kwargs) -> "_EwmWindow":
        # Pandas-style EWM object; com converts to alpha like pandas.
        if axis not in (0, "index"):
            raise HybridFrameError("ewm axis=1 unsupported")
        if kwargs:
            raise HybridFrameError(
                "ewm unsupported parameters: " + str(sorted(kwargs))
            )
        if com is not None:
            # With times=, halflife is the timescale unit and may
            # accompany exactly one of com/span/alpha (pandas rule).
            _given = (
                [x is not None for x in (span, alpha)]
                if times is not None
                else [x is not None for x in (span, halflife, alpha)]
            )
            if any(_given):
                raise ValueError(
                    "comass, span, halflife, and alpha are mutually exclusive"
                )
            alpha = 1.0 / (1.0 + float(com))
        return _EwmWindow(
            self, span=span, halflife=halflife, alpha=alpha, adjust=adjust,
            min_periods=min_periods, ignore_na=ignore_na, times=times,
        )

    def resample(self, rule, on=None, level=None, axis=0, **kwargs) -> "_Resampler":
        # Pandas-style resampler object delegating to the flat resample_* ops.
        if axis not in (0, "index"):
            raise HybridFrameError("resample axis=1 unsupported")
        return _Resampler(self, rule, on=on, level=level, **kwargs)

    def add_prefix(self, prefix) -> "HybridFrame":
        # Pandas semantics: new frame with prefixed column names.
        out = self.copy()
        return out.rename(columns={c: f"{prefix}{c}" for c in out.columns})

    def add_suffix(self, suffix) -> "HybridFrame":
        # Pandas semantics: new frame with suffixed column names.
        out = self.copy()
        return out.rename(columns={c: f"{c}{suffix}" for c in out.columns})

    def _rolling_op(self, window, min_periods, agg="mean", ddof=1, center=False) -> "HybridFrame":
        if int(window) < 1:
            raise HybridFrameError("rolling window must be >= 1")
        window = int(window)
        mp = window if min_periods is None else int(min_periods)
        if mp < 1:
            raise HybridFrameError("rolling min_periods must be >= 1")
        _needs3 = bool(center) or ddof != 1 or agg in ("count", "median", "var")
        if self._engine is Engine.DUCKDB_RELATION and self._relation is not None:
            # Rolling windows are order-dependent; a DuckDB window
            # without ORDER BY would scramble frame order. Always
            # materialize (scan order) and run the Rust rolling kernels.
            self._to_pandas()
        self._to_pandas()
        num_cols = self._get_numeric_columns()
        if not num_cols:
            return self
        handled = set()
        if HAS_RUST and type(self)._PANDAS_THREADS != 1:
            views = {}
            for c in num_cols:
                try:
                    v = _numeric_numpy_view(self._df[c])
                except Exception:
                    continue
                if isinstance(v, np.ndarray) and v.dtype.kind in "fiu":
                    views[c] = v
            total = sum(len(v) for v in views.values())
            if views and total >= type(self)._PARALLEL_MIN_ELEMENTS:
                try:
                    if _needs3:
                        _left = window // 2 if center else window - 1
                        _right = (window - 1 - _left) if center else 0
                        _mode3 = {"sum": 0, "mean": 1, "std": 2, "min": 3, "max": 4, "count": 5, "var": 6, "median": 7}[agg]
                        raw_list, _tags = _core.parallel_rolling3(
                            list(views.values()), _left, _right, mp, _mode3, float(ddof)
                        )
                    else:
                        _mode_code = {"sum": 0, "mean": 1, "std": 2, "min": 3, "max": 4}[agg]
                        raw_list, _tags = _core.parallel_rolling2(
                            list(views.values()), window, mp, _mode_code
                        )
                    for (c, _v), raw in zip(views.items(), raw_list):
                        self._df[c] = np.frombuffer(raw, dtype=np.float64)
                        handled.add(c)
                except Exception:
                    handled = set()
        rem = [c for c in num_cols if c not in handled]
        if rem:
            roll = self._df[rem].rolling(window, min_periods=mp, center=center)
            _kw = {"ddof": ddof} if agg in ("std", "var") else {}
            self._df[rem] = getattr(roll, agg)(**_kw)
        return self
    def _cum_op(self, op: str, order_by: Optional[str] = None) -> "HybridFrame":
        # Without an explicit order_by the frame order is the scan
        # order, which a DuckDB window cannot reproduce (ORDER BY
        # (SELECT NULL) is arbitrary) -- route those to pandas where
        # the Rust cumscan runs in materialized frame order.
        if (
            order_by is not None
            and self._engine is Engine.DUCKDB_RELATION
            and self._relation is not None
        ):
            _rows = self._rows_known_upper()
            if _rows is None or _rows >= 1_000_000:
                rel = self._relation  # noqa: F841 (DuckDB scope resolution)
                num = set(self._get_numeric_columns())
                order_expr = f"ORDER BY {_sql_identifier(order_by)}"
                window = f"OVER ({order_expr} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
                exprs = [
                    f"{op}({_sql_identifier(c)}) {window} AS {_sql_identifier(c)}"
                    if c in num else _sql_identifier(c)
                    for c in self.columns
                ]
                sql = f"SELECT {', '.join(exprs)} FROM rel"
                try:
                    self._relation = self._conn.sql(sql)
                except duckdb.Error as e:
                    raise HybridFrameError(f"{op.lower()} failed: {e}") from e
                return self
        self._to_pandas()
        _op_code = {"SUM": _K_CUMSUM, "PRODUCT": _K_CUMPROD, "MIN": _K_CUMMIN, "MAX": _K_CUMMAX}[op]
        _num_cols = self._get_numeric_columns()
        _handled = self._try_parallel_columnar(_op_code, _num_cols, params={})
        # Numeric-only, matching the DuckDB path (non-numeric columns are
        # left unchanged). Cumsum over string columns in pandas would
        # concatenate cumulatively — O(n^2) memory at scale.
        _rem = [c for c in _num_cols if c not in _handled]
        if _rem and not _handled and len(_rem) == len(self.columns):
            # All columns numeric: whole-frame op avoids subset copy overhead
            if op == "SUM":
                self._df = self._df.cumsum()
            elif op == "PRODUCT":
                self._df = self._df.cumprod()
            elif op == "MIN":
                self._df = self._df.cummin()
            elif op == "MAX":
                self._df = self._df.cummax()
        elif _rem:
            _sub = self._df[_rem]
            if op == "SUM":
                _sub = _sub.cumsum()
            elif op == "PRODUCT":
                _sub = _sub.cumprod()
            elif op == "MIN":
                _sub = _sub.cummin()
            elif op == "MAX":
                _sub = _sub.cummax()
            self._df[_rem] = _sub
        return self


class _RollingWindow:
    # Pandas-style rolling object: aggregations return new frames and
    # leave the source untouched, over the Rust rolling kernels
    # (trailing and centered extents, count, median, var/std ddof).
    def __init__(self, hf, window, min_periods=None, center=False, on=None):
        if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
            raise HybridFrameError(
                "rolling window must be a positive int; "
                "time-based windows unsupported"
            )
        if int(window) < 1:
            raise HybridFrameError("rolling window must be >= 1")
        if on is not None:
            raise HybridFrameError("rolling(on=...) unsupported")
        self._hf = hf
        self._window = int(window)
        self._min_periods = min_periods
        self._center = bool(center)

    def __repr__(self):
        return (
            "<_RollingWindow window="
            + str(self._window)
            + " min_periods="
            + str(self._min_periods)
            + " center="
            + str(self._center)
            + ">"
        )

    def _call(self, meth, **kw):
        out = self._hf.copy()
        getattr(out, meth)(
            self._window, self._min_periods, center=self._center, **kw
        )
        return out

    def mean(self):
        return self._call("rolling_mean")

    def sum(self):
        return self._call("rolling_sum")

    def min(self):
        return self._call("rolling_min")

    def max(self):
        return self._call("rolling_max")

    def std(self, ddof=1):
        return self._call("rolling_std", ddof=ddof)

    def var(self, ddof=1):
        return self._call("rolling_var", ddof=ddof)

    def count(self):
        return self._call("rolling_count")

    def median(self):
        return self._call("rolling_median")


class _ExpandingWindow:
    # Pandas-style expanding object; mean/sum/std/var route to the Rust
    # prefix-scan kernels via the flat ops, the rest use pandas on a copy.
    def __init__(self, hf, min_periods=1):
        self._hf = hf
        self._min_periods = int(min_periods)

    def __repr__(self):
        return "<_ExpandingWindow min_periods=" + str(self._min_periods) + ">"

    def mean(self):
        out = self._hf.copy()
        out.expanding_mean(min_periods=self._min_periods)
        return out

    def sum(self):
        out = self._hf.copy()
        out.expanding_sum(min_periods=self._min_periods)
        return out

    def std(self, ddof=1):
        out = self._hf.copy()
        out.expanding_std(min_periods=self._min_periods, ddof=ddof)
        return out

    def var(self, ddof=1):
        out = self._hf.copy()
        out.expanding_var(min_periods=self._min_periods, ddof=ddof)
        return out

    def _ext(self, name):
        out = self._hf.copy()
        out._to_pandas()
        num = out._get_numeric_columns()
        handled = out._try_kernel_expanding_ext(num, self._min_periods, name) if num else set()
        rem = [c for c in num if c not in handled]
        if rem:
            out._df[rem] = getattr(
                out._df[rem].expanding(min_periods=self._min_periods), name
            )()
        return out

    def min(self):
        return self._ext("min")

    def max(self):
        return self._ext("max")

    def count(self):
        return self._ext("count")

    def median(self):
        return self._ext("median")


class _EwmWindow:
    # Pandas-style EWM object over the native adjust=True/False kernels.
    # times= (irregular spacing) uses the pandas route on a copy.
    def __init__(self, hf, span=None, halflife=None, alpha=None, adjust=True, min_periods=0, ignore_na=False, times=None):
        self._hf = hf
        self._span = span
        self._halflife = halflife
        self._alpha = alpha
        self._adjust = adjust
        self._min_periods = int(min_periods)
        self._ignore_na = bool(ignore_na)
        self._times = times

    def __repr__(self):
        return (
            "<_EwmWindow span="
            + str(self._span)
            + " alpha="
            + str(self._alpha)
            + " adjust="
            + str(self._adjust)
            + ">"
        )

    def _native(self, meth, **kw):
        out = self._hf.copy()
        getattr(out, meth)(
            span=self._span,
            halflife=self._halflife,
            alpha=self._alpha,
            adjust=self._adjust,
            min_periods=self._min_periods,
            ignore_na=self._ignore_na,
            **kw,
        )
        return out

    def mean(self):
        # times= (irregular spacing) goes through the native times
        # kernel in ewm_mean; adjust=False+times raises like pandas.
        out = self._hf.copy()
        out.ewm_mean(
            span=self._span,
            halflife=self._halflife,
            alpha=self._alpha,
            adjust=self._adjust,
            min_periods=self._min_periods,
            ignore_na=self._ignore_na,
            times=self._times,
        )
        return out

    def var(self, bias=False):
        out = self._hf.copy()
        out.ewm_var(
            span=self._span,
            halflife=self._halflife,
            alpha=self._alpha,
            adjust=self._adjust,
            min_periods=self._min_periods,
            bias=bias,
            ignore_na=self._ignore_na,
            times=self._times,
        )
        return out

    def std(self, bias=False):
        out = self._hf.copy()
        out.ewm_std(
            span=self._span,
            halflife=self._halflife,
            alpha=self._alpha,
            adjust=self._adjust,
            min_periods=self._min_periods,
            bias=bias,
            ignore_na=self._ignore_na,
            times=self._times,
        )
        return out


class _Resampler:
    # Pandas-style resampler over the flat resample_* ops (already
    # returning new frames, native kernels for fixed/variable rules).
    _AGGS = ("mean", "sum", "std", "min", "max", "count", "median", "first", "last")

    def __init__(self, hf, rule, on=None, level=None, **kwargs):
        if level is not None:
            raise HybridFrameError(
                "resample(level=...) unsupported; use on= or a DatetimeIndex"
            )
        self._hf = hf
        self._rule = rule
        self._on = on
        self._kwargs = kwargs

    def __repr__(self):
        return "<_Resampler rule=" + str(self._rule) + " on=" + str(self._on) + ">"

    def _apply(self, name):
        return getattr(self._hf, "resample_" + name)(
            self._rule, on=self._on, **self._kwargs
        )

    def mean(self):
        return self._apply("mean")

    def sum(self):
        return self._apply("sum")

    def std(self):
        return self._apply("std")

    def min(self):
        return self._apply("min")

    def max(self):
        return self._apply("max")

    def count(self):
        return self._apply("count")

    def median(self):
        return self._apply("median")

    def first(self):
        return self._apply("first")

    def last(self):
        return self._apply("last")

    def agg(self, func, *args, **kwargs):
        if args or kwargs:
            raise HybridFrameError("resample agg() extra arguments unsupported")
        if not isinstance(func, str) or func not in self._AGGS:
            raise HybridFrameError(
                "resample agg() supports: " + ", ".join(self._AGGS)
            )
        return self._apply(func)


# Sync the Rust thread pool with the configured pandas-engine thread count.
HybridFrame.set_pandas_threads(HybridFrame._PANDAS_THREADS)


