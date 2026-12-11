"""Engine selector (Rust core + Python fallback) and numeric packing tests."""
import itertools

import numpy as np
import pandas as pd
import pytest

import hybrid_frame
from hybrid_frame import HybridFrame
from hybrid_frame.__init__ import (
    _OP_DISTINCT,
    _OP_FILTER,
    _OP_FILTER_SIMPLE,
    _OP_GROUPBY,
    _OP_JOIN,
    _OP_METADATA,
    _OP_PANDAS_ONLY,
    _OP_SORT,
    _decide_engine_core,
    _pack_numeric_matrix,
    _select_engine_py,
)


@pytest.fixture
def df():
    return pd.DataFrame({
        "dept": ["eng", "eng", "mkt", "mkt"],
        "salary": [100.0, 200.0, 50.0, 70.0],
        "n": [1, 2, 3, 4],
    })


def test_selector_rust_python_parity():
    currents = [0, 1, 2]
    ops = [_OP_FILTER, _OP_GROUPBY, _OP_SORT, _OP_DISTINCT, _OP_JOIN,
           _OP_METADATA, _OP_PANDAS_ONLY, _OP_FILTER_SIMPLE]
    rows = [-1, 0, 50, 500_000]
    nbytes = [-1, 10, 10**9]
    for current, op, r, nb in itertools.product(currents, ops, rows, nbytes):
        for prefer in (0, 1):
            expected = _select_engine_py(current, op, r, nb, 100_000, 0, prefer)
            got = _decide_engine_core(current, op, r, nb, 100_000, 0, prefer)
            assert got == expected, (current, op, r, nb, prefer)


def test_rust_core_loaded():
    if hybrid_frame.HAS_RUST:
        assert hybrid_frame._core.policy_version() == "rust-selector/1"
        assert hybrid_frame._core.select_engine(0, _OP_GROUPBY, 50, -1, 100_000, 0, 1) == 0
    else:
        pytest.skip("Rust extension not built (fallback path active)")


def test_small_groupby_stays_pandas(df):
    hf = HybridFrame.from_pandas(df, copy=False)
    hf.groupby_agg(["dept"], {"salary": "sum", "n": ["mean", "nunique"]})
    assert hf._engine.name == "PANDAS_DATAFRAME"
    out = hf.to_pandas(copy=False).set_index("dept")
    assert out.loc["eng", "salary_sum"] == 300.0
    assert out.loc["eng", "n_mean"] == 1.5
    assert out.loc["eng", "n_nunique"] == 2
    assert set(out.columns) >= {"salary_sum", "n_mean", "n_nunique"}


def test_groupby_keeps_null_group(df):
    df2 = df.copy()
    df2.loc[0, "dept"] = None
    df2.loc[1, "dept"] = None
    hf = HybridFrame.from_pandas(df2, copy=False)
    hf.groupby_agg(["dept"], {"salary": "sum"})
    out = hf.to_pandas(copy=False)
    assert out["salary_sum"].sum() == df["salary"].sum()  # NULL group kept, like SQL


def test_threshold_zero_rows_forces_duckdb(df, monkeypatch):
    monkeypatch.setattr(HybridFrame, "_PANDAS_THRESHOLD_ROWS", 0)
    hf = HybridFrame.from_pandas(df, copy=False)
    hf.groupby_agg(["dept"], {"salary": "sum"})
    assert hf._engine.name == "DUCKDB_RELATION"
    out = hf.to_pandas(copy=False).set_index("dept")
    assert out.loc["mkt", "salary_sum"] == 120.0


def test_threshold_rows_boundary(df, monkeypatch):
    # Master threshold 0 disables bypass entirely (per-op floors off).
    monkeypatch.setattr(HybridFrame, "_PANDAS_THRESHOLD_ROWS", 0)
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.groupby_agg(["dept"], {"salary": "sum"})
    assert hf._engine.name == "DUCKDB_RELATION"
    monkeypatch.setattr(HybridFrame, "_PANDAS_THRESHOLD_ROWS", 5)
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.groupby_agg(["dept"], {"salary": "sum"})
    assert hf2._engine.name == "PANDAS_DATAFRAME"  # 4 rows < 5 (floor >= 5)


def test_threshold_bytes_forces_duckdb(df, monkeypatch):
    monkeypatch.setattr(HybridFrame, "_PANDAS_THRESHOLD_ROWS", 100_000)
    monkeypatch.setattr(HybridFrame, "_PANDAS_THRESHOLD_BYTES", 1)
    hf = HybridFrame.from_pandas(df, copy=False)
    hf.groupby_agg(["dept"], {"salary": "sum"})
    assert hf._engine.name == "DUCKDB_RELATION"


def test_sort_bypass_and_list_ascending(df):
    hf = HybridFrame.from_pandas(df, copy=False)
    hf.sort_values(["dept", "salary"], ascending=[True, False])
    assert hf._engine.name == "PANDAS_DATAFRAME"
    out = hf.to_pandas(copy=False)
    assert out.iloc[0]["dept"] == "eng" and out.iloc[0]["salary"] == 200.0


def test_sort_list_ascending_on_duckdb(df):
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf._to_duckdb()
    hf.sort_values(["dept", "salary"], ascending=[True, False])
    out = hf.limit(2).to_pandas(copy=False)
    assert out.iloc[0]["dept"] == "eng" and out.iloc[0]["salary"] == 200.0


def test_distinct_bypass_stays_pandas():
    d = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    hf = HybridFrame.from_pandas(d, copy=False)
    hf.distinct()
    assert hf._engine.name == "PANDAS_DATAFRAME"
    assert hf.shape == (2, 2)


def test_filter_bypass_disabled_routes_duckdb(df, monkeypatch):
    # With the pandas threshold at 0 the selector always routes filter()
    # to DuckDB (translatable-subset bypass covered in filter bypass tests).
    monkeypatch.setattr(HybridFrame, "_PANDAS_THRESHOLD_ROWS", 0)
    hf = HybridFrame.from_pandas(df, copy=False)
    hf.filter("salary > 60")
    assert hf._engine.name == "DUCKDB_RELATION"
    assert hf.to_pandas(copy=False).shape[0] == 3


def test_pack_numeric_matrix(df, monkeypatch):
    mixed = pd.DataFrame({
        "i": pd.array([1, 2, 3], dtype="int64[pyarrow]"),
        "f": pd.array([0.5, 1.5, 2.5], dtype="double[pyarrow]"),
        "s": ["a", "b", "c"],
    })
    expected = np.array([[1, 0.5], [2, 1.5], [3, 2.5]], dtype=np.float32)
    got = _pack_numeric_matrix(mixed, ["i", "f"])
    assert got.dtype == np.float32 and got.shape == (3, 2)
    assert np.array_equal(got, expected)
    # Fallback (no Rust) must produce the identical matrix.
    monkeypatch.setattr(hybrid_frame.core, "HAS_RUST", False)
    got_fb = _pack_numeric_matrix(mixed, ["i", "f"])
    assert np.array_equal(got_fb, expected)


def test_pool_is_bounded():
    assert HybridFrame._pool.maxsize == HybridFrame._POOL_MAX_SIZE


def test_set_pandas_threshold_classmethod(monkeypatch):
    monkeypatch.setattr(HybridFrame, "_PANDAS_THRESHOLD_ROWS", 100_000)
    monkeypatch.setattr(HybridFrame, "_PANDAS_THRESHOLD_BYTES", 0)
    HybridFrame.set_pandas_threshold(rows=42, max_bytes=7)
    assert HybridFrame._PANDAS_THRESHOLD_ROWS == 42
    assert HybridFrame._PANDAS_THRESHOLD_BYTES == 7
