"""Filter pandas-bypass routing: restricted SQL subset stays in pandas
with SQL three-valued logic; everything else routes to DuckDB."""
import numpy as np
import pandas as pd
import pytest

from hybrid_frame import HybridFrame


@pytest.fixture
def df():
    return pd.DataFrame({
        "age": [20.0, 35.0, np.nan, 50.0],
        "name": ["a", "b'b", "c", "dd"],
        "salary": [100.0, 200.0, 300.0, 400.0],
    })


def _duckdb_ref(monkeypatch, df, cond):
    _old = HybridFrame._PANDAS_THRESHOLD_ROWS
    HybridFrame._PANDAS_THRESHOLD_ROWS = 0
    try:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        hf.filter(cond)
        assert hf._engine.name == "DUCKDB_RELATION"
        return hf.to_pandas(copy=False)
    finally:
        HybridFrame._PANDAS_THRESHOLD_ROWS = _old


@pytest.mark.parametrize("cond", [
    "age > 30",
    "age != 35",
    "NOT (age > 30)",
    "age > 30 AND salary < 350",
    "age < 30 OR salary > 350",
    "age IS NULL",
    "age IS NOT NULL",
    "age IN (20, 50)",
    "age NOT IN (20, 50)",
    "salary BETWEEN 150 AND 350",
    "salary NOT BETWEEN 150 AND 350",
    "name = 'b''b'",
    "salary > age",
    "age >= 35 AND NOT (salary = 400)",
])
def test_filter_bypass_matches_duckdb(df, monkeypatch, cond):
    expected = _duckdb_ref(monkeypatch, df, cond)
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.filter(cond)
    assert hf._engine.name == "PANDAS_DATAFRAME"
    got = hf.to_pandas(copy=False)
    # Compare row values ignoring index/order differences
    assert sorted(got["salary"].tolist()) == sorted(expected["salary"].tolist())


def test_filter_arithmetic_bypass_pandas(df):
    # Arithmetic operands now bypass to pandas (vectorized Series ops)
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.filter("age + 1 > 30")
    assert hf._engine.name == "PANDAS_DATAFRAME"
    assert hf.to_pandas(copy=False)["age"].tolist() == [35.0, 50.0]


def test_filter_length_bypass(df):
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.filter("length(name) > 1")
    assert hf._engine.name == "PANDAS_DATAFRAME"  # LENGTH now in bypass grammar
    assert hf.to_pandas(copy=False)["name"].tolist() == ["b'b", "dd"]


def test_filter_threshold_zero_forces_duckdb(df, monkeypatch):
    monkeypatch.setattr(HybridFrame, "_PANDAS_THRESHOLD_ROWS", 0)
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.filter("age > 30")
    assert hf._engine.name == "DUCKDB_RELATION"


def test_filter_list_condition_bypass(df):
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.filter(["age > 30", "salary < 350"])
    assert hf._engine.name == "PANDAS_DATAFRAME"
    assert hf.to_pandas(copy=False)["age"].tolist() == [35.0]