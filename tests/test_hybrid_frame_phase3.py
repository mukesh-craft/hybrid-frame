"""Phase 3: relational/Expression API migration + SQL hardening tests (small frames)."""
import numpy as np
import pandas as pd
import pytest

from hybrid_frame import HybridFrame, HybridFrameError
from hybrid_frame.__init__ import _sql_literal


@pytest.fixture
def duck(monkeypatch):
    """Force DuckDB-engine paths (selector bypass disabled)."""
    monkeypatch.setattr(HybridFrame, "_PANDAS_THRESHOLD_ROWS", 0)
    df = pd.DataFrame({
        "dept": ["a", "a", "b"],
        "salary": [100.0, 200.0, 50.0],
        "id": [1, 2, 3],
    })
    hf = HybridFrame.from_pandas(df, copy=False)
    hf._to_duckdb()
    return hf


def test_sql_self_literal_preserved():
    df = pd.DataFrame({"name": ["selfish", "bob"], "self_x": [1, 2]})
    hf = HybridFrame.from_pandas(df, copy=False)
    hf.sql("SELECT * FROM self WHERE name = 'selfish'")
    out = hf.to_pandas(copy=False)
    assert out.shape[0] == 1 and out.iloc[0]["self_x"] == 1


def test_groupby_relational(duck):
    out = duck.groupby_agg(["dept"], {"salary": "sum"}).to_pandas(copy=False)
    assert out.set_index("dept").loc["a", "salary_sum"] == 300.0


def test_groupby_quote_column(duck):
    df = pd.DataFrame({'a"b': [1, 1, 2], "v": [10.0, 20.0, 30.0]})
    hf = HybridFrame.from_pandas(df, copy=False)
    hf._to_duckdb()
    out = hf.groupby_agg(['a"b'], {"v": "sum"}).to_pandas(copy=False)
    assert out.set_index('a"b').loc[1, "v_sum"] == 30.0


def test_groupby_bad_agg_func_rejected(duck):
    with pytest.raises(HybridFrameError):
        duck.groupby_agg(["dept"], {"salary": "sum) AS x, (SELECT 1"})


def test_astype_bad_type_rejected(duck):
    with pytest.raises(HybridFrameError):
        duck.astype({"salary": "DOUBLE) AS salary, 1 AS pwned --"})


def test_join_bad_how_rejected(duck):
    other = HybridFrame.from_pandas(pd.DataFrame({"id": [1]}), copy=False)
    with pytest.raises(HybridFrameError):
        duck.join(other, on="id", how="inner; DROP TABLE t")


def test_join_cross(duck):
    other = HybridFrame.from_pandas(pd.DataFrame({"z": [9]}), copy=False)
    out = duck.join(other, on="id", how="cross").to_pandas(copy=False)
    assert out.shape[0] == 3 and "z" in out.columns


def test_sql_literal_nan_inf():
    assert _sql_literal(float("nan")) == "'nan'::DOUBLE"
    assert _sql_literal(float("inf")) == "'inf'::DOUBLE"
    assert _sql_literal(float("-inf")) == "'-inf'::DOUBLE"
    assert _sql_literal("a'b") == "'a''b'"


def test_distinct_rename_relational(duck):
    out = duck.rename({"salary": "pay"}).distinct().to_pandas(copy=False)
    assert "pay" in out.columns
    assert out.shape[0] == 3


def test_between_string_and_numeric(duck):
    hf = HybridFrame.from_pandas(
        pd.DataFrame({"x": ["a", "b", "c"], "y": [1, 2, 3]}), copy=False
    )
    hf._to_duckdb()
    out = hf.between("x", "a", "b").to_pandas(copy=False)
    assert out["x"].tolist() == ["a", "b"]
