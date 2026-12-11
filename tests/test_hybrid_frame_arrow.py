"""Phase 1 (v0.4.0): ArrowDtype materialization + schema caching tests."""
import numpy as np
import pandas as pd
import pytest

from hybrid_frame import HybridFrame


@pytest.fixture
def df():
    return pd.DataFrame({
        "x": [1, 2, 3, 4],
        "s": ["a", "b", "c", "d"],
        "f": [1.5, 2.5, 3.5, 4.5],
        "dept": ["eng", "eng", "mkt", "mkt"],
    })


def test_default_materialization_uses_arrow_dtypes(df, monkeypatch):
    # Force the DuckDB route (filter bypass would stay classic pandas)
    monkeypatch.setattr(HybridFrame, "_PANDAS_THRESHOLD_ROWS", 0)
    out = HybridFrame.from_pandas(df, copy=False).filter("x > 1").to_pandas()
    assert list(out["x"]) == [2, 3, 4]
    assert isinstance(out.dtypes["x"], pd.ArrowDtype)
    assert isinstance(out.dtypes["s"], pd.ArrowDtype)


def test_opt_out_returns_classic_dtypes(df):
    out = (
        HybridFrame.from_pandas(df.copy(), copy=False)
        .filter("x > 1")
        .to_pandas(arrow_dtype=False)
    )
    assert out.dtypes["x"] == np.dtype("int64")
    assert out.dtypes["s"] == np.dtype("object")
    assert list(out["x"]) == [2, 3, 4]


def test_opt_out_after_arrow_materialization(df, monkeypatch):
    monkeypatch.setattr(HybridFrame, "_PANDAS_THRESHOLD_ROWS", 0)
    hf = HybridFrame.from_pandas(df, copy=False).filter("x > 1")
    assert isinstance(hf.to_pandas(copy=False).dtypes["x"], pd.ArrowDtype)
    classic = hf.to_pandas(arrow_dtype=False)
    assert classic.dtypes["x"] == np.dtype("int64")


def test_groupby_values_match_pandas(df):
    expected = df.groupby("dept")["f"].sum()
    out = (
        HybridFrame.from_pandas(df.copy(), copy=False)
        .groupby_agg(["dept"], {"f": "sum"})
        .to_pandas()
        .set_index("dept")["f_sum"]
    )
    out.index = out.index.astype(object)  # Arrow string index -> object
    out = out.rename("f")
    pd.testing.assert_series_equal(
        out.astype(float).sort_index(),
        expected.sort_index().astype(float),
        check_dtype=False,
    )


def test_head_uses_fast_path(df):
    # head(n<=1000) uses classic df() conversion (Arrow conversion overhead
    # dominates tiny samples); values/shape must still be exact.
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf._to_duckdb()
    out = hf.head(2).to_pandas()
    assert out.shape == (2, 4)
    assert out["s"].tolist() == ["a", "b"]


def test_dtypes_cache_invalidates_on_select(df):
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf._to_duckdb()
    assert list(hf.dtypes.index) == ["x", "s", "f", "dept"]
    assert list(hf.dtypes.index) == ["x", "s", "f", "dept"]  # cached path
    hf.select(["x"])
    assert list(hf.dtypes.index) == ["x"]


def test_shape_cache_invalidates_on_filter(df):
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf._to_duckdb()
    assert hf.shape == (4, 4)
    hf.filter("x > 2")
    assert hf.shape == (2, 4)
