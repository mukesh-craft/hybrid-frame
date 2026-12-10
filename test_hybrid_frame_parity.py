"""Engine-consistency parity regressions (external fuzz findings).

Same op via pandas-source and parquet-source must agree. Covers:
value_counts dropna, groupby SUM all-NaN + ordering, all-null parquet
columns, describe format, resample from parquet, pct_change warning
parity, and copy=False mutation aliasing.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from hybrid_frame import HybridFrame


@pytest.fixture()
def null_frame():
    return pd.DataFrame(
        {
            "g": ["a", "a", "b", None],
            "v": [1.0, np.nan, np.nan, np.nan],
            "x": pd.Series([None] * 4, dtype=object),
        }
    )


@pytest.fixture()
def null_parquet(null_frame, tmp_path):
    p = tmp_path / "nulls.parquet"
    null_frame.to_parquet(p)
    return p


def test_value_counts_dropna_parquet(null_parquet, null_frame):
    for make in (
        lambda: HybridFrame.from_parquet(null_parquet),
        lambda: HybridFrame.from_pandas(null_frame.copy()),
    ):
        vc = make().value_counts("g")
        assert vc.to_dict() == {"a": 2, "b": 1}
        vc_all = make().value_counts("g", dropna=False)
        assert int(vc_all.max()) == 2
        assert sum(int(v) for v in vc_all) == 4


def test_groupby_sum_all_nan_order_parquet(null_parquet, null_frame):
    got_pq = (
        HybridFrame.from_parquet(null_parquet)
        .groupby_agg(["g"], {"v": "sum"})
        .to_pandas(copy=False)
    )
    got_pd = (
        HybridFrame.from_pandas(null_frame.copy())
        .groupby_agg(["g"], {"v": "sum"})
        .to_pandas(copy=False)
    )
    assert got_pq["g"].astype(object).tolist()[:2] == ["a", "b"]
    assert bool(got_pq["g"].isna().iloc[-1])
    sums = dict(zip(got_pq["g"].astype(object), got_pq["v_sum"].astype(float)))
    assert sums["a"] == 1.0
    assert sums["b"] == 0.0
    # NA-vs-NaN aware comparison (engines differ in null sentinel only).
    assert list(got_pq["g"].isna()) == list(got_pd["g"].isna())
    assert got_pq["g"].dropna().astype(object).tolist() == got_pd[
        "g"
    ].dropna().astype(object).tolist()
    assert np.allclose(
        got_pq["v_sum"].astype(float).to_numpy(),
        got_pd["v_sum"].astype(float).to_numpy(),
        equal_nan=True,
    )


def test_all_null_parquet_column_object_dtype(null_parquet):
    loaded = HybridFrame.from_parquet(null_parquet).to_pandas(copy=False)
    assert loaded["x"].dtype == object
    assert loaded["x"].tolist() == [None] * 4


def test_describe_format_parquet_matches_pandas(null_parquet, null_frame):
    got = HybridFrame.from_parquet(null_parquet).describe()
    exp = HybridFrame.from_pandas(null_frame.copy()).describe()
    assert list(got.columns) == list(exp.columns) == ["v"]
    assert list(got.index) == list(exp.index)
    for c in exp.columns:
        assert np.allclose(
            got[c].astype(float).to_numpy(),
            exp[c].astype(float).to_numpy(),
            equal_nan=True,
        )


def test_resample_from_parquet(tmp_path):
    idx = pd.date_range("2024-01-01", periods=48, freq="h")
    df = pd.DataFrame({"v": np.arange(48, dtype=float)}, index=idx)
    p = tmp_path / "r.parquet"
    df.to_parquet(p)
    got = HybridFrame.from_parquet(p).resample_mean("6h").to_pandas(copy=False)
    exp = HybridFrame.from_pandas(df.copy()).resample_mean("6h").to_pandas(copy=False)
    pd.testing.assert_frame_equal(got, exp, check_dtype=False)
    assert got["v"].tolist() == [2.5, 8.5, 14.5, 20.5, 26.5, 32.5, 38.5, 44.5]


def test_pct_change_warning_parity(tmp_path):
    df_nan = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    df_ok = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    p = tmp_path / "pc.parquet"
    df_nan.to_parquet(p)

    def count_warnings(make):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            make().pct_change()
            return [x for x in w if "pct_change" in str(x.message)]

    assert len(count_warnings(lambda: HybridFrame.from_pandas(df_nan.copy()))) == 1
    assert len(count_warnings(lambda: HybridFrame.from_parquet(p))) == 1
    assert len(count_warnings(lambda: HybridFrame.from_pandas(df_ok.copy()))) == 0


def test_copy_false_mutation_does_not_alias_caller():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
    hf = HybridFrame.from_pandas(df, copy=False)
    hf.assign(c=9)
    assert "c" not in df.columns
    hf2 = HybridFrame.from_pandas(df, copy=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hf2.pct_change()
    pd.testing.assert_frame_equal(
        df, pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
    )
