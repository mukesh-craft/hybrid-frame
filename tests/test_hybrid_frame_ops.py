"""Expanded DataFrame API coverage (reductions, binary ops, mutating ops,
aliases, accessors) — values checked against pandas on small frames."""
import numpy as np
import pandas as pd
import pytest

from hybrid_frame import HybridFrame


@pytest.fixture
def df():
    return pd.DataFrame({
        "a": [1.0, 2.0, 3.0, 4.0],
        "b": [10, 20, 30, 40],
        "s": ["x", "y", "x", "y"],
    })


def test_reductions_match_pandas(df):
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    pd.testing.assert_series_equal(
        hf.sum(numeric_only=True), df.sum(numeric_only=True), check_names=False
    )
    assert hf.mean(numeric_only=True)["a"] == df["a"].mean()
    assert hf.max(numeric_only=True)["b"] == df["b"].max()
    assert hf.count()["s"] == 4
    assert abs(hf.std(numeric_only=True)["a"] - df["a"].std()) < 1e-12
    q = hf.quantile(0.5, numeric_only=True)
    assert q["a"] == df["a"].quantile(0.5)
    corr = hf.corr(numeric_only=True)
    assert abs(corr.loc["a", "b"] - df.corr(numeric_only=True).loc["a", "b"]) < 1e-12
    assert hf.prod(numeric_only=True)["b"] == df["b"].prod()


def test_binary_ops_and_compare(df):
    hf = HybridFrame.from_pandas(df[["a", "b"]].copy(), copy=False)
    hf.add(1)
    assert hf.to_pandas(copy=False)["a"].tolist() == [2.0, 3.0, 4.0, 5.0]
    hf2 = HybridFrame.from_pandas(df[["a"]].copy(), copy=False)
    hf2.radd(100)
    assert hf2.to_pandas(copy=False)["a"].tolist() == [101.0, 102.0, 103.0, 104.0]
    hf3 = HybridFrame.from_pandas(df[["a"]].copy(), copy=False)
    eq = hf3.eq(2.0)
    assert eq["a"].tolist() == [False, True, False, False]
    assert hf3.gt(2.5)["a"].tolist() == [False, False, True, True]


def test_shift_pct_rank(df):
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.shift(1)
    out = hf.to_pandas(copy=False)
    assert out["a"].tolist()[0] != out["a"].tolist()[0]  # NaN first
    assert out["a"].tolist()[1:] == [1.0, 2.0, 3.0]
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.pct_change(1)
    assert abs(hf2.to_pandas(copy=False)["a"].iloc[1] - 1.0) < 1e-12
    hf3 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf3.rank()
    assert hf3.to_pandas(copy=False)["a"].tolist() == [1.0, 2.0, 3.0, 4.0]


def test_rolling_std_min_max():
    df = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.rolling_std(2)
    expected = df.rolling(2).std()
    assert np.allclose(
        hf.to_pandas(copy=False)["v"].astype(float), expected["v"], equal_nan=True
    )
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.rolling_min(2)
    assert hf2.to_pandas(copy=False)["v"].tolist()[1:] == [1.0, 2.0, 3.0]


def test_index_and_structural_ops(df):
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.set_index("s").reset_index()
    assert hf.columns[0] == "s"
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.sort_index(ascending=False)
    assert hf2.to_pandas(copy=False).index.tolist() == [3, 2, 1, 0]
    hf3 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf3.convert_dtypes()
    assert hf3.shape == (4, 3)
    hf4 = HybridFrame.from_pandas(df.copy(), copy=False)
    t = hf4.transpose()
    assert t.shape == (3, 4)


def test_merge_concat_constructors(df):
    other = HybridFrame.from_pandas(
        pd.DataFrame({"s": ["x", "y"], "w": [10, 20]}), copy=False
    )
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.merge(other, on="s", how="inner")
    assert hf.shape[0] == 4 and "w" in hf.columns
    c = HybridFrame.concat([HybridFrame.from_pandas(df.copy(), copy=False)] * 2)
    assert c.shape[0] == 8
    d = HybridFrame.from_dict({"a": [1, 2], "b": ["x", "y"]})
    assert d.shape == (2, 2)
    r = HybridFrame.from_records([{"a": 1, "b": "x"}, {"a": 2, "b": "y"}])
    assert r.shape == (2, 2)


def test_duplicates_isin_dedup(df):
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    dup = hf.duplicated(subset=["s"])
    assert dup.tolist() == [False, False, True, True]
    hf.drop_duplicates(subset=["s"])
    assert hf.shape[0] == 2
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    mask = hf2.isin([1.0, "x"])
    assert mask.shape == df.shape


def test_apply_map_query_eval(df):
    hf = HybridFrame.from_pandas(df[["a", "b"]].copy(), copy=False)
    hf.map(lambda x: x + 1)
    assert hf.to_pandas(copy=False)["a"].tolist() == [2.0, 3.0, 4.0, 5.0]
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.query("a > 2")
    assert hf2.to_pandas(copy=False)["a"].tolist() == [3.0, 4.0]
    hf3 = HybridFrame.from_pandas(df[["a", "b"]].copy(), copy=False)
    hf3.eval("c = a + b")
    assert hf3.to_pandas(copy=False)["c"].tolist() == [11.0, 22.0, 33.0, 44.0]
    hf4 = HybridFrame.from_pandas(df.copy(), copy=False)
    out = hf4.pipe(lambda h: h.limit(2))
    assert out.shape[0] == 2


def test_accessors_and_export(df):
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    assert hf.iloc[0, 0] == 1.0
    assert hf.loc[1, "a"] == 2.0
    assert hf.at[2, "b"] == 30
    assert hf.iat[3, 1] == 40
    assert hf.empty is False and hf.ndim == 2 and hf.size == 12
    assert list(hf.keys()) == ["a", "b", "s"]
    assert hf.get("missing", "dflt") == "dflt"
    assert hf.to_numpy()[0, 0] == 1.0
    assert hf.to_dict("list")["b"] == [10, 20, 30, 40]
    assert hf.equals(df)
    big = hf.nlargest(2, "a")
    assert big.to_pandas(copy=False)["a"].tolist() == [4.0, 3.0]
    cats = hf.cut("a", bins=[0, 2, 5], labels=["lo", "hi"])
    assert cats.iloc[0] == "lo" and cats.iloc[3] == "hi"


def test_ffill_getdummies(df):
    d = df.copy()
    d.loc[1, "a"] = np.nan
    hf = HybridFrame.from_pandas(d, copy=False)
    hf.ffill()
    assert hf.to_pandas(copy=False)["a"].tolist()[1] == 1.0
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.get_dummies(columns=["s"])
    out = hf2.to_pandas(copy=False)
    assert out.shape[0] == 4 and "s_x" in out.columns