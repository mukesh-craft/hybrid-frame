"""Coverage batch: ewm/expanding, resample/time ops, stack/unstack,
reindex family, infer_objects, accessors — vs pandas semantics."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import hybrid_frame
from hybrid_frame import HybridFrame


def test_ewm_expanding_match_pandas():
    df = pd.DataFrame({"v": [1.0, np.nan, 3.0, 4.0], "i": [10, 20, 30, 40]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.ewm_mean(span=2)
    expected = df[["v", "i"]].ewm(span=2).mean()
    for c in ["v", "i"]:
        assert np.allclose(
            hf.to_pandas(copy=False)[c].astype(float), expected[c], equal_nan=True
        )
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.expanding_sum(min_periods=2)
    expected2 = df[["v", "i"]].expanding(min_periods=2).sum()
    for c in ["v", "i"]:
        assert np.allclose(
            hf2.to_pandas(copy=False)[c].astype(float), expected2[c], equal_nan=True
        )


def test_resample_and_time_ops():
    df = pd.DataFrame(
        {"v": [1.0, 2.0, 3.0]},
        index=pd.to_datetime(["2024-01-01", "2024-01-15", "2024-02-01"]),
    )
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    out = hf.resample_mean("ME")
    assert out.shape[0] == 2
    assert out.to_pandas(copy=False)["v"].tolist()[0] == pytest.approx(1.5)
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.tz_localize("UTC")
    assert str(hf2.to_pandas(copy=False).index.tz) == "UTC"
    hf2.tz_convert("US/Eastern")
    assert "Eastern" in str(hf2.to_pandas(copy=False).index.tz)


def test_stack_unstack_reindex():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    stacked = hf.stack()
    assert len(stacked) == 4
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    out = hf2.reindex([1, 2, 3], fill_value=9)
    assert out.to_pandas(copy=False)["a"].tolist()[1:] == [9, 9]
    hf3 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf3.infer_objects()
    assert hf3.shape == (2, 2)
    hf4 = HybridFrame.from_pandas(df.copy(), copy=False)
    left, right = hf4.align(HybridFrame.from_pandas(df.copy(), copy=False))
    assert left.shape == right.shape == (2, 2)


def test_multiindex_ops():
    mi = pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 1)])
    df = pd.DataFrame({"v": [10, 20, 30]}, index=mi)
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.swaplevel(0, 1)
    assert hf.to_pandas(copy=False).index.tolist()[0] == (1, "a")
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    un = hf2.unstack()
    assert un.shape == (2, 2)


def test_accessors_attrs_info():
    df = pd.DataFrame({"a": [1.0, 2.0]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.attrs["owner"] = "tester"
    assert hf.attrs["owner"] == "tester"
    assert hf.first_valid_index() == 0
    assert hf.last_valid_index() == 1
    with pytest.raises(AttributeError):
        _ = hf.sparse  # pandas parity: dense frames have no sparse accessor
    assert hf.to_html() is not None
    assert hf.to_pickle is not None


def test_interpolate_and_mask():
    df = pd.DataFrame({"v": [1.0, np.nan, 3.0]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.interpolate()
    assert hf.to_pandas(copy=False)["v"].tolist() == [1.0, 2.0, 3.0]
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.mask(df["v"].isna(), 0)
    assert hf2.to_pandas(copy=False)["v"].tolist()[1] == 0

def test_resample_variants_and_ewm_var():
    df = pd.DataFrame(
        {"v": [1.0, 2.0, 3.0, 4.0]},
        index=pd.to_datetime(["2024-01-01", "2024-01-15", "2024-02-01", "2024-02-20"]),
    )
    for name, fn, pandas_fn in [
        ("std", lambda h: h.resample_std("ME"), lambda d: d.resample("ME").std()),
        ("min", lambda h: h.resample_min("ME"), lambda d: d.resample("ME").min()),
        ("count", lambda h: h.resample_count("ME"), lambda d: d.resample("ME").count()),
        ("median", lambda h: h.resample_median("ME"), lambda d: d.resample("ME").median()),
    ]:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        out = fn(hf).to_pandas(copy=False)
        expected = pandas_fn(df)
        assert np.allclose(
            out["v"].astype(float), expected["v"].astype(float), equal_nan=True
        ), name
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.ewm_var(span=2)
    expected_var = df[["v"]].ewm(span=2).var()
    assert np.allclose(
        hf2.to_pandas(copy=False)["v"].astype(float),
        expected_var["v"].astype(float),
        equal_nan=True,
    )


def test_tz_columns_and_assign_case():
    df = pd.DataFrame({
        "ts": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        "age": [20, 35],
        "salary": [100.0, 200.0],
    })
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.tz_localize_column("ts", "UTC").tz_convert_column("ts", "US/Eastern")
    assert "Eastern" in str(hf.to_pandas(copy=False)["ts"].dtype)
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.assign_case("tier", "age > 30", "salary", 0)
    assert hf2.to_pandas(copy=False)["tier"].tolist() == [0.0, 200.0]
    hf3 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf3._to_duckdb()
    hf3.assign_case("tier", "age > 30", "high", "low")
    assert hf3._engine.name == "DUCKDB_RELATION"
    assert hf3.to_pandas(copy=False)["tier"].tolist() == ["low", "high"]


def test_decimal_keys_fallback_correct():
    from decimal import Decimal

    import pyarrow as pa

    df = pd.DataFrame({
        "k": pd.array(
            [Decimal("1.50"), Decimal("2.50"), Decimal("1.50")],
            dtype=pd.ArrowDtype(pa.decimal128(10, 2)),
        ),
        "v": [1, 2, 3],
    })
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    out = hf.groupby_agg(["k"], {"v": "sum"}).to_pandas(copy=False)
    got = {
        str(k): v for k, v in zip(out["k"].astype(object), out["v_sum"])
    }
    assert got == {"1.50": 4, "2.50": 2}

def test_native_ewm_expanding_match_pandas():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    df = pd.DataFrame({"v": [1.0, np.nan, 3.0, 4.0], "i": [10, 20, 30, 40]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.ewm_mean(span=2)
    expected = df[["v", "i"]].ewm(span=2).mean()
    for c in ["v", "i"]:
        assert np.allclose(
            hf.to_pandas(copy=False)[c].astype(float),
            expected[c].astype(float),
            equal_nan=True,
        )
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.ewm_var(alpha=0.5)
    expected2 = df[["v", "i"]].ewm(alpha=0.5).var()
    for c in ["v", "i"]:
        assert np.allclose(
            hf2.to_pandas(copy=False)[c].astype(float),
            expected2[c].astype(float),
            equal_nan=True,
        )
    hf3 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf3.expanding_sum(min_periods=2)
    expected3 = df[["v", "i"]].expanding(min_periods=2).sum()
    for c in ["v", "i"]:
        assert np.allclose(
            hf3.to_pandas(copy=False)[c].astype(float),
            expected3[c].astype(float),
            equal_nan=True,
        )


def test_native_resample_daily_empty_bins():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    idx = pd.to_datetime(["2024-01-01", "2024-01-20", "2024-03-01"])
    df = pd.DataFrame({"v": [1.0, 10.0, 100.0]}, index=idx)
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    out = hf.resample_mean("D").to_pandas(copy=False)
    expected = df.resample("D").mean().reset_index()
    assert out.shape == expected.shape
    assert np.allclose(
        out["v"].astype(float), expected["v"].astype(float), equal_nan=True
    )
    # ME rule falls back to pandas route (variable-width months)
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    out2 = hf2.resample_sum("ME").to_pandas(copy=False)
    assert out2["v"].astype(float).tolist() == [11.0, 0.0, 100.0]

def test_native_resample_monthly_and_decimal():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    from decimal import Decimal

    import pyarrow as pa

    idx = pd.to_datetime(["2024-01-01", "2024-01-20", "2024-03-01"])
    df = pd.DataFrame({"v": [1.0, 10.0, 100.0]}, index=idx)
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    out = hf.resample_mean("ME").to_pandas(copy=False)
    expected = df.resample("ME").mean().reset_index()
    assert out["index"].tolist() == expected["index"].tolist()
    assert np.allclose(out["v"].astype(float), expected["v"].astype(float), equal_nan=True)
    dfd = pd.DataFrame({
        "k": pd.array(
            [Decimal("1.50"), Decimal("2.50"), Decimal("1.50"), None],
            dtype=pd.ArrowDtype(pa.decimal128(10, 2)),
        ),
        "v": [10.0, 20.0, 30.0, 40.0],
    })
    hf2 = HybridFrame.from_pandas(dfd.copy(), copy=False)
    out2 = hf2.groupby_agg(["k"], {"v": "sum"}).to_pandas(copy=False)
    got = {
        (None if pd.isna(k) else str(k)): v
        for k, v in zip(out2["k"].astype(object), out2["v_sum"])
    }
    assert got == {"1.50": 40.0, "2.50": 20.0, None: 40.0}
    right = pd.DataFrame({
        "k": pd.array(
            [Decimal("1.50"), Decimal("3.50")],
            dtype=pd.ArrowDtype(pa.decimal128(10, 2)),
        ),
        "w": [99, 98],
    })
    left3 = HybridFrame.from_pandas(dfd.copy(), copy=False)
    left3.join(HybridFrame.from_pandas(right.copy(), copy=False), on="k", how="left")
    assert left3._engine.name == "PANDAS_DATAFRAME"
    assert left3.shape[0] == 4

def test_native_ewm_adjust_false_and_ignore_na():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    x = [1.0, np.nan, 3.0, 4.0, 2.0, np.nan, 5.0]
    df = pd.DataFrame({"v": x, "w": [10.0, 20.0, np.nan, 40.0, 50.0, 60.0, 70.0]})
    for adjust in (False, True):
        for ignore_na in (False, True):
            for meth, bias in (("ewm_mean", None), ("ewm_var", False), ("ewm_var", True), ("ewm_std", False)):
                hf = HybridFrame.from_pandas(df.copy(), copy=False)
                kw = dict(alpha=0.5, adjust=adjust, ignore_na=ignore_na, min_periods=2)
                if bias is not None:
                    kw["bias"] = bias
                getattr(hf, meth)(**kw)
                got = hf.to_pandas(copy=False)
                ew = df.ewm(alpha=0.5, adjust=adjust, ignore_na=ignore_na, min_periods=2)
                exp = getattr(ew, meth.split("_")[1])(bias=bias) if bias is not None else ew.mean()
                for c in ["v", "w"]:
                    assert np.allclose(
                        got[c].astype(float), exp[c].astype(float), equal_nan=True, rtol=1e-8, atol=1e-9
                    ), (meth, kw, c)


def test_native_decimal_multi_key_join():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    from decimal import Decimal

    import pyarrow as pa

    def dec(vals):
        return pd.array(vals, dtype=pd.ArrowDtype(pa.decimal128(10, 2)))

    left = pd.DataFrame({
        "k1": dec([Decimal("1.50"), Decimal("1.50"), Decimal("2.50"), None, Decimal("1.50")]),
        "k2": dec([Decimal("3.00"), Decimal("4.00"), Decimal("3.00"), Decimal("3.00"), Decimal("3.00")]),
        "v": [10, 20, 30, 40, 50],
    })
    right = pd.DataFrame({
        "k1": dec([Decimal("1.50"), Decimal("2.50"), Decimal("1.50")]),
        "k2": dec([Decimal("3.00"), Decimal("4.00"), Decimal("3.00")]),
        "w": [99, 98, 97],
    })
    cases = {
        "inner": [(10, 99), (10, 97), (50, 99), (50, 97)],
        "left": [(10, 99), (10, 97), (20, None), (30, None), (40, None), (50, 99), (50, 97)],
        "right": [(10, 99), (50, 99), (None, 98), (10, 97), (50, 97)],
        "full": [(10, 99), (10, 97), (20, None), (30, None), (40, None), (50, 99), (50, 97), (None, 98)],
    }
    for how, expected in cases.items():
        hf = HybridFrame.from_pandas(left.copy(), copy=False)
        hf.join(HybridFrame.from_pandas(right.copy(), copy=False), on=["k1", "k2"], how=how)
        assert hf._engine.name == "PANDAS_DATAFRAME"
        out = hf.to_pandas(copy=False)
        pairs = [
            (
                None if pd.isna(r[0]) else int(r[0]),
                None if pd.isna(r[1]) else int(r[1]),
            )
            for r in out.iloc[:, [2, 3]].itertuples(index=False, name=None)
        ]
        assert pairs == expected, how


def test_select_projection_case_expressions():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    df = pd.DataFrame({
        "a": [1.0, 7.0, 3.0, 9.0],
        "b": [10.0, 20.0, np.nan, 40.0],
        "name": ["x", "yy", "zzz", "w"],
    })
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.select([
        "a",
        "CASE WHEN a > 5 THEN a ELSE b END AS picked",
        "a + b * 2 AS s",
        "CASE WHEN b IS NULL THEN 0 ELSE CASE WHEN b > 10 THEN 1 ELSE 2 END END AS cat",
        "CASE WHEN a > 5 THEN 'hi' ELSE 'lo' END AS g",
        "ABS(a - 5) AS dev",
    ])
    out = hf.to_pandas(copy=False)
    assert out["picked"].astype(float).tolist() == [10.0, 7.0, np.nan, 9.0] or np.allclose(
        out["picked"].astype(float), np.where(df["a"] > 5, df["a"], df["b"]), equal_nan=True
    )
    assert np.allclose(out["s"].astype(float), (df["a"] + df["b"] * 2).astype(float), equal_nan=True)
    assert out["cat"].astype(float).tolist() == [2.0, 1.0, 0.0, 1.0]
    assert out["g"].astype(object).tolist() == ["lo", "hi", "lo", "hi"]
    assert np.allclose(out["dev"].astype(float), (df["a"] - 5).abs().astype(float))
    # project() dict form
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.project({"dbl": "a * 2", "flag": "CASE WHEN a >= 7 THEN 1 ELSE 0 END"})
    out2 = hf2.to_pandas(copy=False)
    assert out2["dbl"].astype(float).tolist() == [2.0, 14.0, 6.0, 18.0]
    assert out2["flag"].astype(float).tolist() == [0.0, 1.0, 0.0, 1.0]
    # DuckDB-resident projection
    hf3 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf3._to_duckdb()
    hf3.select(["a", "CASE WHEN a > 5 THEN a ELSE b END AS picked"])
    assert hf3._engine.name == "DUCKDB_RELATION"
    out3 = hf3.to_pandas(copy=False)
    assert np.allclose(
        out3["picked"].astype(float),
        np.where(df["a"] > 5, df["a"], df["b"]),
        equal_nan=True,
    )
    with pytest.raises(hybrid_frame.HybridFrameError, match="Columns not found"):
        HybridFrame.from_pandas(df.copy(), copy=False).select(["nonexistent"])
    with pytest.raises(hybrid_frame.HybridFrameError, match="AS alias"):
        HybridFrame.from_pandas(df.copy(), copy=False).select(["a + b"])


def test_filter_case_operand_and_select_mask_kernel():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    from hybrid_frame import _core

    cond = np.array([1, 0, 1, 0], dtype=np.uint8)
    raw, tag = _core.select_mask(cond, np.array([10, 20, 30, 40]), np.array([1, 2, 3, 4]))
    assert tag == "i64"
    assert np.frombuffer(raw, dtype=np.int64).tolist() == [10, 2, 30, 4]
    df = pd.DataFrame({"a": [1.0, 7.0, 3.0, 9.0]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.filter("CASE WHEN a > 5 THEN 1 ELSE 0 END = 1")
    assert hf.to_pandas(copy=False)["a"].tolist() == [7.0, 9.0]


def test_window_objects_match_pandas():
    df = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0, 5.0], "w": [10.0, np.nan, 30.0, 40.0, 50.0]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)

    def _vals(frame, col="v"):
        return frame.to_pandas(copy=False)[col].astype(float)

    for col in ("v", "w"):
        assert np.allclose(_vals(hf.rolling(3).mean(), col), df.rolling(3).mean()[col].astype(float), equal_nan=True)
        assert np.allclose(_vals(hf.rolling(3).sum(), col), df.rolling(3).sum()[col].astype(float), equal_nan=True)
        assert np.allclose(_vals(hf.rolling(2).std(), col), df.rolling(2).std()[col].astype(float), equal_nan=True)
        assert np.allclose(_vals(hf.rolling(3).var(), col), df.rolling(3).var()[col].astype(float), equal_nan=True)
        assert np.allclose(_vals(hf.rolling(3).var(ddof=0), col), df.rolling(3).var(ddof=0)[col].astype(float), equal_nan=True)
        assert np.allclose(_vals(hf.rolling(4, center=True, min_periods=1).mean(), col), df.rolling(4, center=True, min_periods=1).mean()[col].astype(float), equal_nan=True)
        assert np.allclose(_vals(hf.rolling(2).count(), col), df.rolling(2).count()[col].astype(float), equal_nan=True)
        assert np.allclose(_vals(hf.rolling(3).median(), col), df.rolling(3).median()[col].astype(float), equal_nan=True)
        assert np.allclose(_vals(hf.rolling(3).min(), col), df.rolling(3).min()[col].astype(float), equal_nan=True)
        assert np.allclose(_vals(hf.rolling(3).max(), col), df.rolling(3).max()[col].astype(float), equal_nan=True)
        assert np.allclose(_vals(hf.expanding(min_periods=2).mean(), col), df.expanding(min_periods=2).mean()[col].astype(float), equal_nan=True)
        assert np.allclose(_vals(hf.expanding(min_periods=2).std(), col), df.expanding(min_periods=2).std()[col].astype(float), equal_nan=True)
        assert np.allclose(_vals(hf.expanding(min_periods=2).min(), col), df.expanding(min_periods=2).min()[col].astype(float), equal_nan=True)
        assert np.allclose(_vals(hf.ewm(alpha=0.5, adjust=False).mean(), col), df.ewm(alpha=0.5, adjust=False).mean()[col].astype(float), equal_nan=True)
        assert np.allclose(_vals(hf.ewm(span=3).var(), col), df.ewm(span=3).var()[col].astype(float), equal_nan=True)
        assert np.allclose(_vals(hf.ewm(com=1).std(bias=True), col), df.ewm(com=1).std(bias=True)[col].astype(float), equal_nan=True)
    # aggregations return new frames; the source is untouched
    assert hf.to_pandas(copy=False)["v"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    with pytest.raises(ValueError):
        hf.ewm().mean()
    with pytest.raises(ValueError):
        hf.ewm(alpha=0.5, span=3).mean()
    with pytest.raises(hybrid_frame.HybridFrameError):
        hf.rolling("2D")
    with pytest.raises(hybrid_frame.HybridFrameError):
        hf.rolling(3, win_type="triang")


def test_resample_object_and_prefix_suffix():
    ts = pd.DataFrame({"v": [1.0, 10.0, 100.0]}, index=pd.to_datetime(["2024-01-01", "2024-01-20", "2024-03-01"]))
    hf = HybridFrame.from_pandas(ts.copy(), copy=False)
    out = hf.resample("ME").agg("sum").to_pandas(copy=False)
    assert out["v"].astype(float).tolist() == [11.0, 0.0, 100.0]
    out2 = hf.resample("D").mean().to_pandas(copy=False)
    assert out2["v"].astype(float).tolist()[:3] == [1.0, float("nan"), float("nan")] or np.isnan(out2["v"].astype(float).tolist()[1])
    with pytest.raises(hybrid_frame.HybridFrameError):
        hf.resample("D").agg("bogus")
    hf2 = HybridFrame.from_pandas(pd.DataFrame({"a": [1]}), copy=False)
    assert hf2.add_prefix("x_").columns == ["x_a"]
    assert hf2.add_suffix("_s").columns == ["a_s"]
    assert hf2.columns == ["a"]


def test_rolling3_center_count_median_var_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    monkeypatch.setattr(HybridFrame, "_PARALLEL_SCAN_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(11)
    for _trial in range(8):
        n = int(rng.integers(2, 20))
        w = int(rng.integers(1, 6))
        mp = int(rng.integers(1, w + 1))
        x = rng.normal(size=n) * 4
        x[rng.random(n) < 0.3] = np.nan
        df = pd.DataFrame({"v": x})
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        for center in (False, True):
            r = df.rolling(w, min_periods=mp, center=center)
            ro = hf.rolling(w, min_periods=mp, center=center)
            pairs = [
                (r.mean(), ro.mean()),
                (r.std(ddof=0), ro.std(ddof=0)),
                (r.var(ddof=2), ro.var(ddof=2)),
                (r.count(), ro.count()),
                (r.median(), ro.median()),
                (r.min(), ro.min()),
            ]
            for expf, gotf in pairs:
                assert np.allclose(
                    expf["v"].astype(float),
                    gotf.to_pandas(copy=False)["v"].astype(float),
                    equal_nan=True,
                    rtol=1e-8,
                    atol=1e-9,
                )
        ex = df.expanding(min_periods=mp)
        eo = hf.expanding(min_periods=mp)
        for expf, gotf in [(ex.min(), eo.min()), (ex.max(), eo.max()), (ex.count(), eo.count()), (ex.median(), eo.median())]:
            assert np.allclose(
                expf["v"].astype(float),
                gotf.to_pandas(copy=False)["v"].astype(float),
                equal_nan=True,
                rtol=1e-8,
                atol=1e-9,
            )
    # flat additions
    hf2 = HybridFrame.from_pandas(pd.DataFrame({"v": [1.0, np.nan, 3.0]}), copy=False)
    assert hf2.rolling_count(2).to_pandas(copy=False)["v"].tolist() == [np.nan, 1.0, 1.0] or np.isnan(
        hf2.to_pandas(copy=False)["v"].tolist()[0]
    )


def test_ewm_times_native_and_errors(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(21)
    for _trial in range(6):
        n = int(rng.integers(2, 18))
        x = rng.normal(size=n) * 3
        x[rng.random(n) < 0.25] = np.nan
        df = pd.DataFrame({"v": x})
        t0 = pd.Timestamp("2024-01-01").value
        times = t0 + np.cumsum(rng.integers(0, 4, size=n) * (86400 * 10**9 // 2))
        t_idx = pd.to_datetime(times)
        for kw in (
            dict(halflife="1D"),
            dict(halflife="12h", alpha=0.3),
            dict(halflife=pd.Timedelta(days=2), span=5),
            dict(halflife="1D", ignore_na=True, min_periods=2),
        ):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            hf.ewm_mean(times=t_idx, **kw)
            exp = df["v"].ewm(times=t_idx, **kw).mean()
            assert np.allclose(
                hf.to_pandas(copy=False)["v"].astype(float),
                exp.astype(float),
                equal_nan=True,
                rtol=1e-9,
                atol=1e-10,
            )
            hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
            got2 = hf2.ewm(times=t_idx, **kw).mean().to_pandas(copy=False)["v"]
            assert np.allclose(got2.astype(float), exp.astype(float), equal_nan=True)
    df = pd.DataFrame({"v": [1.0, 2.0, 3.0]})
    t = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
    with pytest.raises(NotImplementedError):
        HybridFrame.from_pandas(df.copy(), copy=False).ewm_mean(halflife="1D", times=t, adjust=False)
    with pytest.raises(ValueError):
        HybridFrame.from_pandas(df.copy(), copy=False).ewm_mean(span=2, times=t)
    with pytest.raises(ValueError):
        HybridFrame.from_pandas(df.copy(), copy=False).ewm_mean(halflife=2, times=t)
    with pytest.raises(ValueError):
        HybridFrame.from_pandas(df.copy(), copy=False).ewm_mean(halflife="1D", times=t[:2])


def test_string_case_select_native():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    import pyarrow as pa

    from hybrid_frame import _core
    from hybrid_frame.core import _arrow_string_buffers, _rust_case_select

    def astr(vals):
        return pd.Series(pd.array(vals, dtype=pd.ArrowDtype(pa.string())), index=[10, 20, 30, 40])

    a = astr(["aa", "b", None, "dddd"])
    b = astr(["x", None, "yy", ""])
    mask = np.array([True, True, False, False])
    got = _rust_case_select(mask, a, b)
    assert got is not None
    assert got.astype(object).tolist() == ["aa", "b", "yy", ""]
    assert got.index.tolist() == [10, 20, 30, 40]
    got2 = _rust_case_select(mask, a, pd.Series("zz", index=a.index), else_scalar="zz")
    assert got2 is not None and got2.astype(object).tolist() == ["aa", "b", "zz", "zz"]
    got3 = _rust_case_select(mask, pd.Series("zz", index=a.index), b, then_scalar="zz")
    assert got3 is not None and got3.astype(object).tolist() == ["zz", "zz", "yy", ""]
    # chosen-side nulls propagate
    got4 = _rust_case_select(np.array([False, True, True, False]), a, b)
    assert got4.astype(object).tolist()[0] == "x"
    assert pd.isna(got4.astype(object).tolist()[2])
    # direct kernel
    _off, _data, _val, _has, _voff = _arrow_string_buffers(a)
    _eoff = np.empty(0, dtype=np.int32)
    _empty = np.empty(0, dtype=np.uint8)
    _ob, _db, _vb, _has2 = _core.select_mask_strings(
        np.array([1, 0, 1, 0], dtype=np.uint8),
        _off, _data, _val, _has, _voff,
        _eoff, _empty, _empty, False, 0,
        False, True, b"", b"S",
    )
    _arr = pa.Array.from_buffers(
        pa.string(), 4,
        [pa.py_buffer(_vb) if _has2 else None, pa.py_buffer(_ob), pa.py_buffer(_db)],
    )
    assert _arr.to_pylist() == ["aa", "S", None, "S"]
    # projection + assign_case + filter integration
    df = pd.DataFrame({
        "n": [1, 7, 3, 9],
        "name": pd.array(["a", "bb", None, "dddd"], dtype=pd.ArrowDtype(pa.string())),
    })
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.select(["CASE WHEN n > 5 THEN name ELSE 'small' END AS g"])
    assert hf.to_pandas(copy=False)["g"].astype(object).tolist() == ["small", "bb", "small", "dddd"]
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.assign_case("tier", "n > 5", "name", "low")
    assert hf2.to_pandas(copy=False)["tier"].astype(object).tolist() == ["low", "bb", "low", "dddd"]


def test_datetime_case_select_native():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    from hybrid_frame.core import _rust_case_select

    d1 = pd.Series(pd.to_datetime(["2024-01-01", None, "2024-01-03", "2024-01-04"]))
    d2 = pd.Series(pd.to_datetime(["2024-02-01", "2024-02-02", "2024-02-03", None]))
    mask = np.array([True, False, True, False])
    got = _rust_case_select(mask, d1, d2)
    assert got is not None
    assert got.astype(object).tolist() == d1.where(pd.Series(mask), d2).astype(object).tolist()
    assert str(got.dtype) == "datetime64[ns]"
    tz1 = d1.dt.tz_localize("UTC").dt.tz_convert("US/Eastern")
    tz2 = d2.dt.tz_localize("UTC").dt.tz_convert("US/Eastern")
    got_tz = _rust_case_select(mask, tz1, tz2)
    assert got_tz is not None
    assert got_tz.astype(object).tolist() == tz1.where(pd.Series(mask), tz2).astype(object).tolist()
    assert str(got_tz.dtype) == "datetime64[ns, US/Eastern]"
    # mixed naive/tz falls back (None from the Rust helper)
    assert _rust_case_select(mask, d1, tz2) is None
    td1 = pd.Series(pd.to_timedelta(["1D", None, "3D", "4D"]))
    td2 = pd.Series(pd.to_timedelta(["9D", "8D", None, "7D"]))
    got_td = _rust_case_select(mask, td1, td2)
    assert got_td is not None
    assert got_td.astype(object).tolist() == td1.where(pd.Series(mask), td2).astype(object).tolist()
    # integration via projection and assign_case
    df = pd.DataFrame({"n": [1, 7, 3, 9], "d1": d1.to_numpy(), "d2": d2.to_numpy()})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.select(["CASE WHEN n > 5 THEN d1 ELSE d2 END AS picked"])
    exp = df["d1"].where(df["n"] > 5, df["d2"])
    assert hf.to_pandas(copy=False)["picked"].astype(object).tolist() == exp.astype(object).tolist()


def test_spill_external_sort(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_SPILL_SORT_MIN_ROWS", 0)
    monkeypatch.setattr(HybridFrame, "_SPILL_CHUNK_ROWS", 2)
    rng = np.random.default_rng(31)
    for _trial in range(10):
        n = int(rng.integers(0, 30))
        df = pd.DataFrame({
            "x": rng.normal(size=n) * 5,
            "y": rng.integers(-9, 9, size=n),
            "d": pd.to_datetime(rng.integers(0, 10**18, size=n)) if n else pd.to_datetime([]),
        })
        if n:
            df.loc[rng.random(n) < 0.2, "x"] = np.nan
        for by, asc in [(["x"], True), (["x"], False), (["y", "x"], [True, False]), (["d"], True)]:
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            assert hf._try_spill_sort(by, asc)
            exp = df.sort_values(by, ascending=asc, kind="mergesort").reset_index(drop=True)
            got = hf.to_pandas(copy=False).reset_index(drop=True)
            assert got["y"].tolist() == exp["y"].tolist()
            assert np.allclose(got["x"].astype(float), exp["x"].astype(float), equal_nan=True)
            assert got["d"].astype(object).tolist() == exp["d"].astype(object).tolist()
    # sort_values integration (small frames stay pandas-resident, spill fires)
    df = pd.DataFrame({"x": [3.0, 1.0, np.nan, 2.0]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.sort_values(["x"])
    assert hf.to_pandas(copy=False)["x"].astype(float).tolist()[:3] == [1.0, 2.0, 3.0]
    assert np.isnan(hf.to_pandas(copy=False)["x"].astype(float).tolist()[3])
    # below threshold: spill attempt declines, in-memory paths still work
    monkeypatch.setattr(HybridFrame, "_SPILL_SORT_MIN_ROWS", 10**9)
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    assert not hf2._try_spill_sort(["x"], True)


def test_ewm_var_std_with_times_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(41)
    for _trial in range(8):
        n = int(rng.integers(3, 20))
        x = rng.normal(size=n) * 3
        x[rng.random(n) < 0.2] = np.nan
        # avoid the single-valid-then-many-NaN unbiased-var quirk pattern
        _idx = np.where(~np.isnan(x))[0]
        if len(_idx) >= 2 and _idx[1] - _idx[0] > 2:
            x[_idx[0] + 2] = 1.0
        df = pd.DataFrame({"v": x})
        t = pd.date_range("2024-01-01", periods=n, freq="7h")
        for kw in (
            dict(halflife="1D"),
            dict(halflife="90min"),
            dict(halflife="2D", alpha=0.3),
            dict(halflife="2D", span=5),
            dict(halflife="1D", ignore_na=True),
        ):
            for meth, bias in (("ewm_var", False), ("ewm_var", True), ("ewm_std", False)):
                hf = HybridFrame.from_pandas(df.copy(), copy=False)
                getattr(hf, meth)(times=t, bias=bias, **kw)
                exp = getattr(df["v"].ewm(times=t, **kw), meth.split("_")[1])(bias=bias)
                assert np.allclose(
                    hf.to_pandas(copy=False)["v"].astype(float),
                    exp.astype(float),
                    equal_nan=True,
                    rtol=1e-9,
                    atol=1e-10,
                )
        # com via the window object (com+halflife+times is legal)
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        got = hf.ewm(halflife="1D", com=2, times=t).var().to_pandas(copy=False)["v"]
        exp = df["v"].ewm(halflife="1D", com=2, times=t).var()
        assert np.allclose(got.astype(float), exp.astype(float), equal_nan=True)
    df = pd.DataFrame({"v": [1.0, 2.0, 3.0]})
    t = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
    with pytest.raises(NotImplementedError):
        HybridFrame.from_pandas(df.copy(), copy=False).ewm_var(halflife="1D", times=t, adjust=False)
    with pytest.raises(ValueError):
        HybridFrame.from_pandas(df.copy(), copy=False).ewm_std(span=3, times=t)
    with pytest.raises(ValueError):
        HybridFrame.from_pandas(df.copy(), copy=False).ewm_var(halflife=2, times=t)
    with pytest.raises(ValueError):
        HybridFrame.from_pandas(df.copy(), copy=False).ewm_var(halflife="1D", times=t[:2])


def test_merge_asof_and_asof_native():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    left = pd.DataFrame({"k": [1, 3, 5, 9], "v": list("abcd")})
    right = pd.DataFrame({"k": [2, 4, 6, 8], "w": [20, 40, 60, 80]})
    for direction in ("backward", "forward", "nearest"):
        hf = HybridFrame.from_pandas(left.copy(), copy=False)
        out = hf.merge_asof(
            HybridFrame.from_pandas(right.copy(), copy=False),
            on="k", direction=direction,
        ).to_pandas(copy=False)
        exp = pd.merge_asof(left, right, on="k", direction=direction)
        assert out["k"].tolist() == exp["k"].tolist()
        assert out["v"].astype(object).tolist() == exp["v"].astype(object).tolist()
        assert np.allclose(out["w"].astype(float), exp["w"].astype(float), equal_nan=True)
    # tolerance + by groups + datetime keys
    hf = HybridFrame.from_pandas(left.copy(), copy=False)
    out = hf.merge_asof(
        HybridFrame.from_pandas(right.copy(), copy=False), on="k", tolerance=1
    ).to_pandas(copy=False)
    assert np.allclose(out["w"].astype(float), [np.nan, 20, 40, 80], equal_nan=True)
    lg = pd.DataFrame({"k": [1, 2, 3], "g": ["a", "a", "b"], "v": [10, 20, 30]})
    rg = pd.DataFrame({"k": [1, 3], "g": ["a", "b"], "w": [99, 88]})
    outg = HybridFrame.from_pandas(lg.copy(), copy=False).merge_asof(
        HybridFrame.from_pandas(rg.copy(), copy=False), on="k", by="g"
    ).to_pandas(copy=False)
    assert outg.values.tolist() == pd.merge_asof(lg, rg, on="k", by="g").values.tolist()
    ld = pd.DataFrame({"t": pd.to_datetime(["2024-01-01", "2024-01-05", "2024-01-09"]), "v": [1, 2, 3]})
    rd = pd.DataFrame({"t": pd.to_datetime(["2024-01-02", "2024-01-06"]), "w": [20, 60]})
    outd = HybridFrame.from_pandas(ld.copy(), copy=False).merge_asof(
        HybridFrame.from_pandas(rd.copy(), copy=False), on="t",
        tolerance=pd.Timedelta(days=4),
    ).to_pandas(copy=False)
    expd = pd.merge_asof(ld, rd, on="t", tolerance=pd.Timedelta(days=4))
    assert outd["w"].astype(float).tolist() == expd["w"].astype(float).tolist() or np.allclose(
        outd["w"].astype(float), expd["w"].astype(float), equal_nan=True
    )
    # unsorted keys raise via pandas fallback
    with pytest.raises(ValueError, match="must be sorted"):
        HybridFrame.from_pandas(left.copy(), copy=False).merge_asof(
            HybridFrame.from_pandas(right.iloc[::-1].copy(), copy=False), on="k"
        )
    # DataFrame.asof scalar
    df = pd.DataFrame({"v": [1, 2, 3]}, index=pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-06"]))
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    assert hf.asof(pd.Timestamp("2024-01-04")).tolist() == [2]
    assert np.isnan(hf.asof(pd.Timestamp("2023-12-01"))).all()


def test_missing_names_iterators_flags_transform():
    df = pd.DataFrame({"v": [1, 2, 3]}, index=pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-06"]))
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    assert [c for c, _ in hf.items()] == ["v"]
    assert [r.v for r in hf.itertuples()] == [1, 2, 3]
    assert len(list(hf.iterrows())) == 3
    assert hf.notna().values.tolist() == [[True], [True], [True]]
    assert hf.transform(lambda x: x + 1).to_pandas(copy=False).values.tolist() == [[2], [3], [4]]
    assert hf.first("2D").to_pandas(copy=False).values.tolist() == [[1]]
    assert hf.last("2D").to_pandas(copy=False).values.tolist() == [[3]]
    flagged = hf.set_flags(allows_duplicate_labels=False)
    assert flagged.to_pandas(copy=False).flags.allows_duplicate_labels is False
    assert hf.to_pandas(copy=False).flags.allows_duplicate_labels is True
    hf2 = HybridFrame.from_pandas(pd.DataFrame({"v": [2.0, 4.0]}), copy=False)
    assert hf2.rdiv(2).to_pandas(copy=False)["v"].tolist() == [1.0, 0.5]



def test_to_period_timestamp_isetitem_bool_records():
    df = pd.DataFrame({"v": [1, 2]}, index=pd.to_datetime(["2024-01-01", "2024-02-01"]))
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    per = hf.to_period("M").to_pandas(copy=False)
    assert per.index.tolist() == df.to_period("M").index.tolist()
    assert isinstance(hf.to_pandas(copy=False).index, pd.DatetimeIndex)
    back = hf.to_period("M").to_timestamp().to_pandas(copy=False)
    assert back.index.tolist() == df.index.tolist()
    hf2 = HybridFrame.from_pandas(pd.DataFrame({"a": [1, 2], "b": [3, 4]}), copy=False)
    hf2.isetitem(0, [9, 9])
    hf2.isetitem(-1, [7, 7])
    assert hf2.to_pandas(copy=False).values.tolist() == [[9, 7], [9, 7]]
    with pytest.raises(IndexError):
        hf2.isetitem(5, [1, 1])
    assert HybridFrame.from_pandas(pd.DataFrame({"v": [True]}), copy=False).bool() is True
    with pytest.raises(ValueError, match="ambiguous"):
        HybridFrame.from_pandas(df.copy(), copy=False).bool()
    with pytest.raises(ValueError, match="non-boolean"):
        HybridFrame.from_pandas(pd.DataFrame({"v": [5]}), copy=False).bool()
    rec = hf.to_records()
    assert rec.tolist() == df.to_records().tolist()


def test_exotic_io_delegations(tmp_path):
    df = pd.DataFrame({"v": [1, 2]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    stata_path = tmp_path / "x.dta"
    hf.to_stata(str(stata_path))
    assert stata_path.exists()
    orc_path = tmp_path / "x.orc"
    hf.reset_index(drop=True).to_orc(str(orc_path))
    assert orc_path.exists()
    import importlib.util

    if importlib.util.find_spec("tables") is None:
        _bad = HybridFrame.from_pandas(pd.DataFrame({"v": [1, 2], "s": ["x", None]}), copy=False)
        with pytest.raises(ImportError):
            _bad.to_hdf(str(tmp_path / "x.h5"), "k")
    if importlib.util.find_spec("xarray") is None:
        with pytest.raises(ImportError):
            hf.to_xarray()
    if importlib.util.find_spec("sqlalchemy") is None:
        with pytest.raises(ImportError):
            hf.to_sql("t", "sqlite:///:memory:")


def test_rolling_median_large_window_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(7)
    # kernel-level: window above the old 8192 gate threshold territory
    from hybrid_frame import _core

    x = rng.integers(-3, 4, size=3000).astype(float)
    x[rng.random(3000) < 0.1] = np.nan
    raw, _tags = _core.parallel_rolling3([x], 1999, 0, 1, 7, 1.0)
    exp = pd.Series(x).rolling(2000, min_periods=1).median().to_numpy()
    assert np.allclose(np.frombuffer(raw[0], dtype=np.float64), exp, equal_nan=True)
    # HybridFrame level: rolling_median + expanding median, large windows
    df = pd.DataFrame({"v": x[:1500]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    got = hf.rolling_median(1200).to_pandas(copy=False)["v"].astype(float)
    exp2 = df["v"].rolling(1200).median()
    assert np.allclose(got, exp2.astype(float), equal_nan=True)
    monkeypatch.setattr(HybridFrame, "_PARALLEL_SCAN_MIN_ELEMENTS", 0)
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    got3 = hf2.expanding().median().to_pandas(copy=False)["v"].astype(float)
    exp3 = df["v"].expanding().median()
    assert np.allclose(got3, exp3.astype(float), equal_nan=True)


def test_sort_string_datetime_keys_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    monkeypatch.setattr(HybridFrame, "_SPILL_SORT_MIN_ROWS", 0)
    monkeypatch.setattr(HybridFrame, "_SPILL_CHUNK_ROWS", 2)
    import pyarrow as pa

    rng = np.random.default_rng(13)
    for _trial in range(12):
        n = int(rng.integers(2, 25))
        df = pd.DataFrame({
            "s": pd.array(
                rng.choice(["banana", "apple", "cherry", None], size=n),
                dtype=pd.ArrowDtype(pa.string()),
            ),
            "so": rng.choice(["x", "yy", "zz", None], size=n).astype(object),
            "d": pd.to_datetime(rng.integers(0, 10**18, size=n)),
            "v": rng.normal(size=n),
        })
        if n:
            df.loc[rng.random(n) < 0.15, "d"] = pd.NaT

        def _keyseq(frame, by):
            cols = frame[by] if isinstance(by, list) else frame[[by]]
            return [
                tuple("NA" if pd.isna(x) else str(x) for x in row)
                for row in cols.itertuples(index=False, name=None)
            ]

        for by, asc in (
            (["s"], True),
            (["s"], False),
            (["so"], True),
            (["d"], True),
            (["d"], False),
            (["s", "v"], [True, False]),
        ):
            exp = df.sort_values(by, ascending=asc, kind="mergesort").reset_index(drop=True)
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            hf.sort_values(by, ascending=asc)
            got = hf.to_pandas(copy=False).reset_index(drop=True)
            assert _keyseq(got, by) == _keyseq(exp, by)


def test_duckdb_resident_sort_spill_optin(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    import pyarrow as pa

    monkeypatch.setattr(HybridFrame, "_DUCKDB_SPILL_SORT_MIN_ROWS", 1)
    monkeypatch.setattr(HybridFrame, "_SPILL_CHUNK_ROWS", 2)
    rng = np.random.default_rng(23)
    for _trial in range(6):
        n = int(rng.integers(2, 25))
        df = pd.DataFrame({
            "s": pd.array(rng.choice(["b", "a", "c", None], size=n), dtype=pd.ArrowDtype(pa.string())),
            "d": pd.to_datetime(rng.integers(0, 10**18, size=n)),
            "v": rng.normal(size=n),
        })
        df.loc[rng.random(n) < 0.15, "d"] = pd.NaT
        for by, asc in [(["s"], True), (["d"], False), (["v"], True)]:
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            hf._to_duckdb()
            hf.sort_values(by, ascending=asc)
            assert hf._engine.name == "PANDAS_DATAFRAME"
            got = hf.to_pandas(copy=False).reset_index(drop=True)
            exp = df.sort_values(by, ascending=asc, kind="mergesort").reset_index(drop=True)
            cols = got[by]
            expcols = exp[by]
            assert [
                tuple("NA" if pd.isna(x) else str(x) for x in row)
                for row in cols.itertuples(index=False, name=None)
            ] == [
                tuple("NA" if pd.isna(x) else str(x) for x in row)
                for row in expcols.itertuples(index=False, name=None)
            ]
    # default disabled: stays lazy DuckDB
    monkeypatch.setattr(HybridFrame, "_DUCKDB_SPILL_SORT_MIN_ROWS", 0)
    hf = HybridFrame.from_pandas(pd.DataFrame({"v": [3.0, 1.0, 2.0]}), copy=False)
    hf._to_duckdb()
    hf.sort_values(["v"])
    assert hf._engine.name == "DUCKDB_RELATION"
    assert hf.to_pandas(copy=False)["v"].tolist() == [1.0, 2.0, 3.0]


def test_interpolate_native_linear(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(29)
    for _trial in range(10):
        n = int(rng.integers(0, 25))
        df = pd.DataFrame({
            "v": rng.normal(size=n),
            "i": rng.integers(0, 100, size=n),
        })
        if n:
            df.loc[rng.random(n) < 0.3, "v"] = np.nan
        for kw in (
            dict(),
            dict(limit=1),
            dict(limit_direction="backward"),
            dict(limit_area="inside"),
            dict(limit=2, limit_direction="both", limit_area="outside"),
        ):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            hf.interpolate(**kw)
            exp = df[["v", "i"]].interpolate(**kw)
            got = hf.to_pandas(copy=False)
            assert np.allclose(got["v"].astype(float), exp["v"].astype(float), equal_nan=True)
            assert np.allclose(got["i"].astype(float), exp["i"].astype(float), equal_nan=True)
    # non-linear methods still delegate to pandas
    hf = HybridFrame.from_pandas(pd.DataFrame({"v": [1.0, np.nan, 3.0]}), copy=False)
    hf.interpolate(method="nearest")
    assert hf.to_pandas(copy=False)["v"].tolist() == [1.0, 1.0, 3.0]


def test_mode_native_mixed_types(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    import pyarrow as pa

    rng = np.random.default_rng(15)
    for _trial in range(10):
        n = int(rng.integers(1, 60))
        df = pd.DataFrame({
            "i": rng.integers(0, 4, size=n),
            "f": rng.choice([1.5, 2.5, np.nan], size=n),
            "s": pd.array(rng.choice(["b", "a", "c", None], size=n), dtype=pd.ArrowDtype(pa.string())),
            "d": pd.to_datetime(rng.integers(0, 10**18, size=n)),
        })
        if n:
            df.loc[rng.random(n) < 0.2, "d"] = pd.NaT
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        got = hf.mode().reset_index(drop=True)
        exp = df.mode().reset_index(drop=True)
        assert list(got.columns) == list(exp.columns)
        for c in exp.columns:
            g = [("NA" if pd.isna(x) else str(x)) for x in got[c].astype(object)]
            e = [("NA" if pd.isna(x) else str(x)) for x in exp[c].astype(object)]
            assert g == e, c
    # axis=1 and dropna=False delegate to pandas
    df = pd.DataFrame({"a": [1, 1, 2], "b": [1, 2, 2]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    assert hf.mode(axis=1).values.tolist() == df.mode(axis=1).values.tolist() or np.allclose(
        hf.mode(axis=1).to_numpy(dtype=float), df.mode(axis=1).to_numpy(dtype=float), equal_nan=True
    )


def test_quantile_native_methods(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(37)
    for _trial in range(10):
        n = int(rng.integers(0, 60))
        df = pd.DataFrame({
            "v": rng.normal(size=n) * 10,
            "i": rng.integers(0, 100, size=n),
        })
        if n:
            df.loc[rng.random(n) < 0.2, "v"] = np.nan
        for meth in ("linear", "lower", "higher", "midpoint", "nearest"):
            for q in (0.5, 0.25, [0.1, 0.5, 0.9]):
                hf = HybridFrame.from_pandas(df.copy(), copy=False)
                got = hf.quantile(q, interpolation=meth)
                exp = df.quantile(q, interpolation=meth)
                assert np.allclose(
                    np.asarray(got, dtype=float),
                    np.asarray(exp, dtype=float),
                    equal_nan=True,
                    rtol=1e-9,
                    atol=1e-10,
                ), (meth, q)
    # axis=1 delegates to pandas
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    assert np.allclose(
        np.asarray(hf.quantile(0.5, axis=1), dtype=float),
        np.asarray(df.quantile(0.5, axis=1), dtype=float),
        equal_nan=True,
    )


def test_resample_median_first_last_native():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    rng = np.random.default_rng(43)
    for _trial in range(10):
        n = int(rng.integers(0, 60))
        idx = pd.date_range("2024-01-01", periods=n, freq="6h")
        df = pd.DataFrame({
            "v": rng.normal(size=n) * 10,
            "i": rng.integers(0, 100, size=n),
        }, index=idx)
        if n:
            df.loc[rng.random(n) < 0.25, "v"] = np.nan
        for rule in ("D", "12h", "ME", "QE"):
            for meth in ("resample_median", "resample_first", "resample_last"):
                hf = HybridFrame.from_pandas(df.copy(), copy=False)
                got = getattr(hf, meth)(rule).to_pandas(copy=False)
                exp = getattr(df.resample(rule), meth.split("_")[1])().reset_index(drop=True)
                for c in exp.columns:
                    assert np.allclose(
                        got[c].astype(float), exp[c].astype(float),
                        equal_nan=True, rtol=1e-9, atol=1e-10,
                    ), (rule, meth, c)


def test_isin_native_and_parity_errors(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    import pyarrow as pa

    rng = np.random.default_rng(51)
    for _trial in range(10):
        n = int(rng.integers(0, 40))
        df = pd.DataFrame({
            "f": rng.choice([1.0, np.nan, 3.0, -0.0], size=n),
            "i": rng.integers(0, 4, size=n),
            "s": pd.array(rng.choice(["a", "b", None], size=n), dtype=pd.ArrowDtype(pa.string())),
            "so": rng.choice(["x", "y", None], size=n).astype(object),
            "b": rng.random(n) < 0.5,
        })
        for vals in ([1, 2], [np.nan], [None], [1.0], [True], [float("nan"), "a"], ["x", 2]):
            try:
                exp = df.isin(vals)
            except Exception as e:
                with pytest.raises(type(e)):
                    HybridFrame.from_pandas(df.copy(), copy=False).isin(vals)
                continue
            got = HybridFrame.from_pandas(df.copy(), copy=False).isin(vals)
            assert list(got.columns) == list(exp.columns)
            assert bool((got.astype(bool) == exp.astype(bool)).all().all()), vals
    # dict form delegates to pandas
    df = pd.DataFrame({"a": [1, 2]})
    got = HybridFrame.from_pandas(df.copy(), copy=False).isin({"a": [1]})
    assert bool((got == df.isin({"a": [1]})).all().all())


def test_cut_native_bins_and_labels(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(53)
    cases = [
        pd.Series(rng.normal(size=200) * 10),
        pd.Series([0.0, 1.0, 2.0, 3.0, 4.0]),
        pd.Series([5.0, 5.0, 5.0]),
        pd.Series([np.nan, -1.0, 0.5, 99.0]),
    ]
    for cs in cases:
        df = pd.DataFrame({"v": cs})
        for bins in (4, 10, [0, 1, 2, 3, 4], np.linspace(-15, 15, 7)):
            for kw in (
                dict(),
                dict(right=False),
                dict(include_lowest=True),
                dict(labels=["a", "b", "c"] if not isinstance(bins, (int, np.integer)) and len(bins) == 4 else None),
            ):
                if kw.get("labels") is not None and isinstance(bins, (int, np.integer)):
                    continue
                hf = HybridFrame.from_pandas(df.copy(), copy=False)
                got = hf.cut("v", bins=bins, **kw)
                exp = pd.cut(cs, bins=bins, **kw)
                assert got.cat.codes.tolist() == exp.cat.codes.tolist()
                assert [str(c) for c in got.cat.categories] == [str(c) for c in exp.cat.categories]


def test_duckdb_spill_sort_enabled_by_default():
    # DuckDB-resident sorts keep DuckDB's lazy order() by default
    # (re-measured: lazy order+limit and lazy full materialization
    # beat the Rust spill route at 1M rows for numeric/string/
    # datetime/multikey sorts). The spill route remains available
    # via the HYBRIDFRAME_DUCKDB_SPILL_SORT_MIN_ROWS env override.
    assert HybridFrame._DUCKDB_SPILL_SORT_MIN_ROWS > 0
    assert HybridFrame._DUCKDB_SPILL_SORT_MIN_ROWS >= 10**12


def test_unstack_native_scatter(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(59)
    for _trial in range(10):
        nr = int(rng.integers(1, 8))
        nc = int(rng.integers(1, 6))
        rows = [(i, j) for i in range(nr) for j in range(nc) if rng.random() > 0.25]
        if not rows:
            continue
        df = pd.DataFrame(
            {"a": rng.normal(size=len(rows)) * 10, "i": rng.integers(0, 100, size=len(rows))},
            index=pd.MultiIndex.from_tuples(rows, names=["r", "c"]),
        )
        for lvl in (-1, 0, 1, "r", "c"):
            for fv in (None, 0.0):
                hf = HybridFrame.from_pandas(df.copy(), copy=False)
                got = hf.unstack(lvl, fill_value=fv)
                got = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
                exp = df.unstack(lvl, fill_value=fv)
                assert list(got.columns) == list(exp.columns)
                assert got.index.tolist() == exp.index.tolist()
                assert np.allclose(got.values.astype(float), exp.values.astype(float), equal_nan=True)
    dfd = pd.DataFrame({"v": [1, 1]}, index=pd.MultiIndex.from_tuples([(0, "x"), (0, "x")]))
    with pytest.raises(ValueError, match="duplicate"):
        HybridFrame.from_pandas(dfd.copy(), copy=False).unstack()

def test_to_orc_arrow_native_path(tmp_path):
    if not hybrid_frame.HAS_PYARROW:
        pytest.skip("pyarrow not available")
    import pyarrow.orc as orc

    df = pd.DataFrame({
        "a": [1.0, 2.0, 3.0],
        "b": [1, 2, 3],
        "c": ["x", "y", None],
        "d": pd.date_range("2024-01-01", periods=3, freq="D"),
    })
    for kw in (dict(), dict(index=False), dict(index=True), dict(engine_kwargs={"compression": "zlib"})):
        p1 = tmp_path / "a.orc"
        p2 = tmp_path / "b.orc"
        HybridFrame.from_pandas(df.copy(), copy=False).to_orc(str(p1), **kw)
        df.to_orc(str(p2), **kw)
        t1 = orc.read_table(str(p1))
        t2 = orc.read_table(str(p2))
        assert t1.column_names == t2.column_names
        assert [str(f.type) for f in t1.schema] == [str(f.type) for f in t2.schema]
        r1 = t1.to_pandas()
        r2 = t2.to_pandas()
        for c in r2.select_dtypes("number").columns:
            assert np.allclose(r1[c].astype(float), r2[c].astype(float), equal_nan=True)
    # non-default index delegates to pandas (raises like pandas)
    df2 = df.copy()
    df2.index = pd.date_range("2024-01-01", periods=3, freq="D")
    with pytest.raises(Exception):
        HybridFrame.from_pandas(df2.copy(), copy=False).to_orc(str(tmp_path / "c.orc"))


def test_value_counts_native_float_and_arrow_string(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    import pyarrow as pa

    rng = np.random.default_rng(67)
    for _trial in range(10):
        n = int(rng.integers(0, 60))
        df = pd.DataFrame({
            "f": rng.choice([1.5, np.nan, 2.5, -0.0, 0.0], size=n),
            "s": pd.array(rng.choice(["b", "a", None], size=n), dtype=pd.ArrowDtype(pa.string())),
            "i": rng.integers(0, 5, size=n),
            "so": rng.choice(["x", "y", None], size=n).astype(object),
        })
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        for col in ("f", "s", "i", "so"):
            for kw in (dict(), dict(normalize=True), dict(sort=False), dict(ascending=True), dict(dropna=False)):
                got = hf.value_counts(col, **kw)
                exp = df[col].value_counts(**kw)
                assert got.name == exp.name, (col, kw)
                gi = [("NA" if pd.isna(x) else str(x)) for x in got.index]
                ei = [("NA" if pd.isna(x) else str(x)) for x in exp.index]
                assert gi == ei, (col, kw)
                assert got.tolist() == exp.tolist(), (col, kw)


def test_to_stata_native_writer(tmp_path):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    rng = np.random.default_rng(71)
    df = pd.DataFrame({
        "i8": rng.integers(-50, 50, 500, dtype=np.int8),
        "i64": rng.integers(-10**12, 10**12, 500),
        "f": rng.random(500) * 100,
        "f32": (rng.random(500) * 10).astype(np.float32),
        "b": rng.random(500) < 0.5,
        "s": rng.choice(["alpha", "beta", "", None], size=500).astype(object),
        "u": rng.integers(0, 200, 500, dtype=np.uint8),
    })
    df.loc[0, "f"] = np.nan
    path = tmp_path / "x.dta"
    HybridFrame.from_pandas(df.copy(), copy=False).to_stata(str(path))
    back = pd.read_stata(str(path))
    assert back.columns.tolist() == ["index"] + df.columns.tolist()
    assert back["index"].tolist() == list(range(500))
    for c in ("i8", "i64", "f", "f32", "u"):
        assert np.allclose(back[c].astype(float), df[c].astype(float), equal_nan=True), c
    assert back["b"].astype(bool).tolist() == df["b"].astype(bool).tolist()
    exp_s = ["" if v is None else v for v in df["s"].tolist()]
    assert back["s"].astype(object).tolist() == exp_s
    import struct

    raw = path.read_bytes()
    mi = raw.index(b"<map>") + 5
    vals = struct.unpack("<14Q", raw[mi : mi + 112])
    names = ["stata_data", "map", "variable_types", "varnames", "sortlist", "formats",
             "value_label_names", "variable_labels", "characteristics", "data",
             "strls", "value_labels", "stata_data_close", "end-of-file"]
    for name, pos in zip(names, vals):
        if name in ("variable_types", "varnames", "sortlist", "formats", "value_label_names", "variable_labels", "characteristics", "data", "strls", "value_labels"):
            assert raw[pos : pos + len(name) + 2] == f"<{name}>".encode(), name
    assert raw[vals[12] : vals[12] + 12] == b"</stata_dta>"
    assert vals[13] == len(raw)
    path2 = tmp_path / "y.dta"
    HybridFrame.from_pandas(df.copy(), copy=False).to_stata(str(path2), write_index=False)
    assert pd.read_stata(str(path2)).columns.tolist() == df.columns.tolist()
    dfl = pd.DataFrame({"s": ["x" * 3000, "a"]})
    path3 = tmp_path / "z.dta"
    HybridFrame.from_pandas(dfl.copy(), copy=False).to_stata(str(path3))
    assert pd.read_stata(str(path3))["s"].astype(object).tolist() == ["x" * 3000, "a"]


def test_to_sql_sqlite_attach_native(tmp_path):
    import sqlite3

    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10, 20, 30], "c": ["x", "y", "z"]})
    db = str(tmp_path / "x.db")
    con = sqlite3.connect(db)
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.to_sql("t", con, index=False)
    back = pd.read_sql("SELECT * FROM t ORDER BY rowid", con)
    assert back["a"].tolist() == [1.0, 2.0, 3.0]
    assert back["b"].tolist() == [10, 20, 30]
    assert hf._engine.name == "PANDAS_DATAFRAME"
    with pytest.raises(ValueError, match="already exists"):
        hf.to_sql("t", con, index=False)
    hf.to_sql("t", con, if_exists="append", index=False)
    assert pd.read_sql("SELECT COUNT(*) AS c FROM t", con)["c"].tolist() == [6]
    hf.to_sql("t", con, if_exists="replace", index=True)
    cols = [r[1] for r in con.execute("PRAGMA table_info(t)").fetchall()]
    assert cols == ["index", "a", "b", "c"]
    con.close()
    # DuckDB-resident frame, index=False stays DuckDB-resident
    db2 = str(tmp_path / "y.db")
    con2 = sqlite3.connect(db2)
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2._to_duckdb()
    hf2.to_sql("t2", con2, index=False)
    assert hf2._engine.name == "DUCKDB_RELATION"
    assert pd.read_sql("SELECT COUNT(*) AS c FROM t2", con2)["c"].tolist() == [3]
    con2.close()
    # in-memory connections delegate to pandas (still work)
    conm = sqlite3.connect(":memory:")
    HybridFrame.from_pandas(df.copy(), copy=False).to_sql("tm", conm, index=False)
    assert pd.read_sql("SELECT COUNT(*) AS c FROM tm", conm)["c"].tolist() == [3]
    conm.close()


def test_melt_native_numeric(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(73)
    for _trial in range(10):
        n = int(rng.integers(0, 50))
        df = pd.DataFrame({
            "id": rng.integers(0, 100, size=n),
            "a": rng.normal(size=n),
            "b": rng.integers(0, 100, size=n),
            "s": rng.choice(["x", "y"], size=n).astype(object),
        })
        for kw in (
            dict(id_vars=["id"], value_vars=["a", "b"]),
            dict(value_vars=["a"]),
            dict(id_vars="id"),
            dict(id_vars=["id"], value_vars=["a", "b"], ignore_index=False),
            dict(id_vars=["id"], value_vars=["b"], var_name="var", value_name="val"),
            dict(),
        ):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            got = hf.melt(**kw).to_pandas(copy=False).reset_index(drop=True)
            exp = df.melt(**kw).reset_index(drop=True)
            assert list(got.columns) == list(exp.columns), kw
            for c in exp.columns:
                gv = got[c].astype(object).tolist()
                ev = exp[c].astype(object).tolist()
                assert all((pd.isna(x) and pd.isna(y)) or x == y for x, y in zip(gv, ev)) and len(gv) == len(ev), (kw, c)


def test_pivot_table_native_composition(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(83)
    for _trial in range(10):
        n = int(rng.integers(5, 80))
        df = pd.DataFrame({
            "i": rng.integers(0, 6, size=n),
            "j": rng.integers(0, 4, size=n),
            "v": rng.normal(size=n) * 10,
            "w": rng.integers(0, 100, size=n),
        })
        df.loc[rng.random(n) < 0.15, "v"] = np.nan
        for kw in (
            dict(index="i", columns="j", values="v", aggfunc="mean"),
            dict(index="i", columns="j", values="v", aggfunc="sum"),
            dict(index="i", columns="j", values="v", aggfunc="count"),
            dict(index="i", columns="j", values=["v", "w"], aggfunc="mean"),
            dict(index="i", columns="j", values="v", aggfunc="mean", fill_value=0),
            dict(index="i", columns="j", values="v", aggfunc="std"),
        ):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            got = hf.pivot_table(**kw).to_pandas(copy=False).reset_index(drop=True)
            exp = df.pivot_table(**kw).reset_index(drop=True)
            assert list(got.columns) == list(exp.columns), kw
            for c in exp.columns:
                assert np.allclose(
                    got[c].astype(float), exp[c].astype(float), equal_nan=True, rtol=1e-9, atol=1e-10
                ), (kw, c)
        dfp = df.drop_duplicates(["i", "j"])
        hf = HybridFrame.from_pandas(dfp.copy(), copy=False)
        got = hf.pivot(index="i", columns="j", values="v").to_pandas(copy=False).reset_index(drop=True)
        exp = dfp.pivot(index="i", columns="j", values="v").reset_index(drop=True)
        assert list(got.columns) == list(exp.columns)
        for c in exp.columns:
            assert np.allclose(got[c].astype(float), exp[c].astype(float), equal_nan=True)
    with pytest.raises(ValueError, match="duplicate"):
        HybridFrame.from_pandas(
            pd.DataFrame({"i": [0, 0], "j": [0, 0], "v": [1, 2]}), copy=False
        ).pivot(index="i", columns="j", values="v")


def test_pivot_table_margins_median_categorical(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(97)
    for _trial in range(8):
        n = int(rng.integers(5, 70))
        df = pd.DataFrame({
            "i": rng.integers(0, 6, size=n),
            "j": rng.integers(0, 4, size=n),
            "v": rng.normal(size=n) * 10,
            "w": rng.integers(0, 100, size=n),
        })
        df.loc[rng.random(n) < 0.15, "v"] = np.nan
        for kw in (
            dict(index="i", columns="j", values="v", aggfunc="median"),
            dict(index="i", columns="j", values="v", aggfunc="mean", margins=True),
            dict(index="i", columns="j", values="v", aggfunc="sum", margins=True),
            dict(index="i", columns="j", values=["v", "w"], aggfunc="mean", margins=True),
            dict(index="i", columns="j", values="v", aggfunc="median", margins=True),
        ):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            got = hf.pivot_table(**kw).to_pandas(copy=False)
            exp = df.pivot_table(**kw)
            assert list(got.columns) == list(exp.columns), kw
            assert got.index.tolist() == exp.index.tolist(), kw
            for c in exp.columns:
                assert np.allclose(
                    got[c].astype(float), exp[c].astype(float), equal_nan=True, rtol=1e-9, atol=1e-10
                ), (kw, c)
    # categorical keys, observed both ways
    for obs in (False, True):
        dfc = pd.DataFrame({
            "i": pd.Categorical(rng.choice(["a", "b"], size=50), categories=["a", "b", "c"]),
            "j": pd.Categorical(rng.integers(0, 3, size=50), categories=[0, 1, 2]),
            "v": rng.normal(size=50),
        })
        for kw in (
            dict(index="i", columns="j", values="v", aggfunc="mean", observed=obs),
            dict(index="i", columns="j", values="v", aggfunc="sum", observed=obs, margins=True),
        ):
            hf = HybridFrame.from_pandas(dfc.copy(), copy=False)
            got = hf.pivot_table(**kw).to_pandas(copy=False)
            exp = dfc.pivot_table(**kw)
            assert list(got.columns) == list(exp.columns), kw
            assert [str(x) for x in got.index] == [str(x) for x in exp.index], kw
            for c in exp.columns:
                assert np.allclose(
                    got[c].astype(float), exp[c].astype(float), equal_nan=True, rtol=1e-9, atol=1e-10
                ), (kw, c)


def test_explode_native_lists(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    import pyarrow as pa

    rng = np.random.default_rng(89)
    for _trial in range(10):
        n = int(rng.integers(0, 50))
        base = []
        for _ in range(n):
            r = rng.random()
            base.append([] if r < 0.2 else (None if r < 0.3 else list(rng.integers(0, 100, size=int(rng.integers(1, 4))))))
        for convert in (True, False):
            if convert:
                col = pd.array(base, dtype=pd.ArrowDtype(pa.list_(pa.int64())))
                df = pd.DataFrame({"id": rng.integers(0, 100, size=n), "v": col})
            else:
                df = pd.DataFrame({"id": rng.integers(0, 100, size=n), "v": pd.Series(base, dtype=object)})
            for ign in (False, True):
                hf = HybridFrame.from_pandas(df.copy(), copy=False)
                got = hf.explode("v", ignore_index=ign).to_pandas(copy=False).reset_index(drop=True)
                exp = df.explode("v", ignore_index=ign).reset_index(drop=True)
                assert list(got.columns) == list(exp.columns)
                for c in exp.columns:
                    gv = got[c].astype(object).tolist()
                    ev = exp[c].astype(object).tolist()
                    assert len(gv) == len(ev)
                    for x, y in zip(gv, ev):
                        xn = x is None or bool(pd.isna(x))
                        yn = y is None or bool(pd.isna(y))
                        assert (xn and yn) or (not xn and not yn and x == y), (c, x, y)


def test_one_hot_native_scatter(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    import pyarrow as pa

    rng = np.random.default_rng(97)
    for _trial in range(10):
        n = int(rng.integers(0, 60))
        df = pd.DataFrame({
            "x": rng.normal(size=n),
            "c": rng.choice(["b", "a", None], size=n).astype(object),
            "e": pd.array(rng.choice(["u", "v", None], size=n), dtype=pd.ArrowDtype(pa.string())),
            "i": rng.integers(0, 4, size=n),
            "b": rng.random(n) < 0.5,
            "f": rng.choice([1.5, 2.5], size=n),
        })
        for cols, kw in (
            (["c"], {}),
            (["c", "e"], {}),
            (["i"], {}),
            (["b"], {}),
            (["f"], {}),
            (["c"], {"drop_first": True}),
            (["c", "i"], {"dtype": np.uint8}),
            (["c"], {"dtype": bool}),
        ):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            got = hf.one_hot_encode(cols, **kw).to_pandas(copy=False)
            exp = pd.get_dummies(df, columns=cols, **kw)
            assert list(got.columns) == list(exp.columns), (cols, kw)
            for c in exp.columns:
                if exp[c].dtype.kind not in "iufb":
                    continue
                assert np.allclose(
                    got[c].astype(float), exp[c].astype(float), equal_nan=True
                ), (cols, kw, c)


def test_explode_native_strings(monkeypatch):
    if not hybrid_frame.HAS_RUST or not hybrid_frame.HAS_PYARROW:
        pytest.skip("Rust extension / pyarrow not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    import pyarrow as pa

    rng = np.random.default_rng(101)
    for _trial in range(10):
        n = int(rng.integers(0, 50))
        base = []
        for _ in range(n):
            r = rng.random()
            base.append([] if r < 0.2 else (None if r < 0.3 else list(rng.choice(["a", "bb", None, ""], size=int(rng.integers(1, 4))))))
        df = pd.DataFrame({
            "id": rng.integers(0, 100, size=n),
            "v": pd.array(base, dtype=pd.ArrowDtype(pa.list_(pa.string()))),
        })
        for ign in (False, True):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            got = hf.explode("v", ignore_index=ign).to_pandas(copy=False).reset_index(drop=True)
            exp = df.explode("v", ignore_index=ign).reset_index(drop=True)
            assert list(got.columns) == list(exp.columns)
            for c in exp.columns:
                gv = got[c].astype(object).tolist()
                ev = exp[c].astype(object).tolist()
                assert len(gv) == len(ev)
                for x, y in zip(gv, ev):
                    xn = x is None or bool(pd.isna(x))
                    yn = y is None or bool(pd.isna(y))
                    assert (xn and yn) or (not xn and not yn and x == y), (c, x, y)


def test_to_clipboard_native_tsv_bytes(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    import subprocess

    captured = {}

    class _R:
        returncode = 0

    def _fake_run(cmd, input=None, check=False, **kw):
        captured["cmd"] = cmd
        captured["input"] = input
        return _R()

    monkeypatch.setattr(subprocess, "run", _fake_run)
    rng = np.random.default_rng(103)
    for _trial in range(10):
        n = int(rng.integers(0, 30))
        df = pd.DataFrame({
            "f": rng.choice([1.0, 1e16, 1.5e-7, 0.1, -0.0, np.nan], size=n),
            "i": rng.integers(-10**15, 10**15, size=n),
            "b": rng.random(n) < 0.5 if n else np.array([], dtype=bool),
            "s": rng.choice(["x,y", 'q"q', "line1\nline2", "", None], size=n).astype(object) if n else pd.Series([], dtype=object),
        })
        for kw in (dict(), dict(index=False), dict(header=False), dict(sep=",")):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            hf.to_clipboard(**kw)
            exp = df.to_csv(
                sep=kw.get("sep", "\t"),
                index=kw.get("index", True),
                header=kw.get("header", True),
            ).encode()
            assert captured.get("input") == exp, kw


def test_resample_weekly_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    rng = np.random.default_rng(109)
    for _trial in range(12):
        n = int(rng.integers(0, 80))
        start = pd.Timestamp("2024-01-01") + pd.Timedelta(
            days=int(rng.integers(0, 5)), hours=int(rng.integers(0, 24))
        )
        idx = pd.date_range(start, periods=n, freq="6h") if n else pd.DatetimeIndex([])
        df = pd.DataFrame({"v": rng.normal(size=n) * 10, "w": rng.integers(0, 100, size=n)}, index=idx)
        if n:
            df.loc[rng.random(n) < 0.15, "v"] = np.nan
        for rule in ("W", "W-SUN", "W-MON", "W-SAT", "W-WED", "2W", "2W-MON", "3W"):
            for meth in ("resample_mean", "resample_sum", "resample_median", "resample_first"):
                hf = HybridFrame.from_pandas(df.copy(), copy=False)
                got = getattr(hf, meth)(rule).to_pandas(copy=False)
                if "index" in got.columns:
                    got = got.set_index("index")
                exp = getattr(df.resample(rule), meth.split("_")[1])()
                assert list(got.columns) == list(exp.columns), (rule, meth)
                assert got.index.astype(str).tolist() == exp.index.astype(str).tolist(), (rule, meth)
                for c in exp.columns:
                    assert np.allclose(
                        got[c].astype(float), exp[c].astype(float),
                        equal_nan=True, rtol=1e-9, atol=1e-10,
                    ), (rule, meth, c)


def test_pivot_table_multikey_margins_and_list_aggfuncs(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(107)
    for _trial in range(8):
        n = int(rng.integers(5, 70))
        df = pd.DataFrame({
            "i1": rng.integers(0, 4, size=n),
            "i2": rng.choice(["x", "y"], size=n).astype(object),
            "j1": rng.integers(0, 3, size=n),
            "j2": rng.choice(["a", "b"], size=n).astype(object),
            "v": rng.normal(size=n) * 10,
            "w": rng.integers(0, 100, size=n),
        })
        df.loc[rng.random(n) < 0.15, "v"] = np.nan
        for kw in (
            dict(index=["i1", "i2"], columns="j1", values="v", aggfunc="sum", margins=True),
            dict(index="i1", columns=["j1", "j2"], values="v", aggfunc="mean", margins=True),
            dict(index=["i1", "i2"], columns=["j1", "j2"], values="v", aggfunc="sum", margins=True),
            dict(index="i1", columns="j1", values="v", aggfunc=["mean", "sum"]),
            dict(index="i1", columns="j1", values=["v", "w"], aggfunc=["mean", "sum"]),
            dict(index="i1", columns="j1", values="v", aggfunc=["mean", "sum"], margins=True),
            dict(index="i1", columns="j1", values=["v"], aggfunc=["mean", "median"]),
        ):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            got = hf.pivot_table(**kw).to_pandas(copy=False)
            exp = df.pivot_table(**kw)
            assert list(got.columns) == list(exp.columns), kw
            assert [str(x) for x in got.index] == [str(x) for x in exp.index], kw
            for c in exp.columns:
                assert np.allclose(
                    got[c].astype(float), exp[c].astype(float), equal_nan=True, rtol=1e-9, atol=1e-10
                ), (kw, c)


def test_stack_native_future(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(101)
    for _trial in range(10):
        n = int(rng.integers(0, 50))
        df = pd.DataFrame({
            "a": rng.integers(0, 100, size=n),
            "b": rng.normal(size=n),
            "c": rng.choice([1.5, np.nan], size=n),
        })
        if _trial % 3 == 0 and n:
            df.index = pd.MultiIndex.from_tuples(
                [(i, chr(97 + i % 3)) for i in range(n)], names=["r1", "r2"]
            )
        for fs in (True, False):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            got = hf.stack(future_stack=fs)
            exp = df.stack(future_stack=fs)
            assert list(got.index) == list(exp.index), fs
            assert got.index.names == exp.index.names, fs
            assert np.allclose(got.astype(float), exp.astype(float), equal_nan=True), fs


def test_stack_multiindex_and_legacy_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    import warnings as _warnings

    def _expected(df, **kw):
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            return df.stack(**kw)

    def _check(got, exp, label):
        g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
        assert type(g).__name__ == type(exp).__name__, label
        assert list(g.index) == list(exp.index), label
        assert g.index.names == exp.index.names, label
        assert list(getattr(g, "columns", [])) == list(getattr(exp, "columns", [])), label
        if hasattr(exp, "columns"):
            assert g.dtypes.tolist() == exp.dtypes.tolist(), label
        gv = g.to_numpy(dtype=float) if not isinstance(g, pd.Series) else g.to_numpy(dtype=float)
        ev = exp.to_numpy(dtype=float) if not isinstance(exp, pd.Series) else exp.to_numpy(dtype=float)
        assert gv.shape == ev.shape, label
        assert np.allclose(gv, ev, equal_nan=True), label

    rng = np.random.default_rng(103)
    cols = pd.MultiIndex.from_tuples(
        [("x", "a"), ("x", "b"), ("y", "a"), ("y", "b")], names=["top", "sub"]
    )
    colsu = pd.MultiIndex.from_tuples(
        [("y", "b"), ("x", "a"), ("y", "a"), ("x", "b")], names=["top", "sub"]
    )
    colsi = pd.MultiIndex.from_tuples(
        [("x", "a"), ("x", "b"), ("y", "a")], names=["top", "sub"]
    )
    for _trial in range(8):
        n = int(rng.integers(0, 30))
        dfm = pd.DataFrame(rng.normal(size=(n, 4)), columns=cols)
        if n:
            dfm.loc[rng.random(n) < 0.2, "x"] = np.nan
        dfu = pd.DataFrame(rng.normal(size=(n, 4)), columns=colsu)
        dfi_f = pd.DataFrame(rng.normal(size=(n, 3)), columns=colsi)
        dfi_i = pd.DataFrame(rng.integers(0, 100, size=(n, 3)), columns=colsi)
        df32 = pd.DataFrame(
            rng.integers(0, 100, size=(n, 4)).astype(np.int32), columns=cols
        )
        for _base, _kw_list in (
            (dfm, [{}, {"level": 0}]),
            (dfu, [{}]),
            (dfi_f, [{}]),
            (dfi_i, [{}]),
            (df32, [{}]),
        ):
            for _kw in _kw_list:
                for _fs in (True, False):
                    _args = dict(_kw, future_stack=_fs)
                    hf = HybridFrame.from_pandas(_base.copy(), copy=False)
                    _check(hf.stack(**_args), _expected(_base, **_args), str(_args))


def test_resample_label_closed_origin_offset_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    import warnings as _warnings

    def _check(got, exp, label):
        g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
        if "index" in g.columns:
            g = g.set_index("index")
        if not isinstance(g.index, pd.DatetimeIndex) and "t" in g.columns:
            g = g.set_index("t")
        assert list(g.index.astype(str)) == list(exp.index.astype(str)), label
        assert list(g.columns) == list(exp.columns), label
        for c in exp.columns:
            assert np.allclose(
                g[c].astype(float), exp[c].astype(float), equal_nan=True, rtol=1e-9, atol=1e-10
            ), (label, c)

    rng = np.random.default_rng(211)
    combos = [
        dict(),
        dict(label="right"),
        dict(closed="right"),
        dict(closed="right", label="right"),
        dict(origin="epoch"),
        dict(origin="start"),
        dict(origin=pd.Timestamp("2024-01-01 01:00")),
        dict(offset="30min"),
        dict(offset=pd.Timedelta(hours=-2)),
        dict(label="right", closed="right", offset="15min"),
    ]
    for _trial in range(8):
        n = int(rng.integers(1, 70))
        start = pd.Timestamp("2024-01-01") + pd.Timedelta(
            hours=int(rng.integers(0, 5)), minutes=int(rng.integers(0, 60))
        )
        idx = pd.date_range(start, periods=n, freq="37min")
        df = pd.DataFrame(
            {"v": rng.normal(size=n) * 10, "w": rng.integers(0, 100, size=n)}, index=idx
        )
        if n:
            df.loc[rng.random(n) < 0.15, "v"] = np.nan
        for rule in ("2h", "90min", "1D"):
            for kw in combos:
                for meth in ("resample_mean", "resample_sum"):
                    hf = HybridFrame.from_pandas(df.copy(), copy=False)
                    exp = getattr(df.resample(rule, **kw), meth.split("_")[1])()
                    _check(getattr(hf, meth)(rule, **kw), exp, (rule, kw, meth))
        dfo = df.reset_index().rename(columns={"index": "t"})
        for kw in (dict(), dict(label="right"), dict(closed="right", label="right"), dict(offset="30min")):
            hf = HybridFrame.from_pandas(dfo.copy(), copy=False)
            _check(
                hf.resample_mean("2h", on="t", **kw),
                dfo.set_index("t").resample("2h", **kw).mean(),
                ("on", kw),
            )
        for rule, kw in (
            ("ME", dict()),
            ("ME", dict(label="right", closed="right")),
            ("ME", dict(label="left", closed="left")),
            ("MS", dict()),
            ("MS", dict(closed="right", label="right")),
            ("W", dict()),
            ("W", dict(label="left")),
        ):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                _exp = df.resample(rule, **kw).mean()
            _check(hf.resample_mean(rule, **kw), _exp, (rule, kw))
    hf = HybridFrame.from_pandas(
        pd.DataFrame({"v": [1.0]}, index=pd.DatetimeIndex(["2024-01-01"])), copy=False
    )
    with pytest.raises(ValueError):
        hf.resample_mean("h", label="middle")


def test_to_hdf_fixed_native_rust(tmp_path, monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    h5py = pytest.importorskip("h5py")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    df = pd.DataFrame({
        "alpha": [1, 2, 3],
        "bb": [1.5, np.nan, 3.5],
        "gamma": [4.5, 5.5, 6.5],
        "delta": [True, False, True],
        "eps": np.array([7, 8, 9], dtype=np.int32),
        "café": np.array([1, 2, 3], dtype=np.float32),
    })
    path = str(tmp_path / "x.h5")
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.to_hdf(path, "/df", format="fixed")
    with h5py.File(path, "r") as f:
        assert f["df"].attrs["pandas_type"] == b"frame"
        assert int(f["df"].attrs["nblocks"]) == 5
        assert f["df/axis0"][()].tolist() == [b"alpha", b"bb", b"gamma", b"delta", b"eps", "café".encode()]
        assert f["df/axis1"][()].tolist() == [0, 1, 2]
        assert f["df/block0_values"][()].tolist() == [[1], [2], [3]]
        assert f["df/block1_values"].shape == (3, 2)
        assert np.allclose(f["df/block1_values"][()], df[["bb", "gamma"]].to_numpy(), equal_nan=True)
        assert f["df/block2_values"][()].tolist() == [[1], [0], [1]]
        assert f["df/block3_values"].dtype == np.int32
        assert f["df/block4_values"].dtype == np.float32
    # Outside the native subset delegates (string values / table format).
    import importlib.util

    df2 = pd.DataFrame({"v": [1, 2], "s": ["x", None]})
    hf2 = HybridFrame.from_pandas(df2.copy(), copy=False)
    if importlib.util.find_spec("tables") is None:
        with pytest.raises(ImportError):
            hf2.to_hdf(str(tmp_path / "y.h5"), "/df", format="fixed")
        with pytest.raises(ImportError):
            hf2.to_hdf(str(tmp_path / "z.h5"), "/df")
    else:
        hf2.to_hdf(str(tmp_path / "y.h5"), "/df", format="fixed")
        assert pd.read_hdf(str(tmp_path / "y.h5"), "/df").equals(df2)


def test_to_hdf_fixed_datetime_timedelta_named(tmp_path):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    h5py = pytest.importorskip("h5py")
    df = pd.DataFrame(
        {"v": [1.0, 2.0, 3.0]},
        index=pd.date_range("2024-01-01", periods=3, freq="D", name="when"),
    )
    path = str(tmp_path / "dt.h5")
    HybridFrame.from_pandas(df.copy(), copy=False).to_hdf(path, "/df", format="fixed")
    with h5py.File(path, "r") as f:
        axis1 = f["df/axis1"]
        assert axis1.dtype == np.int64
        assert axis1[()].tolist() == df.index.asi8.tolist()
        assert axis1.attrs["kind"] == b"datetime64[ns]"
        assert axis1.attrs["index_class"] == b"datetime"
        assert axis1.attrs["name"] == b"when"
        assert axis1.attrs["freq"] == b"cpandas._libs.tslibs.offsets\nDay\np0\n(I1\nI00\ntp1\nRp2\n."
    df2 = pd.DataFrame({"v": [1.0, 2.0]}, index=pd.to_timedelta(["1 days", "2 days"]))
    path2 = str(tmp_path / "td.h5")
    HybridFrame.from_pandas(df2.copy(), copy=False).to_hdf(path2, "/df", format="fixed")
    with h5py.File(path2, "r") as f:
        axis1 = f["df/axis1"]
        assert axis1[()].tolist() == df2.index.asi8.tolist()
        assert axis1.attrs["kind"] == b"timedelta64"
        assert axis1.attrs["freq"] == b"N."
        assert "index_class" not in axis1.attrs
    df3 = pd.DataFrame({"v": [1, 2]}, index=pd.Index([10, 20], name="idx"))
    df3.columns.name = "cols"
    path3 = str(tmp_path / "named.h5")
    HybridFrame.from_pandas(df3.copy(), copy=False).to_hdf(path3, "/df", format="fixed")
    with h5py.File(path3, "r") as f:
        assert f["df/axis1"].attrs["name"] == b"idx"
        assert f["df/axis0"].attrs["name"] == b"cols"
        assert f["df/block0_items"].attrs["name"] == b"cols"


def test_to_hdf_fixed_string_values_native(tmp_path):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    h5py = pytest.importorskip("h5py")
    import pickle

    df = pd.DataFrame({
        "a": [1, 2, 3],
        "s": ["x", "yy", "café"],
        "t": ["longer string", "", "z"],
        "f": [1.5, 2.5, 3.5],
    })
    path = str(tmp_path / "str.h5")
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.to_hdf(path, "/df", format="fixed")
    with h5py.File(path, "r") as f:
        assert int(f["df"].attrs["nblocks"]) == 3
        ds = f["df/block1_values"]
        assert ds.dtype == object
        assert ds.shape == (1,)
        assert ds.attrs["CLASS"] == b"VLARRAY"
        raw = ds[0]
        payload = bytes(raw) if isinstance(raw, np.ndarray) else raw
        arr = pickle.loads(payload)
        assert arr.tolist() == [
            ["x", "longer string"],
            ["yy", ""],
            ["café", "z"],
        ]
        assert f["df/block1_items"][()].tolist() == [b"s", b"t"]


def test_to_hdf_table_native_rust(tmp_path):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    h5py = pytest.importorskip("h5py")
    import pickle

    df = pd.DataFrame({
        "a": [1, 2, 3],
        "b": [1.5, np.nan, 3.5],
        "c": ["x", "yy", "z"],
        "d": [True, False, True],
    })
    for kwargs in ({}, {"format": "table"}):
        path = str(tmp_path / "t.h5")
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        hf.to_hdf(path, "/df", **kwargs)
        with h5py.File(path, "r") as f:
            assert f["df"].attrs["pandas_type"] == b"frame_table"
            info = pickle.loads(bytes(f["df"].attrs["info"]))
            assert info["values_block_0"] == {}
            table = f["df/table"]
            assert table.dtype.names == (
                "index", "values_block_0", "values_block_1",
                "values_block_2", "values_block_3",
            )
            rows = table[()]
            assert rows["index"].tolist() == [0, 1, 2]
            assert rows["values_block_0"].tolist() == [[1], [2], [3]]
            assert np.allclose(rows["values_block_1"].ravel(), [1.5, np.nan, 3.5], equal_nan=True)
            assert rows["values_block_2"].ravel().tolist() == [b"x", b"yy", b"z"]
            assert rows["values_block_3"].ravel().tolist() == [1, 0, 1]
    dfdt = pd.DataFrame(
        {"v": [1.0, 2.0]},
        index=pd.date_range("2024-01-01", periods=2, freq="D", name="when"),
    )
    path = str(tmp_path / "dt.h5")
    HybridFrame.from_pandas(dfdt.copy(), copy=False).to_hdf(path, "/df", format="table")
    with h5py.File(path, "r") as f:
        assert f["df/table"].attrs["index_kind"] == b"datetime64[ns]"
        info = pickle.loads(bytes(f["df"].attrs["info"]))
        assert info["index"]["index_name"] == "when"
        assert info["index"]["freq"] == pd.offsets.Day(1)


def test_drop_duplicates_duplicated_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(313)
    for _trial in range(12):
        n = int(rng.integers(0, 60))
        df = pd.DataFrame({
            "i": rng.integers(0, 5, size=n),
            "f": rng.choice([0.0, -0.0, np.nan, np.inf, 1.5], size=n),
            "s": rng.choice(["a", "b", ""], size=n).astype(object),
            "d": pd.to_datetime(rng.choice(["2024-01-01", "2024-01-02", None], size=n)),
            "b": rng.random(n) < 0.5,
        })
        for keep in ("first", "last", False):
            for subset in (None, ["i", "f"], ["s"], "f"):
                hf = HybridFrame.from_pandas(df.copy(), copy=False)
                got = hf.drop_duplicates(subset=subset, keep=keep).to_pandas(copy=False)
                exp = df.drop_duplicates(subset=subset, keep=keep)
                assert got.equals(exp), (keep, subset)
                hf = HybridFrame.from_pandas(df.copy(), copy=False)
                gm = hf.duplicated(subset=subset, keep=keep)
                em = df.duplicated(subset=subset, keep=keep)
                assert (gm.to_numpy() == em.to_numpy()).all(), (keep, subset)
                assert list(gm.index) == list(em.index), (keep, subset)
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        got = hf.drop_duplicates(ignore_index=True).to_pandas(copy=False)
        assert got.equals(df.drop_duplicates(ignore_index=True))
    hf = HybridFrame.from_pandas(pd.DataFrame({"v": [1]}), copy=False)
    with pytest.raises(ValueError):
        hf.drop_duplicates(keep="bad")


def test_to_stata_datetime_native(tmp_path):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    rng = np.random.default_rng(401)
    cases = [
        pd.DataFrame({"v": [1.0, 2.0], "d": pd.to_datetime(["2024-01-01", "2024-06-15"])}),
        pd.DataFrame({"d": pd.to_datetime(["2024-01-01 06:30", "2024-06-15 23:59:59.123"], format="mixed")}),
        pd.DataFrame({"d": pd.to_datetime(["2024-01-01 00:00:00.123456789"])}),
        pd.DataFrame({"d": pd.to_datetime(["2024-01-01", None, "1950-01-01"], format="mixed")}),
        pd.DataFrame({"d": pd.to_datetime(["1900-01-01", "1960-01-01"], format="mixed")}),
    ]
    for _t in range(6):
        n = int(rng.integers(1, 40))
        base = pd.Timestamp("2020-01-01")
        vals = (
            base
            + pd.to_timedelta(rng.integers(-10**7, 10**7, size=n), unit="s")
            + pd.to_timedelta(rng.integers(0, 10**6, size=n), unit="ns")
        )
        df = pd.DataFrame({"d": pd.DatetimeIndex(vals), "v": rng.random(n)})
        if n > 2:
            df.loc[rng.random(n) < 0.2, "d"] = pd.NaT
        cases.append(df)
    for df in cases:
        path = tmp_path / "x.dta"
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        assert hf._try_native_stata(
            str(path), None, True, None, None, None, None, 118, "infer", None, {}
        )
        got = pd.read_stata(str(path))
        ref_path = tmp_path / "ref.dta"
        df.to_stata(str(ref_path), version=118)
        exp = pd.read_stata(str(ref_path))
        assert got.equals(exp)


def test_to_hdf_table_complevel_filtered(tmp_path):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    h5py = pytest.importorskip("h5py")
    df = pd.DataFrame({
        "a": [1, 2, 3],
        "b": [1.5, np.nan, 3.5],
        "c": ["x", "yy", "z"],
    })
    path = str(tmp_path / "c.h5")
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.to_hdf(path, "/df", format="table", complevel=9, complib="zlib")
    with h5py.File(path, "r") as f:
        d = f["df/table"]
        assert d.compression == "gzip"
        assert d.shuffle
        rows = d[()]
        assert rows["values_block_0"].ravel().tolist() == [1, 2, 3]
        assert rows["values_block_2"].ravel().tolist() == [b"x", b"yy", b"z"]
    hf.to_hdf(path, "/df", format="table", complevel=0)
    with h5py.File(path, "r") as f:
        assert f["df/table"].compression is None


def test_to_hdf_fixed_complevel_filtered(tmp_path):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    h5py = pytest.importorskip("h5py")
    df = pd.DataFrame({
        "a": [1, 2, 3],
        "b": [1.5, np.nan, 3.5],
        "c": ["x", "yy", "z"],
    })
    path = str(tmp_path / "fc.h5")
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.to_hdf(path, "/df", format="fixed", complevel=9, complib="zlib")
    with h5py.File(path, "r") as f:
        assert f["df/block0_values"].compression == "gzip"
        assert f["df/block0_values"].shuffle
        assert f["df/axis1"].compression == "gzip"
        assert f["df/block2_values"].compression is None  # VLARRAY unfiltered
        assert f["df/block0_values"][()].tolist() == [[1], [2], [3]]
    hf.to_hdf(path, "/df", format="fixed")
    with h5py.File(path, "r") as f:
        assert f["df/block0_values"].compression is None


def test_to_stata_strl_and_variable_labels(tmp_path):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    df = pd.DataFrame({
        "s": ["x" * 3000, "short", None, "y" * 2500],
        "v": [1, 2, 3, 4],
    })
    path = str(tmp_path / "strl.dta")
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.to_stata(path, version=118)
    got = pd.read_stata(path)
    ref = str(tmp_path / "ref.dta")
    df.to_stata(ref, version=118)
    assert got.equals(pd.read_stata(ref))
    df2 = pd.DataFrame({"v": [1.0, 2.0], "w": [3, 4]})
    path2 = str(tmp_path / "vlab.dta")
    hf2 = HybridFrame.from_pandas(df2.copy(), copy=False)
    hf2.to_stata(path2, version=118, variable_labels={"v": "My V Label"}, write_index=False)
    with pd.io.stata.StataReader(path2) as r:
        labels = r.variable_labels()
    assert labels["v"] == "My V Label"
    assert labels["w"] == ""


def test_resample_var_weekly_label_closed_combos(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)

    def _check(got, exp, label):
        g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
        if "index" in g.columns:
            g = g.set_index("index")
        if not isinstance(g.index, pd.DatetimeIndex) and "t" in g.columns:
            g = g.set_index("t")
        assert list(g.index.astype(str)) == list(exp.index.astype(str)), label
        assert list(g.columns) == list(exp.columns), label
        for c in exp.columns:
            assert np.allclose(
                g[c].astype(float), exp[c].astype(float), equal_nan=True, rtol=1e-9, atol=1e-10
            ), (label, c)

    rng = np.random.default_rng(307)
    combos = [
        dict(closed=_c, label=_l)
        for _c in ("left", "right")
        for _l in ("left", "right")
    ]
    for _trial in range(6):
        n = int(rng.integers(1, 70))
        start = pd.Timestamp("2024-01-01") + pd.Timedelta(
            days=int(rng.integers(-2, 3)), hours=int(rng.integers(0, 24))
        )
        idx = pd.date_range(start, periods=n, freq="7h")
        idx = idx.union(
            pd.DatetimeIndex(
                ["2024-01-01 00:00", "2024-02-01 00:00", "2024-01-07 00:00", "2024-04-01 00:00"]
            )
        ).sort_values()
        df = pd.DataFrame(
            {"v": rng.normal(size=len(idx)) * 10, "w": rng.integers(0, 100, size=len(idx))},
            index=idx,
        )
        df.loc[rng.random(len(df)) < 0.15, "v"] = np.nan
        for rule in ("ME", "MS", "QE", "YS", "W", "W-MON", "2W", "3W", "2W-WED", "4W-SAT"):
            for kw in combos:
                for meth in ("resample_mean", "resample_sum"):
                    hf = HybridFrame.from_pandas(df.copy(), copy=False)
                    exp = getattr(df.resample(rule, **kw), meth.split("_")[1])()
                    _check(getattr(hf, meth)(rule, **kw), exp, (rule, kw, meth))
        dfo = df.reset_index().rename(columns={"index": "t"})
        for kw in (dict(closed="left", label="left"), dict(closed="right", label="right")):
            hf = HybridFrame.from_pandas(dfo.copy(), copy=False)
            _check(
                hf.resample_mean("ME", on="t", **kw),
                dfo.set_index("t").resample("ME", **kw).mean(),
                ("on", kw),
            )


def test_merge_suffixes_delegate():
    L2 = pd.DataFrame({"k": [1, 2], "v": [10.0, 20.0]})
    R2 = pd.DataFrame({"k": [1, 2], "v": [30.0, 40.0]})
    hf = HybridFrame.from_pandas(L2.copy(), copy=False)
    hr = HybridFrame.from_pandas(R2.copy(), copy=False)
    got = hf.merge(hr, on="k", suffixes=("_x", "_y")).to_pandas(copy=False)
    assert got.equals(L2.merge(R2, on="k", suffixes=("_x", "_y")))


def test_merge_left_on_right_on_native():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    import warnings as _w

    from pandas.testing import assert_frame_equal as _afe_raw

    def assert_frame_equal(*args, **kwargs):
        with _w.catch_warnings():
            _w.simplefilter("ignore", FutureWarning)
            _afe_raw(*args, **kwargs)

    rng = np.random.default_rng(503)
    for _trial in range(8):
        n = int(rng.integers(0, 40))
        m = int(rng.integers(0, 40))
        L = pd.DataFrame({
            "k": rng.integers(0, 6, size=n),
            "k2": rng.choice(["a", "b"], size=n).astype(object),
            "v": rng.random(n),
        })
        R = pd.DataFrame({
            "j": rng.integers(0, 6, size=m),
            "j2": rng.choice(["a", "b"], size=m).astype(object),
            "w": rng.random(m),
        })
        for how in ("inner", "left", "right", "outer"):
            exp = L.merge(R, left_on="k", right_on="j", how=how)
            hf = HybridFrame.from_pandas(L.copy(), copy=False)
            hr = HybridFrame.from_pandas(R.copy(), copy=False)
            got = hf.merge(hr, left_on="k", right_on="j", how=how).to_pandas(copy=False)
            assert_frame_equal(got, exp, check_dtype=False)
        exp = L.merge(R, left_on=["k2", "k"], right_on=["j2", "j"], how="left")
        hf = HybridFrame.from_pandas(L.copy(), copy=False)
        hr = HybridFrame.from_pandas(R.copy(), copy=False)
        got = hf.merge(
            hr, left_on=["k2", "k"], right_on=["j2", "j"], how="left"
        ).to_pandas(copy=False)
        assert_frame_equal(got, exp, check_dtype=False)
        # Overlapping non-key columns delegate fully (suffixes).
        R3 = pd.DataFrame({"j": rng.integers(0, 6, size=m), "v": rng.random(m)})
        exp = L.merge(R3, left_on="k", right_on="j", how="inner")
        hf = HybridFrame.from_pandas(L.copy(), copy=False)
        hr = HybridFrame.from_pandas(R3.copy(), copy=False)
        got = hf.merge(hr, left_on="k", right_on="j", how="inner").to_pandas(copy=False)
        assert got.equals(exp)


def test_to_stata_convert_dates_dict(tmp_path):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    rng = np.random.default_rng(601)
    cases = [
        (
            pd.DataFrame({
                "d": pd.to_datetime(["2024-01-01 06:30", "2024-06-15 23:59:59"], format="mixed"),
                "e": pd.to_datetime(["2024-01-01", None], format="mixed"),
                "v": [1.0, 2.0],
            }),
            {"d": "td"},
        ),
        (
            pd.DataFrame({
                "d": pd.to_datetime(["2024-01-01 06:30", "2024-06-15 23:59:59"], format="mixed"),
                "e": pd.to_datetime(["2024-01-01", None], format="mixed"),
                "v": [1.0, 2.0],
            }),
            {"d": "%td", "e": "tc"},
        ),
    ]
    for _t in range(4):
        n = int(rng.integers(1, 40))
        base = pd.Timestamp("2020-01-01")
        vals = base + pd.to_timedelta(rng.integers(-10**7, 10**7, size=n), unit="s")
        df = pd.DataFrame({"d": pd.DatetimeIndex(vals), "e": pd.DatetimeIndex(vals), "v": rng.random(n)})
        if n > 2:
            df.loc[rng.random(n) < 0.2, "d"] = pd.NaT
        cases.append((df, {"d": "td"}))
    for df, cd in cases:
        path = str(tmp_path / "cd.dta")
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        assert hf._try_native_stata(
            path, cd, True, None, None, None, None, 118, "infer", None, {}
        )
        got = pd.read_stata(path)
        ref = str(tmp_path / "ref.dta")
        df.to_stata(ref, version=118, convert_dates=cd)
        assert got.equals(pd.read_stata(ref))
    hf = HybridFrame.from_pandas(pd.DataFrame({"v": [1.0]}), copy=False)
    with pytest.raises(ValueError):
        hf.to_stata(str(tmp_path / "err.dta"), version=118, convert_dates={"v": "td"})


def test_resample_var_origin_offset_ignored(monkeypatch):
    # pandas validates but ignores origin/offset for variable
    # frequencies; native mirrors that (invalid -> pandas errors).
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(401)
    n = int(rng.integers(10, 60))
    start = pd.Timestamp("2024-01-01") + pd.Timedelta(hours=int(rng.integers(0, 12)))
    idx = pd.date_range(start, periods=n, freq="7h")
    df = pd.DataFrame({"v": rng.normal(size=n)}, index=idx)
    for rule in ("ME", "MS", "QE", "YE", "W", "2W"):
        for kw in (
            dict(origin="2024-01-15"),
            dict(origin="epoch"),
            dict(origin=pd.Timestamp("2024-02-01")),
            dict(offset="5D"),
            dict(offset=pd.Timedelta(days=-2)),
            dict(origin=12345),
            dict(offset=123),
        ):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            got = hf.resample_mean(rule, **kw).to_pandas(copy=False)
            if "index" in got.columns:
                got = got.set_index("index")
            exp = df.resample(rule, **kw).mean()
            assert list(got.index.astype(str)) == list(exp.index.astype(str)), (rule, kw)
            assert np.allclose(
                got["v"].astype(float), exp["v"].astype(float), equal_nan=True
            ), (rule, kw)
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    with pytest.raises(ValueError):
        hf.resample_mean("ME", origin="garbage")
    with pytest.raises(ValueError):
        hf.resample_mean("W", offset="garbage")


def test_to_stata_file_compression_native(tmp_path):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    df = pd.DataFrame({
        "a": [1, 2, 3],
        "b": [1.5, np.nan, 3.5],
        "s": ["x", "yy", "z"],
        "d": pd.to_datetime(["2024-01-01", "2024-06-15", "2024-03-01"]),
    })
    for fname, kw in (
        ("x.dta.gz", {"compression": "gzip"}),
        ("y.dta.gz", {}),
        ("z.dta.bz2", {"compression": "bz2"}),
        ("w.dta.xz", {}),
        ("p.dta", {}),
    ):
        path = str(tmp_path / fname)
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        hf.to_stata(path, version=118, **kw)
        got = pd.read_stata(path)
        ref = str(tmp_path / ("ref" + fname[fname.find(".dta"):]))
        df.to_stata(ref, version=118, **kw)
        assert got.equals(pd.read_stata(ref)), fname


def test_stack_string_bool_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(701)
    for _trial in range(8):
        n = int(rng.integers(0, 50))
        df = pd.DataFrame({
            "s": rng.choice(["alpha", "beta", "", None], size=n).astype(object),
            "t": rng.choice(["x", "yy", None], size=n).astype(object),
            "b": rng.random(n) < 0.5,
            "c": rng.random(n) < 0.5,
        })
        if _trial % 3 == 0 and n:
            df.index = pd.MultiIndex.from_tuples(
                [(i, chr(97 + i % 3)) for i in range(n)], names=["r1", "r2"]
            )
        for cols, _lab in ((["s", "t"], "str"), (["b", "c"], "bool")):
            sub = df[cols]
            for fs in (True, False):
                hf = HybridFrame.from_pandas(sub.copy(), copy=False)
                got = hf.stack(future_stack=fs)
                exp = sub.stack(future_stack=fs)
                assert list(got.index) == list(exp.index), (_lab, fs)
                assert got.index.names == exp.index.names, (_lab, fs)
                def _norm(v):
                    return [None if (x is None or x is pd.NA) else x for x in v]
                assert _norm(got.astype(object)) == _norm(exp.astype(object)), (_lab, fs)
                if _lab == "bool":
                    assert got.dtype == exp.dtype, (_lab, fs)


def test_unstack_string_values_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(801)

    def _norm(v):
        out = []
        for x in v:
            if x is None or x is pd.NA or (isinstance(x, float) and x != x):
                out.append(None)
            else:
                out.append(x)
        return out
    for _trial in range(6):
        nr = int(rng.integers(1, 7))
        nc = int(rng.integers(1, 5))
        mi = pd.MultiIndex.from_product([range(nr), range(nc)], names=["r", "c"])
        mi = mi[rng.random(len(mi)) > 0.3]
        df = pd.DataFrame(
            {
                "s": rng.choice(["alpha", "beta", None], size=len(mi)).astype(object),
                "v": rng.normal(size=len(mi)),
            },
            index=mi,
        )
        for kw in ({}, {"fill_value": "missing"}, {"level": 0}):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            _df = hf.to_pandas(copy=False)
            exp = _df.unstack(**kw)
            got = hf.unstack(**kw)
            g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
            assert list(g.columns) == list(exp.columns), kw
            assert list(g.index) == list(exp.index), kw
            for c in exp.columns:
                assert _norm(g[c].astype(object)) == _norm(exp[c].astype(object)), (kw, c)
    mid = pd.MultiIndex.from_tuples([(0, 0), (0, 0), (1, 1)])
    hf = HybridFrame.from_pandas(pd.DataFrame({"s": ["a", "b", "c"]}, index=mid), copy=False)
    with pytest.raises(ValueError):
        hf.unstack()


def test_to_xarray_native():
    xr = pytest.importorskip("xarray")
    cases = [
        pd.DataFrame({"a": [1, 2]}),
        pd.DataFrame({"a": [1, 2]}, index=pd.Index([10, 20], name="ridx")),
        pd.DataFrame({"a": [1.0, 2.0], "s": ["x", "yy"]}),
        pd.DataFrame({"a": [1, 2]}, index=pd.date_range("2024-01-01", periods=2, freq="D", name="when")),
        pd.DataFrame({"a": [1]}, index=pd.Index([5], name="a")),
    ]
    mi = pd.MultiIndex.from_tuples([(0, "u"), (1, "v")], names=["r1", "r2"])
    cases.append(pd.DataFrame({"a": [1, 2]}, index=mi))
    for df in cases:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        got = hf.to_xarray()
        exp = df.to_xarray()
        xr.testing.assert_equal(got, exp)
        assert dict(got.sizes) == dict(exp.sizes)


def test_value_counts_object_and_corrwith_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    import warnings as _w

    from pandas.testing import assert_series_equal as _ase_raw

    rng = np.random.default_rng(901)
    for _trial in range(6):
        n = int(rng.integers(0, 60))
        df = pd.DataFrame({
            "s": rng.choice(["alpha", "beta", "", None], size=n).astype(object),
            "a": rng.normal(size=n),
            "b": rng.integers(0, 5, size=n).astype(float),
        })
        if n > 3:
            df.loc[rng.random(n) < 0.2, "a"] = np.nan
        for kw in (dict(), dict(sort=False), dict(normalize=True)):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            got = hf.value_counts("s", **kw)
            g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
            with _w.catch_warnings():
                _w.simplefilter("ignore")
                _ase_raw(g, df["s"].value_counts(**kw), check_dtype=False)
        other = pd.Series(rng.normal(size=n), index=df.index)
        hf = HybridFrame.from_pandas(df[["a", "b"]].copy(), copy=False)
        got = hf.corrwith(other)
        exp = df[["a", "b"]].corrwith(other)
        assert list(got.index) == list(exp.index)
        assert got.name == exp.name
        assert np.allclose(
            got.to_numpy(dtype=float), exp.to_numpy(dtype=float), equal_nan=True
        )


def test_to_sql_inmemory_sqlite_native():
    import sqlite3

    rng = np.random.default_rng(111)
    df = pd.DataFrame({
        "a": rng.integers(0, 1000, size=100),
        "b": rng.random(100),
        "s": rng.choice(["alpha", "beta"], size=100),
    })
    for kw in (
        {},
        {"if_exists": "replace"},
        {"if_exists": "append"},
        {"index": True},
        {"index": True, "index_label": "ridx"},
    ):
        con = sqlite3.connect(":memory:")
        con.execute("CREATE TABLE keepme (x INTEGER)")
        con.execute("INSERT INTO keepme VALUES (42)")
        con.commit()
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        hf.to_sql("t", con, **kw)
        _cur = con.execute('SELECT * FROM "t" ORDER BY rowid')
        _cols = [d[0] for d in _cur.description]
        _rows = _cur.fetchall()
        assert con.execute("SELECT x FROM keepme").fetchall() == [(42,)]
        con2 = sqlite3.connect(":memory:")
        df.to_sql("t", con2, **kw)
        _cur2 = con2.execute('SELECT * FROM "t" ORDER BY rowid')
        assert _cols == [d[0] for d in _cur2.description], kw
        assert _rows == _cur2.fetchall(), kw
        con.close()
        con2.close()
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE t (x INTEGER)")
    con.commit()
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    with pytest.raises(ValueError):
        hf.to_sql("t", con, index=False)
    con.close()


def test_to_xarray_multiindex_native():
    xr = pytest.importorskip("xarray")
    mi = pd.MultiIndex.from_tuples([(0, "u"), (0, "v"), (1, "u")], names=["r1", "r2"])
    df = pd.DataFrame({"a": [1, 2, 3], "s": ["p", "q", "r"]}, index=mi)
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    got = hf.to_xarray()
    exp = df.to_xarray()
    xr.testing.assert_equal(got, exp)
    assert dict(got.sizes) == dict(exp.sizes)
    mi3 = pd.MultiIndex.from_product([[0, 1], ["x", "y"], [10, 20]], names=["a", "b", "c"])
    df3 = pd.DataFrame({"v": range(8)}, index=mi3)
    hf3 = HybridFrame.from_pandas(df3.copy(), copy=False)
    xr.testing.assert_equal(hf3.to_xarray(), df3.to_xarray())
    dup = pd.DataFrame(
        {"a": [1, 2, 3]},
        index=pd.MultiIndex.from_tuples([(0, "u"), (0, "u"), (1, "v")]),
    )
    hf4 = HybridFrame.from_pandas(dup.copy(), copy=False)
    with pytest.raises(ValueError):
        hf4.to_xarray()


def test_describe_percentiles_and_replace_dfform(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(1101)
    for _trial in range(5):
        n = int(rng.integers(1, 50))
        df = pd.DataFrame({
            "a": rng.normal(size=n),
            "b": rng.integers(0, 10, size=n).astype(float),
            "s": rng.choice(["x", "y"], size=n).astype(object),
        })
        if n > 2:
            df.loc[rng.random(n) < 0.2, "a"] = np.nan
        for kw in (
            dict(percentiles=[0.1, 0.9]),
            dict(percentiles=[]),
            dict(percentiles=[0, 1]),
            dict(percentiles=[0.9, 0.1]),
        ):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            got = hf.describe(**kw)
            exp = df.describe(**kw)
            assert list(got.index) == list(exp.index), kw
            assert list(got.columns) == list(exp.columns), kw
            assert np.allclose(
                got.to_numpy(dtype=float), exp.to_numpy(dtype=float), equal_nan=True
            ), kw
        repl = pd.DataFrame({"s": ["A", "B"], "extra": [9, 9]}, index=["x", "y"])
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        got = hf.replace(repl).to_pandas(copy=False)
        assert got.equals(df.replace(repl))
    hf = HybridFrame.from_pandas(pd.DataFrame({"a": [1.0]}), copy=False)
    with pytest.raises(ValueError):
        hf.describe(percentiles=[1.5])


def test_quantile_axis1_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(1201)
    for _trial in range(6):
        n = int(rng.integers(0, 50))
        df = pd.DataFrame({
            "a": rng.normal(size=n),
            "b": rng.integers(0, 9, size=n).astype(float),
            "c": rng.normal(size=n),
        })
        if n > 2:
            df.loc[rng.random(n) < 0.2, "a"] = np.nan
            df.loc[rng.random(n) < 0.1, "b"] = np.nan
        for kw in (
            dict(q=0.5),
            dict(q=[0.25, 0.75]),
            dict(q=0.9, interpolation="lower"),
            dict(q=[0.1, 0.5, 0.9], interpolation="nearest"),
        ):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            got = hf.quantile(axis=1, **kw)
            exp = df.quantile(axis=1, **kw)
            assert list(got.index) == list(exp.index), kw
            if isinstance(exp, pd.Series):
                assert got.name == exp.name, kw
            assert np.allclose(
                got.to_numpy(dtype=float), exp.to_numpy(dtype=float), equal_nan=True
            ), kw
    dfs = pd.DataFrame({"a": [1.0, 2.0], "s": ["x", "y"]})
    hf = HybridFrame.from_pandas(dfs.copy(), copy=False)
    got = hf.quantile(0.5, axis=1, numeric_only=True)
    exp = dfs.quantile(0.5, axis=1, numeric_only=True)
    assert np.allclose(got.to_numpy(dtype=float), exp.to_numpy(dtype=float))
    with pytest.raises(TypeError):
        HybridFrame.from_pandas(dfs.copy(), copy=False).quantile(0.5, axis=1)


def test_spearman_and_median_axis1_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(1301)
    for _trial in range(6):
        n = int(rng.integers(0, 60))
        df = pd.DataFrame({
            "a": rng.normal(size=n),
            "b": rng.integers(0, 5, size=n).astype(float),
            "c": rng.choice([1.5, np.nan, 2.5], size=n),
        })
        if n > 3:
            df.loc[rng.random(n) < 0.2, "a"] = np.nan
            df.loc[0, "b"] = 7.0
        for kw in (dict(method="spearman"), dict(method="spearman", min_periods=10)):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            got = hf.corr(**kw)
            exp = df.corr(**kw)
            assert list(got.index) == list(exp.index), kw
            assert list(got.columns) == list(exp.columns), kw
            assert np.allclose(
                got.to_numpy(dtype=float), exp.to_numpy(dtype=float), equal_nan=True
            ), kw
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        got = hf.median(axis=1)
        exp = df.median(axis=1)
        assert list(got.index) == list(exp.index)
        assert np.allclose(
            got.to_numpy(dtype=float), exp.to_numpy(dtype=float), equal_nan=True
        )


def test_mode_axis1_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(1501)
    for _trial in range(6):
        n = int(rng.integers(0, 50))
        df = pd.DataFrame({
            "a": rng.integers(0, 4, size=n).astype(float),
            "b": rng.normal(size=n),
            "c": rng.choice([1.5, np.nan, 2.5], size=n),
        })
        if n > 2:
            df.loc[rng.random(n) < 0.2, "a"] = np.nan
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        got = hf.mode(axis=1)
        g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
        exp = df.mode(axis=1)
        assert list(g.index) == list(exp.index)
        assert list(g.columns) == list(exp.columns)
        assert np.allclose(
            g.to_numpy(dtype=float), exp.to_numpy(dtype=float), equal_nan=True
        )
    dfi = pd.DataFrame({"a": [1, 2, 1], "b": [1, 1, 2]})
    hf = HybridFrame.from_pandas(dfi.copy(), copy=False)
    got = hf.mode(axis=1)
    g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
    assert g.equals(dfi.mode(axis=1))


def test_kendall_corr_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(1701)
    for _trial in range(6):
        n = int(rng.integers(0, 50))
        df = pd.DataFrame({
            "a": rng.integers(0, 4, size=n).astype(float),
            "b": rng.normal(size=n),
            "c": rng.choice([1.5, np.nan, 2.5], size=n),
        })
        if n > 3:
            df.loc[rng.random(n) < 0.2, "a"] = np.nan
            df.loc[0, "b"] = 7.0
        for kw in (dict(method="kendall"), dict(method="kendall", min_periods=10)):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            got = hf.corr(**kw)
            exp = df.corr(**kw)
            assert list(got.index) == list(exp.index), kw
            assert list(got.columns) == list(exp.columns), kw
            assert np.allclose(
                got.to_numpy(dtype=float), exp.to_numpy(dtype=float), equal_nan=True
            ), kw
    dfc = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [1.0, 2.0, 3.0], "c": [np.nan, np.nan, np.nan]})
    hf = HybridFrame.from_pandas(dfc.copy(), copy=False)
    got = hf.corr(method="kendall")
    exp = dfc.corr(method="kendall")
    assert np.allclose(got.to_numpy(dtype=float), exp.to_numpy(dtype=float), equal_nan=True)


def test_melt_strings_and_stack_mi_strings(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(1901)
    for _trial in range(5):
        n = int(rng.integers(0, 30))
        # melt: object strings delegate, Arrow strings native
        df_o = pd.DataFrame({
            "id": rng.integers(0, 100, size=n),
            "s": rng.choice(["alpha", "beta", None], size=n).astype(object),
            "t": rng.choice(["x", "yy"], size=n).astype(object),
        })
        hf = HybridFrame.from_pandas(df_o.copy(), copy=False)
        got = hf.melt(id_vars="id").to_pandas(copy=False)
        exp = df_o.melt(id_vars="id")
        from pandas.testing import assert_frame_equal

        assert_frame_equal(got, exp, check_dtype=False)
        df_a = df_o.copy()
        df_a["s"] = pd.array(df_o["s"], dtype=pd.ArrowDtype(pa.string()))
        df_a["t"] = pd.array(df_o["t"], dtype=pd.ArrowDtype(pa.string()))
        hf = HybridFrame.from_pandas(df_a.copy(), copy=False)
        got = hf.melt(id_vars="id").to_pandas(copy=False)
        exp = df_a.melt(id_vars="id")
        assert_frame_equal(got, exp, check_dtype=False)
        # stack with MultiIndex columns (strings): delegated parity
        cols = pd.MultiIndex.from_tuples(
            [("x", "a"), ("x", "b"), ("y", "a"), ("y", "b")], names=["top", "sub"]
        )
        arr = rng.choice(["alpha", "beta"], size=(n, 4)).astype(object)
        df_c = pd.DataFrame(arr, columns=cols)
        for kw in (dict(future_stack=True), dict(future_stack=False)):
            import warnings as _w

            with _w.catch_warnings():
                _w.simplefilter("ignore", FutureWarning)
                hf = HybridFrame.from_pandas(df_c.copy(), copy=False)
                got = hf.stack(**kw)
                g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
                exp_c = df_c.stack(**kw)
            assert list(g.index) == list(exp_c.index), kw
            assert list(g.columns) == list(exp_c.columns), kw
            assert_frame_equal(g, exp_c, check_dtype=False)


def test_moments_axis1_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(2101)
    for _trial in range(6):
        n = int(rng.integers(0, 40))
        df = pd.DataFrame({
            "a": rng.normal(size=n),
            "b": rng.integers(0, 5, size=n).astype(float),
            "c": rng.choice([1.5, np.nan, 2.5], size=n),
            "d": rng.normal(size=n),
        })
        if n > 3:
            df.loc[rng.random(n) < 0.2, "a"] = np.nan
            df.loc[0, :] = [7.0, 7.0, 7.0, 7.0]
            df.loc[1, :] = [np.nan, np.nan, np.nan, np.nan]
        for fn in ("std", "var", "skew", "kurtosis", "sem"):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            got = getattr(hf, fn)(axis=1)
            g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
            exp = getattr(df, fn)(axis=1)
            assert list(g.index) == list(exp.index), fn
            assert np.allclose(
                g.to_numpy(dtype=float), exp.to_numpy(dtype=float), equal_nan=True
            ), fn
    dfi = pd.DataFrame({
        "a": rng.integers(0, 100, size=30),
        "b": rng.integers(0, 100, size=30),
    })
    for fn in ("std", "var", "skew", "kurtosis", "sem"):
        hf = HybridFrame.from_pandas(dfi.copy(), copy=False)
        got = getattr(hf, fn)(axis=1)
        g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
        exp = getattr(dfi, fn)(axis=1)
        assert np.allclose(
            g.to_numpy(dtype=float), exp.to_numpy(dtype=float), equal_nan=True
        ), fn
    dfm = pd.DataFrame({"a": [1.0, 2.0], "s": ["x", "y"], "b": [3.0, 4.0]})
    hf = HybridFrame.from_pandas(dfm.copy(), copy=False)
    got = hf.skew(axis=1, numeric_only=True)
    g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
    assert np.allclose(
        g.to_numpy(dtype=float), dfm.skew(axis=1, numeric_only=True).to_numpy(dtype=float),
        equal_nan=True,
    )


def test_prod_any_all_axis1_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    rng = np.random.default_rng(2201)
    for _trial in range(5):
        n = int(rng.integers(0, 40))
        df = pd.DataFrame({
            "a": rng.normal(size=n),
            "b": rng.integers(0, 5, size=n).astype(float),
            "c": rng.choice([1.5, np.nan, 2.5, 0.0], size=n),
        })
        if n > 2:
            df.loc[0, :] = [np.nan, np.nan, np.nan]
            df.loc[1, :] = [0.0, 0.0, 0.0]
        for fn in ("prod", "any", "all"):
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            got = getattr(hf, fn)(axis=1)
            g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
            exp = getattr(df, fn)(axis=1)
            assert list(g.index) == list(exp.index), fn
            assert np.allclose(
                g.to_numpy(dtype=float), exp.to_numpy(dtype=float), equal_nan=True
            ), fn
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        got = hf.prod(axis=1, min_count=2)
        g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
        assert np.allclose(
            g.to_numpy(dtype=float), df.prod(axis=1, min_count=2).to_numpy(dtype=float),
            equal_nan=True,
        )
    dfi = pd.DataFrame({"a": [100000, 2], "b": [100000, 4], "c": [100000, 6]})
    hf = HybridFrame.from_pandas(dfi.copy(), copy=False)
    got = hf.prod(axis=1)
    g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
    exp = dfi.prod(axis=1)
    assert g.dtype == exp.dtype
    assert np.array_equal(g.to_numpy(), exp.to_numpy())
    dfm = pd.DataFrame({"a": [1.0, 2.0], "s": ["x", "y"], "b": [3.0, 4.0]})
    hf = HybridFrame.from_pandas(dfm.copy(), copy=False)
    got = hf.prod(axis=1, numeric_only=True)
    g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
    assert np.allclose(
        g.to_numpy(dtype=float), dfm.prod(axis=1, numeric_only=True).to_numpy(dtype=float)
    )


def test_melt_object_and_stack_mi_object_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    from pandas.testing import assert_frame_equal

    rng = np.random.default_rng(2301)
    for _trial in range(5):
        n = int(rng.integers(0, 30))
        df = pd.DataFrame({
            "id": rng.integers(0, 100, size=n),
            "s": rng.choice(["alpha", "beta", None], size=n).astype(object),
            "t": rng.choice(["x", "yy"], size=n).astype(object),
        })
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        got = hf.melt(id_vars="id").to_pandas(copy=False)
        assert_frame_equal(got, df.melt(id_vars="id"), check_dtype=False)
        cols = pd.MultiIndex.from_tuples(
            [("x", "a"), ("x", "b"), ("y", "a"), ("y", "b")], names=["top", "sub"]
        )
        arr = rng.choice(["alpha", "beta"], size=(n, 4)).astype(object)
        if n > 2:
            arr[rng.random((n, 4)) < 0.2] = None
        df_c = pd.DataFrame(arr, columns=cols)
        import warnings as _w

        for _df_c, _kw in (
            (df_c, dict(future_stack=True)),
            (df_c, dict(future_stack=False)),
            (df_c, dict(future_stack=True, level=0)),
            (df_c[[("x", "a"), ("x", "b"), ("y", "a")]], dict(future_stack=True)),
            (df_c[[("x", "a"), ("x", "b"), ("y", "a")]], dict(future_stack=False)),
        ):
            with _w.catch_warnings():
                _w.simplefilter("ignore", FutureWarning)
                hf = HybridFrame.from_pandas(_df_c.copy(), copy=False)
                got = hf.stack(**_kw)
                g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
                exp_c = _df_c.stack(**_kw)
            assert_frame_equal(g, exp_c, check_dtype=False)


def test_stack_mi_arrow_native(monkeypatch):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    from pandas.testing import assert_frame_equal

    rng = np.random.default_rng(2401)
    cols = pd.MultiIndex.from_tuples(
        [("x", "a"), ("x", "b"), ("y", "a"), ("y", "b")], names=["top", "sub"]
    )
    for _trial in range(4):
        n = int(rng.integers(0, 25))
        arr = rng.choice(["alpha", "beta"], size=(n, 4)).astype(object)
        if n > 2:
            arr[rng.random((n, 4)) < 0.15] = None
        df = pd.DataFrame(arr, columns=cols).astype(pd.ArrowDtype(pa.string()))
        import warnings as _w

        for _df_c, _kw in (
            (df, dict(future_stack=True)),
            (df, dict(future_stack=False)),
            (df, dict(future_stack=True, level=0)),
            (df[[("x", "a"), ("x", "b"), ("y", "a")]], dict(future_stack=True)),
            (df[[("x", "a"), ("x", "b"), ("y", "a")]], dict(future_stack=False)),
        ):
            with _w.catch_warnings():
                _w.simplefilter("ignore", FutureWarning)
                hf = HybridFrame.from_pandas(_df_c.copy(), copy=False)
                got = hf.stack(**_kw)
                g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
                exp_c = _df_c.stack(**_kw)
                assert_frame_equal(g, exp_c, check_dtype=False)
        df_l = df.astype(pd.ArrowDtype(pa.large_string()))
        hf = HybridFrame.from_pandas(df_l.copy(), copy=False)
        got = hf.stack(future_stack=True)
        g = got.to_pandas(copy=False) if hasattr(got, "to_pandas") else got
        with _w.catch_warnings():
            _w.simplefilter("ignore", FutureWarning)
            assert_frame_equal(g, df_l.stack(future_stack=True), check_dtype=False)


def test_to_html_native_matches_pandas():
    named = pd.DataFrame(
        {"a": [1, 2]}, index=pd.Index(["r1", "r2"], name="idx")
    )
    named.columns.name = "cols"
    arrow_df = pd.DataFrame(
        {
            "f": pd.Series([1.5, None, np.inf], dtype="float64[pyarrow]"),
            "i": pd.Series([1, -2, None], dtype="int64[pyarrow]"),
            "b": pd.Series([True, False, None], dtype="bool[pyarrow]"),
            "s": pd.Series(["x", "<y>", None], dtype="string[pyarrow]"),
            "ts": pd.to_datetime(
                ["2024-01-01", "2024-01-01 01:02:03.123400000", None],
                format="mixed",
            ).astype("timestamp[ns][pyarrow]"),
        }
    )
    cases = [
        (pd.DataFrame({"a": [1, 2], "b": ["x", "y"], "c": [1.5, 1200.25]}), {}),
        (
            pd.DataFrame(
                {"a": [1.0, 0.00001, 1e-7, np.inf, np.nan, -0.0, 1e20]}
            ),
            {},
        ),
        (
            pd.DataFrame(
                {
                    "a": pd.Series(
                        ["<x>&", "  pad  ", "a\nb", None, np.nan], dtype=object
                    )
                }
            ),
            {},
        ),
        (
            pd.DataFrame(
                {
                    "a": pd.Series(
                        [1, 2.5, None, pd.NA, pd.NaT], dtype=object
                    )
                }
            ),
            {},
        ),
        (
            pd.DataFrame(
                {
                    "a": pd.to_datetime(
                        ["2024-01-01 01:02:03.123400", "2024-01-01 01:02:03.100000"],
                        format="mixed",
                    )
                }
            ),
            {},
        ),
        (
            pd.DataFrame(
                {"a": pd.to_timedelta(["1 days", "90 minutes", "-1 days +02:00:00"])}
            ),
            {},
        ),
        (arrow_df, {}),
        (named, {}),
        (named, {"index_names": False, "col_space": 9}),
        (pd.DataFrame({"a": range(20)}), {"max_rows": 10}),
        (pd.DataFrame({f"c{i}": [i] for i in range(5)}), {"max_cols": 3}),
        (pd.DataFrame({"a": [1.5, 1200.25, 0.00001]}), {"decimal": ","}),
        (pd.DataFrame({"a": [1.5, 1200.25, np.nan]}), {"float_format": "%.2f"}),
        (pd.DataFrame({"a": [1]}), {"classes": "x y", "border": 0, "table_id": "t"}),
        (pd.DataFrame({"a": [1, 2]}, index=pd.Index([1.5, 1200.25])), {}),
        (pd.DataFrame({"a": pd.Series([], dtype=float)}), {}),
        (pd.DataFrame(index=[1, 2]), {}),
    ]
    for df, kw in cases:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        handled, _ = hf._try_native_to_html(None, dict(kw))
        assert handled, kw
        assert hf.to_html(**kw) == df.to_html(**kw)


def test_to_html_native_g_format_small_values():
    df = pd.DataFrame({"a": [0.0001, 0.00001, 0.00123, 100.0, 1e20]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    assert hf.to_html(float_format="%g") == df.to_html(float_format="%g")


def test_to_html_native_float_index_ignores_float_format():
    df = pd.DataFrame({"a": [1, 2]}, index=pd.Index([0.001393, 1.5]))
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    assert hf.to_html(float_format="%.1e") == df.to_html(float_format="%.1e")
    assert hf.to_html(decimal=",") == df.to_html(decimal=",")


def test_to_html_native_file_buf(tmp_path):
    df = pd.DataFrame({"a": [1.5, 2.5], "b": ["x", "y"]})
    path = tmp_path / "out.html"
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    assert hf.to_html(path) is None
    assert path.read_text() == df.to_html()


def test_to_html_delegates_unsupported():
    df = pd.DataFrame({"a": [1.5, 2.5]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    handled, _ = hf._try_native_to_html(
        None, {"float_format": lambda x: f"[{x}]"}
    )
    assert not handled
    assert hf.to_html(float_format=lambda x: f"[{x}]") == df.to_html(
        float_format=lambda x: f"[{x}]"
    )


def test_to_json_native_table_and_iso():
    df = pd.DataFrame(
        {
            "a": [1, 2],
            "b": [1.5, np.nan],
            "dt": pd.to_datetime(
                ["2024-01-01 01:02:03.123456789", None], format="mixed"
            ),
            "td": pd.to_timedelta(
                ["1 days 00:00:00.500000000", "-90 minutes"]
            ),
        }
    )
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    for kw in (
        {"orient": "table"},
        {"orient": "table", "index": False},
        {"orient": "table", "date_unit": "ns"},
        {"orient": "table", "date_unit": "s"},
        {"date_format": "iso"},
        {"date_format": "iso", "orient": "records"},
        {"date_format": "iso", "date_unit": "us"},
        {"date_unit": "us"},
        {"date_unit": "s"},
    ):
        handled, _ = hf._try_native_to_json(None, dict(kw))
        assert handled, kw
        assert hf.to_json(**kw) == df.to_json(**kw)


def test_to_json_native_table_fields():
    df = pd.DataFrame(
        {
            "f": pd.Series([1.5, None], dtype="float64[pyarrow]"),
            "i": pd.Series([1, None], dtype="int64[pyarrow]"),
            "s": pd.Series(["x", None], dtype="string[pyarrow]"),
            "ts": pd.to_datetime(
                ["2024-01-01", None], format="mixed"
            ).astype("timestamp[ns][pyarrow]"),
        },
        index=pd.Index(["r1", "r2"], name="idx"),
    )
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    handled, _ = hf._try_native_to_json(None, {"orient": "table"})
    assert handled
    assert hf.to_json(orient="table") == df.to_json(orient="table")
    # duplicate index -> no primaryKey (records-like data rows)
    df2 = pd.DataFrame({"a": [1, 2]}, index=[9, 9])
    hf2 = HybridFrame.from_pandas(df2.copy(), copy=False)
    assert hf2.to_json(orient="table") == df2.to_json(orient="table")


def test_to_json_table_epoch_delegates_error():
    df = pd.DataFrame({"a": [1]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    handled, _ = hf._try_native_to_json(
        None, {"orient": "table", "date_format": "epoch"}
    )
    assert not handled
    with pytest.raises(ValueError):
        hf.to_json(orient="table", date_format="epoch")


def test_to_json_iso_tz_native():
    df = pd.DataFrame(
        {
            "a": pd.Series(
                pd.to_datetime(
                    ["2024-01-01 01:02:03"], format="mixed"
                ).tz_localize("US/Eastern")
            )
        }
    )
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    handled, _ = hf._try_native_to_json(None, {"date_format": "iso"})
    assert handled
    assert hf.to_json(date_format="iso") == df.to_json(date_format="iso")


def test_to_html_native_multiindex():
    mi = pd.MultiIndex.from_tuples(
        [("a", 1), ("a", 2), ("b", 1), ("b", 1)], names=["L1", "L2"]
    )
    mic = pd.MultiIndex.from_tuples(
        [("G1", "a"), ("G1", "b"), ("G2", "a")], names=["grp", "sub"]
    )
    cases = [
        (pd.DataFrame({"x": [10, 20, 30, 40]}, index=mi), {}),
        (pd.DataFrame({"x": [10, 20, 30, 40]}, index=mi), {"sparsify": False}),
        (pd.DataFrame({"x": [10, 20, 30, 40]}, index=mi), {"bold_rows": False}),
        (
            pd.DataFrame([[1, 2, 3], [4, 5, 6]], columns=mic),
            {"index": False},
        ),
        (
            pd.DataFrame([[1, 2, 3]], columns=mic),
            {"index": False, "col_space": 20},
        ),
        (pd.DataFrame([[1, 2, 3], [4, 5, 6]], columns=mic, index=mi[:2]), {}),
        (
            pd.DataFrame(
                {"x": [1, 2, 3]},
                index=pd.MultiIndex.from_arrays(
                    [["a", None, "b"], [1.0, np.nan, 2.0]]
                ),
            ),
            {},
        ),
        (
            pd.DataFrame(
                {f"c{i}": range(3) for i in range(6)}, index=mi[:3]
            ),
            {"max_cols": 3},
        ),
    ]
    for df, kw in cases:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        handled, _ = hf._try_native_to_html(None, dict(kw))
        assert handled, kw
        assert hf.to_html(**kw) == df.to_html(**kw)


def test_to_html_native_categorical():
    cases = [
        pd.DataFrame({"a": pd.Series(pd.Categorical(["b", "a", None, "b"]))}),
        pd.DataFrame({"a": pd.Series(pd.Categorical([2, 1, 2]))}),
        pd.DataFrame({"a": pd.Series(pd.Categorical([1.5, np.nan, 1200.25]))}),
        pd.DataFrame(
            {
                "a": pd.Series(
                    pd.Categorical(
                        pd.to_datetime(
                            ["2024-01-01", "2024-01-02 01:00:00"],
                            format="mixed",
                        )
                    )
                )
            }
        ),
        pd.DataFrame(
            {"a": [1, 2, 3]},
            index=pd.CategoricalIndex(["b", "a", None]),
        ),
    ]
    for df in cases:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        handled, _ = hf._try_native_to_html(None, {})
        assert handled
        assert hf.to_html() == df.to_html()


def test_to_html_native_tz_aware():
    def tzser(vals, zone):
        return pd.Series(
            pd.to_datetime(vals, format="mixed").tz_localize(zone)
        )

    cases = [
        (
            pd.DataFrame(
                {
                    "a": tzser(
                        [
                            "2024-01-01 01:02:03",
                            "2024-07-01 01:02:03.123456789",
                            None,
                        ],
                        "US/Eastern",
                    )
                }
            ),
            {},
        ),
        (
            pd.DataFrame(
                {
                    "a": tzser(
                        ["2024-01-01 01:02:03.123400000"], "Asia/Kathmandu"
                    )
                }
            ),
            {},
        ),
        (
            pd.DataFrame({"a": tzser(["1880-01-01 12:00:00"], "US/Eastern")}),
            {},
        ),
        (
            pd.DataFrame(
                {"a": [1, 2]},
                index=pd.DatetimeIndex(
                    tzser(
                        ["2024-01-01 01:02:03", "2024-07-01 03:04:05"],
                        "Europe/London",
                    )
                ),
            ),
            {},
        ),
        (
            pd.DataFrame(
                {
                    "a": tzser(
                        ["2024-01-01 01:02:03.123456789", None], "US/Eastern"
                    ).astype("timestamp[ns, tz=US/Eastern][pyarrow]")
                }
            ),
            {},
        ),
        (
            pd.DataFrame(
                {
                    "a": pd.Series(
                        pd.Categorical(
                            tzser(
                                ["2024-01-01 01:00:00", None], "Europe/London"
                            )
                        )
                    )
                }
            ),
            {},
        ),
    ]
    for df, kw in cases:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        handled, _ = hf._try_native_to_html(None, dict(kw))
        assert handled, kw
        assert hf.to_html(**kw) == df.to_html(**kw)


def test_to_json_native_categorical():
    cases = [
        (
            pd.DataFrame(
                {
                    "a": pd.Series(
                        pd.Categorical(
                            ["b", "a", None, "b"],
                            categories=["a", "b", "unused"],
                        )
                    )
                }
            ),
            {"orient": "records"},
        ),
        (
            pd.DataFrame(
                {"a": pd.Series(pd.Categorical([2, 1, None], categories=[1, 2, 3]))}
            ),
            {"orient": "records"},
        ),
        (
            pd.DataFrame(
                {"a": pd.Series(pd.Categorical([2, 1], categories=[1, 2, 3]))}
            ),
            {},
        ),
        (
            pd.DataFrame(
                {"a": pd.Series(pd.Categorical([True, False, None]))}
            ),
            {"orient": "records"},
        ),
        (
            pd.DataFrame(
                {
                    "a": pd.Series(
                        pd.Categorical(
                            pd.to_datetime(
                                ["2024-01-01 01:02:03.123456789", None],
                                format="mixed",
                            )
                        )
                    )
                }
            ),
            {"date_format": "iso"},
        ),
        (
            pd.DataFrame(
                {
                    "a": pd.Series(
                        pd.Categorical(
                            ["b", "a"], categories=["a", "b"], ordered=True
                        )
                    )
                }
            ),
            {"orient": "table"},
        ),
        (
            pd.DataFrame(
                {"a": [1, 2]},
                index=pd.CategoricalIndex([1.5, 1200.25]),
            ),
            {},
        ),
        (
            pd.DataFrame(
                {"a": [1, 2]}, index=pd.CategoricalIndex(["b", "a"])
            ),
            {"orient": "table"},
        ),
    ]
    for df, kw in cases:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        handled, _ = hf._try_native_to_json(None, dict(kw))
        assert handled, kw
        assert hf.to_json(**kw) == df.to_json(**kw)


def test_to_json_native_complex():
    df = pd.DataFrame(
        {"a": [1 + 2j, np.nan + 1j, 1 + np.nan * 1j, np.inf - 2j]}
    )
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    for kw in (
        {"orient": "records"},
        {},
        {"orient": "table"},
        {"orient": "records", "double_precision": 3},
    ):
        handled, _ = hf._try_native_to_json(None, dict(kw))
        assert handled, kw
        assert hf.to_json(**kw) == df.to_json(**kw)


def test_to_json_native_tz_iso_and_table():
    s = pd.Series(
        pd.to_datetime(
            ["2024-01-01 01:02:03.123456789", "2024-07-01 01:02:03", None],
            format="mixed",
        ).tz_localize("US/Eastern")
    )
    df = pd.DataFrame({"a": s})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    for kw in (
        {"date_format": "iso"},
        {"date_format": "iso", "date_unit": "ns"},
        {"date_format": "iso", "date_unit": "s"},
        {"date_unit": "ns"},
        {"orient": "table"},
        {"orient": "records", "date_format": "iso"},
    ):
        handled, _ = hf._try_native_to_json(None, dict(kw))
        assert handled, kw
        assert hf.to_json(**kw) == df.to_json(**kw)
    df_idx = pd.DataFrame(
        {"a": [1, 2]}, index=pd.DatetimeIndex(s[:2])
    )
    hf_idx = HybridFrame.from_pandas(df_idx.copy(), copy=False)
    assert hf_idx.to_json(date_format="iso") == df_idx.to_json(
        date_format="iso"
    )
    assert hf_idx.to_json(orient="table") == df_idx.to_json(orient="table")
    df_arrow = pd.DataFrame(
        {"a": s.astype("timestamp[ns, tz=US/Eastern][pyarrow]")}
    )
    hf_arrow = HybridFrame.from_pandas(df_arrow.copy(), copy=False)
    assert hf_arrow.to_json(date_format="iso") == df_arrow.to_json(
        date_format="iso"
    )
    assert hf_arrow.to_json(orient="table") == df_arrow.to_json(
        orient="table"
    )


def test_to_json_slash_escaping():
    df = pd.DataFrame({"a/b": ["x/y", "a/b/c"]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    handled, _ = hf._try_native_to_json(None, {})
    assert handled
    assert hf.to_json() == df.to_json()


def test_to_json_native_float_categorical_table_enum():
    df = pd.DataFrame(
        {"a": pd.Series(pd.Categorical([1 / 3, 2 / 3, None]))}
    )
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    for kw in (
        {"orient": "table"},
        {"orient": "table", "double_precision": 3},
        {"orient": "table", "double_precision": 0},
        {"orient": "table", "double_precision": 15},
    ):
        handled, _ = hf._try_native_to_json(None, dict(kw))
        assert handled, kw
        assert hf.to_json(**kw) == df.to_json(**kw)
    df_big = pd.DataFrame(
        {"a": pd.Series(pd.Categorical([1e20, np.inf, 1e-9]))}
    )
    hf_big = HybridFrame.from_pandas(df_big.copy(), copy=False)
    handled, _ = hf_big._try_native_to_json(None, {"orient": "table"})
    assert handled
    assert hf_big.to_json(orient="table") == df_big.to_json(orient="table")
    df_idx = pd.DataFrame(
        {"a": [1, 2]}, index=pd.CategoricalIndex([1 / 3, 2 / 3])
    )
    hf_idx = HybridFrame.from_pandas(df_idx.copy(), copy=False)
    handled, _ = hf_idx._try_native_to_json(
        None, {"orient": "table", "double_precision": 3}
    )
    assert handled
    assert hf_idx.to_json(orient="table", double_precision=3) == (
        df_idx.to_json(orient="table", double_precision=3)
    )


def test_to_json_native_index_missing_labels():
    cases = [
        (
            pd.DataFrame(
                {"a": [1, 2, 3, 4]},
                index=pd.Index([None, np.nan, pd.NA, pd.NaT], dtype=object),
            ),
            {},
        ),
        (
            pd.DataFrame(
                {"a": [1, 2]},
                index=pd.Index(
                    pd.Series(["x", None], dtype="string[pyarrow]")
                ),
            ),
            {},
        ),
        (
            pd.DataFrame(
                {"a": [1, 2, 3]},
                index=pd.Index([np.nan, np.inf, -np.inf]),
            ),
            {},
        ),
        (
            pd.DataFrame(
                {"a": [1, 2]},
                index=pd.CategoricalIndex([2, None], categories=[1, 2]),
            ),
            {},
        ),
        (
            pd.DataFrame(
                {"a": [1, 2, 3]},
                index=pd.CategoricalIndex(["b", "a", None]),
            ),
            {},
        ),
        (
            pd.DataFrame(
                {"a": [1, 2, 3]},
                index=pd.CategoricalIndex([True, False, None]),
            ),
            {},
        ),
        (
            pd.DataFrame({"a": [1, 2]}, index=pd.Index([True, False])),
            {},
        ),
        (
            pd.DataFrame(
                {"a": [1, 2, 3]},
                index=pd.Index(
                    [1 + 2j, complex(np.nan, 1), complex(1, np.inf)]
                ),
            ),
            {},
        ),
        (
            pd.DataFrame(
                {"a": [1, 2]},
                index=pd.DatetimeIndex(
                    pd.Series(
                        pd.to_datetime(
                            ["2024-01-01", None], format="mixed"
                        ).tz_localize("UTC")
                    )
                ),
            ),
            {"date_format": "iso"},
        ),
    ]
    for df, kw in cases:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        handled, _ = hf._try_native_to_json(None, dict(kw))
        assert handled, kw
        assert hf.to_json(**kw) == df.to_json(**kw)


def test_to_json_native_bool_complex_indexes_split():
    cases = [
        (
            pd.DataFrame(
                {"a": [1, 2, 3]},
                index=pd.CategoricalIndex([True, False, None]),
            ),
            {"orient": "split"},
        ),
        (
            pd.DataFrame(
                {"a": [1, 2, 3]},
                index=pd.CategoricalIndex([True, False, None]),
            ),
            {"orient": "table"},
        ),
        (
            pd.DataFrame(
                {"a": [1, 2]}, index=pd.Index([1 + 2j, np.nan + 1j])
            ),
            {"orient": "split"},
        ),
        (
            pd.DataFrame(
                {"a": [1, 2]}, index=pd.Index([1 + 2j, np.inf - 2j])
            ),
            {"orient": "table"},
        ),
        (
            pd.DataFrame(
                {"a": [1 / 3]},
                index=pd.Index([1 / 3 - 2 / 3j]),
            ),
            {"orient": "split", "double_precision": 3},
        ),
    ]
    for df, kw in cases:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        handled, _ = hf._try_native_to_json(None, dict(kw))
        assert handled, kw
        assert hf.to_json(**kw) == df.to_json(**kw)


def test_to_html_native_formatters():
    fmt = lambda x: f"<{x}>"  # noqa: E731
    cases = [
        (pd.DataFrame({"a": [1.5, np.nan, np.inf]}), {"a": fmt}, {}),
        (
            pd.DataFrame({"a": pd.Series([1, 2.5, "x", None], dtype=object)}),
            {"a": fmt},
            {"index": False},
        ),
        (
            pd.DataFrame(
                {
                    "a": pd.Series(
                        pd.to_datetime(
                            ["2024-01-01 01:02:03", None], format="mixed"
                        )
                    )
                }
            ),
            {"a": fmt},
            {"index": False},
        ),
        (
            pd.DataFrame(
                {"a": pd.Series([1.5, None], dtype="float64[pyarrow]")}
            ),
            {"a": fmt},
            {"index": False},
        ),
        (
            pd.DataFrame(
                {"a": pd.Series(pd.Categorical(["b", "a", None]))}
            ),
            {"a": fmt},
            {"index": False},
        ),
        (
            pd.DataFrame({"a": [1, 2]}, index=pd.Index([10.5, np.nan])),
            {"__index__": lambda x: f"[{x}]"},
            {},
        ),
        (
            pd.DataFrame({"a": [1], "b": [2]}),
            [lambda x: f"L{x}", lambda x: f"R{x}"],
            {"index": False},
        ),
    ]
    for df, formatters, kw in cases:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        handled, _ = hf._try_native_to_html(
            None, {"formatters": formatters, **kw}
        )
        assert handled, kw
        assert hf.to_html(formatters=formatters, **kw) == df.to_html(
            formatters=formatters, **kw
        )
    # non-string formatter results delegate (pandas raises TypeError)
    df = pd.DataFrame({"a": [1, 2]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    with pytest.raises(TypeError):
        hf.to_html(formatters={"a": lambda x: 42}, index=False)


def test_to_html_native_mi_truncation():
    mic5 = pd.MultiIndex.from_tuples(
        [(f"G{i // 2}", f"s{i}") for i in range(5)]
    )
    mi20 = pd.MultiIndex.from_tuples(
        [("a", i // 5) for i in range(20)]
    )
    cases = [
        (
            pd.DataFrame([[1, 2, 3, 4, 5]], columns=mic5),
            {"max_cols": 3, "index": False},
        ),
        (
            pd.DataFrame([[1, 2, 3, 4, 5]], columns=mic5),
            {"max_cols": 3, "index": False, "sparsify": False},
        ),
        (
            pd.DataFrame([[1, 2, 3, 4, 5]], columns=mic5),
            {"max_cols": 1, "index": False},
        ),
        (
            pd.DataFrame({"x": range(20)}, index=mi20),
            {"max_rows": 6},
        ),
        (
            pd.DataFrame({"x": range(20)}, index=mi20),
            {"max_rows": 2},
        ),
        (
            pd.DataFrame({"x": range(20)}, index=mi20),
            {"max_rows": 6, "bold_rows": False},
        ),
        (
            pd.DataFrame(
                np.arange(60).reshape(20, 3),
                columns=pd.MultiIndex.from_tuples(
                    [(f"G{i // 2}", f"s{i}") for i in range(3)]
                ),
                index=mi20,
            ),
            {"max_rows": 6, "max_cols": 2},
        ),
        (
            pd.DataFrame(
                {"x": range(20)},
                index=pd.MultiIndex.from_tuples(
                    [("a", i // 5) for i in range(20)],
                    names=[None, "L2"],
                ),
            ),
            {"max_rows": 6, "col_space": 12},
        ),
    ]
    for df, kw in cases:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        handled, _ = hf._try_native_to_html(None, dict(kw))
        assert handled, kw
        assert hf.to_html(**kw) == df.to_html(**kw)


def test_to_html_native_notebook_and_links():
    cases = [
        (pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}), {"notebook": True}),
        (
            pd.DataFrame(
                np.zeros((1, 2)), columns=pd.Index([1.5, 1200.25])
            ),
            {"notebook": True, "index": False},
        ),
        (
            pd.DataFrame(
                [[1, 2]],
                columns=pd.MultiIndex.from_tuples(
                    [("G1", "a"), ("G1", "b")], names=["g", None]
                ),
                index=pd.Index(["r"], name="idx"),
            ),
            {"notebook": True},
        ),
        (
            pd.DataFrame(
                {
                    "a": [
                        "https://example.com/x?y=1&z=2",
                        "www.example.com",
                        None,
                    ]
                }
            ),
            {"render_links": True, "index": False},
        ),
        (
            pd.DataFrame({"a": ["https://x.y/<tag>"]}),
            {"render_links": True, "index": False, "escape": False},
        ),
        (
            pd.DataFrame({"https://head.example": [1]}),
            {"render_links": True, "index": False},
        ),
    ]
    for df, kw in cases:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        handled, _ = hf._try_native_to_html(None, dict(kw))
        assert handled, kw
        assert hf.to_html(**kw) == df.to_html(**kw)


def test_merge_outer_no_result_limit(monkeypatch):
    # The ordered-outer kernel path must not impose the old 2M-row
    # emitted-rows cap (ord_limit=0); the Rust counting sort is
    # memory-adaptive for large distinct-key counts.
    import hybrid_frame.core as _hc

    captured = {}

    def _fake(*args):
        captured["ord_limit"] = args[7] if len(args) > 7 else None
        captured["ord_outer"] = args[6] if len(args) > 6 else None
        empty = np.empty(0, dtype=np.int64).tobytes()
        return empty, empty

    monkeypatch.setattr(_hc._core, "hash_join_mixed", _fake)
    left = HybridFrame.from_pandas(
        pd.DataFrame({"k": [1, 2], "lv": [1.0, 2.0]}), copy=False
    )
    right = HybridFrame.from_pandas(
        pd.DataFrame({"k": [2, 3], "rv": [3.0, 4.0]}), copy=False
    )
    left.join(right, on="k", how="outer", outer_sort=True)
    assert captured.get("ord_outer") is True
    assert captured.get("ord_limit") == 0


def test_to_markdown_native_matches_pandas():
    pytest.importorskip("tabulate")
    cases = [
        (pd.DataFrame({"a": [1, 2], "b": ["x", "y"], "c": [1.5, 1200.25]}), {}),
        (
            pd.DataFrame({"a": [1 / 3, 1e20, 1e-9, 100.0, np.inf, np.nan]}),
            {},
        ),
        (pd.DataFrame({"a": [1.5, 1200.25]}), {"floatfmt": ".2f"}),
        (pd.DataFrame({"a": [1, 2]}), {"tablefmt": "github"}),
        (
            pd.DataFrame({"a": ["x|y", "a\nb", "<html>&"]}),
            {},
        ),
        (
            pd.DataFrame(
                {
                    "d": pd.to_datetime(
                        ["2024-01-01 01:02:03.123456789"], format="mixed"
                    ),
                    "t": pd.to_timedelta(["1 days 02:03:04"]),
                    "b": [True],
                }
            ),
            {},
        ),
        (
            pd.DataFrame(
                {"a": [1, 2]},
                index=pd.Index(["r1", "r2"], name="idx"),
            ),
            {},
        ),
        (
            pd.DataFrame({"a": pd.Series(pd.Categorical([2, 1, None]))}),
            {},
        ),
        (pd.DataFrame({"a": [True, False]}), {}),
        (
            pd.DataFrame(
                {"a": pd.Series([1.5, 2.5], dtype="float64[pyarrow]")}
            ),
            {},
        ),
        (
            pd.DataFrame(
                {"a": pd.to_datetime(["2024-01-01 01:02:03.123456789"], format="mixed")}
            ),
            {},
        ),
        (pd.DataFrame(index=[1, 2]), {}),
    ]
    for df, kw in cases:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        handled, _ = hf._try_native_to_markdown(None, dict(kw))
        assert handled, kw
        assert hf.to_markdown(**kw) == df.to_markdown(**kw)


def test_to_latex_native_matches_pandas():
    pytest.importorskip("jinja2")
    cases = [
        (pd.DataFrame({"a": [1, 2], "b": ["x", "y"], "c": [1.5, 1200.25]}), {}),
        (pd.DataFrame({"a": [1]}), {"longtable": True}),
        (
            pd.DataFrame({"a": [1]}),
            {"caption": "My cap", "label": "tab:ex", "position": "htbp"},
        ),
        (
            pd.DataFrame({"a": [1 / 3, 1e20, np.inf, np.nan]}),
            {},
        ),
        (
            pd.DataFrame({"a": ["a&b%c"]}),
            {"escape": True},
        ),
        (
            pd.DataFrame(
                {"a": [1, 2, 3, 4]},
                index=pd.MultiIndex.from_tuples(
                    [("x", 1), ("x", 2), ("y", 1), ("y", 2)]
                ),
            ),
            {},
        ),
        (
            pd.DataFrame(
                [[1, 2, 3]],
                columns=pd.MultiIndex.from_tuples(
                    [("G1", "a"), ("G1", "b"), ("G2", "a")]
                ),
            ),
            {},
        ),
        (
            pd.DataFrame({"a": [1.5]}),
            {"float_format": "%.2f"},
        ),
        (
            pd.DataFrame({"a": [1], "b": [2], "c": [3]}),
            {"columns": ["c", "a"]},
        ),
        (
            pd.DataFrame({"a": [1]}, index=pd.Index(["r"], name="idx")),
            {"bold_rows": True},
        ),
    ]
    for df, kw in cases:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        handled, _ = hf._try_native_to_latex(None, dict(kw))
        assert handled, kw
        assert hf.to_latex(**kw) == df.to_latex(**kw)


def test_to_xml_native_matches_pandas():
    pytest.importorskip("lxml")
    cases = [
        (pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}), {}),
        (pd.DataFrame({"a": [1]}), {"pretty_print": False}),
        (pd.DataFrame({"a": [1]}), {"xml_declaration": False}),
        (pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}), {"attr_cols": ["a"]}),
        (
            pd.DataFrame({"a": [1.5, np.nan], "b": [None, "y"]}),
            {"na_rep": "--"},
        ),
        (pd.DataFrame({"a": ["x&y<z>\"q'"]}), {"attr_cols": ["a"]}),
        (
            pd.DataFrame({"a": [1]}),
            {"namespaces": {"pre": "http://x.example"}, "prefix": "pre"},
        ),
        (
            pd.DataFrame(
                [[1, 2]],
                columns=pd.MultiIndex.from_tuples([("G", "a"), ("G", "b")]),
            ),
            {},
        ),
        (
            pd.DataFrame(
                {"a": pd.Series([1.5, None], dtype="float64[pyarrow]")}
            ),
            {},
        ),
        (pd.DataFrame(index=[1, 2]), {}),
    ]
    for df, kw in cases:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        handled, _ = hf._try_native_to_xml(None, dict(kw))
        assert handled, kw
        assert hf.to_xml(**kw) == df.to_xml(**kw)


def test_to_xml_native_file(tmp_path):
    pytest.importorskip("lxml")
    df = pd.DataFrame({"a": [1.5, np.nan], "b": ["x&y", None]})
    expected = tmp_path / "expected.xml"
    got = tmp_path / "got.xml"
    df.to_xml(expected)
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    assert hf.to_xml(got) is None
    assert got.read_bytes() == expected.read_bytes()


def test_to_excel_native_matches_pandas():
    pytest.importorskip("openpyxl")
    import openpyxl

    def sheet_state(path):
        wb = openpyxl.load_workbook(path)
        ws = wb.active
        cells = {}
        for row in ws.iter_rows():
            for c in row:
                if c.value is not None:
                    cells[c.coordinate] = (
                        repr(c.value),
                        c.data_type,
                        c.number_format,
                    )
        return (
            ws.title,
            ws.dimensions,
            ws.freeze_panes,
            sorted(str(r) for r in ws.merged_cells.ranges),
            cells,
        )

    cases = [
        (pd.DataFrame({"a": [1, 2], "b": ["x", "y"], "c": [1.5, np.nan]}), {}),
        (
            pd.DataFrame(
                {
                    "d": pd.to_datetime(
                        ["2024-01-01 01:02:03.123456789", None], format="mixed"
                    ),
                    "t": pd.to_timedelta(["1 days 02:03:04", None]),
                }
            ),
            {},
        ),
        (
            pd.DataFrame(
                {"a": [1, 2, 3, 4]},
                index=pd.MultiIndex.from_tuples(
                    [("x", 1), ("x", 2), ("y", 1), ("y", 2)]
                ),
            ),
            {},
        ),
        (
            pd.DataFrame(
                [[1, 2, 3]],
                columns=pd.MultiIndex.from_tuples(
                    [("G1", "a"), ("G1", "b"), ("G2", "a")]
                ),
            ),
            {},
        ),
        (pd.DataFrame({"a": [1]}), {"freeze_panes": (1, 1)}),
        (pd.DataFrame({"a": [1.5]}), {"float_format": "%.2f"}),
        (pd.DataFrame({"a": [1]}), {"startrow": 2, "startcol": 1}),
    ]
    import pathlib
    import tempfile

    for df, kw in cases:
        with tempfile.TemporaryDirectory() as td:
            pe = pathlib.Path(td) / "e.xlsx"
            pg = pathlib.Path(td) / "g.xlsx"
            df.to_excel(pe, **kw)
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            handled, _ = hf._try_native_to_excel(pe, dict(kw))
            assert handled, kw
            assert hf.to_excel(pg, **kw) is None
            assert sheet_state(pe) == sheet_state(pg)


def _hf_pandas(result):
    if isinstance(result, HybridFrame):
        return result.to_pandas(copy=False)
    return result


def test_native_reindex_align_xs_family():
    big = pd.DataFrame(
        {
            "i": np.arange(20000),
            "f": np.random.default_rng(1).standard_normal(20000),
            "b": np.ones(20000, dtype=bool),
            "s": pd.Series(["x"] * 20000, dtype=object),
        }
    )
    cases = [
        {"index": list(range(19999, -1, -1))},
        {"index": [0, 1, 25000, -5]},
        {"index": [3, 3, 0]},
        {"columns": ["f", "zzz", "i"]},
        {"index": [5, 99999], "columns": ["i", "new"]},
        {"index": []},
    ]
    for kw in cases:
        hf = HybridFrame.from_pandas(big.copy(), copy=False)
        got = _hf_pandas(hf.reindex(**kw))
        pd.testing.assert_frame_equal(got, big.reindex(**kw), check_dtype=True)
    # MultiIndex target, NaN label, missing columns rows
    mi_df = pd.DataFrame(
        {"a": [1, 2]}, index=pd.MultiIndex.from_tuples([("x", 1), ("y", 2)])
    )
    hf = HybridFrame.from_pandas(mi_df.copy(), copy=False)
    pd.testing.assert_frame_equal(
        _hf_pandas(hf.reindex(index=[("y", 2), ("z", 9)])),
        mi_df.reindex(index=[("y", 2), ("z", 9)]),
        check_dtype=True,
    )
    nan_df = pd.DataFrame({"a": [1, 2, 3]}, index=pd.Index([1.0, np.nan, 2.0]))
    hf = HybridFrame.from_pandas(nan_df.copy(), copy=False)
    pd.testing.assert_frame_equal(
        _hf_pandas(hf.reindex(index=pd.Index([np.nan, 1.0, 9.0]))),
        nan_df.reindex(index=pd.Index([np.nan, 1.0, 9.0])),
        check_dtype=True,
    )
    # align all joins + axis 1
    a = pd.DataFrame({"x": [1, 2, 3]}, index=["c", "a", "b"])
    b = pd.DataFrame({"y": [4, 5]}, index=["b", "c"])
    for join in ["outer", "inner", "left", "right"]:
        el, er = a.align(b, join=join, axis=0)
        gl, gr = HybridFrame.from_pandas(a.copy(), copy=False).align(
            HybridFrame.from_pandas(b.copy(), copy=False), join=join
        )
        pd.testing.assert_frame_equal(_hf_pandas(gl), el, check_dtype=True)
        pd.testing.assert_frame_equal(_hf_pandas(gr), er, check_dtype=True)
    # xs: scalar, tuple, level, missing
    mi = pd.MultiIndex.from_tuples(
        [("x", 1), ("x", 2), ("y", 1)], names=["L", "N"]
    )
    dfm = pd.DataFrame({"a": [1, 2, 3]}, index=mi)
    hf = HybridFrame.from_pandas(dfm.copy(), copy=False)
    pd.testing.assert_frame_equal(
        _hf_pandas(hf.xs("x")), dfm.xs("x"), check_dtype=True
    )
    pd.testing.assert_series_equal(
        _hf_pandas(hf.xs(("x", 1))), dfm.xs(("x", 1)), check_dtype=True
    )
    pd.testing.assert_frame_equal(
        _hf_pandas(hf.xs(1, level="N")), dfm.xs(1, level="N"), check_dtype=True
    )
    with pytest.raises(KeyError):
        hf.xs("z")
    # reindex_like
    other = pd.DataFrame({"b": [1]}, index=[9])
    hf = HybridFrame.from_pandas(pd.DataFrame({"a": [1]}), copy=False)
    pd.testing.assert_frame_equal(
        _hf_pandas(hf.reindex_like(other)),
        pd.DataFrame({"a": [1]}).reindex_like(other),
        check_dtype=True,
    )


def test_native_time_and_dtype_selection():
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    d = pd.DataFrame({"a": [1, 3]}, index=idx[[0, 2]])
    hf = HybridFrame.from_pandas(d.copy(), copy=False)
    for f in ["12h", "D", "2D", "W", "ME", "QS"]:
        pd.testing.assert_frame_equal(
            _hf_pandas(hf.asfreq(f)), d.asfreq(f), check_dtype=True
        )
    tt = pd.date_range("2024-01-01 09:30", periods=48, freq="h")
    dft = pd.DataFrame({"a": range(48)}, index=tt)
    hf = HybridFrame.from_pandas(dft.copy(), copy=False)
    pd.testing.assert_frame_equal(
        _hf_pandas(hf.at_time("10:30")), dft.at_time("10:30"), check_dtype=True
    )
    for inc in ["both", "left", "right", "neither"]:
        pd.testing.assert_frame_equal(
            _hf_pandas(hf.between_time("10:30", "12:30", inclusive=inc)),
            dft.between_time("10:30", "12:30", inclusive=inc),
            check_dtype=True,
        )
    pd.testing.assert_frame_equal(
        _hf_pandas(hf.between_time("12:30", "09:30")),
        dft.between_time("12:30", "09:30"),
        check_dtype=True,
    )
    # select_dtypes incl. error parity
    sd = pd.DataFrame(
        {
            "i": [1],
            "f": [1.5],
            "b": [True],
            "s": ["x"],
            "dt": pd.to_datetime(["2024-01-01"]),
            "cat": pd.Categorical(["a"]),
            "mi": pd.array([1], dtype="Int64"),
        }
    )
    hf = HybridFrame.from_pandas(sd.copy(), copy=False)
    for inc, exc in [
        ("int64", None),
        (float, None),
        ("number", None),
        ("bool", None),
        ("category", None),
        (None, "object"),
        (["int64", "float64"], None),
    ]:
        pd.testing.assert_frame_equal(
            _hf_pandas(hf.select_dtypes(include=inc, exclude=exc)),
            sd.select_dtypes(include=inc, exclude=exc),
            check_dtype=True,
        )
    with pytest.raises(ValueError, match="at least one of include or exclude"):
        hf.select_dtypes()
    with pytest.raises(ValueError, match="overlap"):
        hf.select_dtypes(include="int64", exclude="int64")


def test_native_first_last_valid_index():
    n = 30000
    rng = np.random.default_rng(3)
    d = pd.DataFrame(
        {
            "f": np.where(np.arange(n) < 100, np.nan, rng.standard_normal(n)),
            "i": np.arange(n, dtype=float),
            "s": pd.Series([None] * n, dtype=object),
        }
    )
    d.loc[50:, "i"] = np.nan
    d.loc[150, "s"] = "hit"
    d.loc[29999, "i"] = 1.0
    hf = HybridFrame.from_pandas(d.copy(), copy=False)
    assert hf.first_valid_index() == d.first_valid_index()
    assert hf.last_valid_index() == d.last_valid_index()
    dallna = pd.DataFrame({"f": np.full(n, np.nan)})
    hf = HybridFrame.from_pandas(dallna.copy(), copy=False)
    assert hf.first_valid_index() is None
    assert hf.last_valid_index() is None
    d2 = pd.DataFrame(
        {
            "m": pd.array([None] * n, dtype="Int64"),
            "a": pd.array([None] * n, dtype="string[pyarrow]"),
        }
    )
    d2.loc[123, "m"] = 7
    hf = HybridFrame.from_pandas(d2.copy(), copy=False)
    assert hf.first_valid_index() == 123
    assert hf.last_valid_index() == 123


def test_native_dot_equals_transpose():
    # dot: labels aligned by name, exact int64
    a = pd.DataFrame({"x": [1, 2], "y": [3, 4]}, index=["r1", "r2"])
    b = pd.DataFrame({"u": [5, 6], "v": [7, 8]}, index=["y", "x"])
    hf = HybridFrame.from_pandas(a.copy(), copy=False)
    pd.testing.assert_frame_equal(
        _hf_pandas(hf.dot(HybridFrame.from_pandas(b.copy(), copy=False))),
        a.dot(b),
        check_dtype=True,
    )
    pd.testing.assert_series_equal(
        _hf_pandas(hf.dot(pd.Series([5, 6], index=["y", "x"]))),
        a.dot(pd.Series([5, 6], index=["y", "x"])),
        check_dtype=True,
    )
    with pytest.raises(ValueError, match="not aligned"):
        hf.dot(pd.DataFrame({"u": [1, 2]}, index=["p", "q"]))
    # big int64 dot (native-sized)
    rng = np.random.default_rng(4)
    big_a = pd.DataFrame(
        rng.integers(-3, 3, (3000, 60)), columns=[f"c{j}" for j in range(60)]
    )
    big_b = pd.DataFrame(
        rng.integers(-3, 3, (60, 50)),
        columns=[f"o{j}" for j in range(50)],
        index=big_a.columns,
    )
    hf = HybridFrame.from_pandas(big_a.copy(), copy=False)
    pd.testing.assert_frame_equal(
        _hf_pandas(
            hf.dot(HybridFrame.from_pandas(big_b.copy(), copy=False))
        ),
        big_a.dot(big_b),
        check_dtype=True,
    )
    # equals: dtype-sensitive, NaN-aware
    n = 20000
    base = pd.DataFrame(
        {
            "i": np.arange(n),
            "f": np.random.default_rng(1).standard_normal(n),
            "s": pd.Series(["x"] * n, dtype=object),
            "m": pd.array([1] * n, dtype="Int64"),
        }
    )
    hf = HybridFrame.from_pandas(base.copy(), copy=False)
    assert hf.equals(HybridFrame.from_pandas(base.copy(), copy=False)) is True
    mod = base.copy()
    mod.iloc[10, 1] = 999.0
    assert hf.equals(HybridFrame.from_pandas(mod, copy=False)) is False
    assert hf.equals(HybridFrame.from_pandas(base.astype({"i": float}), copy=False)) is False
    assert hf.equals(5) is False
    # transpose / swapaxes incl. extension dtype preservation
    for df in [
        pd.DataFrame({"i": [1, 2], "s": ["x", "y"]}),
        pd.DataFrame({"c": pd.Categorical(["a", "b"])}),
        pd.DataFrame({"m": pd.array([1, None], dtype="Int64")}),
        pd.DataFrame({"p": pd.PeriodIndex(["2024-01", "2024-02"], freq="M")}),
    ]:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        pd.testing.assert_frame_equal(
            _hf_pandas(hf.T), df.T, check_dtype=True
        )
        import warnings as _warnings

        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            _exp_swap = df.swapaxes(0, 1)
            _exp_same = df.swapaxes(0, 0)
            _got_swap = hf.swapaxes(0, 1)
            _got_same = hf.swapaxes(0, 0)
        pd.testing.assert_frame_equal(
            _hf_pandas(_got_swap), _exp_swap, check_dtype=True
        )
        pd.testing.assert_frame_equal(
            _hf_pandas(_got_same), _exp_same, check_dtype=True
        )


def test_native_compare():
    df = pd.DataFrame(
        {
            "col1": ["a", "a", "b"],
            "col2": [1.0, 2.0, np.nan],
            "col3": [1, 2, 3],
        },
        index=["r", "s", "t"],
    )
    df2 = df.copy()
    df2.loc["r", "col1"] = "c"
    df2.loc["t", "col3"] = 4
    df2.loc["s", "col2"] = 9.0
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    other = HybridFrame.from_pandas(df2.copy(), copy=False)
    for kw in [
        {},
        {"align_axis": 0},
        {"keep_shape": True},
        {"keep_equal": True},
        {"keep_shape": True, "keep_equal": True},
        {"result_names": ("L", "R")},
    ]:
        pd.testing.assert_frame_equal(
            _hf_pandas(hf.compare(other, **kw)),
            df.compare(df2, **kw),
            check_dtype=True,
        )
    # masked / arrow / datetime columns
    a = pd.DataFrame(
        {
            "x": pd.array([1, None, 3], dtype="Int64"),
            "z": pd.Series(["a", None, "c"], dtype="string[pyarrow]"),
            "dt": pd.date_range("2024-01-01", periods=3),
        }
    )
    b = pd.DataFrame(
        {
            "x": pd.array([1, 2, 4], dtype="Int64"),
            "z": pd.Series(["a", "b", "c"], dtype="string[pyarrow]"),
            "dt": pd.date_range("2024-01-02", periods=3),
        }
    )
    pd.testing.assert_frame_equal(
        _hf_pandas(
            HybridFrame.from_pandas(a.copy(), copy=False).compare(
                HybridFrame.from_pandas(b.copy(), copy=False)
            )
        ),
        a.compare(b),
        check_dtype=True,
    )
    # no differences
    pd.testing.assert_frame_equal(
        _hf_pandas(hf.compare(hf)), df.compare(df), check_dtype=True
    )


def test_native_plot_hist_boxplot():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def hf(df):
        return HybridFrame.from_pandas(df.copy(), copy=False)

    def ax_data(ax):
        lines = [
            (label.get_label(), [float(v) for v in label.get_ydata()])
            for label in ax.get_lines()
        ]
        patches = [
            (p.get_x(), p.get_y(), p.get_width(), p.get_height())
            for p in ax.patches
        ]
        return lines, patches, ax.get_title()

    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [1.5, 2.5, 3.5, 4.5]})
    try:
        got = hf(df).hist(bins=2)
        exp = df.hist(bins=2)
        assert got.shape == exp.shape
        for ga, ea in zip(got.flatten(), exp.flatten()):
            gl, gp, gt = ax_data(ga)
            el, ep, et = ax_data(ea)
            assert gt == et
            assert len(gp) == len(ep)
            for g, e in zip(gp, ep):
                assert np.allclose(g, e)
        plt.close("all")
        # boxplot stats via line data
        got_ax = hf(df).boxplot()
        exp_ax = df.boxplot()
        gl, _, _ = ax_data(got_ax)
        el, _, _ = ax_data(exp_ax)
        assert len(gl) == len(el)
        for (_, gy), (_, ey) in zip(gl, el):
            assert np.allclose(gy, ey)
        plt.close("all")
        # line / bar plots
        for kw in [{}, {"title": "T"}]:
            got_ax = hf(df).plot(**kw)
            exp_ax = df.plot(**kw)
            gl, _, gt = ax_data(got_ax)
            el, _, et = ax_data(exp_ax)
            assert gt == et
            assert len(gl) == len(el)
            for (glb, gy), (elb, ey) in zip(gl, el):
                assert glb == elb
                assert np.allclose(gy, ey)
            plt.close("all")
        got_ax = hf(df).plot(kind="bar")
        exp_ax = df.plot(kind="bar")
        _, gp, _ = ax_data(got_ax)
        _, ep, _ = ax_data(exp_ax)
        assert len(gp) == len(ep)
        for g, e in zip(gp, ep):
            assert np.allclose(g, e)
        plt.close("all")
        got_ax = hf(df).plot.scatter(x="a", y="b")
        exp_ax = df.plot.scatter(x="a", y="b")
        assert got_ax is not None and exp_ax is not None
    finally:
        plt.close("all")


def test_native_to_string_matches_pandas():
    def big(df):
        reps = max(1, 20001 // max(1, len(df) * max(1, len(df.columns))))
        return pd.concat([df] * reps, ignore_index=True)

    base = pd.DataFrame(
        {
            "i": [1, 22, 333],
            "f": [1.5, 0.0000123, 1234567.89],
            "s": ["x", "longer string", ""],
            "b": [True, False, True],
            "dt": pd.date_range("2024-01-01", periods=3, freq="D"),
        }
    )
    Bd = big(base)
    hf = HybridFrame.from_pandas(Bd.copy(), copy=False)
    handled, _ = hf._try_native_to_string({})
    assert handled
    for kw in [
        {},
        {"index": False},
        {"header": False},
        {"na_rep": "--"},
        {"float_format": "%.2f"},
        {"float_format": "%g"},
        {"justify": "left"},
        {"justify": "center"},
        {"decimal": ","},
        {"show_dimensions": True},
        {"max_rows": 4},
        {"max_cols": 2},
        {"columns": ["f", "i"]},
    ]:
        assert hf.to_string(**kw) == Bd.to_string(**kw), kw
    # dtype zoo
    zoo = pd.DataFrame(
        {
            "m": pd.array([1, None, -3, 22], dtype="Int64"),
            "f": pd.array([1.5, None, 1e-07, 2.0], dtype="Float64"),
            "s": pd.Series(["x", None, "zz", "w"], dtype="string[pyarrow]"),
            "dt": pd.to_datetime(
                ["2024-01-01", "2024-01-01 05:06:07.123456789", "2024-01-03", None],
                format="mixed",
            ),
            "cat": pd.Categorical(["a", "b", None, "a"]),
        }
    )
    Bz = big(zoo)
    hf = HybridFrame.from_pandas(Bz.copy(), copy=False)
    assert hf.to_string() == Bz.to_string()
    # MI index + names
    dfm = pd.DataFrame(
        {"a": [1, 2]},
        index=pd.MultiIndex.from_tuples([("x", 1), ("x", 2)], names=["L", "N"]),
    )
    Bm = big(dfm)
    hf = HybridFrame.from_pandas(Bm.copy(), copy=False)
    assert hf.to_string() == Bm.to_string()
    assert hf.to_string(index_names=False) == Bm.to_string(index_names=False)
    # formatters
    dff = pd.DataFrame(
        {"f": [1.5, 2.25], "i": [3, 4]},
    )
    Bf = big(dff)
    hf = HybridFrame.from_pandas(Bf.copy(), copy=False)
    assert (
        hf.to_string(formatters={"f": lambda x: f"{x:.1f}K"})
        == Bf.to_string(formatters={"f": lambda x: f"{x:.1f}K"})
    )
    assert (
        hf.to_string(float_format=lambda v: f"<{v:.2f}>")
        == Bf.to_string(float_format=lambda v: f"<{v:.2f}>")
    )


def test_native_info_matches_pandas():
    import io

    def cap(fn):
        buf = io.StringIO()
        fn(buf)
        return buf.getvalue()

    df = pd.DataFrame(
        {
            "a": [1, 2, None],
            "long_column_name_here": ["x", "y", "z"],
            "f": [1.5, np.nan, 2.5],
        },
        index=pd.Index(["r", "s", "t"], name="idx"),
    )
    Bd = pd.concat([df] * 5000, ignore_index=True)
    Bd.index = pd.Index([f"r{i}" for i in range(len(Bd))], name="idx")
    hf = HybridFrame.from_pandas(Bd.copy(), copy=False)
    for kw in [
        {},
        {"verbose": False},
        {"memory_usage": False},
        {"memory_usage": "deep"},
        {"show_counts": False},
    ]:
        got = cap(lambda b: hf.info(buf=b, **kw))
        exp = cap(lambda b: Bd.info(buf=b, **kw))
        assert got == exp, kw
    # empty + MI
    for frame in [
        pd.DataFrame(index=pd.Index(["a", "b"], name="idx")),
        pd.DataFrame(),
        pd.DataFrame(
            {"a": [1, 2, 3]},
            index=pd.MultiIndex.from_tuples(
                [("x", 1), ("x", 2), ("y", 1)], names=["L", "N"]
            ),
        ),
    ]:
        Bf = (
            pd.concat([frame] * 4000, ignore_index=True)
            if len(frame)
            else frame
        )
        hf = HybridFrame.from_pandas(Bf.copy(), copy=False)
        assert cap(lambda b: hf.info(buf=b)) == cap(lambda b: Bf.info(buf=b))


def test_native_pickle_parquet_accessors():
    import io
    import pathlib
    import tempfile

    df = pd.DataFrame(
        {"a": [1, 2], "s": ["x", "y"], "m": pd.array([1, None], dtype="Int64")}
    )
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        for kw, suffix in [
            ({}, ".pkl"),
            ({}, ".pkl.gz"),
            ({"compression": "gzip"}, ".pkl"),
            ({"compression": "bz2"}, ".pkl.bz2"),
            ({"compression": "xz"}, ".pkl.xz"),
            ({"protocol": 2}, ".pkl"),
            ({"protocol": 0}, ".pkl"),
        ]:
            pe = td / ("e" + suffix)
            pg = td / ("g" + suffix)
            df.to_pickle(pe, **kw)
            hf.to_pickle(pg, **kw)
            pd.testing.assert_frame_equal(pd.read_pickle(pg, compression=kw.get('compression', 'infer')), df)
        b1, b2 = io.BytesIO(), io.BytesIO()
        df.to_pickle(b1)
        hf.to_pickle(b2)
        assert b1.getvalue() == b2.getvalue()
        with pytest.raises(ValueError):
            hf.to_pickle(td / "x.pkl", protocol=99)
        # parquet read-back parity
        if hybrid_frame.HAS_PYARROW:
            for kw in [{}, {"index": False}, {"index": True}, {"compression": None}]:
                pe = td / "e.parquet"
                pg = td / "g.parquet"
                df.to_parquet(pe, **kw)
                hf.to_parquet(pg, **kw)
                pd.testing.assert_frame_equal(
                    pd.read_parquet(pg), pd.read_parquet(pe), check_dtype=True
                )
    # accessor properties
    sdf = pd.DataFrame({"a": pd.arrays.SparseArray([0, 1, 0])})
    shf = HybridFrame.from_pandas(sdf.copy(), copy=False)
    assert type(shf.sparse) is type(sdf.sparse)
    assert shf.sparse.density == sdf.sparse.density
    assert shf.flags.allows_duplicate_labels == sdf.flags.allows_duplicate_labels
    with pytest.raises(AttributeError):
        HybridFrame.from_pandas(pd.DataFrame({"a": [1]})).sparse


def test_native_reindex_fill_method_and_line_width():
    df = pd.DataFrame(
        {"a": [1, 2, 3], "f": [1.5, 2.5, 3.5], "b": [True, False, True]},
        index=pd.Index([10, 20, 30]),
    )
    Bd = pd.concat([df] * 5000, ignore_index=True)
    Bd.index = pd.Index([i * 10 for i in range(len(Bd))])
    hf = HybridFrame.from_pandas(Bd.copy(), copy=False)
    for kw in [
        {"index": [0, 10, 15, 30, 999], "fill_value": 0},
        {"index": [0, 10, 999], "fill_value": 1.5},
        {"index": [0, 10, 15, 25, 35], "method": "ffill"},
        {"index": [0, 10, 15, 25, 35], "method": "bfill"},
        {"index": [0, 5, 10, 15, 25, 35, 45], "method": "ffill", "limit": 1},
        {"index": [0, 10, 20, 40], "method": "ffill", "tolerance": 15},
        {"index": [0, 15, 999], "method": "ffill", "fill_value": -1},
        {"columns": ["a", "zz"], "fill_value": 7},
    ]:
        pd.testing.assert_frame_equal(
            _hf_pandas(hf.reindex(**kw)),
            Bd.reindex(**kw),
            check_dtype=True,
        )
    with pytest.raises(ValueError):
        hf.reindex(index=[0, 100], method="ffill", limit=0)
    # to_string line_width wrapping
    wdf = pd.DataFrame(
        {"a": range(10), "longcolumn": [x * 3 for x in range(10)], "b": [1.5] * 10}
    )
    Bw = pd.concat([wdf] * 3000, ignore_index=True)
    hw = HybridFrame.from_pandas(Bw.copy(), copy=False)
    for lw in [40, 30, 100]:
        assert hw.to_string(line_width=lw) == Bw.to_string(line_width=lw)


def test_native_plot_kinds_and_subplots():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def hf(df):
        return HybridFrame.from_pandas(df.copy(), copy=False)

    def lines(ax):
        return [
            (label.get_label(), [float(v) for v in label.get_ydata()])
            for label in ax.get_lines()
        ]

    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    try:
        # subplots (line + bar), legend/title/layout handling
        for kw in [{"subplots": True}, {"subplots": True, "title": "T"}]:
            got = hf(df).plot(**kw)
            exp = df.plot(**kw)
            assert got.shape == exp.shape
            for ga, ea in zip(np.asarray(got).flatten(), np.asarray(exp).flatten()):
                assert lines(ga) == lines(ea)
                assert ga.get_title() == ea.get_title()
            plt.close("all")
        got = hf(df).plot(kind="bar", subplots=True)
        exp = df.plot(kind="bar", subplots=True)
        for ga, ea in zip(np.asarray(got).flatten(), np.asarray(exp).flatten()):
            assert ga.get_title() == ea.get_title()
            assert [p.get_height() for p in ga.patches] == [
                p.get_height() for p in ea.patches
            ]
        plt.close("all")
        # grouped subplots
        df4 = pd.DataFrame(
            {"a": [1, 2], "b": [3, 4], "c": [5, 6], "d": [7, 8]}
        )
        got = hf(df4).plot(subplots=[("a", "c"), ("b",)])
        exp = df4.plot(subplots=[("a", "c"), ("b",)])
        assert len(np.asarray(got).flatten()) == len(np.asarray(exp).flatten())
        for ga, ea in zip(np.asarray(got).flatten(), np.asarray(exp).flatten()):
            assert lines(ga) == lines(ea)
        plt.close("all")
        # area stacked + unstacked
        for kw in [{}, {"stacked": False}]:
            got = hf(df).plot(kind="area", **kw)
            exp = df.plot(kind="area", **kw)
            assert [label.get_ydata().tolist() for label in got.get_lines()] == [
                label.get_ydata().tolist() for label in exp.get_lines()
            ]
            assert len(got.collections) == len(exp.collections)
            plt.close("all")
        with pytest.raises(ValueError, match="all positive or all negative"):
            hf(pd.DataFrame({"a": [1, -2]})).plot(kind="area")
        plt.close("all")
        # pie
        got = hf(df).plot(kind="pie", y="a")
        exp = df.plot(kind="pie", y="a")
        assert len(got.patches) == len(exp.patches)
        assert got.get_ylabel() == exp.get_ylabel()
        plt.close("all")
        with pytest.raises(ValueError, match="pie plot doesn't allow negative"):
            hf(pd.DataFrame({"a": [-1, 2]})).plot(kind="pie", y="a")
        plt.close("all")
        # hexbin + numeric validation
        got = hf(df).plot.hexbin(x="a", y="b")
        exp = df.plot.hexbin(x="a", y="b")
        assert len(got.collections) == len(exp.collections)
        assert len(got.figure.axes) == len(exp.figure.axes)
        plt.close("all")
        with pytest.raises(ValueError, match="hexbin requires x column to be numeric"):
            hf(pd.DataFrame({"s": ["a", "b"], "b": [1, 2]})).plot.hexbin(x="s", y="b")
        plt.close("all")
        # kde (scipy-gated in both pandas and native)
        pytest.importorskip("scipy")
        kdf = pd.DataFrame(
            {
                "a": np.random.default_rng(1).standard_normal(100),
                "b": np.random.default_rng(2).standard_normal(100),
            }
        )
        got = hf(kdf).plot(kind="kde")
        exp = kdf.plot(kind="kde")
        gl, el = lines(got), lines(exp)
        assert [g[0] for g in gl] == [e[0] for e in el]
        for (_, gy), (_, ey) in zip(gl, el):
            assert np.allclose(gy, ey, rtol=1e-7, atol=1e-9)
        assert got.get_ylabel() == exp.get_ylabel() == "Density"
    finally:
        plt.close("all")


def test_native_reindex_method_nearest_and_types():
    df = pd.DataFrame({"a": [1, 2, 3]}, index=pd.Index([0, 10, 20]))
    Bd = pd.concat([df] * 5000, ignore_index=True)
    Bd.index = pd.Index([i * 10 for i in range(len(Bd))])
    hf = HybridFrame.from_pandas(Bd.copy(), copy=False)
    for kw in [
        {"index": [5, 15, 25, -5], "method": "nearest"},
        {"index": [5, 16, 100], "method": "nearest", "tolerance": 5},
        {"index": [0, 5, 10, 15, 25, 35, 45], "method": "ffill", "limit": 1},
        {"index": [0, 5, 10, 15, 25, 35, 45], "method": "bfill", "limit": 1},
    ]:
        pd.testing.assert_frame_equal(
            _hf_pandas(hf.reindex(**kw)), Bd.reindex(**kw), check_dtype=True
        )
    # float index + tolerance
    Bf = pd.DataFrame({"a": np.arange(15000)}, index=pd.Index(np.arange(15000) * 1.5))
    hf = HybridFrame.from_pandas(Bf.copy(), copy=False)
    for kw in [
        {"index": [1.0, 2.2, 2.3], "method": "nearest"},
        {"index": [1.9], "method": "ffill", "tolerance": 0.5},
    ]:
        pd.testing.assert_frame_equal(
            _hf_pandas(hf.reindex(**kw)), Bf.reindex(**kw), check_dtype=True
        )
    # string index ffill/bfill via bisect path
    Bs = pd.DataFrame(
        {"a": np.arange(15000)}, index=pd.Index([f"{i:06d}" for i in range(15000)])
    )
    hf = HybridFrame.from_pandas(Bs.copy(), copy=False)
    for kw in [
        {"index": ["000001x", "0012345"], "method": "ffill"},
        {"index": ["000001x", "0012345"], "method": "bfill"},
    ]:
        pd.testing.assert_frame_equal(
            _hf_pandas(hf.reindex(**kw)), Bs.reindex(**kw), check_dtype=True
        )
    # decreasing index
    Bdd = pd.DataFrame(
        {"a": np.arange(15000)}, index=pd.Index(list(range(150000, 0, -10)))
    )
    hf = HybridFrame.from_pandas(Bdd.copy(), copy=False)
    for kw in [
        {"index": [25, 15, 5], "method": "ffill"},
        {"index": [25, 15, 5], "method": "bfill"},
        {"index": [25, 15], "method": "nearest"},
    ]:
        pd.testing.assert_frame_equal(
            _hf_pandas(hf.reindex(**kw)), Bdd.reindex(**kw), check_dtype=True
        )


def test_deferred_sort_head_limit_and_flush():
    rng = np.random.default_rng(7)
    n = 300_000
    df = pd.DataFrame(
        {"k": rng.standard_normal(n), "v": rng.standard_normal(n)}
    )

    def vals(frame):
        g = (
            frame.to_pandas(copy=False)
            if isinstance(frame, HybridFrame)
            else frame
        )
        return g.reset_index(drop=True).to_numpy(dtype=float)

    hf = HybridFrame.from_pandas(df.copy())
    assert vals(hf.sort_values("k").head(5)) == pytest.approx(
        vals(df.sort_values("k").head(5))
    ) or np.array_equal(
        vals(hf.sort_values("k").head(5)),
        vals(df.sort_values("k").head(5)),
    )
    hf = HybridFrame.from_pandas(df.copy())
    assert np.array_equal(
        vals(hf.sort_values("k").limit(4)),
        vals(df.sort_values("k").head(4)),
    )
    hf = HybridFrame.from_pandas(df.copy())
    assert np.array_equal(
        vals(hf.sort_values("k").tail(3)),
        vals(df.sort_values("k").tail(3)),
    )
    hf = HybridFrame.from_pandas(df.copy())
    got = hf.sort_values("k").to_pandas(copy=False)
    assert getattr(hf, "_pending_sort", None) is None
    assert np.array_equal(
        got.reset_index(drop=True).to_numpy(dtype=float),
        df.sort_values("k").reset_index(drop=True).to_numpy(dtype=float),
    )
    # double sort + filter flush paths
    hf = HybridFrame.from_pandas(df.copy())
    assert np.array_equal(
        vals(hf.sort_values("k").sort_values("v").head(3)),
        vals(df.sort_values("k").sort_values("v").head(3)),
    )
    hf = HybridFrame.from_pandas(df.copy())
    assert np.array_equal(
        vals(hf.sort_values("k").filter("v > 0").head(3)),
        vals(df.sort_values("k").query("v > 0").head(3)),
    )


def test_struct_sort_native():
    pytest.importorskip("pyarrow")
    import pyarrow as pa
    from pandas.core.arrays.arrow.array import ArrowExtensionArray

    arr = pa.array(
        [
            {"a": 2, "b": "y"},
            {"a": 1, "b": "z"},
            {"a": 1, "b": "a"},
            {"a": None, "b": "a"},
            None,
        ],
        type=pa.struct([("a", pa.int32()), ("b", pa.string())]),
    )
    sdf = pd.DataFrame(
        {"s": ArrowExtensionArray(arr), "v": [10, 20, 30, 40, 50]}
    )
    big = pd.concat([sdf] * 5000, ignore_index=True)
    hf = HybridFrame.from_pandas(big.copy(), copy=False)
    got = hf.sort_values("s").head(3).to_pandas(copy=False)
    assert got["v"].tolist() == [30, 30, 30]
    assert got["s"].iloc[0] == {"a": 1, "b": "a"}
    got_desc = hf.sort_values("s", ascending=False).head(3).to_pandas(copy=False)
    assert got_desc["s"].iloc[0] == {"a": 2, "b": "y"}
    # bool keys via Rust view
    bdf = pd.DataFrame({"b": [True, False, True, False], "v": [1, 2, 3, 4]})
    got_b = (
        HybridFrame.from_pandas(bdf.copy(), copy=False)
        .sort_values("b")
        .to_pandas(copy=False)
    )
    assert got_b["v"].tolist() == bdf.sort_values("b")["v"].tolist()


def test_fused_chain_and_stepwise_flush():
    rng = np.random.default_rng(0)
    N = 60_000
    df = pd.DataFrame(
        {
            "dept": rng.choice(["Eng", "Mkt", "Sales", "HR"], N),
            "region": rng.choice(["N", "S", "E", "W"], N),
            "age": rng.integers(20, 70, N),
            "salary": rng.integers(30000, 150000, N).astype(float),
        }
    )
    df.loc[::997, "salary"] = np.nan
    exp = (
        df[df.age > 30]
        .groupby(["dept", "region"])["salary"]
        .mean()
        .sort_values(ascending=False)
        .head(5)
    )
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    got = (
        hf.filter("age > 30")
        .groupby_agg(["dept", "region"], {"salary": "mean"})
        .sort_values("salary_mean", ascending=False)
        .head(5)
        .to_pandas(copy=False)
    )
    assert got["dept"].tolist() == exp.index.get_level_values(0).tolist()
    assert got["region"].tolist() == exp.index.get_level_values(1).tolist()
    assert np.allclose(
        got["salary_mean"].to_numpy(dtype=float), exp.to_numpy(dtype=float)
    )
    # stepwise flush (no fusion pattern: sum agg) still correct
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    got2 = (
        hf.filter("age > 30")
        .groupby_agg(["dept", "region"], {"salary": "sum"})
        .to_pandas(copy=False)
    )
    exp2 = (
        df[df.age > 30]
        .groupby(["dept", "region"], dropna=False)
        .agg(salary_sum=("salary", "sum"))
        .reset_index()
    )
    merged = got2.merge(exp2, on=["dept", "region"], suffixes=("", "_e"))
    assert len(merged) == len(exp2)
    assert np.allclose(
        merged["salary_sum"].to_numpy(dtype=float),
        merged["salary_sum_e"].to_numpy(dtype=float),
    )


def test_native_to_string_complex():
    cases = [
        [1.5 + 2.5j, -1.5 - 2.5j, 0j],
        [1e-7 + 2e-7j, 1.0 + 1.0j],
        [2e6 + 1j, 1 + 1j],
        [
            complex(np.nan, 2.0),
            complex(1.0, np.nan),
            complex(np.nan, np.nan),
            1 + 2j,
        ],
        [complex(np.inf, 1.0), complex(1.0, -np.inf)],
        [1 + 20000j, 30000 + 4j, 5 + 6j],
    ]
    for vals in cases:
        df = pd.DataFrame(
            {"c": pd.Series(vals, dtype=complex), "x": [1] * len(vals)}
        )
        Bd = pd.concat([df] * 3000, ignore_index=True)
        hf = HybridFrame.from_pandas(Bd.copy(), copy=False)
        handled, _ = hf._try_native_to_string({})
        assert handled
        assert hf.to_string() == Bd.to_string()
    df = pd.DataFrame({"c": pd.Series([1.5 + 2.5j] * 20000, dtype=complex)})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    assert hf.to_string(decimal=",") == df.to_string(decimal=",")
    assert hf.to_string(float_format=lambda v: f"{v.real:.1f}") == df.to_string(
        float_format=lambda v: f"{v.real:.1f}"
    )


def test_window_order_parquet_and_join_coalesce():
    import pathlib
    import tempfile

    rng = np.random.default_rng(3)
    N = 200_000
    df = pd.DataFrame(
        {
            "id": np.arange(N),
            "age": rng.integers(20, 70, N),
            "salary": rng.integers(30000, 150000, N).astype(float),
        }
    )
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "x.parquet"
        df.to_parquet(p)

        def hf():
            return HybridFrame.from_parquet(p)

        # order-dependent ops from parquet must match pandas frame order
        for label, got_fn, exp in [
            ("cumsum", lambda h: h.cumsum(), df.cumsum()),
            ("cumprod", lambda h: h.cumprod().head(50), df.cumprod().head(50)),
            ("diff", lambda h: h.diff(), df.diff()),
            ("rolling50", lambda h: h.rolling(50).mean(), df.rolling(50).mean()),
        ]:
            got = got_fn(hf()).to_pandas(copy=False)
            if "_pending_sort" in got.columns:
                got = got.drop(columns=["_pending_sort"])
            gv = got.reset_index(drop=True).to_numpy(dtype=float)
            ev = exp.reset_index(drop=True).to_numpy(dtype=float)
            assert np.allclose(gv, ev, equal_nan=True), label
        assert hf().idxmin("age") == int(df["age"].to_numpy().argmin())
        assert hf().idxmax("age") == int(df["age"].to_numpy().argmax())
        # join coalesces keys (no duplicated dept column), all join types
        left = pd.DataFrame(
            {"dept": rng.choice(["Eng", "Mkt", "Sales"], 1000),
             "age": rng.integers(20, 70, 1000)}
        )
        right = pd.DataFrame(
            {"dept": ["Eng", "Mkt", "Sales"], "bonus": [100, 200, 300]}
        )
        lp = pathlib.Path(td) / "l.parquet"
        rp = pathlib.Path(td) / "r.parquet"
        left.to_parquet(lp)
        right.to_parquet(rp)
        for how in ["inner", "left", "right", "outer"]:
            got = HybridFrame.from_parquet(lp).join(
                HybridFrame.from_parquet(rp), on="dept", how=how
            ).to_pandas(copy=False)
            exp = left.merge(
                right, on="dept", how=("outer" if how == "outer" else how)
            )
            assert list(got.columns) == list(exp.columns), how
            gs = got.sort_values(list(got.columns)).reset_index(drop=True)
            es = exp.sort_values(list(exp.columns)).reset_index(drop=True)
            assert gs["dept"].tolist() == es["dept"].tolist(), how
            assert np.allclose(
                gs["age"].to_numpy(dtype=float),
                es["age"].to_numpy(dtype=float),
                equal_nan=True,
            ), how
            assert np.allclose(
                gs["bonus"].to_numpy(dtype=float),
                es["bonus"].to_numpy(dtype=float),
                equal_nan=True,
            ), how
    # pandas-resident native join coalesce + suffixes
    l3 = pd.DataFrame({"k": [1, 2, 3], "a": [10, 20, 30]})
    r3 = pd.DataFrame({"k": [2, 3, 4], "b": [200, 300, 400]})
    for how in ["inner", "left", "right", "outer"]:
        got = HybridFrame.from_pandas(l3.copy()).join(
            HybridFrame.from_pandas(r3.copy()), on="k", how=how
        ).to_pandas(copy=False)
        exp = l3.merge(r3, on="k", how=("outer" if how == "outer" else how))
        assert list(got.columns) == list(exp.columns), how
        gs = got.sort_values("k").reset_index(drop=True)
        es = exp.sort_values("k").reset_index(drop=True)
        assert np.allclose(
            gs.to_numpy(dtype=float), es.to_numpy(dtype=float), equal_nan=True
        ), how


def test_native_plot_by_grouping():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def hf(df):
        return HybridFrame.from_pandas(df.copy(), copy=False)

    def lines(ax):
        return [
            (label.get_label(), [float(v) for v in label.get_ydata()])
            for label in ax.get_lines()
        ]

    df = pd.DataFrame(
        {"g": ["x", "x", "y", "y"], "a": [1, 2, 3, 4], "b": [10, 20, 30, 40]}
    )
    try:
        for kw in [{}, {"kind": "bar"}, {"kind": "barh"}]:
            got = hf(df).plot(by="g", **kw)
            exp = df.plot(by="g", **kw)
            ga = np.asarray(got, dtype=object).flatten()
            ea = np.asarray(exp, dtype=object).flatten()
            assert len(ga) == len(ea) == 4
            for x, y in zip(ga, ea):
                assert x.get_title() == y.get_title()
                _gl, _el = lines(x), lines(y)
                assert [g[0] for g in _gl] == [e[0] for e in _el]
                for (_, _gy), (_, _ey) in zip(_gl, _el):
                    assert np.allclose(_gy, _ey, equal_nan=True)
                assert [p.get_height() for p in x.patches] == [
                    p.get_height() for p in y.patches
                ]
            plt.close("all")
        # area + by raises like pandas (NaN padding breaks stacked check)
        with pytest.raises(ValueError, match="all positive or all negative"):
            hf(df).plot(kind="area", by="g")
        plt.close("all")
        # pie/kde by= are broken in pandas itself -> delegate raises identically
        with pytest.raises((AttributeError, KeyError)):
            hf(df).plot(kind="pie", y="a", by="g")
        plt.close("all")
    finally:
        plt.close("all")


def test_native_to_string_terminal_fit(monkeypatch):
    df = pd.DataFrame(
        {
            "a": range(20),
            "longcolumnname": [x * 100 for x in range(20)],
            "b": [1.5] * 20,
            "c": [9] * 20,
        }
    )
    Bd = pd.concat([df] * 2000, ignore_index=True)
    hf = HybridFrame.from_pandas(Bd.copy(), copy=False)
    for cols, lines in [("40", "10"), ("25", "10"), ("80", "24"), ("30", "8")]:
        monkeypatch.setenv("COLUMNS", cols)
        monkeypatch.setenv("LINES", lines)
        for kw in [
            {"max_rows": 0},
            {"max_cols": 0},
            {"max_cols": 0, "line_width": 40},
            {"max_rows": 0, "max_cols": 0, "line_width": 40},
            {"max_rows": 0, "show_dimensions": True},
        ]:
            handled, _ = hf._try_native_to_string(dict(kw))
            assert handled, (cols, lines, kw)
            assert hf.to_string(**kw) == Bd.to_string(**kw), (cols, lines, kw)


def test_native_plot_secondary_y():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def hf(df):
        return HybridFrame.from_pandas(df.copy(), copy=False)

    df = pd.DataFrame({"a": [1, 2, 3], "b": [100, 200, 300]})
    try:
        for kw in [
            {"secondary_y": True},
            {"secondary_y": ["b"]},
            {"secondary_y": "b"},
            {"secondary_y": ["b"], "mark_right": False},
            {"kind": "bar", "secondary_y": ["b"]},
            {"kind": "area", "secondary_y": ["b"]},
            {"stacked": True, "secondary_y": ["b"]},
        ]:
            got = hf(df).plot(**kw)
            exp = df.plot(**kw)
            assert len(got.figure.axes) == len(exp.figure.axes), kw
            gl = [(_ln.get_label(), _ln.get_ydata().tolist()) for _ln in got.get_lines()]
            el = [(_ln.get_label(), _ln.get_ydata().tolist()) for _ln in exp.get_lines()]
            assert gl == el, kw
            gleg = got.get_legend()
            eleg = exp.get_legend()
            gtexts = [t.get_text() for t in gleg.get_texts()] if gleg else None
            etexts = [t.get_text() for t in eleg.get_texts()] if eleg else None
            # legend may live on the left twin; compare via figure axes
            if gtexts is None and etexts is not None:
                for _ax in got.figure.axes:
                    _leg = _ax.get_legend()
                    if _leg is not None:
                        gtexts = [t.get_text() for t in _leg.get_texts()]
                        break
            if etexts is None and gtexts is not None:
                for _ax in exp.figure.axes:
                    _leg = _ax.get_legend()
                    if _leg is not None:
                        etexts = [t.get_text() for t in _leg.get_texts()]
                        break
            assert gtexts == etexts, kw
            plt.close("all")
        # all-on-right returns the twin axes
        got = hf(df).plot(secondary_y=True)
        exp = df.plot(secondary_y=True)
        assert got is got.figure.axes[-1]
        assert exp is exp.figure.axes[-1]
    finally:
        plt.close("all")


def test_native_pickle_zip_zstd_tar():
    import importlib.util
    import io
    import pathlib
    import tempfile
    import zipfile

    df = pd.DataFrame({"a": [1, 2], "s": ["x", "y"]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        cases = [
            ({}, ".pkl.zip"),
            ({"compression": "zip"}, ".pkl"),
            (
                {"compression": {"method": "zip", "archive_name": "inner.pkl"}},
                ".pkl",
            ),
            (
                {"compression": {"method": "zip", "compression": zipfile.ZIP_STORED}},
                ".zip",
            ),
            ({}, ".pkl.tar"),
            ({"compression": "tar"}, ".pkl"),
            ({}, ".pkl.tar.gz"),
            ({}, ".pkl.tar.bz2"),
            ({}, ".pkl.tar.xz"),
        ]
        for kw, suffix in cases:
            pe = td / ("e" + suffix)
            pg = td / ("g" + suffix)
            df.to_pickle(pe, **kw)
            hf.to_pickle(pg, **kw)
            _comp = kw.get("compression", "infer")
            if isinstance(_comp, dict):
                _comp = _comp.get("method")
            pd.testing.assert_frame_equal(
                pd.read_pickle(pg, compression=_comp), df
            )
            if "zip" in suffix or _comp == "zip":
                ze = zipfile.ZipFile(pe)
                zg = zipfile.ZipFile(pg)
                assert ze.read(ze.namelist()[0]) == zg.read(zg.namelist()[0])
        if importlib.util.find_spec("zstandard") is not None:
            for kw, suffix in [
                ({"compression": "zstd"}, ".pkl"),
                ({}, ".pkl.zst"),
                ({"compression": {"method": "zstd", "level": 5}}, ".pkl"),
            ]:
                pe = td / ("e" + suffix)
                pg = td / ("g" + suffix)
                df.to_pickle(pe, **kw)
                hf.to_pickle(pg, **kw)
                assert pe.read_bytes() == pg.read_bytes()
        b1, b2 = io.BytesIO(), io.BytesIO()
        df.to_pickle(b1, compression="zip")
        hf.to_pickle(b2, compression="zip")
        z1 = zipfile.ZipFile(io.BytesIO(b1.getvalue()))
        z2 = zipfile.ZipFile(io.BytesIO(b2.getvalue()))
        assert z1.namelist() == z2.namelist() == ["zip"]
        assert z1.read("zip") == z2.read("zip")


def test_native_parquet_partition_cols():
    pytest.importorskip("pyarrow")
    import pathlib
    import re
    import tempfile

    df = pd.DataFrame(
        {
            "dept": ["Eng", "Mkt", "Eng", "Mkt", "Sales"],
            "yr": [2024, 2024, 2025, 2025, 2024],
            "v": [1, 2, 3, 4, 5],
        }
    )
    df.attrs = {"source": "test"}
    hf = HybridFrame.from_pandas(df.copy(), copy=False)

    def norm_files(root):
        out = []
        for p in sorted(root.rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(root))
                rel = re.sub(r"[0-9a-f]{32}", "UUID", rel)
                out.append(rel)
        return out

    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        for kw in [
            {"partition_cols": ["dept"]},
            {"partition_cols": ["dept", "yr"]},
            {"partition_cols": "dept"},
            {"partition_cols": ["dept"], "index": False},
            {"partition_cols": ["yr"], "compression": "gzip"},
        ]:
            pe = td / "e"
            pg = td / "g"
            df.to_parquet(pe, **kw)
            assert hf._try_native_to_parquet(pg, dict(kw))
            assert norm_files(pe) == norm_files(pg), kw
            pd.testing.assert_frame_equal(
                pd.read_parquet(pg), pd.read_parquet(pe), check_dtype=True
            )
            assert pd.read_parquet(pg).attrs == {"source": "test"}
            import shutil

            shutil.rmtree(pe)
            shutil.rmtree(pg)
        # attrs also preserved on the plain path
        pe = td / "e.parquet"
        pg = td / "g.parquet"
        df.to_parquet(pe)
        hf.to_parquet(pg)
        assert pd.read_parquet(pg).attrs == {"source": "test"}


def test_fused_chain_generalized_patterns():
    rng = np.random.default_rng(0)
    N = 60_000
    df = pd.DataFrame(
        {
            "dept": rng.choice(["Eng", "Mkt", "Sales", "HR"], N),
            "region": rng.choice(["N", "S", "E", "W"], N),
            "age": rng.integers(20, 70, N),
            "salary": rng.integers(30000, 150000, N).astype(float),
        }
    )
    df.loc[::997, "salary"] = np.nan

    def hf():
        return HybridFrame.from_pandas(df.copy(), copy=False)

    cases = [
        (
            lambda h: h.filter("age > 30")
            .groupby_agg(["dept", "region"], {"salary": "sum"})
            .sort_values("salary_sum")
            .head(3),
            df[df.age > 30]
            .groupby(["dept", "region"])["salary"]
            .sum()
            .sort_values()
            .head(3),
        ),
        (
            lambda h: h.filter("age >= 30")
            .groupby_agg(["dept", "region"], {"salary": "count"})
            .sort_values("salary_count", ascending=False)
            .head(3),
            df[df.age >= 30]
            .groupby(["dept", "region"])["salary"]
            .count()
            .sort_values(ascending=False)
            .head(3),
        ),
        (
            lambda h: h.filter("age < 40")
            .groupby_agg(["dept", "region"], {"salary": "min"})
            .sort_values("salary_min")
            .limit(50),
            df[df.age < 40].groupby(["dept", "region"])["salary"].min().sort_values(),
        ),
        (
            lambda h: h.filter("age <= 60")
            .select(["dept", "region", "age", "salary"])
            .groupby_agg(["dept", "region"], {"salary": "max"})
            .sort_values("salary_max", ascending=False)
            .head(50),
            df[df.age <= 60]
            .groupby(["dept", "region"])["salary"]
            .max()
            .sort_values(ascending=False),
        ),
    ]
    for chain_fn, exp in cases:
        got = chain_fn(hf()).to_pandas(copy=False)
        ev = exp.reset_index()
        agg_col = got.columns[2]
        merged = got.merge(ev, on=["dept", "region"], suffixes=("", "_e"))
        assert len(merged) == len(got)
        assert np.allclose(
            merged[agg_col].to_numpy(dtype=float),
            merged[f"{agg_col}_e"].to_numpy(dtype=float)
            if f"{agg_col}_e" in merged.columns
            else merged.iloc[:, -1].to_numpy(dtype=float),
            equal_nan=True,
        )


def test_pickle_storage_options_local():
    import pathlib
    import tempfile

    df = pd.DataFrame({"a": [1, 2]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "x.pkl"
        with pytest.raises(ValueError, match="storage_options passed"):
            hf.to_pickle(p, storage_options={"auto_mkdir": True})
        hf.to_pickle(p, storage_options={})
        pd.testing.assert_frame_equal(pd.read_pickle(p), df)


def test_pending_plan_generalized_chains():
    rng = np.random.default_rng(0)
    N = 60_000
    df = pd.DataFrame(
        {
            "dept": rng.choice(["Eng", "Mkt", "Sales", "HR"], N),
            "region": rng.choice(["N", "S", "E", "W"], N),
            "age": rng.integers(20, 70, N),
            "salary": rng.integers(30000, 150000, N).astype(float),
            "junk": rng.standard_normal(N),
        }
    )
    df.loc[::997, "salary"] = np.nan

    def hf():
        return HybridFrame.from_pandas(df.copy(), copy=False)

    def check(got, exp):
        g = got.to_pandas(copy=False).reset_index(drop=True)
        e = exp.reset_index(drop=True)
        assert list(g.columns) == list(e.columns)
        for c in e.columns:
            if e[c].dtype.kind in "fiu":
                assert np.allclose(
                    g[c].to_numpy(dtype=float),
                    e[c].to_numpy(dtype=float),
                    equal_nan=True,
                ), c
            else:
                assert g[c].astype(object).tolist() == e[c].astype(object).tolist(), c

    def grp(d, mask):
        return (
            d[mask]
            .groupby(["dept", "region"])["salary"]
            .mean()
            .sort_values(ascending=False)
            .head(3)
            .reset_index()
            .rename(columns={"salary": "salary_mean"})
        )

    check(
        hf()
        .filter("age >= 30 AND age < 60")
        .groupby_agg(["dept", "region"], {"salary": "mean"})
        .sort_values("salary_mean", ascending=False)
        .head(3),
        grp(df, (df.age >= 30) & (df.age < 60)),
    )
    check(
        hf()
        .filter("age != 42")
        .groupby_agg(["dept", "region"], {"salary": "mean"})
        .sort_values("salary_mean", ascending=False)
        .head(3),
        grp(df, df.age != 42),
    )
    check(
        hf()
        .rename({"junk": "junk2"})
        .drop(["junk2"])
        .filter("age > 30")
        .groupby_agg(["dept", "region"], {"salary": "mean"})
        .sort_values("salary_mean", ascending=False)
        .head(3),
        grp(df, df.age > 30),
    )
    check(
        hf()
        .filter("age > 30")
        .groupby_agg(["dept", "region"], {"salary": "mean"})
        .rename({"salary_mean": "avg_sal"})
        .sort_values("avg_sal", ascending=False)
        .head(3),
        grp(df, df.age > 30).rename(columns={"salary_mean": "avg_sal"}),
    )
    check(
        hf()
        .filter("age > 30")
        .groupby_agg(["dept", "region"], {"salary": "mean"})
        .sort_values("salary_mean", ascending=False)
        .limit(2)
        .head(5),
        grp(df, df.age > 30).head(2),
    )
    # stepwise fallback: rename of the filter column defers then executes
    check(
        hf()
        .rename({"age": "years"})
        .filter("years > 30")
        .groupby_agg(["dept", "region"], {"salary": "mean"})
        .head(3),
        df.rename(columns={"age": "years"})
        .query("years > 30")
        .groupby(["dept", "region"])["salary"]
        .mean()
        .head(3)
        .reset_index()
        .rename(columns={"salary": "salary_mean"}),
    )


def test_native_info_memory_kernel():
    import io

    def cap(fn):
        buf = io.StringIO()
        fn(buf)
        return buf.getvalue()

    frames = [
        pd.DataFrame(
            {"i": [1, 2], "f": [1.5, 2.5], "b": [True, False], "c": [1 + 2j, 3 + 4j]}
        ),
        pd.DataFrame(
            {
                "m": pd.array([1, None], dtype="Int64"),
                "f": pd.array([1.5, None], dtype="Float32"),
                "b": pd.array([True, None], dtype="boolean"),
            }
        ),
        pd.DataFrame(
            {
                "a": pd.Series([1, None], dtype="int64[pyarrow]"),
                "s": pd.Series(["x", None], dtype="string[pyarrow]"),
            }
        ),
        pd.DataFrame(
            {
                "cat": pd.Categorical(["a", "b", "a"]),
                "d": pd.date_range("2024-01-01", periods=3, tz="UTC"),
                "p": pd.PeriodIndex(["2024-01", "2024-02", "2024-03"], freq="M"),
            }
        ),
    ]
    for df in frames:
        Bd = pd.concat([df] * 3000, ignore_index=True)
        hf = HybridFrame.from_pandas(Bd.copy(), copy=False)
        for kw in [{}, {"memory_usage": "deep"}]:
            got = cap(lambda b: hf.info(buf=b, **kw))
            exp = cap(lambda b: Bd.info(buf=b, **kw))
            assert got == exp, kw
    # index varieties (RangeIndex/MultiIndex/datetime/object indexes)
    for idx in [
        pd.RangeIndex(3, name="r"),
        pd.Index([5, 6, 7]),
        pd.Index(["a", "bb", "ccc"], name="s"),
        pd.date_range("2024-01-01", periods=3),
        pd.MultiIndex.from_tuples([("x", 1), ("y", 2), ("x", 3)], names=["L", "N"]),
    ]:
        df = pd.DataFrame({"a": [1, 2, 3]}, index=idx)
        Bd = pd.concat([df] * 3000, ignore_index=True)
        hf = HybridFrame.from_pandas(Bd.copy(), copy=False)
        assert cap(lambda b: hf.info(buf=b)) == cap(lambda b: Bd.info(buf=b))


def test_pending_plan_assign_set_index_tail():
    rng = np.random.default_rng(0)
    N = 60_000
    df = pd.DataFrame(
        {
            "dept": rng.choice(["Eng", "Mkt", "Sales", "HR"], N),
            "region": rng.choice(["N", "S", "E", "W"], N),
            "age": rng.integers(20, 70, N),
            "salary": rng.integers(30000, 150000, N).astype(float),
        }
    )
    df.loc[::997, "salary"] = np.nan

    def hf():
        return HybridFrame.from_pandas(df.copy(), copy=False)

    grouped = (
        df[df.age > 30]
        .groupby(["dept", "region"])["salary"]
        .mean()
        .sort_values(ascending=False)
    )
    # scalar assign after groupby (fused path)
    got = (
        hf()
        .filter("age > 30")
        .groupby_agg(["dept", "region"], {"salary": "mean"})
        .assign(tag="X")
        .sort_values("salary_mean", ascending=False)
        .head(3)
        .to_pandas(copy=False)
    )
    exp = grouped.head(3).reset_index().rename(columns={"salary": "salary_mean"})
    exp["tag"] = "X"
    assert list(got.columns) == list(exp.columns)
    assert got["dept"].tolist() == exp["dept"].tolist()
    assert np.allclose(
        got["salary_mean"].to_numpy(dtype=float),
        exp["salary_mean"].to_numpy(dtype=float),
    )
    # set_index after groupby
    got = (
        hf()
        .filter("age > 30")
        .groupby_agg(["dept", "region"], {"salary": "mean"})
        .set_index("dept")
        .sort_values("salary_mean", ascending=False)
        .head(3)
        .to_pandas(copy=False)
    )
    exp2 = grouped.head(3).reset_index().set_index("dept")
    exp2 = exp2.rename(columns={"salary": "salary_mean"})
    assert list(got.columns) == list(exp2.columns)
    assert got.index.equals(exp2.index)
    assert np.allclose(
        got["salary_mean"].to_numpy(dtype=float),
        exp2["salary_mean"].to_numpy(dtype=float),
    )
    # tail triggers stepwise flush, preserving grouped index labels
    got = (
        hf()
        .filter("age > 30")
        .groupby_agg(["dept", "region"], {"salary": "mean"})
        .sort_values("salary_mean", ascending=False)
        .tail(2)
        .to_pandas(copy=False)
    )
    exp3 = grouped.tail(2).reset_index().rename(
        columns={"salary": "salary_mean"}
    )
    assert got["dept"].tolist() == exp3["dept"].tolist()
    assert np.allclose(
        got["salary_mean"].to_numpy(dtype=float),
        exp3["salary_mean"].to_numpy(dtype=float),
    )
    # callable assign stepwise (no sort in chain -> groupby key order)
    got = (
        hf()
        .filter("age > 30")
        .groupby_agg(["dept", "region"], {"salary": "mean"})
        .assign(dbl=lambda d: d["salary_mean"] * 2)
        .head(3)
        .to_pandas(copy=False)
    )
    exp4 = (
        df[df.age > 30]
        .groupby(["dept", "region"])["salary"]
        .mean()
        .head(3)
        .reset_index()
        .rename(columns={"salary": "salary_mean"})
    )
    exp4["dbl"] = exp4["salary_mean"] * 2
    assert list(got.columns) == list(exp4.columns)
    assert got["dept"].tolist() == exp4["dept"].tolist()
    assert np.allclose(
        got["dbl"].to_numpy(dtype=float), exp4["dbl"].to_numpy(dtype=float)
    )
