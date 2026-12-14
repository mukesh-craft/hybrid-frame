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

    # HF never leaks pandas' pct_change FutureWarning (any route),
    # while values keep pandas' pad-fill semantics.
    assert len(count_warnings(lambda: HybridFrame.from_pandas(df_nan.copy()))) == 0
    assert len(count_warnings(lambda: HybridFrame.from_parquet(p))) == 0
    assert len(count_warnings(lambda: HybridFrame.from_pandas(df_ok.copy()))) == 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = df_nan.pct_change()["a"].tolist()
    got = HybridFrame.from_pandas(df_nan.copy()).pct_change().to_pandas(copy=False)
    assert np.allclose(got["a"].to_numpy(dtype=float), np.array(expected, dtype=float), equal_nan=True)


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


def test_to_xarray_edge_cases_native():
    xr = pytest.importorskip("xarray")

    def check(df):
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        native = hf._try_native_to_xarray()
        assert native is not None  # no pandas delegation for this subset
        xr.testing.assert_identical(df.to_xarray(), native)
        xr.testing.assert_identical(df.to_xarray(), hf.to_xarray())

    mi = pd.MultiIndex.from_tuples([("x", 1), ("x", 2), ("y", 1)], names=["a", "b"])
    # single-index name collides with a column (column overwrites coord)
    check(pd.DataFrame({"a": [1, 2, 3]}, index=pd.Index([10, 20, 30], name="a")))
    # unnamed index with a column literally named "index"
    check(pd.DataFrame({"index": [7, 8]}))
    # MI level name collides with a column (column becomes 2-D coord)
    check(pd.DataFrame({"a": [1.0, 2.0, 3.0], "v": [4.0, 5.0, 6.0]}, index=mi))
    # MI duplicate level names (single dimension survives)
    check(
        pd.DataFrame(
            {"v": [1.0, 2.0]},
            index=pd.MultiIndex.from_tuples([("x", 1), ("y", 2)], names=["a", "a"]),
        )
    )
    # MI with a missing (NaN) level entry: negative code wraps, as in xarray
    check(
        pd.DataFrame(
            {"v": [1.0, 2.0, 3.0]},
            index=pd.MultiIndex.from_arrays(
                [["x", None, "y"], [1, 2, 1]], names=["L", "N"]
            ),
        )
    )
    # partial MI grids across dtypes + 3 levels
    mi9 = pd.MultiIndex.from_tuples([("x", 1), ("y", 2)], names=["L", "N"])
    check(
        pd.DataFrame(
            {
                "b": [True, False],
                "t": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                "o": ["p", "q"],
                "i": [5, 6],
                "f": [1.5, 2.5],
                "m": pd.array([1, None], dtype="Int64"),
                "c": [1 + 2j, 3 + 4j],
            },
            index=mi9,
        )
    )
    check(
        pd.DataFrame(
            {"v": [1.0, 2.0]},
            index=pd.MultiIndex.from_tuples(
                [("x", 1, "p"), ("y", 2, "q")], names=["L", "N", "S"]
            ),
        )
    )
    # unused levels / categories are dropped like xarray's cleanup
    check(
        pd.DataFrame(
            {"v": [1.0, 2.0]},
            index=pd.MultiIndex(
                levels=[["x", "y", "UNUSED"], [1, 2]],
                codes=[[0, 1], [0, 1]],
                names=["L", "N"],
            ),
        )
    )


def test_to_xarray_error_parity_native():
    pytest.importorskip("xarray")
    # duplicate columns: native raises xarray's exact ValueError
    df = pd.DataFrame([[1, 2], [3, 4]], columns=["a", "a"])
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    with pytest.raises(ValueError, match="non-unique columns"):
        hf.to_xarray()
    # duplicate MI tuples
    df2 = pd.DataFrame(
        {"v": [1.0, 2.0]},
        index=pd.MultiIndex.from_tuples([("x", 1), ("x", 1)], names=["L", "N"]),
    )
    hf2 = HybridFrame.from_pandas(df2.copy(), copy=False)
    with pytest.raises(
        ValueError, match="non-unique MultiIndex into xarray"
    ):
        hf2.to_xarray()


def test_xr_flat_indices_kernel():
    from hybrid_frame import _core

    if not hasattr(_core, "xr_flat_indices"):
        pytest.skip("Rust kernel unavailable")
    codes = np.array([0, -1, 1, 0, 1, 0], dtype=np.int64)
    flat = np.frombuffer(
        _core.xr_flat_indices(codes, [2, 2], 3), dtype=np.int64
    )
    assert flat.tolist() == [0, 3, 2]
    with pytest.raises(ValueError):
        _core.xr_flat_indices(codes, [2, 2], 2)


def test_merge_int_key_stays_int_plain_numpy():
    # L5: plain-numeric native join must not promote a complete int
    # key to float64 on right/outer merges.
    rng = np.random.default_rng(0)
    n = 20_000
    left = pd.DataFrame(
        {"k": rng.integers(0, 10_000, n), "a": rng.standard_normal(n)}
    )
    right = pd.DataFrame(
        {"k": np.arange(5_000, 15_000), "b": rng.standard_normal(10_000)}
    )
    for how in ("right", "outer", "inner", "left"):
        got = (
            HybridFrame.from_pandas(left.copy(), copy=False)
            .merge(HybridFrame.from_pandas(right.copy(), copy=False), on="k", how=how)
            .to_pandas(copy=False)
        )
        assert got["k"].dtype.kind in "iu", (how, got["k"].dtype)
        exp = left.merge(right, on="k", how=how)
        assert len(got) == len(exp)


def test_groupby_numeric_only_kwarg():
    df = pd.DataFrame(
        {"g": ["x", "x", "y"], "v": [1.0, 2.0, 3.0], "s": ["a", "b", "c"]}
    )
    got = (
        HybridFrame.from_pandas(df.copy(), copy=False)
        .groupby("g")
        .mean(numeric_only=True)
        .to_pandas(copy=False)
    )
    assert got["v_mean"].tolist() == [1.5, 3.0]
    # numeric_only=False aggregates strings too -> pandas TypeError parity
    with pytest.raises(TypeError):
        HybridFrame.from_pandas(df.copy(), copy=False).groupby("g").mean(
            numeric_only=False
        )
    with pytest.raises(TypeError, match="unexpected keyword"):
        HybridFrame.from_pandas(df.copy(), copy=False).groupby("g").mean(bogus=True)


def test_filter_backtick_quoted_identifier():
    df = pd.DataFrame({'we"ird': [1, 2, 3], "a": [5, 6, 7]})
    for expr in ('"we""ird" > 1', '`we"ird` > 1'):
        out = (
            HybridFrame.from_pandas(df.copy(), copy=False)
            .filter(expr)
            .to_pandas(copy=False)
        )
        assert out["a"].tolist() == [6, 7]


def test_all_null_parquet_column_head_tail(tmp_path):
    p = tmp_path / "n.parquet"
    pd.DataFrame(
        {"x": pd.Series([None] * 4, dtype=object), "v": [1, 2, 3, 4]}
    ).to_parquet(p)
    for make in (
        lambda: HybridFrame.from_parquet(p).head(2),
        lambda: HybridFrame.from_parquet(p).tail(2),
    ):
        out = make().to_pandas(copy=False)
        assert out["x"].dtype == object
        assert out["x"].tolist() == [None, None]


def test_to_parquet_fastparquet_gated_native(tmp_path):
    pytest.importorskip("fastparquet")
    df = pd.DataFrame(
        {"i": [1, 2, 3], "f": [1.5, 2.5, 3.5], "s": ["a", "bb", "ccc"]},
        index=pd.Index([10, 20, 30], name="idx"),
    )
    df.attrs = {"k": "v"}
    ph = tmp_path / "hf.parquet"
    pp = tmp_path / "pd.parquet"
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    assert hf._try_native_to_parquet(ph, {"engine": "fastparquet"}) is True
    df.to_parquet(pp, engine="fastparquet")
    for eng in ("fastparquet", "pyarrow"):
        a = pd.read_parquet(ph, engine=eng)
        b = pd.read_parquet(pp, engine=eng)
        pd.testing.assert_frame_equal(a, b)
        assert a.attrs == {"k": "v"}
    # outside the gate: delegate (timedelta), pandas-identical result
    df2 = pd.DataFrame({"td": pd.to_timedelta(["1 days", "2 days"])})
    hf2 = HybridFrame.from_pandas(df2.copy(), copy=False)
    assert hf2._try_native_to_parquet(tmp_path / "t.parquet", {"engine": "fastparquet"}) is False
    hf2.to_parquet(tmp_path / "t2.parquet", engine="fastparquet")
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "t2.parquet", engine="fastparquet"),
        df2.to_parquet(tmp_path / "t3.parquet", engine="fastparquet") or df2,
    )


def _plot_collections(ax):
    flat = ax.ravel() if hasattr(ax, "ravel") else [ax]
    out = []
    for a in flat:
        for c in a.collections:
            off = c.get_offsets()
            filled = np.ma.filled(off, np.nan) if np.ma.isMaskedArray(off) else off
            mask = (
                np.ma.getmaskarray(off) if np.ma.isMaskedArray(off) else None
            )
            out.append((a.get_title(), a.get_xlabel(), a.get_ylabel(), filled, mask))
    return out


def test_plot_scatter_hexbin_by_native():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    df = pd.DataFrame(
        {
            "g": ["x", "x", "y", "y", "z", "z"],
            "x": [1, 2, 3, 4, 5, 6],
            "y": [5, 6, 7, 8, 9, 10],
        }
    )
    for kind in ("scatter", "hexbin"):
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        native = hf._try_native_plot(
            (), {"kind": kind, "x": "x", "y": "y", "by": "g"}
        )
        assert native is not None  # handled natively, not delegated
        exp = _plot_collections(df.plot(kind=kind, x="x", y="y", by="g"))
        got = _plot_collections(native)
        assert len(exp) == len(got)
        for (et, exl, eyl, eoff, emask), (gt, gxl, gyl, goff, gmask) in zip(exp, got):
            assert (et, exl, eyl) == (gt, gxl, gyl)
            assert np.allclose(eoff, goff, equal_nan=True)
            assert (emask is None and gmask is None) or (
                emask is not None
                and gmask is not None
                and bool((emask == gmask).all())
            )
    # normal names: pandas KeyError parity (bug-for-bug)
    df2 = pd.DataFrame({"g": ["gx", "gy"], "a": [1, 2], "b": [3, 4]})
    with pytest.raises(KeyError):
        df2.plot(kind="scatter", x="a", y="b", by="g")
    with pytest.raises(KeyError):
        HybridFrame.from_pandas(df2.copy(), copy=False).plot(
            kind="scatter", x="a", y="b", by="g"
        )


def test_to_parquet_rust_writer_gated(tmp_path):
    import pyarrow.parquet as pq

    df = pd.DataFrame(
        {
            "i": [1, 2, 3000000000],
            "f": [1.5, np.nan, -2.25],
            "b": [True, False, True],
            "s": ["aa", None, "ccc"],
        }
    )
    p = tmp_path / "rust.parquet"
    HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(
        p, index=False, compression=None
    )
    assert pq.read_metadata(p).created_by.startswith("hybrid-frame rust writer")
    for eng in ("pyarrow", "fastparquet"):
        pytest.importorskip("fastparquet") if eng == "fastparquet" else None
        back = pd.read_parquet(p, engine=eng)
        pd.testing.assert_frame_equal(back, df)
    # masked int column now routes through the Rust writer too
    # (metadata-driven Int64 restoration, pairwise-verified in
    # test_to_parquet_rust_writer_masked_and_multiindex)
    df2 = pd.DataFrame({"i": pd.array([1, None], dtype="Int64")})
    p2 = tmp_path / "masked.parquet"
    HybridFrame.from_pandas(df2.copy(), copy=False).to_parquet(
        p2, index=False, compression=None
    )
    assert pq.read_metadata(p2).created_by.startswith("hybrid-frame rust writer")
    pd.testing.assert_frame_equal(pd.read_parquet(p2), df2)


def test_to_parquet_rust_writer_index_and_codecs(tmp_path):
    import pyarrow.parquet as pq

    base = pd.DataFrame(
        {"i": [1, 2, 3], "f": [1.5, np.nan, 2.5], "s": ["a", None, "ccc"]}
    )
    cases = [
        ("range_unnamed", base, {}),
        ("range_named", base.set_index(pd.RangeIndex(3, name="r")), {}),
        ("int_named", base.set_index(pd.Index([10, 20, 30], name="idx")), {}),
        ("str_named", base.set_index(pd.Index(["p", "q", "r"], name="label")), {}),
        ("gzip", base, {"index": False, "compression": "gzip"}),
        ("snappy", base, {"index": False, "compression": "snappy"}),
        (
            "kinds32",
            pd.DataFrame(
                {
                    "i32": np.array([1, 2, 3], dtype=np.int32),
                    "u32": np.array([1, 2, 3000000000], dtype=np.uint32),
                    "f32": np.array([1.5, 2.5, 3.5], dtype=np.float32),
                }
            ),
            {"index": False, "compression": "gzip"},
        ),
    ]
    for label, df, kw in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine, **kw)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref, **kw)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )


def test_to_parquet_rust_writer_timestamps(tmp_path):
    import pyarrow.parquet as pq

    idx = pd.date_range("2024-01-01", periods=4, freq="h")
    cases = [
        ("ns", pd.DataFrame({"t": idx, "v": [1, 2, 3, 4]})),
        ("us", pd.DataFrame({"t": idx.astype("datetime64[us]"), "v": [1, 2, 3, 4]})),
        ("ms", pd.DataFrame({"t": idx.astype("datetime64[ms]"), "v": [1, 2, 3, 4]})),
        (
            "nat",
            pd.DataFrame(
                {"t": pd.Series(idx).mask([False, True, False, False]), "v": [1, 2, 3, 4]}
            ),
        ),
        (
            "tzutc",
            pd.DataFrame(
                {
                    "t": pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC"),
                    "v": [1, 2, 3, 4],
                }
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine, index=False)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref, index=False)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )


def test_to_parquet_rust_writer_datetime_index(tmp_path):
    import pyarrow.parquet as pq

    idx = pd.date_range("2024-01-01", periods=4, freq="h")
    df = pd.DataFrame({"v": [1, 2, 3, 4]}, index=pd.Index(idx, name="t"))
    mine = tmp_path / "mine.parquet"
    ref = tmp_path / "ref.parquet"
    HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df.to_parquet(ref)
    for eng in ("pyarrow", "fastparquet"):
        if eng == "fastparquet":
            pytest.importorskip("fastparquet")
        pd.testing.assert_frame_equal(
            pd.read_parquet(mine, engine=eng), pd.read_parquet(ref, engine=eng)
        )


def test_to_parquet_rust_writer_dictionary_strings(tmp_path):
    import pyarrow.parquet as pq

    df = pd.DataFrame(
        {
            "s": ["aa", "bb", "aa", "cc", None, "aa"],
            "n": [1, 2, 3, 4, 5, 6],
        }
    )
    mine = tmp_path / "mine.parquet"
    ref = tmp_path / "ref.parquet"
    HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine, index=False)
    md = pq.read_metadata(mine)
    assert md.created_by.startswith("hybrid-frame rust writer")
    assert md.row_group(0).column(0).encodings == (
        "PLAIN",
        "RLE",
        "RLE_DICTIONARY",
    )
    df.to_parquet(ref, index=False)
    for eng in ("pyarrow", "fastparquet"):
        if eng == "fastparquet":
            pytest.importorskip("fastparquet")
        pd.testing.assert_frame_equal(
            pd.read_parquet(mine, engine=eng),
            pd.read_parquet(ref, engine=eng),
        )


def test_to_parquet_rust_writer_masked_and_multiindex(tmp_path):
    import pyarrow.parquet as pq

    cases = [
        (
            "masked",
            pd.DataFrame(
                {
                    "i": pd.array([1, None, 3], dtype="Int64"),
                    "b": pd.array([True, None, False], dtype="boolean"),
                    "f": pd.array([1.5, None, 2.5], dtype="Float64"),
                }
            ),
            {"index": False},
        ),
        (
            "mi_named",
            pd.DataFrame(
                {"v": [1, 2, 3]},
                index=pd.MultiIndex.from_tuples(
                    [("x", 1), ("y", 2), ("x", 3)], names=["L", "N"]
                ),
            ),
            {},
        ),
        (
            "mi_unnamed",
            pd.DataFrame(
                {"v": [1, 2, 3]},
                index=pd.MultiIndex.from_tuples([("x", 1), ("y", 2), ("x", 3)]),
            ),
            {},
        ),
    ]
    for label, df, kw in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine, **kw)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref, **kw)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )


def test_to_parquet_rust_writer_decimal_and_date(tmp_path):
    from decimal import Decimal

    import pyarrow.parquet as pq

    cases = [
        (
            "decimal",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [Decimal("4.56"), Decimal("-1.20"), None], dtype=object
                    ),
                    "v": [1, 2, 3],
                }
            ),
        ),
        (
            "date",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [
                            pd.Timestamp("2024-01-02").date(),
                            pd.Timestamp("2023-12-31").date(),
                            None,
                        ],
                        dtype=object,
                    )
                }
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(
            mine, index=False, compression="gzip"
        )
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref, index=False, compression="gzip")
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )


def test_to_parquet_rust_writer_timedelta_arrow(tmp_path):
    import pyarrow.parquet as pq

    cases = [
        (
            "timedelta",
            pd.DataFrame({"x": pd.to_timedelta(["1 days", None, "3 days"])}),
        ),
        (
            "arrow_double",
            pd.DataFrame(
                {"x": pd.Series([1.5, None, 2.5], dtype="double[pyarrow]")}
            ),
        ),
        (
            "arrow_int64_noNA",
            pd.DataFrame({"x": pd.Series([1, 2, 3], dtype="int64[pyarrow]")}),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(
            mine, index=False
        )
        md = pq.read_metadata(mine)
        assert md.created_by.startswith("hybrid-frame rust writer"), label
        assert b"ARROW:schema" in (md.metadata or {}), label
        df.to_parquet(ref, index=False)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )


def test_to_parquet_rust_writer_partitions(tmp_path):
    import pyarrow.parquet as pq

    def sorted_read(path, eng):
        back = pd.read_parquet(path, engine=eng)
        return back.sort_values(list(back.columns), kind="mergesort").reset_index(
            drop=True
        )

    cases = [
        (
            "str",
            pd.DataFrame({"g": ["a", "b", "a"], "v": [1, 2, 3]}),
            {"partition_cols": "g"},
        ),
        (
            "int_gzip",
            pd.DataFrame({"g": [10, 20, 10], "v": [1, 2, 3]}),
            {"partition_cols": "g", "compression": "gzip"},
        ),
        (
            "multi",
            pd.DataFrame({"g1": ["a", "a", "b"], "g2": [1, 1, 2], "v": [1, 2, 3]}),
            {"partition_cols": ["g1", "g2"]},
        ),
    ]
    for label, df, kw in cases:
        mine = tmp_path / f"{label}-mine"
        ref = tmp_path / f"{label}-ref"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(
            mine, index=False, **kw
        )
        parts = sorted(mine.rglob("part-0.parquet"))
        assert parts, label
        assert pq.read_metadata(parts[0]).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref, index=False, **kw)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                sorted_read(mine, eng), sorted_read(ref, eng)
            )
    # null partition value: pyarrow reader rejects BOTH files identically
    df = pd.DataFrame(
        {"g": pd.Series(["a", None, "a"], dtype=object), "v": [1, 2, 3]}
    )
    mine = tmp_path / "null-mine"
    ref = tmp_path / "null-ref"
    HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(
        mine, partition_cols="g", index=False
    )
    assert (mine / "g=__HIVE_DEFAULT_PARTITION__" / "part-0.parquet").exists()
    df.to_parquet(ref, partition_cols="g", index=False)
    pytest.importorskip("fastparquet")
    pd.testing.assert_frame_equal(
        sorted_read(mine, "fastparquet"), sorted_read(ref, "fastparquet")
    )


def test_to_parquet_rust_writer_zstd(tmp_path):
    import pyarrow.parquet as pq

    df = pd.DataFrame(
        {
            "i": [1, 2, 3000000000],
            "s": ["aa", "bb", "aa"],
            "f": [1.5, np.nan, 2.5],
        }
    )
    mine = tmp_path / "mine.parquet"
    ref = tmp_path / "ref.parquet"
    HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(
        mine, index=False, compression="zstd"
    )
    md = pq.read_metadata(mine)
    assert md.created_by.startswith("hybrid-frame rust writer")
    assert md.row_group(0).column(0).compression == "ZSTD"
    df.to_parquet(ref, index=False, compression="zstd")
    for eng in ("pyarrow", "fastparquet"):
        if eng == "fastparquet":
            pytest.importorskip("fastparquet")
        pd.testing.assert_frame_equal(
            pd.read_parquet(mine, engine=eng),
            pd.read_parquet(ref, engine=eng),
        )


def test_to_parquet_rust_writer_brotli(tmp_path):
    import pyarrow.parquet as pq

    df = pd.DataFrame(
        {
            "i": [1, 2, 3000000000],
            "s": ["aa", "bb", "aa"],
            "f": [1.5, np.nan, 2.5],
        }
    )
    mine = tmp_path / "mine.parquet"
    ref = tmp_path / "ref.parquet"
    HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(
        mine, index=False, compression="brotli"
    )
    md = pq.read_metadata(mine)
    assert md.created_by.startswith("hybrid-frame rust writer")
    assert md.row_group(0).column(0).compression == "BROTLI"
    df.to_parquet(ref, index=False, compression="brotli")
    for eng in ("pyarrow", "fastparquet"):
        if eng == "fastparquet":
            pytest.importorskip("fastparquet")
            pytest.importorskip("brotli")
        pd.testing.assert_frame_equal(
            pd.read_parquet(mine, engine=eng),
            pd.read_parquet(ref, engine=eng),
        )


def test_to_parquet_rust_writer_lz4(tmp_path):
    import pyarrow.parquet as pq

    df = pd.DataFrame(
        {
            "i": [1, 2, 3000000000],
            "s": ["aa", "bb", "aa"],
            "f": [1.5, np.nan, 2.5],
        }
    )
    mine = tmp_path / "mine.parquet"
    ref = tmp_path / "ref.parquet"
    HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(
        mine, index=False, compression="lz4"
    )
    md = pq.read_metadata(mine)
    assert md.created_by.startswith("hybrid-frame rust writer")
    assert md.row_group(0).column(0).compression == "LZ4"
    df.to_parquet(ref, index=False, compression="lz4")
    for eng in ("pyarrow", "fastparquet"):
        if eng == "fastparquet":
            pytest.importorskip("fastparquet")
        pd.testing.assert_frame_equal(
            pd.read_parquet(mine, engine=eng),
            pd.read_parquet(ref, engine=eng),
        )


def test_to_parquet_rust_writer_string_dtype(tmp_path):
    import pyarrow.parquet as pq

    for storage in ("python", "pyarrow"):
        df = pd.DataFrame(
            {
                "x": pd.Series(
                    ["aa", "bb", "aa", None], dtype=f"string[{storage}]"
                ),
                "v": [1, 2, 3, 4],
            }
        )
        mine = tmp_path / f"mine-{storage}.parquet"
        ref = tmp_path / f"ref-{storage}.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(
            mine, index=False
        )
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), storage
        df.to_parquet(ref, index=False)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )


def test_to_parquet_rust_writer_s_unit_timestamp(tmp_path):
    import pyarrow.parquet as pq

    df = pd.DataFrame(
        {
            "t": pd.date_range("2024-01-01", periods=4, freq="h").astype(
                "datetime64[s]"
            ),
            "v": [1, 2, 3, 4],
        }
    )
    mine = tmp_path / "mine.parquet"
    ref = tmp_path / "ref.parquet"
    HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine, index=False)
    assert pq.read_metadata(mine).created_by.startswith(
        "hybrid-frame rust writer"
    )
    df.to_parquet(ref, index=False)
    for eng in ("pyarrow", "fastparquet"):
        if eng == "fastparquet":
            pytest.importorskip("fastparquet")
        pd.testing.assert_frame_equal(
            pd.read_parquet(mine, engine=eng),
            pd.read_parquet(ref, engine=eng),
        )


def test_to_parquet_rust_writer_period(tmp_path):
    import pyarrow.parquet as pq

    cases = [
        ("D", pd.period_range("2024-01-01", periods=3, freq="D")),
        ("M", pd.period_range("2024-01", periods=3, freq="M")),
        ("Q", pd.period_range("2024Q1", periods=2, freq="Q")),
    ]
    for label, idx in cases:
        df = pd.DataFrame({"x": idx, "v": [1, 2, 3][: len(idx)]})
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine, index=False)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref, index=False)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )


def test_to_parquet_rust_writer_schema_kwarg(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    cases = [
        (
            "int64",
            pd.DataFrame({"x": pd.array([1, 2, 3], dtype="Int64")}),
            pa.schema([("x", pa.int64())]),
        ),
        (
            "string",
            pd.DataFrame({"x": ["aa", "bb", "aa"]}),
            pa.schema([("x", pa.string())]),
        ),
        (
            "duration",
            pd.DataFrame({"x": pd.to_timedelta(["1 days", "2 days"])}),
            pa.schema([("x", pa.duration("ns"))]),
        ),
    ]
    for label, df, sch in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(
            mine, index=False, schema=sch
        )
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref, index=False, schema=sch)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )


def test_to_parquet_rust_writer_tz_aware(tmp_path):
    import pyarrow.parquet as pq

    cases = [
        (
            "ny_col",
            pd.DataFrame(
                {
                    "t": pd.date_range(
                        "2024-03-10", periods=4, freq="3h", tz="America/New_York"
                    ),
                    "v": [1, 2, 3, 4],
                }
            ),
            {"index": False},
        ),
        (
            "tokyo_col",
            pd.DataFrame(
                {
                    "t": pd.date_range(
                        "2024-01-01", periods=3, freq="5h", tz="Asia/Tokyo"
                    ),
                    "v": [1, 2, 3],
                }
            ),
            {"index": False},
        ),
        (
            "ny_index",
            pd.DataFrame(
                {"v": [1, 2, 3, 4]},
                index=pd.date_range(
                    "2024-03-10", periods=4, freq="3h", tz="America/New_York"
                ).rename("t"),
            ),
            {},
        ),
    ]
    for label, df, kw in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine, **kw)
        md = pq.read_metadata(mine)
        assert md.created_by.startswith("hybrid-frame rust writer"), label
        assert b"ARROW:schema" in (md.metadata or {}), label
        df.to_parquet(ref, **kw)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )


def test_to_parquet_rust_writer_tz_units(tmp_path):
    import pyarrow.parquet as pq

    cases = [
        (
            "tz_s_col",
            pd.DataFrame(
                {
                    "t": pd.date_range(
                        "2024-01-01", periods=3, freq="h", tz="America/New_York"
                    ).astype("datetime64[s, America/New_York]"),
                    "v": [1, 2, 3],
                }
            ),
            {"index": False},
        ),
        (
            "tz_us_col",
            pd.DataFrame(
                {
                    "t": pd.date_range(
                        "2024-01-01", periods=3, freq="h", tz="Asia/Tokyo"
                    ).astype("datetime64[us, Asia/Tokyo]"),
                    "v": [1, 2, 3],
                }
            ),
            {"index": False},
        ),
        (
            "tz_s_index",
            pd.DataFrame(
                {"v": [1, 2, 3]},
                index=pd.date_range(
                    "2024-01-01", periods=3, freq="h", tz="Asia/Tokyo"
                )
                .astype("datetime64[s, Asia/Tokyo]")
                .rename("t"),
            ),
            {},
        ),
    ]
    for label, df, kw in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine, **kw)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref, **kw)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )


def test_to_parquet_rust_writer_schema_casts(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    cases = [
        (
            "float_to_int64",
            pd.DataFrame({"x": [1.0, 2.0, 3.0]}),
            pa.schema([("x", pa.int64())]),
        ),
        (
            "int_to_float64",
            pd.DataFrame({"x": [1, 2, 3]}),
            pa.schema([("x", pa.float64())]),
        ),
        (
            "ns_to_us",
            pd.DataFrame(
                {"x": pd.date_range("2024-01-01", periods=3, freq="h")}
            ),
            pa.schema([("x", pa.timestamp("us"))]),
        ),
    ]
    for label, df, sch in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(
            mine, index=False, schema=sch
        )
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref, index=False, schema=sch)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )


def test_memory_usage_native_matches_pandas():
    frames = [
        pd.DataFrame({"i": [1, 2], "f": [1.5, 2.5]}),
        pd.DataFrame(
            {
                "m": pd.array([1, None], dtype="Int64"),
                "b": pd.array([True, None], dtype="boolean"),
            }
        ),
        pd.DataFrame(
            {
                "a": pd.Series([1, None], dtype="int64[pyarrow]"),
                "s": pd.Series(["x", None], dtype="string[pyarrow]"),
            }
        ),
        pd.DataFrame({"c": pd.Categorical(["a", "b", "a"])}),
    ]
    for df in frames:
        Bd = pd.concat([df] * 2000, ignore_index=True)
        hf = HybridFrame.from_pandas(Bd.copy(), copy=False)
        for deep in (False, True):
            for idxflag in (True, False):
                pd.testing.assert_series_equal(
                    hf.memory_usage(index=idxflag, deep=deep),
                    Bd.memory_usage(index=idxflag, deep=deep),
                )


def test_to_parquet_rust_writer_lists(tmp_path):
    import pyarrow.parquet as pq

    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series([[1, 2], [], None, [3]], dtype=object),
                    "v": [1, 2, 3, 4],
                }
            ),
            {},
        ),
        (
            "strs",
            pd.DataFrame(
                {"x": pd.Series([["a", "bb"], [], ["c"], None], dtype=object)}
            ),
            {},
        ),
        (
            "bools_gzip",
            pd.DataFrame({"x": pd.Series([[True, False], [True]], dtype=object)}),
            {"compression": "gzip"},
        ),
    ]
    for label, df, kw in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(
            mine, index=False, **kw
        )
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref, index=False, **kw)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )


def test_to_parquet_rust_writer_period_index(tmp_path):
    import pyarrow.parquet as pq

    for label, idx in [
        ("D", pd.PeriodIndex(["2024-01-01", "2024-01-02", "2024-01-03"], freq="D", name="p")),
        ("M", pd.PeriodIndex(["2024-01", "2024-02", "2024-03"], freq="M", name="p")),
    ]:
        df = pd.DataFrame({"v": [1, 2, 3]}, index=idx)
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )


def test_to_parquet_rust_writer_list_null_elements(tmp_path):
    import pyarrow.parquet as pq

    cases = [
        (
            "int_nulls",
            pd.DataFrame(
                {"x": pd.Series([[1, None, 2], [], [None], [3]], dtype=object)}
            ),
        ),
        (
            "str_nulls",
            pd.DataFrame(
                {"x": pd.Series([["a", None], ["b"]], dtype=object)}
            ),
        ),
        (
            "bool_nulls",
            pd.DataFrame(
                {"x": pd.Series([[True, None], [False]], dtype=object)}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine, index=False)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref, index=False)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )


def test_to_parquet_rust_writer_timedelta_date_index(tmp_path):
    import pyarrow.parquet as pq

    cases = [
        (
            "td",
            pd.DataFrame(
                {"v": [1, 2, 3]},
                index=pd.TimedeltaIndex(
                    ["1 days", "2 days", "3 days"], name="td"
                ),
            ),
        ),
        (
            "date",
            pd.DataFrame(
                {"v": [1, 2, 3]},
                index=pd.Index(
                    [
                        pd.Timestamp("2024-01-02").date(),
                        pd.Timestamp("2024-01-03").date(),
                        pd.Timestamp("2024-01-04").date(),
                    ],
                    name="d",
                ),
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )


def test_to_parquet_rust_writer_struct_columns(tmp_path):
    import datetime
    import decimal

    import pyarrow as pa
    import pyarrow.parquet as pq

    # Object-dict struct columns (inferred struct type).
    df_obj = pd.DataFrame(
        {
            "s": [{"x": 1, "y": "a"}, {"x": 2, "y": None}, None, {"x": None, "y": "b"}],
            "a": [{"z": 1.5}, {"z": None}, {"z": 2.5}, None],
            "v": [10, 20, 30, 40],
        }
    )
    mine = tmp_path / "obj-mine.parquet"
    ref = tmp_path / "obj-ref.parquet"
    HybridFrame.from_pandas(df_obj.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_obj.to_parquet(ref)
    for eng in ("pyarrow", "fastparquet"):
        if eng == "fastparquet":
            pytest.importorskip("fastparquet")
        pd.testing.assert_frame_equal(
            pd.read_parquet(mine, engine=eng),
            pd.read_parquet(ref, engine=eng),
        )

    # ArrowDtype struct with many leaf types: compare via the
    # pyarrow table reader (pandas' pyarrow-engine conversion of
    # ArrowDtype struct columns fails even on reference files).
    st = pa.struct(
        [
            ("i", pa.int32()),
            ("f", pa.float64()),
            ("f32", pa.float32()),
            ("b", pa.bool_()),
            ("u", pa.uint32()),
            ("d", pa.date32()),
            ("t", pa.timestamp("us")),
            ("td", pa.duration("ns")),
            ("dec", pa.decimal128(10, 2)),
            ("s", pa.string()),
        ]
    )
    row = {
        "i": 1,
        "f": 1.5,
        "f32": 2.5,
        "b": True,
        "u": 7,
        "d": datetime.date(2024, 1, 2),
        "t": datetime.datetime(2024, 1, 2, 3, 4, 5),
        "td": datetime.timedelta(days=1),
        "dec": decimal.Decimal("12.34"),
        "s": "hi",
    }
    arr = pa.array([row, None, {k: None for k in row}], type=st)
    df_arrow = pd.DataFrame(
        {"v": [1, 2, 3], "s": pd.array(arr, dtype=pd.ArrowDtype(st))}
    )
    mine2 = tmp_path / "arrow-mine.parquet"
    ref2 = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine2)
    assert pq.read_metadata(mine2).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref2)
    tm = pq.read_table(mine2)
    tr = pq.read_table(ref2)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_masked_arrow_temporal(tmp_path):
    import pyarrow.parquet as pq

    def frame_of(series):
        return pd.DataFrame({"x": series, "v": range(len(series))})

    cases = [
        ("int64", pd.array([1, pd.NA, 3], dtype="int64[pyarrow]")),
        ("int32", pd.array([1, pd.NA, 3], dtype="int32[pyarrow]")),
        ("uint32", pd.array([1, pd.NA, 3], dtype="uint32[pyarrow]")),
        ("bool", pd.array([True, pd.NA, False], dtype="bool[pyarrow]")),
        ("float64", pd.array([1.5, pd.NA, 3.5], dtype="double[pyarrow]")),
        (
            "ts_s",
            pd.to_datetime(["2024-01-01", None, "2024-01-03"]).astype(
                "timestamp[s][pyarrow]"
            ),
        ),
        (
            "ts_us",
            pd.to_datetime(["2024-01-01", None, "2024-01-03"]).astype(
                "timestamp[us][pyarrow]"
            ),
        ),
        (
            "ts_ns_tz",
            pd.to_datetime(["2024-01-01", None])
            .tz_localize("America/New_York")
            .astype("timestamp[ns, tz=America/New_York][pyarrow]"),
        ),
        (
            "date32",
            pd.array(
                [pd.Timestamp("2024-01-01").date(), None],
                dtype="date32[pyarrow]",
            ),
        ),
        (
            "date64",
            pd.array(
                [pd.Timestamp("2024-01-01").date(), None],
                dtype="date64[pyarrow]",
            ),
        ),
        (
            "duration_ns",
            pd.array([pd.Timedelta(days=1), None], dtype="duration[ns][pyarrow]"),
        ),
        (
            "duration_us",
            pd.array([pd.Timedelta(days=1), None], dtype="duration[us][pyarrow]"),
        ),
    ]
    for label, series in cases:
        df = frame_of(series)
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        pd.testing.assert_frame_equal(
            pd.read_parquet(mine, engine="pyarrow"),
            pd.read_parquet(ref, engine="pyarrow"),
        )


def test_to_parquet_rust_writer_integer_widths(tmp_path):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    def frame_of(series):
        return pd.DataFrame({"x": series, "v": range(len(series))})

    dual_cases = [
        ("int8", pd.Series(np.array([-128, 0, 127], dtype=np.int8))),
        ("int16", pd.Series(np.array([-32768, 0, 32767], dtype=np.int16))),
        ("uint8", pd.Series(np.array([0, 255], dtype=np.uint8))),
        ("uint16", pd.Series(np.array([0, 65535], dtype=np.uint16))),
        ("uint64", pd.Series(np.array([0, 2**64 - 1], dtype=np.uint64))),
        ("Int8", pd.Series(pd.array([1, pd.NA, 3], dtype="Int8"))),
        ("Int16", pd.Series(pd.array([1, pd.NA, 3], dtype="Int16"))),
        ("UInt8", pd.Series(pd.array([1, pd.NA, 3], dtype="UInt8"))),
        ("UInt16", pd.Series(pd.array([1, pd.NA, 3], dtype="UInt16"))),
        ("UInt64", pd.Series(pd.array([1, pd.NA, 3], dtype="UInt64"))),
        ("int8_arrow", pd.Series(pd.array([1, 2], dtype="int8[pyarrow]"))),
        ("int16_arrow", pd.Series(pd.array([1, 2], dtype="int16[pyarrow]"))),
        ("uint8_arrow", pd.Series(pd.array([1, 2], dtype="uint8[pyarrow]"))),
        ("uint16_arrow", pd.Series(pd.array([1, 2], dtype="uint16[pyarrow]"))),
        ("uint64_arrow", pd.Series(pd.array([1, 2], dtype="uint64[pyarrow]"))),
    ]
    for label, series in dual_cases:
        df = frame_of(series)
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    # Masked Arrow widths: fastparquet crashes on the reference
    # files themselves (NAType), so pyarrow-reader parity only.
    for label, dt in [
        ("int8_arrow_masked", "int8[pyarrow]"),
        ("int16_arrow_masked", "int16[pyarrow]"),
        ("uint8_arrow_masked", "uint8[pyarrow]"),
        ("uint16_arrow_masked", "uint16[pyarrow]"),
        ("uint64_arrow_masked", "uint64[pyarrow]"),
    ]:
        df = frame_of(pd.Series(pd.array([1, pd.NA, 3], dtype=dt)))
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        pd.testing.assert_frame_equal(
            pd.read_parquet(mine, engine="pyarrow"),
            pd.read_parquet(ref, engine="pyarrow"),
        )

    # Struct leaves with the new widths.
    st = pa.struct(
        [
            ("a", pa.int8()),
            ("b", pa.int16()),
            ("c", pa.uint8()),
            ("d", pa.uint16()),
            ("e", pa.uint64()),
        ]
    )
    arr = pa.array(
        [
            {"a": -5, "b": 300, "c": 200, "d": 60000, "e": 2**64 - 1},
            None,
            {"a": None, "b": None, "c": None, "d": None, "e": None},
        ],
        type=st,
    )
    df_struct = pd.DataFrame(
        {"s": pd.array(arr, dtype=pd.ArrowDtype(st)), "v": [1, 2, 3]}
    )
    mine = tmp_path / "struct-mine.parquet"
    ref = tmp_path / "struct-ref.parquet"
    HybridFrame.from_pandas(df_struct.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_struct.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_binary_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    cases = [
        (
            "object_bytes",
            pd.DataFrame(
                {"x": [b"abc", None, b"", b"\x00\xff"], "v": [1, 2, 3, 4]}
            ),
        ),
        (
            "object_bytearray",
            pd.DataFrame({"x": [bytearray(b"ab"), b"cd"], "v": [1, 2]}),
        ),
        (
            "arrow_binary",
            pd.DataFrame(
                {
                    "x": pd.array([b"abc", None, b"d"], dtype="binary[pyarrow]"),
                    "v": [1, 2, 3],
                }
            ),
        ),
        (
            "arrow_large_binary",
            pd.DataFrame(
                {
                    "x": pd.array(
                        [b"abc", None], dtype="large_binary[pyarrow]"
                    ),
                    "v": [1, 2],
                }
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    # Struct binary / large_binary leaves.
    st = pa.struct(
        [("b", pa.binary()), ("lb", pa.large_binary()), ("n", pa.int64())]
    )
    arr = pa.array(
        [
            {"b": b"xy", "lb": b"zz", "n": 1},
            None,
            {"b": None, "lb": None, "n": 2},
        ],
        type=st,
    )
    df_struct = pd.DataFrame(
        {"s": pd.array(arr, dtype=pd.ArrowDtype(st)), "v": [1, 2, 3]}
    )
    mine = tmp_path / "struct-mine.parquet"
    ref = tmp_path / "struct-ref.parquet"
    HybridFrame.from_pandas(df_struct.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_struct.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [[[1, 2], [3]], [], None, [[], [4, None]], [[None]]],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [[['a', 'b'], []], [[None, 'c']]], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series([[[1, 2.5], [3]], [[4]]], dtype=object),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "bools",
            pd.DataFrame(
                {
                    "x": pd.Series([[[True, None], [False]]], dtype=object),
                    "v": [1],
                }
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    # ArrowDtype nested lists: compare via the pyarrow table reader
    # (pandas' pyarrow-engine conversion fails on Arrow nested
    # dtypes even for reference files).
    lt = pa.list_(pa.list_(pa.int64()))
    arr = pa.array([[[1, 2], None], [], [[3]]], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2, 3]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_cast_int_widths_and_float16(tmp_path):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    df = pd.DataFrame(
        {"x": pd.array([1, None, 3], dtype="Int64"), "v": [1, 2, 3]}
    )
    for label, ty in [
        ("int8", pa.int8()),
        ("int16", pa.int16()),
        ("uint8", pa.uint8()),
        ("uint16", pa.uint16()),
        ("uint64", pa.uint64()),
    ]:
        sch = pa.schema([("x", ty), ("v", pa.int64())])
        mine = tmp_path / f"cast-{label}-mine.parquet"
        ref = tmp_path / f"cast-{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(
            mine, schema=sch, index=False
        )
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref, schema=sch, index=False)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    # float16 via schema cast, plain float16 column, and bool cast.
    sch16 = pa.schema([("x", pa.float16()), ("v", pa.int64())])
    df16 = pd.DataFrame({"x": [1.5, 2.25, None], "v": [1, 2, 3]})
    mine = tmp_path / "cast-float16-mine.parquet"
    ref = tmp_path / "cast-float16-ref.parquet"
    HybridFrame.from_pandas(df16.copy(), copy=False).to_parquet(
        mine, schema=sch16, index=False
    )
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df16.to_parquet(ref, schema=sch16, index=False)
    for eng in ("pyarrow", "fastparquet"):
        if eng == "fastparquet":
            pytest.importorskip("fastparquet")
        pd.testing.assert_frame_equal(
            pd.read_parquet(mine, engine=eng),
            pd.read_parquet(ref, engine=eng),
        )

    df_plain16 = pd.DataFrame(
        {"x": np.array([1.5, np.nan, 2.25], dtype=np.float16), "v": [1, 2, 3]}
    )
    mine = tmp_path / "plain-float16-mine.parquet"
    ref = tmp_path / "plain-float16-ref.parquet"
    HybridFrame.from_pandas(df_plain16.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_plain16.to_parquet(ref)
    for eng in ("pyarrow", "fastparquet"):
        if eng == "fastparquet":
            pytest.importorskip("fastparquet")
        pd.testing.assert_frame_equal(
            pd.read_parquet(mine, engine=eng),
            pd.read_parquet(ref, engine=eng),
        )

    sch_bool = pa.schema([("x", pa.bool_()), ("v", pa.int64())])
    df_bool = pd.DataFrame({"x": [1, 0, 1], "v": [1, 2, 3]})
    mine = tmp_path / "cast-bool-mine.parquet"
    ref = tmp_path / "cast-bool-ref.parquet"
    HybridFrame.from_pandas(df_bool.copy(), copy=False).to_parquet(
        mine, schema=sch_bool, index=False
    )
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_bool.to_parquet(ref, schema=sch_bool, index=False)
    for eng in ("pyarrow", "fastparquet"):
        if eng == "fastparquet":
            pytest.importorskip("fastparquet")
        pd.testing.assert_frame_equal(
            pd.read_parquet(mine, engine=eng),
            pd.read_parquet(ref, engine=eng),
        )


def test_resample_returns_datetimeindex(tmp_path):
    df = pd.DataFrame(
        {"v": [1.0, 2.0, 3.0, 4.0]},
        index=pd.to_datetime(
            ["2024-01-01 01:00", "2024-01-01 02:00", "2024-01-02 01:00", "2024-01-03 05:00"]
        ),
    )
    for rule in ("D", "12h", "ME", "W"):
        got = HybridFrame.from_pandas(df.copy(), copy=False).resample_mean(rule)
        pd.testing.assert_frame_equal(got.to_pandas(copy=False), df.resample(rule).mean())
    # Named index is preserved as the result index name.
    df_named = df.copy()
    df_named.index.name = "ts"
    got = HybridFrame.from_pandas(df_named.copy(), copy=False).resample("D").sum()
    pd.testing.assert_frame_equal(
        got.to_pandas(copy=False), df_named.resample("D").sum()
    )
    # on= form: bin column becomes the DatetimeIndex (no extra column).
    df_on = df.reset_index().rename(columns={"index": "ts"})
    got = HybridFrame.from_pandas(df_on.copy(), copy=False).resample("D", on="ts").sum()
    pd.testing.assert_frame_equal(
        got.to_pandas(copy=False), df_on.resample("D", on="ts").sum()
    )
    # Non-UTC tz-aware index bins in local wall time like pandas.
    df_tz = df.copy()
    df_tz.index = df_tz.index.tz_localize("America/New_York")
    got = HybridFrame.from_pandas(df_tz.copy(), copy=False).resample_mean("D")
    pd.testing.assert_frame_equal(
        got.to_pandas(copy=False), df_tz.resample("D").mean()
    )
    # Parquet roundtrip keeps DatetimeIndex semantics through resample.
    p = tmp_path / "resample.parquet"
    HybridFrame.from_pandas(df_named.copy(), copy=False).to_parquet(p)
    back = pd.read_parquet(p)
    got = HybridFrame.from_pandas(back.copy(), copy=False).resample_mean("D")
    pd.testing.assert_frame_equal(
        got.to_pandas(copy=False), back.resample("D").mean()
    )


def test_to_parquet_rust_writer_triple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [
                            [[[1, 2], [3]], [[4]]],
                            [],
                            None,
                            [[[None]], []],
                            [[[]]],
                        ],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame(
                {
                    "x": pd.Series([[[['a'], []], [[None, 'b']]]], dtype=object),
                    "v": [1],
                }
            ),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series([[[[1, 2.5]]], [[[3]]]], dtype=object),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "bools",
            pd.DataFrame(
                {
                    "x": pd.Series([[[[True, None], [False]]]], dtype=object),
                    "v": [1],
                }
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.list_(pa.list_(pa.list_(pa.string())))
    arr = pa.array([[[['a'], None]], [[['b', 'c']]]], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_quad_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [
                            [[[[1, 2], [3]], [[4]]], [[[5]]]],
                            [],
                            None,
                            [[[[]]]],
                            [[[[None]]]],
                        ],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame(
                {
                    "x": pd.Series([[[[['a'], []], [[None, 'b']]]]], dtype=object),
                    "v": [1],
                }
            ),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series([[[[[1, 2.5]]]], [[[[3]]]]], dtype=object),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "bools",
            pd.DataFrame(
                {
                    "x": pd.Series([[[[[True, None], [False]]]]], dtype=object),
                    "v": [1],
                }
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.list_(pa.list_(pa.list_(pa.list_(pa.string()))))
    row1 = [[[['a'], None]]]
    row2 = [[[['b', 'c']]]]
    arr = pa.array([row1, row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_merge_outer_masked_int_keys_and_dtype_promotion():
    # Masked Int64 keys: one side materializes as float64 view (with
    # NaN for NA), the other as int64; matching must still work, and
    # outer order puts NA keys last like pandas. Result key dtype is
    # Arrow int64 (the native join Arrow path), so dtype is not
    # compared for the masked cases.
    left = pd.DataFrame(
        {"k": pd.array([1, 2, None], dtype="Int64"), "a": [1.0, 2.0, 3.0]}
    )
    right = pd.DataFrame(
        {"k": pd.array([2, 3], dtype="Int64"), "b": [4.0, 5.0]}
    )
    for how in ("inner", "left", "outer"):
        got = HybridFrame.from_pandas(left.copy()).merge(
            HybridFrame.from_pandas(right.copy()), on="k", how=how
        ).to_pandas(copy=False)
        exp = left.merge(right, on="k", how=how)
        with warnings.catch_warnings():
            # Arrow-path nulls (<NA>) vs pandas masked nulls (NaN in
            # float columns) trip pandas' null-like FutureWarning.
            warnings.simplefilter("ignore", FutureWarning)
            pd.testing.assert_frame_equal(got, exp, check_dtype=False)
    # Both sides NA keys match each other (pandas semantics).
    left2 = pd.DataFrame(
        {"k": pd.array([1, None], dtype="Int64"), "a": [1, 2]}
    )
    right2 = pd.DataFrame(
        {"k": pd.array([None, 2], dtype="Int64"), "b": [3, 4]}
    )
    got = HybridFrame.from_pandas(left2.copy()).merge(
        HybridFrame.from_pandas(right2.copy()), on="k", how="outer"
    ).to_pandas(copy=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        pd.testing.assert_frame_equal(
            got, left2.merge(right2, on="k", how="outer"), check_dtype=False
        )
    # int32/int64 outer: sorted order and key dtype promotion.
    l3 = pd.DataFrame({"k": np.array([1, 2], dtype=np.int32), "a": [1, 2]})
    r3 = pd.DataFrame({"k": np.array([2, 3], dtype=np.int64), "b": [4, 5]})
    got = HybridFrame.from_pandas(l3.copy()).merge(
        HybridFrame.from_pandas(r3.copy()), on="k", how="outer"
    ).to_pandas(copy=False)
    pd.testing.assert_frame_equal(got, l3.merge(r3, on="k", how="outer"))
    # Float NaN keys: outer order sorted with NaN last.
    l4 = pd.DataFrame({"k": [1.0, np.nan, 3.0], "a": [1, 2, 3]})
    r4 = pd.DataFrame({"k": [2.0, 4.0], "b": [4, 5]})
    got = HybridFrame.from_pandas(l4.copy()).merge(
        HybridFrame.from_pandas(r4.copy()), on="k", how="outer"
    ).to_pandas(copy=False)
    pd.testing.assert_frame_equal(got, l4.merge(r4, on="k", how="outer"))


def test_resample_level_multiindex():
    df = pd.DataFrame(
        {"v": [1.0, 2.0, 3.0, 4.0]},
        index=pd.MultiIndex.from_tuples(
            [
                ("b", pd.Timestamp("2024-01-02")),
                ("a", pd.Timestamp("2024-01-01")),
                ("b", pd.Timestamp("2024-01-01")),
                ("a", pd.Timestamp("2024-01-03")),
            ],
            names=["g", "ts"],
        ),
    )
    # pandas resample(level=...) aggregates across the other levels;
    # the result index is the datetime level alone.
    got = HybridFrame.from_pandas(df.copy()).resample("D", level="ts").sum()
    pd.testing.assert_frame_equal(
        got.to_pandas(copy=False), df.resample("D", level="ts").sum()
    )
    got = HybridFrame.from_pandas(df.copy()).resample_mean("ME", level=1)
    pd.testing.assert_frame_equal(
        got.to_pandas(copy=False), df.resample("ME", level=1).mean()
    )
    got = HybridFrame.from_pandas(df.copy()).resample_count("D", level="ts")
    pd.testing.assert_frame_equal(
        got.to_pandas(copy=False), df.resample("D", level="ts").count()
    )
    # Datetime level first, negative int level, NaN group key.
    df_first = pd.DataFrame(
        {"v": [1.0, 2.0, 3.0]},
        index=pd.MultiIndex.from_tuples(
            [
                (pd.Timestamp("2024-01-01"), "a"),
                (pd.Timestamp("2024-01-01"), "b"),
                (pd.Timestamp("2024-01-02"), "a"),
            ],
            names=["ts", "g"],
        ),
    )
    got = HybridFrame.from_pandas(df_first.copy()).resample_mean("D", level=-2)
    pd.testing.assert_frame_equal(
        got.to_pandas(copy=False), df_first.resample("D", level=-2).mean()
    )
    df_nan = pd.DataFrame(
        {"v": [1.0, 2.0, 3.0]},
        index=pd.MultiIndex.from_tuples(
            [
                ("a", pd.Timestamp("2024-01-01")),
                (None, pd.Timestamp("2024-01-01")),
                ("a", pd.Timestamp("2024-01-02")),
            ],
            names=["g", "ts"],
        ),
    )
    got = HybridFrame.from_pandas(df_nan.copy()).resample_mean("D", level="ts")
    pd.testing.assert_frame_equal(
        got.to_pandas(copy=False), df_nan.resample("D", level="ts").mean()
    )
    # Error parity with pandas.
    with pytest.raises(KeyError):
        HybridFrame.from_pandas(df.copy()).resample("D", level="nope").sum()
    with pytest.raises(ValueError):
        HybridFrame.from_pandas(df.copy()).resample("D", on="v", level="ts")
    with pytest.raises(TypeError):
        HybridFrame.from_pandas(df.copy()).resample("D", level="g").sum()


def test_to_parquet_rust_writer_quint_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Bottom-up quintuple-nested rows (L5 scalars -> L4 -> L3 -> L2 -> L1).
    l5a = [1, 2]
    l4a = [l5a, [3]]
    l3a = [l4a, [[4]]]
    l2a = [l3a, [[[5]]]]
    ints_row = [l2a]
    s_l5a = ["a"]
    s_l4a = [s_l5a, []]
    s_l4b = [[None, "b"]]
    s_l3a = [s_l4a, s_l4b]
    strs_row = [[s_l3a]]
    f_row1 = [[[[[1, 2.5]]]]]
    f_row2 = [[[[[3]]]]]
    b_row1 = [[[[[True, None], [False]]]]]

    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, [[[[[]]]]], [[[[[None]]]]]],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {"x": pd.Series([f_row1, f_row2], dtype=object), "v": [1, 2]}
            ),
        ),
        (
            "bools",
            pd.DataFrame({"x": pd.Series([b_row1], dtype=object), "v": [1]}),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.list_(pa.list_(pa.list_(pa.list_(pa.list_(pa.string())))))
    row1 = [[[[['a'], None]]]]
    row2 = [[[[['b', 'c']]]]]
    arr = pa.array([row1, row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_struct_dict_string_leaves(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    st = pa.struct([("s", pa.string()), ("n", pa.int64())])
    arr = pa.array(
        [
            {"s": "a", "n": 1},
            {"s": "b", "n": 2},
            {"s": "a", "n": 3},
            None,
            {"s": "a", "n": 4},
            {"s": None, "n": 5},
        ],
        type=st,
    )
    df = pd.DataFrame(
        {"s": pd.array(arr, dtype=pd.ArrowDtype(st)), "v": [1, 2, 3, 4, 5, 6]}
    )
    mine = tmp_path / "dict-mine.parquet"
    ref = tmp_path / "dict-ref.parquet"
    HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()
    # The string leaf is dictionary-encoded like the reference.
    enc_mine = pq.read_metadata(mine).row_group(0).column(0).encodings
    assert "RLE_DICTIONARY" in enc_mine

    # All-unique strings fall back to PLAIN for the leaf.
    arr2 = pa.array([{"s": f"v{i}", "n": i} for i in range(20)], type=st)
    df2 = pd.DataFrame(
        {"s": pd.array(arr2, dtype=pd.ArrowDtype(st)), "v": list(range(20))}
    )
    mine2 = tmp_path / "plain-mine.parquet"
    ref2 = tmp_path / "plain-ref.parquet"
    HybridFrame.from_pandas(df2.copy(), copy=False).to_parquet(mine2)
    assert pq.read_metadata(mine2).created_by.startswith("hybrid-frame rust writer")
    df2.to_parquet(ref2)
    tm2 = pq.read_table(mine2)
    tr2 = pq.read_table(ref2)
    assert tm2.schema.equals(tr2.schema)
    assert tm2.to_pylist() == tr2.to_pylist()
    enc2 = pq.read_metadata(mine2).row_group(0).column(0).encodings
    assert "RLE_DICTIONARY" not in enc2


def test_to_parquet_rust_writer_sextuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    l6a = [1, 2]
    l5a = [l6a, [3]]
    l4a = [l5a, [[4]]]
    l3a = [l4a, [[[5]]]]
    l2a = [l3a]
    ints_row = [l2a]
    s6 = ["a"]
    s5 = [s6, []]
    s4 = [s5, [[None, "b"]]]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    f_row1 = [[[[[[1, 2.5]]]]]]
    f_row2 = [[[[[[3]]]]]]
    b6 = [True, None]
    b6b = [False]
    b5 = [b6, b6b]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    bools_row = [b2]

    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, [[[[[[]]]]]], [[[[[[None]]]]]]],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {"x": pd.Series([f_row1, f_row2], dtype=object), "v": [1, 2]}
            ),
        ),
        (
            "bools",
            pd.DataFrame({"x": pd.Series([bools_row], dtype=object), "v": [1]}),
        ),
        (
            "all_empty_single",
            pd.DataFrame(
                {"x": pd.Series([[], []], dtype=object), "v": [1, 2]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.list_(pa.list_(pa.list_(pa.list_(pa.list_(pa.list_(pa.string()))))))
    b6c = ["a"]
    b5c = [b6c, None]
    b4c = [b5c]
    b3c = [b4c]
    b2c = [b3c]
    a_row1 = [b2c]
    c6 = ["b", "c"]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_all_empty_nested_lists(tmp_path):
    import pyarrow.parquet as pq

    cases = [
        ("single", [[], []]),
        ("double", [[[]], []]),
        ("triple", [[[[]]], [[]]]),
        ("quad", [[[[[]]]], [[[]]]]),
        ("quint", [[[[[[]]]]]]),
        ("sext", [[[[[[[]]]]]]]),
        ("null_scalars_double", [[[None], [None, None]]]),
        ("mixed_empty_double", [[[1], []], [[], [2]]]),
    ]
    for label, rows in cases:
        df = pd.DataFrame(
            {
                "x": pd.Series(rows, dtype=object),
                "v": list(range(1, len(rows) + 1)),
            }
        )
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )
        # Null-typed leaf in the Rust-written schema.
        if label.startswith("empty"):
            schema_str = str(pq.read_metadata(mine).schema)
            assert "Null" in schema_str, label


def test_to_parquet_rust_writer_septuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l7a = [1, 2]
    l6a = [l7a, [3]]
    l5a = [l6a, [[4]]]
    l4a = [l5a, [[[5]]]]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s7 = ["a"]
    s6 = [s7, []]
    s5 = [s6, [[None, "b"]]]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 6), wrap([None], 6)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series([wrap([1, 2.5], 6), wrap([3], 6)], dtype=object),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 6)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.list_(
        pa.list_(pa.list_(pa.list_(pa.list_(pa.list_(pa.list_(pa.string()))))))
    )
    b7 = ["a"]
    b6 = [b7, None]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c7 = ["b", "c"]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_large_pending_plan_chain_head_tail_limit():
    # Regression: filter+sort pending plans at DuckDB-transition sizes
    # used to crash in head()/tail() with AttributeError (_df is None)
    # because the stepwise flush changed engines mid-method.
    rng = np.random.default_rng(7)
    n = 600_000
    df = pd.DataFrame(
        {
            "age": rng.integers(20, 70, n),
            "salary": rng.normal(75000, 20000, n),
        }
    )
    exp_sorted = df[df["age"] > 30].sort_values("salary", ascending=False)
    for meth, exp, arg in [
        ("head", exp_sorted.head(10), 10),
        ("tail", exp_sorted.tail(5), 5),
        ("limit", exp_sorted.head(7), 7),
    ]:
        got = (
            HybridFrame.from_pandas(df.copy())
            .filter("age > 30")
            .sort_values("salary", ascending=False)
            .__getattribute__(meth)(arg)
            .to_pandas(copy=False)
        )
        pd.testing.assert_frame_equal(
            got.reset_index(drop=True),
            exp.reset_index(drop=True),
            check_dtype=False,
        )


def test_to_parquet_rust_writer_octuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l8a = [1, 2]
    l7a = [l8a, [3]]
    l6a = [l7a, [[4]]]
    l5a = [l6a, [[[5]]]]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s8 = ["a"]
    s7 = [s8, []]
    s6 = [s7, [[None, "b"]]]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 7), wrap([None], 7)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 7), wrap([3], 7)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 7)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.list_(
        pa.list_(
            pa.list_(
                pa.list_(pa.list_(pa.list_(pa.list_(pa.list_(pa.string())))))
            )
        )
    )
    b8 = ["a"]
    b7 = [b8, None]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c8 = ["b", "c"]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_nonuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l9a = [1, 2]
    l8a = [l9a, [3]]
    l7a = [l8a, [[4]]]
    l6a = [l7a, [[[5]]]]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s9 = ["a"]
    s8 = [s9, []]
    s7 = [s8, [[None, "b"]]]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 8), wrap([None], 8)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 8), wrap([3], 8)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 8)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.list_(
        pa.list_(
            pa.list_(
                pa.list_(
                    pa.list_(pa.list_(pa.list_(pa.list_(pa.list_(pa.string())))))
                )
            )
        )
    )
    b9 = ["a"]
    b8 = [b9, None]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c9 = ["b", "c"]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_decuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l10a = [1, 2]
    l9a = [l10a, [3]]
    l8a = [l9a, [[4]]]
    l7a = [l8a, [[[5]]]]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s10 = ["a"]
    s9 = [s10, []]
    s8 = [s9, [[None, "b"]]]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 9), wrap([None], 9)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 9), wrap([3], 9)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 9)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(10):
        lt = pa.list_(lt)
    b10 = ["a"]
    b9 = [b10, None]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c10 = ["b", "c"]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_undecuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l11a = [1, 2]
    l10a = [l11a, [3]]
    l9a = [l10a, [[4]]]
    l8a = [l9a, [[[5]]]]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s11 = ["a"]
    s10 = [s11, []]
    s9 = [s10, [[None, "b"]]]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 10), wrap([None], 10)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 10), wrap([3], 10)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 10)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(11):
        lt = pa.list_(lt)
    b11 = ["a"]
    b10 = [b11, None]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c11 = ["b", "c"]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_duodecuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l12a = [1, 2]
    l11a = [l12a, [3]]
    l10a = [l11a, [[4]]]
    l9a = [l10a, [[[5]]]]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s12 = ["a"]
    s11 = [s12, []]
    s10 = [s11, [[None, "b"]]]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 11), wrap([None], 11)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 11), wrap([3], 11)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 11)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(12):
        lt = pa.list_(lt)
    b12 = ["a"]
    b11 = [b12, None]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c12 = ["b", "c"]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_tridecuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l13a = [1, 2]
    l12a = [l13a, [3]]
    l11a = [l12a, [[4]]]
    l10a = [l11a, [[[5]]]]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s13 = ["a"]
    s12 = [s13, []]
    s11 = [s12, [[None, "b"]]]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 12), wrap([None], 12)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 12), wrap([3], 12)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 12)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(13):
        lt = pa.list_(lt)
    b13 = ["a"]
    b12 = [b13, None]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c13 = ["b", "c"]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_quattuordecuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l14a = [1, 2]
    l13a = [l14a, [3]]
    l12a = [l13a, [[4]]]
    l11a = [l12a, [[[5]]]]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s14 = ["a"]
    s13 = [s14, []]
    s12 = [s13, [[None, "b"]]]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 13), wrap([None], 13)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 13), wrap([3], 13)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 13)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(14):
        lt = pa.list_(lt)
    b14 = ["a"]
    b13 = [b14, None]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c14 = ["b", "c"]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_quindecuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l15a = [1, 2]
    l14a = [l15a, [3]]
    l13a = [l14a, [[4]]]
    l12a = [l13a, [[[5]]]]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s15 = ["a"]
    s14 = [s15, []]
    s13 = [s14, [[None, "b"]]]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 14), wrap([None], 14)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 14), wrap([3], 14)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 14)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(15):
        lt = pa.list_(lt)
    b15 = ["a"]
    b14 = [b15, None]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c15 = ["b", "c"]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_sexdecuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l16a = [1, 2]
    l15a = [l16a, [3]]
    l14a = [l15a, [[4]]]
    l13a = [l14a, [[[5]]]]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s16 = ["a"]
    s15 = [s16, []]
    s14 = [s15, [[None, "b"]]]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 15), wrap([None], 15)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 15), wrap([3], 15)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 15)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(16):
        lt = pa.list_(lt)
    b16 = ["a"]
    b15 = [b16, None]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c16 = ["b", "c"]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_septdecuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l17a = [1, 2]
    l16a = [l17a, [3]]
    l15a = [l16a, [[4]]]
    l14a = [l15a, [[[5]]]]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s17 = ["a"]
    s16 = [s17, []]
    s15 = [s16, [[None, "b"]]]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 16), wrap([None], 16)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 16), wrap([3], 16)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 16)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(17):
        lt = pa.list_(lt)
    b17 = ["a"]
    b16 = [b17, None]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c17 = ["b", "c"]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_octodecuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l18a = [1, 2]
    l17a = [l18a, [3]]
    l16a = [l17a, [[4]]]
    l15a = [l16a, [[[5]]]]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s18 = ["a"]
    s17 = [s18, []]
    s16 = [s17, [[None, "b"]]]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 17), wrap([None], 17)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 17), wrap([3], 17)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 17)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(18):
        lt = pa.list_(lt)
    b18 = ["a"]
    b17 = [b18, None]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c18 = ["b", "c"]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_novemdecuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l19a = [1, 2]
    l18a = [l19a, [3]]
    l17a = [l18a, [[4]]]
    l16a = [l17a, [[[5]]]]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s19 = ["a"]
    s18 = [s19, []]
    s17 = [s18, [[None, "b"]]]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 18), wrap([None], 18)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 18), wrap([3], 18)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 18)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(19):
        lt = pa.list_(lt)
    b19 = ["a"]
    b18 = [b19, None]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c19 = ["b", "c"]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_vigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l20a = [1, 2]
    l19a = [l20a, [3]]
    l18a = [l19a, [[4]]]
    l17a = [l18a, [[[5]]]]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s20 = ["a"]
    s19 = [s20, []]
    s18 = [s19, [[None, "b"]]]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 19), wrap([None], 19)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 19), wrap([3], 19)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 19)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(20):
        lt = pa.list_(lt)
    b20 = ["a"]
    b19 = [b20, None]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c20 = ["b", "c"]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_unvigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l21a = [1, 2]
    l20a = [l21a, [3]]
    l19a = [l20a, [[4]]]
    l18a = [l19a, [[[5]]]]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s21 = ["a"]
    s20 = [s21, []]
    s19 = [s20, [[None, "b"]]]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 20), wrap([None], 20)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 20), wrap([3], 20)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 20)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(21):
        lt = pa.list_(lt)
    b21 = ["a"]
    b20 = [b21, None]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c21 = ["b", "c"]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_duovigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l22a = [1, 2]
    l21a = [l22a, [3]]
    l20a = [l21a, [[4]]]
    l19a = [l20a, [[[5]]]]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s22 = ["a"]
    s21 = [s22, []]
    s20 = [s21, [[None, "b"]]]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 21), wrap([None], 21)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 21), wrap([3], 21)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 21)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(22):
        lt = pa.list_(lt)
    b22 = ["a"]
    b21 = [b22, None]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c22 = ["b", "c"]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_trivigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l23a = [1, 2]
    l22a = [l23a, [3]]
    l21a = [l22a, [[4]]]
    l20a = [l21a, [[[5]]]]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s23 = ["a"]
    s22 = [s23, []]
    s21 = [s22, [[None, "b"]]]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 22), wrap([None], 22)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 22), wrap([3], 22)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 22)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(23):
        lt = pa.list_(lt)
    b23 = ["a"]
    b22 = [b23, None]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c23 = ["b", "c"]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_quattuorvigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l24a = [1, 2]
    l23a = [l24a, [3]]
    l22a = [l23a, [[4]]]
    l21a = [l22a, [[[5]]]]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s24 = ["a"]
    s23 = [s24, []]
    s22 = [s23, [[None, "b"]]]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 23), wrap([None], 23)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 23), wrap([3], 23)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 23)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(24):
        lt = pa.list_(lt)
    b24 = ["a"]
    b23 = [b24, None]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c24 = ["b", "c"]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_quinquavigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l25a = [1, 2]
    l24a = [l25a, [3]]
    l23a = [l24a, [[4]]]
    l22a = [l23a, [[[5]]]]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s25 = ["a"]
    s24 = [s25, []]
    s23 = [s24, [[None, "b"]]]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 24), wrap([None], 24)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 24), wrap([3], 24)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 24)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(25):
        lt = pa.list_(lt)
    b25 = ["a"]
    b24 = [b25, None]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c25 = ["b", "c"]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_sexvigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l26a = [1, 2]
    l25a = [l26a, [3]]
    l24a = [l25a, [[4]]]
    l23a = [l24a, [[[5]]]]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s26 = ["a"]
    s25 = [s26, []]
    s24 = [s25, [[None, "b"]]]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 25), wrap([None], 25)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 25), wrap([3], 25)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 25)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(26):
        lt = pa.list_(lt)
    b26 = ["a"]
    b25 = [b26, None]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c26 = ["b", "c"]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_septvigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l27a = [1, 2]
    l26a = [l27a, [3]]
    l25a = [l26a, [[4]]]
    l24a = [l25a, [[[5]]]]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s27 = ["a"]
    s26 = [s27, []]
    s25 = [s26, [[None, "b"]]]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 26), wrap([None], 26)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 26), wrap([3], 26)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 26)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(27):
        lt = pa.list_(lt)
    b27 = ["a"]
    b26 = [b27, None]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c27 = ["b", "c"]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_octovigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l28a = [1, 2]
    l27a = [l28a, [3]]
    l26a = [l27a, [[4]]]
    l25a = [l26a, [[[5]]]]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s28 = ["a"]
    s27 = [s28, []]
    s26 = [s27, [[None, "b"]]]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 27), wrap([None], 27)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 27), wrap([3], 27)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 27)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(28):
        lt = pa.list_(lt)
    b28 = ["a"]
    b27 = [b28, None]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c28 = ["b", "c"]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_novemvigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l29a = [1, 2]
    l28a = [l29a, [3]]
    l27a = [l28a, [[4]]]
    l26a = [l27a, [[[5]]]]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s29 = ["a"]
    s28 = [s29, []]
    s27 = [s28, [[None, "b"]]]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 28), wrap([None], 28)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 28), wrap([3], 28)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 28)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(29):
        lt = pa.list_(lt)
    b29 = ["a"]
    b28 = [b29, None]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c29 = ["b", "c"]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_trigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l30a = [1, 2]
    l29a = [l30a, [3]]
    l28a = [l29a, [[4]]]
    l27a = [l28a, [[[5]]]]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s30 = ["a"]
    s29 = [s30, []]
    s28 = [s29, [[None, "b"]]]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 29), wrap([None], 29)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 29), wrap([3], 29)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 29)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(30):
        lt = pa.list_(lt)
    b30 = ["a"]
    b29 = [b30, None]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c30 = ["b", "c"]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_untrigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l31a = [1, 2]
    l30a = [l31a, [3]]
    l29a = [l30a, [[4]]]
    l28a = [l29a, [[[5]]]]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s31 = ["a"]
    s30 = [s31, []]
    s29 = [s30, [[None, "b"]]]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 30), wrap([None], 30)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 30), wrap([3], 30)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 30)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(31):
        lt = pa.list_(lt)
    b31 = ["a"]
    b30 = [b31, None]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c31 = ["b", "c"]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_duotrigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l32a = [1, 2]
    l31a = [l32a, [3]]
    l30a = [l31a, [[4]]]
    l29a = [l30a, [[[5]]]]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s32 = ["a"]
    s31 = [s32, []]
    s30 = [s31, [[None, "b"]]]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 31), wrap([None], 31)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 31), wrap([3], 31)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 31)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(32):
        lt = pa.list_(lt)
    b32 = ["a"]
    b31 = [b32, None]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c32 = ["b", "c"]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_tritrigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l33a = [1, 2]
    l32a = [l33a, [3]]
    l31a = [l32a, [[4]]]
    l30a = [l31a, [[[5]]]]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s33 = ["a"]
    s32 = [s33, []]
    s31 = [s32, [[None, "b"]]]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 32), wrap([None], 32)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 32), wrap([3], 32)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 32)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(33):
        lt = pa.list_(lt)
    b33 = ["a"]
    b32 = [b33, None]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c33 = ["b", "c"]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_quattuortrigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l34a = [1, 2]
    l33a = [l34a, [3]]
    l32a = [l33a, [[4]]]
    l31a = [l32a, [[[5]]]]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s34 = ["a"]
    s33 = [s34, []]
    s32 = [s33, [[None, "b"]]]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 33), wrap([None], 33)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 33), wrap([3], 33)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 33)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(34):
        lt = pa.list_(lt)
    b34 = ["a"]
    b33 = [b34, None]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c34 = ["b", "c"]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_quinquetrigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l35a = [1, 2]
    l34a = [l35a, [3]]
    l33a = [l34a, [[4]]]
    l32a = [l33a, [[[5]]]]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s35 = ["a"]
    s34 = [s35, []]
    s33 = [s34, [[None, "b"]]]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 34), wrap([None], 34)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 34), wrap([3], 34)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 34)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(35):
        lt = pa.list_(lt)
    b35 = ["a"]
    b34 = [b35, None]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c35 = ["b", "c"]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_sextrigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l36a = [1, 2]
    l35a = [l36a, [3]]
    l34a = [l35a, [[4]]]
    l33a = [l34a, [[[5]]]]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s36 = ["a"]
    s35 = [s36, []]
    s34 = [s35, [[None, "b"]]]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 35), wrap([None], 35)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 35), wrap([3], 35)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 35)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(36):
        lt = pa.list_(lt)
    b36 = ["a"]
    b35 = [b36, None]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c36 = ["b", "c"]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_septtrigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l37a = [1, 2]
    l36a = [l37a, [3]]
    l35a = [l36a, [[4]]]
    l34a = [l35a, [[[5]]]]
    l33a = [l34a]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s37 = ["a"]
    s36 = [s37, []]
    s35 = [s36, [[None, "b"]]]
    s34 = [s35]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 36), wrap([None], 36)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 36), wrap([3], 36)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 36)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(37):
        lt = pa.list_(lt)
    b37 = ["a"]
    b36 = [b37, None]
    b35 = [b36]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c37 = ["b", "c"]
    c36 = [c37]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_octotrigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l38a = [1, 2]
    l37a = [l38a, [3]]
    l36a = [l37a, [[4]]]
    l35a = [l36a, [[[5]]]]
    l34a = [l35a]
    l33a = [l34a]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s38 = ["a"]
    s37 = [s38, []]
    s36 = [s37, [[None, "b"]]]
    s35 = [s36]
    s34 = [s35]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 37), wrap([None], 37)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 37), wrap([3], 37)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 37)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(38):
        lt = pa.list_(lt)
    b38 = ["a"]
    b37 = [b38, None]
    b36 = [b37]
    b35 = [b36]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c38 = ["b", "c"]
    c37 = [c38]
    c36 = [c37]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_novemtrigintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l39a = [1, 2]
    l38a = [l39a, [3]]
    l37a = [l38a, [[4]]]
    l36a = [l37a, [[[5]]]]
    l35a = [l36a]
    l34a = [l35a]
    l33a = [l34a]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s39 = ["a"]
    s38 = [s39, []]
    s37 = [s38, [[None, "b"]]]
    s36 = [s37]
    s35 = [s36]
    s34 = [s35]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 38), wrap([None], 38)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 38), wrap([3], 38)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 38)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(39):
        lt = pa.list_(lt)
    b39 = ["a"]
    b38 = [b39, None]
    b37 = [b38]
    b36 = [b37]
    b35 = [b36]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c39 = ["b", "c"]
    c38 = [c39]
    c37 = [c38]
    c36 = [c37]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_quadragintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l40a = [1, 2]
    l39a = [l40a, [3]]
    l38a = [l39a, [[4]]]
    l37a = [l38a, [[[5]]]]
    l36a = [l37a]
    l35a = [l36a]
    l34a = [l35a]
    l33a = [l34a]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s40 = ["a"]
    s39 = [s40, []]
    s38 = [s39, [[None, "b"]]]
    s37 = [s38]
    s36 = [s37]
    s35 = [s36]
    s34 = [s35]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 39), wrap([None], 39)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 39), wrap([3], 39)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 39)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(40):
        lt = pa.list_(lt)
    b40 = ["a"]
    b39 = [b40, None]
    b38 = [b39]
    b37 = [b38]
    b36 = [b37]
    b35 = [b36]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c40 = ["b", "c"]
    c39 = [c40]
    c38 = [c39]
    c37 = [c38]
    c36 = [c37]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_unquadragintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l41a = [1, 2]
    l40a = [l41a, [3]]
    l39a = [l40a, [[4]]]
    l38a = [l39a, [[[5]]]]
    l37a = [l38a]
    l36a = [l37a]
    l35a = [l36a]
    l34a = [l35a]
    l33a = [l34a]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s41 = ["a"]
    s40 = [s41, []]
    s39 = [s40, [[None, "b"]]]
    s38 = [s39]
    s37 = [s38]
    s36 = [s37]
    s35 = [s36]
    s34 = [s35]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 40), wrap([None], 40)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 40), wrap([3], 40)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 40)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(41):
        lt = pa.list_(lt)
    b41 = ["a"]
    b40 = [b41, None]
    b39 = [b40]
    b38 = [b39]
    b37 = [b38]
    b36 = [b37]
    b35 = [b36]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c41 = ["b", "c"]
    c40 = [c41]
    c39 = [c40]
    c38 = [c39]
    c37 = [c38]
    c36 = [c37]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_duoquadragintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l42a = [1, 2]
    l41a = [l42a, [3]]
    l40a = [l41a, [[4]]]
    l39a = [l40a, [[[5]]]]
    l38a = [l39a]
    l37a = [l38a]
    l36a = [l37a]
    l35a = [l36a]
    l34a = [l35a]
    l33a = [l34a]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s42 = ["a"]
    s41 = [s42, []]
    s40 = [s41, [[None, "b"]]]
    s39 = [s40]
    s38 = [s39]
    s37 = [s38]
    s36 = [s37]
    s35 = [s36]
    s34 = [s35]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 41), wrap([None], 41)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 41), wrap([3], 41)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 41)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(42):
        lt = pa.list_(lt)
    b42 = ["a"]
    b41 = [b42, None]
    b40 = [b41]
    b39 = [b40]
    b38 = [b39]
    b37 = [b38]
    b36 = [b37]
    b35 = [b36]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c42 = ["b", "c"]
    c41 = [c42]
    c40 = [c41]
    c39 = [c40]
    c38 = [c39]
    c37 = [c38]
    c36 = [c37]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_triquadragintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l43a = [1, 2]
    l42a = [l43a, [3]]
    l41a = [l42a, [[4]]]
    l40a = [l41a, [[[5]]]]
    l39a = [l40a]
    l38a = [l39a]
    l37a = [l38a]
    l36a = [l37a]
    l35a = [l36a]
    l34a = [l35a]
    l33a = [l34a]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s43 = ["a"]
    s42 = [s43, []]
    s41 = [s42, [[None, "b"]]]
    s40 = [s41]
    s39 = [s40]
    s38 = [s39]
    s37 = [s38]
    s36 = [s37]
    s35 = [s36]
    s34 = [s35]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 42), wrap([None], 42)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 42), wrap([3], 42)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 42)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(43):
        lt = pa.list_(lt)
    b43 = ["a"]
    b42 = [b43, None]
    b41 = [b42]
    b40 = [b41]
    b39 = [b40]
    b38 = [b39]
    b37 = [b38]
    b36 = [b37]
    b35 = [b36]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c43 = ["b", "c"]
    c42 = [c43]
    c41 = [c42]
    c40 = [c41]
    c39 = [c40]
    c38 = [c39]
    c37 = [c38]
    c36 = [c37]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_quattuorquadragintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l44a = [1, 2]
    l43a = [l44a, [3]]
    l42a = [l43a, [[4]]]
    l41a = [l42a, [[[5]]]]
    l40a = [l41a]
    l39a = [l40a]
    l38a = [l39a]
    l37a = [l38a]
    l36a = [l37a]
    l35a = [l36a]
    l34a = [l35a]
    l33a = [l34a]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s44 = ["a"]
    s43 = [s44, []]
    s42 = [s43, [[None, "b"]]]
    s41 = [s42]
    s40 = [s41]
    s39 = [s40]
    s38 = [s39]
    s37 = [s38]
    s36 = [s37]
    s35 = [s36]
    s34 = [s35]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 43), wrap([None], 43)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 43), wrap([3], 43)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 43)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(44):
        lt = pa.list_(lt)
    b44 = ["a"]
    b43 = [b44, None]
    b42 = [b43]
    b41 = [b42]
    b40 = [b41]
    b39 = [b40]
    b38 = [b39]
    b37 = [b38]
    b36 = [b37]
    b35 = [b36]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c44 = ["b", "c"]
    c43 = [c44]
    c42 = [c43]
    c41 = [c42]
    c40 = [c41]
    c39 = [c40]
    c38 = [c39]
    c37 = [c38]
    c36 = [c37]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_quinquequadragintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l45a = [1, 2]
    l44a = [l45a, [3]]
    l43a = [l44a, [[4]]]
    l42a = [l43a, [[[5]]]]
    l41a = [l42a]
    l40a = [l41a]
    l39a = [l40a]
    l38a = [l39a]
    l37a = [l38a]
    l36a = [l37a]
    l35a = [l36a]
    l34a = [l35a]
    l33a = [l34a]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s45 = ["a"]
    s44 = [s45, []]
    s43 = [s44, [[None, "b"]]]
    s42 = [s43]
    s41 = [s42]
    s40 = [s41]
    s39 = [s40]
    s38 = [s39]
    s37 = [s38]
    s36 = [s37]
    s35 = [s36]
    s34 = [s35]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 44), wrap([None], 44)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 44), wrap([3], 44)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 44)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(45):
        lt = pa.list_(lt)
    b45 = ["a"]
    b44 = [b45, None]
    b43 = [b44]
    b42 = [b43]
    b41 = [b42]
    b40 = [b41]
    b39 = [b40]
    b38 = [b39]
    b37 = [b38]
    b36 = [b37]
    b35 = [b36]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c45 = ["b", "c"]
    c44 = [c45]
    c43 = [c44]
    c42 = [c43]
    c41 = [c42]
    c40 = [c41]
    c39 = [c40]
    c38 = [c39]
    c37 = [c38]
    c36 = [c37]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_sexquadragintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l46a = [1, 2]
    l45a = [l46a, [3]]
    l44a = [l45a, [[4]]]
    l43a = [l44a, [[[5]]]]
    l42a = [l43a]
    l41a = [l42a]
    l40a = [l41a]
    l39a = [l40a]
    l38a = [l39a]
    l37a = [l38a]
    l36a = [l37a]
    l35a = [l36a]
    l34a = [l35a]
    l33a = [l34a]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s46 = ["a"]
    s45 = [s46, []]
    s44 = [s45, [[None, "b"]]]
    s43 = [s44]
    s42 = [s43]
    s41 = [s42]
    s40 = [s41]
    s39 = [s40]
    s38 = [s39]
    s37 = [s38]
    s36 = [s37]
    s35 = [s36]
    s34 = [s35]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 45), wrap([None], 45)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 45), wrap([3], 45)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 45)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(46):
        lt = pa.list_(lt)
    b46 = ["a"]
    b45 = [b46, None]
    b44 = [b45]
    b43 = [b44]
    b42 = [b43]
    b41 = [b42]
    b40 = [b41]
    b39 = [b40]
    b38 = [b39]
    b37 = [b38]
    b36 = [b37]
    b35 = [b36]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c46 = ["b", "c"]
    c45 = [c46]
    c44 = [c45]
    c43 = [c44]
    c42 = [c43]
    c41 = [c42]
    c40 = [c41]
    c39 = [c40]
    c38 = [c39]
    c37 = [c38]
    c36 = [c37]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_septquadragintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l47a = [1, 2]
    l46a = [l47a, [3]]
    l45a = [l46a, [[4]]]
    l44a = [l45a, [[[5]]]]
    l43a = [l44a]
    l42a = [l43a]
    l41a = [l42a]
    l40a = [l41a]
    l39a = [l40a]
    l38a = [l39a]
    l37a = [l38a]
    l36a = [l37a]
    l35a = [l36a]
    l34a = [l35a]
    l33a = [l34a]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s47 = ["a"]
    s46 = [s47, []]
    s45 = [s46, [[None, "b"]]]
    s44 = [s45]
    s43 = [s44]
    s42 = [s43]
    s41 = [s42]
    s40 = [s41]
    s39 = [s40]
    s38 = [s39]
    s37 = [s38]
    s36 = [s37]
    s35 = [s36]
    s34 = [s35]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 46), wrap([None], 46)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 46), wrap([3], 46)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 46)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(47):
        lt = pa.list_(lt)
    b47 = ["a"]
    b46 = [b47, None]
    b45 = [b46]
    b44 = [b45]
    b43 = [b44]
    b42 = [b43]
    b41 = [b42]
    b40 = [b41]
    b39 = [b40]
    b38 = [b39]
    b37 = [b38]
    b36 = [b37]
    b35 = [b36]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c47 = ["b", "c"]
    c46 = [c47]
    c45 = [c46]
    c44 = [c45]
    c43 = [c44]
    c42 = [c43]
    c41 = [c42]
    c40 = [c41]
    c39 = [c40]
    c38 = [c39]
    c37 = [c38]
    c36 = [c37]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_octoquadragintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l48a = [1, 2]
    l47a = [l48a, [3]]
    l46a = [l47a, [[4]]]
    l45a = [l46a, [[[5]]]]
    l44a = [l45a]
    l43a = [l44a]
    l42a = [l43a]
    l41a = [l42a]
    l40a = [l41a]
    l39a = [l40a]
    l38a = [l39a]
    l37a = [l38a]
    l36a = [l37a]
    l35a = [l36a]
    l34a = [l35a]
    l33a = [l34a]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s48 = ["a"]
    s47 = [s48, []]
    s46 = [s47, [[None, "b"]]]
    s45 = [s46]
    s44 = [s45]
    s43 = [s44]
    s42 = [s43]
    s41 = [s42]
    s40 = [s41]
    s39 = [s40]
    s38 = [s39]
    s37 = [s38]
    s36 = [s37]
    s35 = [s36]
    s34 = [s35]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 47), wrap([None], 47)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 47), wrap([3], 47)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 47)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(48):
        lt = pa.list_(lt)
    b48 = ["a"]
    b47 = [b48, None]
    b46 = [b47]
    b45 = [b46]
    b44 = [b45]
    b43 = [b44]
    b42 = [b43]
    b41 = [b42]
    b40 = [b41]
    b39 = [b40]
    b38 = [b39]
    b37 = [b38]
    b36 = [b37]
    b35 = [b36]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c48 = ["b", "c"]
    c47 = [c48]
    c46 = [c47]
    c45 = [c46]
    c44 = [c45]
    c43 = [c44]
    c42 = [c43]
    c41 = [c42]
    c40 = [c41]
    c39 = [c40]
    c38 = [c39]
    c37 = [c38]
    c36 = [c37]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_novemquadragintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l49a = [1, 2]
    l48a = [l49a, [3]]
    l47a = [l48a, [[4]]]
    l46a = [l47a, [[[5]]]]
    l45a = [l46a]
    l44a = [l45a]
    l43a = [l44a]
    l42a = [l43a]
    l41a = [l42a]
    l40a = [l41a]
    l39a = [l40a]
    l38a = [l39a]
    l37a = [l38a]
    l36a = [l37a]
    l35a = [l36a]
    l34a = [l35a]
    l33a = [l34a]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s49 = ["a"]
    s48 = [s49, []]
    s47 = [s48, [[None, "b"]]]
    s46 = [s47]
    s45 = [s46]
    s44 = [s45]
    s43 = [s44]
    s42 = [s43]
    s41 = [s42]
    s40 = [s41]
    s39 = [s40]
    s38 = [s39]
    s37 = [s38]
    s36 = [s37]
    s35 = [s36]
    s34 = [s35]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 48), wrap([None], 48)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 48), wrap([3], 48)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 48)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(49):
        lt = pa.list_(lt)
    b49 = ["a"]
    b48 = [b49, None]
    b47 = [b48]
    b46 = [b47]
    b45 = [b46]
    b44 = [b45]
    b43 = [b44]
    b42 = [b43]
    b41 = [b42]
    b40 = [b41]
    b39 = [b40]
    b38 = [b39]
    b37 = [b38]
    b36 = [b37]
    b35 = [b36]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c49 = ["b", "c"]
    c48 = [c49]
    c47 = [c48]
    c46 = [c47]
    c45 = [c46]
    c44 = [c45]
    c43 = [c44]
    c42 = [c43]
    c41 = [c42]
    c40 = [c41]
    c39 = [c40]
    c38 = [c39]
    c37 = [c38]
    c36 = [c37]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_quinquagintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l50a = [1, 2]
    l49a = [l50a, [3]]
    l48a = [l49a, [[4]]]
    l47a = [l48a, [[[5]]]]
    l46a = [l47a]
    l45a = [l46a]
    l44a = [l45a]
    l43a = [l44a]
    l42a = [l43a]
    l41a = [l42a]
    l40a = [l41a]
    l39a = [l40a]
    l38a = [l39a]
    l37a = [l38a]
    l36a = [l37a]
    l35a = [l36a]
    l34a = [l35a]
    l33a = [l34a]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s50 = ["a"]
    s49 = [s50, []]
    s48 = [s49, [[None, "b"]]]
    s47 = [s48]
    s46 = [s47]
    s45 = [s46]
    s44 = [s45]
    s43 = [s44]
    s42 = [s43]
    s41 = [s42]
    s40 = [s41]
    s39 = [s40]
    s38 = [s39]
    s37 = [s38]
    s36 = [s37]
    s35 = [s36]
    s34 = [s35]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 49), wrap([None], 49)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 49), wrap([3], 49)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 49)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(50):
        lt = pa.list_(lt)
    b50 = ["a"]
    b49 = [b50, None]
    b48 = [b49]
    b47 = [b48]
    b46 = [b47]
    b45 = [b46]
    b44 = [b45]
    b43 = [b44]
    b42 = [b43]
    b41 = [b42]
    b40 = [b41]
    b39 = [b40]
    b38 = [b39]
    b37 = [b38]
    b36 = [b37]
    b35 = [b36]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c50 = ["b", "c"]
    c49 = [c50]
    c48 = [c49]
    c47 = [c48]
    c46 = [c47]
    c45 = [c46]
    c44 = [c45]
    c43 = [c44]
    c42 = [c43]
    c41 = [c42]
    c40 = [c41]
    c39 = [c40]
    c38 = [c39]
    c37 = [c38]
    c36 = [c37]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_unquinquagintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l51a = [1, 2]
    l50a = [l51a, [3]]
    l49a = [l50a, [[4]]]
    l48a = [l49a, [[[5]]]]
    l47a = [l48a]
    l46a = [l47a]
    l45a = [l46a]
    l44a = [l45a]
    l43a = [l44a]
    l42a = [l43a]
    l41a = [l42a]
    l40a = [l41a]
    l39a = [l40a]
    l38a = [l39a]
    l37a = [l38a]
    l36a = [l37a]
    l35a = [l36a]
    l34a = [l35a]
    l33a = [l34a]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s51 = ["a"]
    s50 = [s51, []]
    s49 = [s50, [[None, "b"]]]
    s48 = [s49]
    s47 = [s48]
    s46 = [s47]
    s45 = [s46]
    s44 = [s45]
    s43 = [s44]
    s42 = [s43]
    s41 = [s42]
    s40 = [s41]
    s39 = [s40]
    s38 = [s39]
    s37 = [s38]
    s36 = [s37]
    s35 = [s36]
    s34 = [s35]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 50), wrap([None], 50)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 50), wrap([3], 50)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 50)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(51):
        lt = pa.list_(lt)
    b51 = ["a"]
    b50 = [b51, None]
    b49 = [b50]
    b48 = [b49]
    b47 = [b48]
    b46 = [b47]
    b45 = [b46]
    b44 = [b45]
    b43 = [b44]
    b42 = [b43]
    b41 = [b42]
    b40 = [b41]
    b39 = [b40]
    b38 = [b39]
    b37 = [b38]
    b36 = [b37]
    b35 = [b36]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c51 = ["b", "c"]
    c50 = [c51]
    c49 = [c50]
    c48 = [c49]
    c47 = [c48]
    c46 = [c47]
    c45 = [c46]
    c44 = [c45]
    c43 = [c44]
    c42 = [c43]
    c41 = [c42]
    c40 = [c41]
    c39 = [c40]
    c38 = [c39]
    c37 = [c38]
    c36 = [c37]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()


def test_to_parquet_rust_writer_duoquinquagintuple_nested_list_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wrap(x, n):
        for _ in range(n):
            x = [x]
        return x

    l52a = [1, 2]
    l51a = [l52a, [3]]
    l50a = [l51a, [[4]]]
    l49a = [l50a, [[[5]]]]
    l48a = [l49a]
    l47a = [l48a]
    l46a = [l47a]
    l45a = [l46a]
    l44a = [l45a]
    l43a = [l44a]
    l42a = [l43a]
    l41a = [l42a]
    l40a = [l41a]
    l39a = [l40a]
    l38a = [l39a]
    l37a = [l38a]
    l36a = [l37a]
    l35a = [l36a]
    l34a = [l35a]
    l33a = [l34a]
    l32a = [l33a]
    l31a = [l32a]
    l30a = [l31a]
    l29a = [l30a]
    l28a = [l29a]
    l27a = [l28a]
    l26a = [l27a]
    l25a = [l26a]
    l24a = [l25a]
    l23a = [l24a]
    l22a = [l23a]
    l21a = [l22a]
    l20a = [l21a]
    l19a = [l20a]
    l18a = [l19a]
    l17a = [l18a]
    l16a = [l17a]
    l15a = [l16a]
    l14a = [l15a]
    l13a = [l14a]
    l12a = [l13a]
    l11a = [l12a]
    l10a = [l11a]
    l9a = [l10a]
    l8a = [l9a]
    l7a = [l8a]
    l6a = [l7a]
    l5a = [l6a]
    l4a = [l5a]
    l3a = [l4a]
    l2a = [l3a]
    ints_row = [l2a]
    s52 = ["a"]
    s51 = [s52, []]
    s50 = [s51, [[None, "b"]]]
    s49 = [s50]
    s48 = [s49]
    s47 = [s48]
    s46 = [s47]
    s45 = [s46]
    s44 = [s45]
    s43 = [s44]
    s42 = [s43]
    s41 = [s42]
    s40 = [s41]
    s39 = [s40]
    s38 = [s39]
    s37 = [s38]
    s36 = [s37]
    s35 = [s36]
    s34 = [s35]
    s33 = [s34]
    s32 = [s33]
    s31 = [s32]
    s30 = [s31]
    s29 = [s30]
    s28 = [s29]
    s27 = [s28]
    s26 = [s27]
    s25 = [s26]
    s24 = [s25]
    s23 = [s24]
    s22 = [s23]
    s21 = [s22]
    s20 = [s21]
    s19 = [s20]
    s18 = [s19]
    s17 = [s18]
    s16 = [s17]
    s15 = [s16]
    s14 = [s15]
    s13 = [s14]
    s12 = [s13]
    s11 = [s12]
    s10 = [s11]
    s9 = [s10]
    s8 = [s9]
    s7 = [s8]
    s6 = [s7]
    s5 = [s6]
    s4 = [s5]
    s3 = [s4]
    s2 = [s3]
    strs_row = [s2]
    cases = [
        (
            "ints",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [ints_row, [], None, wrap([], 51), wrap([None], 51)],
                        dtype=object,
                    ),
                    "v": [1, 2, 3, 4, 5],
                }
            ),
        ),
        (
            "strs",
            pd.DataFrame({"x": pd.Series([strs_row], dtype=object), "v": [1]}),
        ),
        (
            "floats",
            pd.DataFrame(
                {
                    "x": pd.Series(
                        [wrap([1, 2.5], 51), wrap([3], 51)], dtype=object
                    ),
                    "v": [1, 2],
                }
            ),
        ),
        (
            "all_empty",
            pd.DataFrame(
                {"x": pd.Series([wrap([], 51)], dtype=object), "v": [1]}
            ),
        ),
    ]
    for label, df in cases:
        mine = tmp_path / f"{label}-mine.parquet"
        ref = tmp_path / f"{label}-ref.parquet"
        HybridFrame.from_pandas(df.copy(), copy=False).to_parquet(mine)
        assert pq.read_metadata(mine).created_by.startswith(
            "hybrid-frame rust writer"
        ), label
        df.to_parquet(ref)
        for eng in ("pyarrow", "fastparquet"):
            if eng == "fastparquet":
                pytest.importorskip("fastparquet")
            pd.testing.assert_frame_equal(
                pd.read_parquet(mine, engine=eng),
                pd.read_parquet(ref, engine=eng),
            )

    lt = pa.string()
    for _ in range(52):
        lt = pa.list_(lt)
    b52 = ["a"]
    b51 = [b52, None]
    b50 = [b51]
    b49 = [b50]
    b48 = [b49]
    b47 = [b48]
    b46 = [b47]
    b45 = [b46]
    b44 = [b45]
    b43 = [b44]
    b42 = [b43]
    b41 = [b42]
    b40 = [b41]
    b39 = [b40]
    b38 = [b39]
    b37 = [b38]
    b36 = [b37]
    b35 = [b36]
    b34 = [b35]
    b33 = [b34]
    b32 = [b33]
    b31 = [b32]
    b30 = [b31]
    b29 = [b30]
    b28 = [b29]
    b27 = [b28]
    b26 = [b27]
    b25 = [b26]
    b24 = [b25]
    b23 = [b24]
    b22 = [b23]
    b21 = [b22]
    b20 = [b21]
    b19 = [b20]
    b18 = [b19]
    b17 = [b18]
    b16 = [b17]
    b15 = [b16]
    b14 = [b15]
    b13 = [b14]
    b12 = [b13]
    b11 = [b12]
    b10 = [b11]
    b9 = [b10]
    b8 = [b9]
    b7 = [b8]
    b6 = [b7]
    b5 = [b6]
    b4 = [b5]
    b3 = [b4]
    b2 = [b3]
    a_row1 = [b2]
    c52 = ["b", "c"]
    c51 = [c52]
    c50 = [c51]
    c49 = [c50]
    c48 = [c49]
    c47 = [c48]
    c46 = [c47]
    c45 = [c46]
    c44 = [c45]
    c43 = [c44]
    c42 = [c43]
    c41 = [c42]
    c40 = [c41]
    c39 = [c40]
    c38 = [c39]
    c37 = [c38]
    c36 = [c37]
    c35 = [c36]
    c34 = [c35]
    c33 = [c34]
    c32 = [c33]
    c31 = [c32]
    c30 = [c31]
    c29 = [c30]
    c28 = [c29]
    c27 = [c28]
    c26 = [c27]
    c25 = [c26]
    c24 = [c25]
    c23 = [c24]
    c22 = [c23]
    c21 = [c22]
    c20 = [c21]
    c19 = [c20]
    c18 = [c19]
    c17 = [c18]
    c16 = [c17]
    c15 = [c16]
    c14 = [c15]
    c13 = [c14]
    c12 = [c13]
    c11 = [c12]
    c10 = [c11]
    c9 = [c10]
    c8 = [c9]
    c7 = [c8]
    c6 = [c7]
    c5 = [c6]
    c4 = [c5]
    c3 = [c4]
    c2 = [c3]
    a_row2 = [c2]
    arr = pa.array([a_row1, a_row2], type=lt)
    df_arrow = pd.DataFrame(
        {"x": pd.array(arr, dtype=pd.ArrowDtype(lt)), "v": [1, 2]}
    )
    mine = tmp_path / "arrow-mine.parquet"
    ref = tmp_path / "arrow-ref.parquet"
    HybridFrame.from_pandas(df_arrow.copy(), copy=False).to_parquet(mine)
    assert pq.read_metadata(mine).created_by.startswith("hybrid-frame rust writer")
    df_arrow.to_parquet(ref)
    tm = pq.read_table(mine)
    tr = pq.read_table(ref)
    assert tm.schema.equals(tr.schema)
    assert tm.to_pylist() == tr.to_pylist()
