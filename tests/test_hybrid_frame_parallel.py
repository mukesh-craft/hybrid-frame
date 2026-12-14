"""Pandas-engine multicore kernels (Rust) correctness + fallback tests.

Kernels are forced on for small frames by monkeypatching the engagement
thresholds to 0; correctness is checked against plain pandas.
"""
import numpy as np
import pandas as pd
import pytest

import hybrid_frame
from hybrid_frame import HybridFrame


@pytest.fixture(autouse=True)
def _force_parallel(monkeypatch):
    monkeypatch.setattr(HybridFrame, "_PARALLEL_MIN_ELEMENTS", 0)
    monkeypatch.setattr(HybridFrame, "_PARALLEL_UNARY_MIN_ELEMENTS", 0)
    monkeypatch.setattr(HybridFrame, "_PARALLEL_GROUPBY_MIN_ROWS", 0)
    monkeypatch.setattr(HybridFrame, "_PARALLEL_SCAN_MIN_ELEMENTS", 0)
    yield


@pytest.fixture
def frame():
    rng = np.random.default_rng(42)
    n = 5_000
    return pd.DataFrame({
        "f": rng.normal(0, 10, n),
        "i": rng.integers(-50, 50, n),
        "dept": rng.choice(["eng", "mkt", "sales"], n),
        "name": rng.choice(["a", "bb", "ccc"], n),
    })


def _assert_close(a, b):
    fa, fb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.allclose(fa, fb, equal_nan=True)


def test_clip_parallel(frame):
    df = frame.copy()
    df.loc[::13, "f"] = np.nan
    expected_f = df["f"].clip(lower=-5, upper=5)
    expected_i = df["i"].clip(lower=-5, upper=5)
    hf = HybridFrame.from_pandas(df, copy=False)
    hf.clip(lower=-5, upper=5)
    out = hf.to_pandas(copy=False)
    _assert_close(out["f"], expected_f)
    assert (out["i"].to_numpy() == expected_i.to_numpy()).all()
    assert out["i"].dtype == expected_i.dtype


def test_clip_dict_bounds(frame):
    expected_f = frame["f"].clip(lower=-1)
    expected_i = frame["i"].clip(upper=10)
    hf = HybridFrame.from_pandas(frame.copy(), copy=False)
    hf.clip(lower={"f": -1}, upper={"i": 10})
    out = hf.to_pandas(copy=False)
    _assert_close(out["f"], expected_f)
    assert (out["i"] == expected_i).all()


def test_fillna_parallel(frame):
    df = frame.copy()
    df.loc[::7, "f"] = np.nan
    expected = df.fillna({"f": 3.5})
    hf = HybridFrame.from_pandas(df, copy=False)
    hf.fillna({"f": 3.5})
    _assert_close(hf.to_pandas(copy=False)["f"], expected["f"])


def test_abs_and_round_parallel(frame):
    # pandas .abs() raises on string columns; HybridFrame preserves that
    # (kernel only engages on all-numeric/bool frames). Use numeric frame.
    num = frame[["f", "i"]].copy()
    hf = HybridFrame.from_pandas(num.copy(), copy=False)
    hf2 = HybridFrame.from_pandas(num.copy(), copy=False)
    hf.abs()
    _assert_close(hf.to_pandas(copy=False)["f"], num["f"].abs())
    hf2.round(2)
    _assert_close(hf2.to_pandas(copy=False)["f"], num["f"].round(2))


def test_diff_parallel(frame):
    hf = HybridFrame.from_pandas(frame.copy(), copy=False)
    hf.diff()
    out = hf.to_pandas(copy=False)
    _assert_close(out["f"], frame["f"].diff())
    _assert_close(out["i"], frame["i"].diff())  # int diff -> float64, like pandas
    assert out["i"].dtype == np.float64


def test_cumops_parallel_mixed(frame):
    hf = HybridFrame.from_pandas(frame.copy(), copy=False)
    hf.cumsum()
    out = hf.to_pandas(copy=False)
    _assert_close(out["f"], frame["f"].cumsum())
    # Non-numeric columns unchanged (matches DuckDB path semantics)
    assert (out["name"] == frame["name"]).all()
    hf2 = HybridFrame.from_pandas(frame.copy(), copy=False)
    hf2.cummin()
    _assert_close(hf2.to_pandas(copy=False)["f"], frame["f"].cummin())


def test_groupby_parallel_matches_pandas(frame):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    expected = (
        frame.groupby("dept", dropna=False)
        .agg(f_sum=("f", "sum"), f_mean=("f", "mean"), i_count=("i", "count"),
             f_min=("f", "min"), f_max=("f", "max"), f_std=("f", "std"))
        .reset_index()
        .sort_values("dept").reset_index(drop=True)
    )
    hf = HybridFrame.from_pandas(frame.copy(), copy=False)
    hf.groupby_agg(
        ["dept"],
        {"f": ["sum", "mean", "min", "max", "std"], "i": "count"},
    )
    assert hf._engine.name == "PANDAS_DATAFRAME"
    out = hf.to_pandas(copy=False).sort_values("dept").reset_index(drop=True)
    for col in ["f_sum", "f_mean", "f_min", "f_max", "f_std"]:
        _assert_close(out[col], expected[col])
    assert (out["i_count"] == expected["i_count"]).all()


def test_groupby_parallel_null_key(frame):
    df = frame.copy()
    df.loc[::11, "dept"] = None
    expected_total = df["f"].sum()
    hf = HybridFrame.from_pandas(df, copy=False)
    hf.groupby_agg(["dept"], {"f": "sum"})
    out = hf.to_pandas(copy=False)
    _assert_close([out["f_sum"].sum()], [expected_total])  # NULL group kept


def test_groupby_nunique_falls_back(frame):
    hf = HybridFrame.from_pandas(frame.copy(), copy=False)
    hf.groupby_agg(["dept"], {"name": "nunique"})
    out = hf.to_pandas(copy=False)
    expected = frame.groupby("dept", dropna=False)["name"].nunique()
    got = out.set_index("dept")["name_nunique"].sort_index()
    assert (got == expected.sort_index()).all()


def test_sort_parallel(frame):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    df = frame.copy()
    df.loc[::17, "f"] = np.nan
    expected = df.sort_values(["dept", "f"], ascending=[True, False])
    hf = HybridFrame.from_pandas(df, copy=False)
    hf.sort_values(["dept", "f"], ascending=[True, False])
    out = hf.to_pandas(copy=False)
    # Key sequences must match exactly (ties within equal keys may reorder).
    assert (out["dept"].tolist() == expected["dept"].tolist())
    _assert_close(out["f"], expected["f"])
    # NaN keys last within each dept group
    eng = out[out["dept"] == "eng"]["f"]
    assert eng.isna().sum() == df.loc[df["dept"] == "eng", "f"].isna().sum()
    assert eng.iloc[-1] != eng.iloc[-1]  # last is NaN


def test_threads_one_disables_kernels(frame):
    hf = HybridFrame.from_pandas(frame.copy(), copy=False)
    try:
        HybridFrame.set_pandas_threads(1)
        hf.clip(lower=-5, upper=5)
        _assert_close(hf.to_pandas(copy=False)["f"], frame["f"].clip(-5, 5))
        hf2 = HybridFrame.from_pandas(frame.copy(), copy=False)
        hf2.groupby_agg(["dept"], {"f": "sum"})
        _assert_close(
            hf2.to_pandas(copy=False).sort_values("dept")["f_sum"],
            frame.groupby("dept")["f"].sum().sort_index(),
        )
    finally:
        HybridFrame.set_pandas_threads(0)


def test_no_rust_fallback_parity(frame, monkeypatch):
    monkeypatch.setattr(hybrid_frame.core, "HAS_RUST", False)
    monkeypatch.setattr(hybrid_frame._selector, "HAS_RUST", False)
    hf = HybridFrame.from_pandas(frame.copy(), copy=False)
    hf.clip(lower=-5, upper=5).cumsum()
    out = hf.to_pandas(copy=False)
    _assert_close(out["f"], frame["f"].clip(-5, 5).cumsum())


def test_groupby_arrow_keys_rust(frame):
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    df = frame.copy()
    df["dept"] = pd.array(df["dept"], dtype="string[pyarrow]")
    df.loc[::11, "dept"] = pd.NA
    hf = HybridFrame.from_pandas(df, copy=False)
    hf.groupby_agg(["dept"], {"f": ["sum", "count"]})
    assert hf._engine.name == "PANDAS_DATAFRAME"
    out = hf.to_pandas(copy=False)
    got = dict(zip(out["dept"].astype(object), out["f_sum"]))
    expected = df.groupby("dept", dropna=False)["f"].sum()
    assert len(got) == len(expected)
    for key, val in expected.items():
        _assert_close([got[key]], [val])


def test_native_chain_groupby_matches_pandas():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    from hybrid_frame.core import _numeric_numpy_view
    rng = np.random.default_rng(7)
    n = 200
    df = pd.DataFrame({
        "dept": pd.array(rng.choice(["a", "b", "c"], n), dtype="string[pyarrow]"),
        "region": pd.array(rng.choice(["x", "y"], n), dtype="string[pyarrow]"),
        "age": rng.integers(20, 70, n),
        "salary": rng.integers(30000, 150000, n).astype(float),
    })
    df.loc[::17, "dept"] = pd.NA
    def buffers(series):
        chunked = series.array.__arrow_array__().combine_chunks()
        bufs = chunked.buffers()
        import pyarrow as pa
        if pa.types.is_large_string(chunked.type):
            off = np.frombuffer(bufs[1], dtype=np.int64).astype(np.int32)
        else:
            off = np.frombuffer(bufs[1], dtype=np.int32)
        off = off[chunked.offset: chunked.offset + len(chunked) + 1]
        data = np.frombuffer(bufs[2], dtype=np.uint8)
        if bufs[0] is None:
            return off, data, np.empty(0, dtype=np.uint8), False, int(chunked.offset)
        return off, data, np.frombuffer(bufs[0], dtype=np.uint8), True, int(chunked.offset)
    o1, d1, v1, hv1, vo1 = buffers(df["dept"])
    o2, d2, v2, hv2, vo2 = buffers(df["region"])
    out = hybrid_frame._core.native_chain_groupby(
        o1, d1, v1, hv1, vo1, o2, d2, v2, hv2, vo2,
        _numeric_numpy_view(df["age"]), 30,
        _numeric_numpy_view(df["salary"]), 3,
    )
    off1_b, data1_b, val1_b, off2_b, data2_b, val2_b, means_b = out
    means = np.frombuffer(means_b, dtype=np.float64)
    def keys(off_b, data_b, val_b):
        import pyarrow as pa
        k = len(means)
        arr = pa.Array.from_buffers(pa.string(), k, [pa.py_buffer(val_b), pa.py_buffer(np.frombuffer(off_b, dtype=np.int32)), pa.py_buffer(data_b)])
        return pd.array(arr).astype(object)
    got = list(zip(keys(off1_b, data1_b, val1_b), keys(off2_b, data2_b, val2_b), means))
    expected = (
        df[df.age > 30].groupby(["dept", "region"], dropna=False)["salary"]
        .mean().sort_values(ascending=False).head(3)
    )
    assert len(got) == len(expected)
    for (gd, gr, gm), (ed, er), em in zip(got, expected.index, expected.values):
        assert (gd == ed) or (pd.isna(gd) and pd.isna(ed))
        assert gr == er
        assert abs(gm - em) < 1e-6


def test_native_join_arrow_keys():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    left = HybridFrame.from_pandas(pd.DataFrame({
        "k": pd.array(["a", "b", "a", None], dtype="string[pyarrow]"),
        "v": [1, 2, 3, 4],
    }), copy=False)
    right = HybridFrame.from_pandas(pd.DataFrame({
        "k": pd.array(["a", "a", "c"], dtype="string[pyarrow]"),
        "w": [10, 20, 30],
    }), copy=False)
    left.join(right, on="k", how="inner")
    assert left._engine.name == "PANDAS_DATAFRAME"
    out = left.to_pandas(copy=False)
    assert out.shape[0] == 4
    left2 = HybridFrame.from_pandas(pd.DataFrame({
        "k": pd.array(["a", "b", "a", None], dtype="string[pyarrow]"),
        "v": [1, 2, 3, 4],
    }), copy=False)
    right2 = HybridFrame.from_pandas(pd.DataFrame({
        "k": pd.array(["a", "c"], dtype="string[pyarrow]"), "w": [10, 30],
    }), copy=False)
    left2.join(right2, on="k", how="left")
    out2 = left2.to_pandas(copy=False)
    assert out2.shape[0] == 4


def test_native_like_filter_arrow():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    df = pd.DataFrame({
        "name": pd.array(["user_1", "admin", "user_2", None], dtype="string[pyarrow]"),
        "v": [1, 2, 3, 4],
    })
    hf = HybridFrame.from_pandas(df, copy=False)
    hf.filter("name LIKE 'user_%'")
    assert hf._engine.name == "PANDAS_DATAFRAME"
    assert hf.to_pandas(copy=False)["v"].tolist() == [1, 3]


def test_native_nunique_all_string():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    df = pd.DataFrame({
        "a": pd.array(["x", "y", "x", None], dtype="string[pyarrow]"),
        "b": pd.array(["m", "m", "n", "n"], dtype="string[pyarrow]"),
    })
    hf = HybridFrame.from_pandas(df, copy=False)
    result = hf.nunique()
    assert dict(result) == dict(df.nunique())

def test_native_join_right_full_multikey():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    left_pdf = pd.DataFrame({
        "k1": pd.array(["a", "b", "a"], dtype="string[pyarrow]"),
        "k2": pd.array(["x", "x", "y"], dtype="string[pyarrow]"),
        "v": [1, 2, 3],
    })
    right_pdf = pd.DataFrame({
        "k1": pd.array(["a", "c"], dtype="string[pyarrow]"),
        "k2": pd.array(["y", "x"], dtype="string[pyarrow]"),
        "w": [10, 20],
    })
    left = HybridFrame.from_pandas(left_pdf.copy(), copy=False)
    right = HybridFrame.from_pandas(right_pdf.copy(), copy=False)
    left.join(right, on=["k1", "k2"], how="right")
    assert left._engine.name == "PANDAS_DATAFRAME"
    out = left.to_pandas(copy=False)
    merged = left_pdf.merge(right_pdf, on=["k1", "k2"], how="right")
    def _norm(v):
        return "<NULL>" if pd.isna(v) else str(v)

    def _norm_num(v):
        return "<NULL>" if pd.isna(v) else str(float(v))

    got = sorted(
        (_norm(a), _norm(b), _norm_num(c), _norm_num(d))
        for a, b, c, d in zip(
            out.iloc[:, 0].astype(object), out.iloc[:, 1].astype(object),
            out.iloc[:, 2].astype(object), out.iloc[:, 3].astype(object),
        )
    )
    # Keys coalesced like pandas merge (right-only rows take key values
    # from the right side).
    expected = sorted(
        (_norm(a), _norm(b), _norm_num(c), _norm_num(d))
        for a, b, c, d in zip(
            merged.iloc[:, 0].astype(object), merged.iloc[:, 1].astype(object),
            merged["v"].astype(object), merged["w"].astype(object),
        )
    )
    assert got == expected
    left2 = HybridFrame.from_pandas(left_pdf.copy(), copy=False)
    right2 = HybridFrame.from_pandas(right_pdf.copy(), copy=False)
    left2.join(right2, on=["k1", "k2"], how="full outer")
    assert left2._engine.name == "PANDAS_DATAFRAME"
    assert left2.shape[0] == 4


def test_filter_arithmetic_bypass():
    df = pd.DataFrame({
        "age": [20, 35, 50],
        "salary": [100.0, 200.0, 300.0],
    })
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.filter("age + 1 > 30")
    assert hf._engine.name == "PANDAS_DATAFRAME"
    assert hf.to_pandas(copy=False)["age"].tolist() == [35, 50]
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.filter("(age + 5) * 2 >= 100")
    assert hf2._engine.name == "PANDAS_DATAFRAME"
    assert hf2.to_pandas(copy=False)["age"].tolist() == [50]
    hf3 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf3.filter("salary / 2 > 75")
    assert hf3._engine.name == "PANDAS_DATAFRAME"
    assert hf3.to_pandas(copy=False)["age"].tolist() == [35, 50]
    hf4 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf4.filter("age / 2 > 10")
    assert hf4._engine.name == "DUCKDB_RELATION"

def test_native_join_numeric_keys():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    left_pdf = pd.DataFrame({"k": [1, 2, 2, 3], "v": [10, 20, 30, 40]})
    right_pdf = pd.DataFrame({"k": [2, 4], "w": [99, 98]})
    left = HybridFrame.from_pandas(left_pdf.copy(), copy=False)
    right = HybridFrame.from_pandas(right_pdf.copy(), copy=False)
    left.join(right, on="k", how="right")
    assert left._engine.name == "PANDAS_DATAFRAME"
    out = left.to_pandas(copy=False)
    assert out.shape[0] == 3
    # full outer adds unmatched left rows (k=1 and k=3)
    left2 = HybridFrame.from_pandas(left_pdf.copy(), copy=False)
    right2 = HybridFrame.from_pandas(right_pdf.copy(), copy=False)
    left2.join(right2, on="k", how="full outer")
    assert left2._engine.name == "PANDAS_DATAFRAME"
    assert left2.shape[0] == 5


def test_filter_functions_and_dates():
    df = pd.DataFrame({
        "name": ["Bob", "alice", "BO"],
        "age": [20, 35, 50],
        "ts": pd.to_datetime(["2024-01-01", "2024-06-01", "2024-12-01"]),
    })
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.filter("ABS(age - 40) < 15")
    assert hf._engine.name == "PANDAS_DATAFRAME"
    assert hf.to_pandas(copy=False)["name"].tolist() == ["alice", "BO"]
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.filter("LENGTH(name) > 3")
    assert hf2._engine.name == "PANDAS_DATAFRAME"
    assert hf2.to_pandas(copy=False)["name"].tolist() == ["alice"]
    hf3 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf3.filter("UPPER(name) = 'BOB'")
    assert hf3._engine.name == "PANDAS_DATAFRAME"
    assert hf3.to_pandas(copy=False)["name"].tolist() == ["Bob"]
    hf4 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf4.filter("ts > DATE '2024-03-01'")
    assert hf4._engine.name == "PANDAS_DATAFRAME"
    assert hf4.to_pandas(copy=False)["name"].tolist() == ["alice", "BO"]

def test_native_join_mixed_keys():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    left_pdf = pd.DataFrame({
        "s": pd.array(["a", "b", "a"], dtype="string[pyarrow]"),
        "n": [1, 1, 2],
        "v": [10, 20, 30],
    })
    right_pdf = pd.DataFrame({
        "s": pd.array(["a", "b"], dtype="string[pyarrow]"),
        "n": [2, 1],
        "w": [99, 98],
    })
    left = HybridFrame.from_pandas(left_pdf.copy(), copy=False)
    right = HybridFrame.from_pandas(right_pdf.copy(), copy=False)
    left.join(right, on=["s", "n"], how="inner")
    assert left._engine.name == "PANDAS_DATAFRAME"
    out = left.to_pandas(copy=False)
    assert out.shape[0] == 2  # (a,2)->w99, (b,1)->w98
    assert set(out["w"].astype(object)) == {98, 99}


def test_native_join_datetime_keys():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    left_pdf = pd.DataFrame({
        "ts": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]),
        "v": [1, 2, 3],
    })
    right_pdf = pd.DataFrame({
        "ts": pd.to_datetime(["2024-02-01", "2024-04-01"]),
        "w": [20, 40],
    })
    left = HybridFrame.from_pandas(left_pdf.copy(), copy=False)
    right = HybridFrame.from_pandas(right_pdf.copy(), copy=False)
    left.join(right, on="ts", how="left")
    assert left._engine.name == "PANDAS_DATAFRAME"
    out = left.to_pandas(copy=False)
    assert out.shape[0] == 3
    assert out["w"].iloc[1] == 20


def test_filter_case_bypass():
    df = pd.DataFrame({
        "name": ["Bob", "alice", "BO"],
        "age": [20, 35, 50],
        "salary": [100.0, 200.0, 300.0],
    })
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.filter("CASE WHEN age > 30 THEN 'old' ELSE 'young' END = 'old'")
    assert hf._engine.name == "PANDAS_DATAFRAME"
    assert hf.to_pandas(copy=False)["name"].tolist() == ["alice", "BO"]


def test_rolling_mean_sum_semantics():
    df = pd.DataFrame({"v": [1.0, np.nan, 3.0, 4.0], "i": [10, 20, 30, 40]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.rolling_mean(2)
    out = hf.to_pandas(copy=False)
    expected = df.rolling(2).mean()
    for c in ["v", "i"]:
        assert np.allclose(out[c].astype(float), expected[c], equal_nan=True)
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.rolling_sum(3, min_periods=1)
    out2 = hf2.to_pandas(copy=False)
    expected2 = df.rolling(3, min_periods=1).sum()
    for c in ["v", "i"]:
        assert np.allclose(out2[c].astype(float), expected2[c], equal_nan=True)

def test_native_reductions_match_pandas():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    df = pd.DataFrame({
        "f": [1.0, 2.0, np.nan, 4.0],
        "i": [10, 20, 30, 40],
    })
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    for name in ["sum", "mean", "min", "max", "count", "prod", "std", "var", "median"]:
        got = getattr(hf, name)()
        expected = getattr(df, name)()
        for c in ["f", "i"]:
            assert np.isclose(
                float(got[c]), float(expected[c]), equal_nan=True
            ), (name, c)
    got1 = hf.sum(axis=1)
    expected1 = df.sum(axis=1)
    assert np.allclose(got1.astype(float), expected1.astype(float), equal_nan=True)


def test_native_shift_pct_rank():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    df = pd.DataFrame({"f": [1.0, 2.0, 3.0], "i": [10, 20, 30]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.shift(1)
    out = hf.to_pandas(copy=False)
    assert np.allclose(out["f"].astype(float), df["f"].shift(1), equal_nan=True)
    assert np.allclose(out["i"].astype(float), df["i"].shift(1).astype(float), equal_nan=True)
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.pct_change(1)
    assert np.allclose(
        hf2.to_pandas(copy=False)["f"].astype(float),
        df["f"].pct_change(1),
        equal_nan=True,
    )
    hf3 = HybridFrame.from_pandas(
        pd.DataFrame({"f": [3.0, 1.0, 2.0, 1.0]}), copy=False
    )
    hf3.rank()
    assert hf3.to_pandas(copy=False)["f"].tolist() == [4.0, 1.5, 3.0, 1.5]

def test_native_binary_ops():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    df = pd.DataFrame({"f": [1.0, 2.0, 3.0], "i": [10, 20, 30]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.add(1)
    out = hf.to_pandas(copy=False)
    assert out["i"].tolist() == [11, 21, 31]
    assert out["f"].tolist() == [2.0, 3.0, 4.0]
    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.mul(2)
    assert hf2.to_pandas(copy=False)["i"].tolist() == [20, 40, 60]
    hf3 = HybridFrame.from_pandas(df.copy(), copy=False)
    assert hf3.eq(2)["f"].tolist() == [False, True, False]
    assert hf3.gt(15)["i"].tolist() == [False, True, True]
    other = HybridFrame.from_pandas(
        pd.DataFrame({"f": [100.0, 200.0, 300.0], "i": [1, 2, 3]}), copy=False
    )
    hf4 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf4.add(other)
    assert hf4.to_pandas(copy=False)["f"].tolist() == [101.0, 202.0, 303.0]


def test_rolling_std_min_max_native():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    df = pd.DataFrame({"v": [1.0, np.nan, 3.0, 4.0, 2.0]})
    for name, fn in [
        ("std", lambda h: h.rolling_std(3, min_periods=1)),
        ("min", lambda h: h.rolling_min(3, min_periods=1)),
        ("max", lambda h: h.rolling_max(3, min_periods=1)),
    ]:
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        fn(hf)
        got = hf.to_pandas(copy=False)["v"].astype(float)
        expected = getattr(df["v"].rolling(3, min_periods=1), name)()
        assert np.allclose(got, expected, equal_nan=True), name

def test_parallel_binary_np_direct():
    if not hybrid_frame.HAS_RUST:
        pytest.skip("Rust extension not built")
    from hybrid_frame import _core

    a = np.array([1.0, 2.0, 3.0])
    b = np.array([10.0, 20.0, 30.0])
    arrs, tags = _core.parallel_binary_np(0, [a], [b], [], False)
    assert tags == ["f64"]
    assert arrs[0].tolist() == [11.0, 22.0, 33.0]
    arrs, _ = _core.parallel_binary_np(0, [a], [], [1.5], True)
    assert arrs[0].tolist() == [2.5, 3.5, 4.5]
    arrs, _ = _core.parallel_binary_np(12, [a], [b], [], False)
    assert arrs[0].tolist() == [1, 1, 1]
    arrs, _ = _core.parallel_binary_np(2, [np.array([1, 2, 3])], [np.array([4, 5, 6])], [], False)
    assert arrs[0].tolist() == [4, 10, 18]
    with pytest.raises(Exception):
        _core.parallel_binary_np(0, [np.array([1, 2])], [], [0.5], True)
    with pytest.raises(Exception):
        _core.parallel_binary_np(3, [np.array([1, 2])], [np.array([1, 1])], [], False)


def test_binary_np_single_column_path():
    df = pd.DataFrame({"v": [1.0, 2.0, 3.0]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.add(1.5)
    assert hf.to_pandas(copy=False)["v"].tolist() == [2.5, 3.5, 4.5]
    hf2 = HybridFrame.from_pandas(pd.DataFrame({"v": np.arange(10)}), copy=False)
    hf2.add(0.5)
    assert hf2.to_pandas(copy=False)["v"].astype(float).tolist() == [x + 0.5 for x in range(10)]
    out = HybridFrame.from_pandas(df.copy(), copy=False).gt(2.0)
    assert out["v"].astype(bool).tolist() == [False, False, True]


def test_moment_reductions_native():
    rng = np.random.default_rng(3)
    for _trial in range(10):
        n = int(rng.integers(50, 300))
        df = pd.DataFrame({
            "v": rng.choice([0.0, 1e6]) + rng.normal(size=n) * 10,
            "i": rng.integers(0, 5, size=n),
        })
        df.loc[rng.random(n) < 0.2, "v"] = np.nan
        # reductions engage above the 50k-element floor; use a wide
        # frame copy by repeating rows is unnecessary: _try_native_reduce
        # floor is max(_PARALLEL_MIN_ELEMENTS, 50_000) = 50_000 here
        # since the fixture sets _PARALLEL_MIN_ELEMENTS=0, floor is 50k.
        # Repeat to exceed it.
        df_big = pd.concat([df] * 300, ignore_index=True)
        hf_big = HybridFrame.from_pandas(df_big.copy(), copy=False)
        for meth in ("skew", "kurtosis", "sem"):
            got = getattr(hf_big, meth)()
            exp = getattr(df_big, meth)()
            assert np.allclose(got.astype(float), exp.astype(float), equal_nan=True, rtol=1e-6, atol=1e-8), meth
        for meth in ("any", "all"):
            got = getattr(hf_big, meth)()
            exp = getattr(df_big, meth)()
            assert got.astype(bool).tolist() == exp.astype(bool).tolist()
    # constant series: skew/kurt are 0.0 in pandas once n is large enough
    dfc = pd.DataFrame({"v": np.full(60000, 3.5)})
    hfc = HybridFrame.from_pandas(dfc.copy(), copy=False)
    assert hfc.skew().tolist() == [0.0]
    assert hfc.kurtosis().tolist() == [0.0]
    assert hfc.sem().tolist() == [0.0]


def test_corr_cov_native_pairwise():
    rng = np.random.default_rng(61)
    for _trial in range(10):
        n = int(rng.integers(0, 80))
        k = int(rng.integers(1, 5))
        df = pd.DataFrame({f"c{j}": rng.normal(size=n) * rng.choice([1.0, 10.0]) for j in range(k)})
        if n and k > 1:
            df.loc[rng.random(n) < 0.2, "c0"] = np.nan
            df.loc[rng.random(n) < 0.2, "c1"] = np.nan
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        for label, got, exp in [
            ("corr", hf.corr(), df.corr()),
            ("corr_mp", hf.corr(min_periods=5), df.corr(min_periods=5)),
            ("cov", hf.cov(), df.cov()),
            ("cov_ddof0", hf.cov(ddof=0), df.cov(ddof=0)),
            ("cov_ddof2", hf.cov(ddof=2, min_periods=3), df.cov(ddof=2, min_periods=3)),
        ]:
            assert np.allclose(
                np.asarray(got, dtype=float), np.asarray(exp, dtype=float),
                equal_nan=True, rtol=1e-8, atol=1e-10,
            ), label
    # constant column: corr diag NaN, cov diag 0.0
    df = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [1.0, 2.0, 3.0]})
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    # below the element gate this delegates; either way values must match
    assert np.allclose(np.asarray(hf.corr(), float), np.asarray(df.corr(), float), equal_nan=True)
    assert np.allclose(np.asarray(hf.cov(), float), np.asarray(df.cov(), float), equal_nan=True)


def test_clip_cumsum_caller_frame_not_mutated_copy_false():
    # Shallow detach: clip/cumsum on a copy=False frame replace columns
    # wholesale and must never write into the caller's blocks, including
    # untouched string columns and columns handled by the fallback path.
    rng = np.random.default_rng(7)
    n = 20_000
    df = pd.DataFrame(
        {
            "x": rng.normal(0, 10, n),
            "k": rng.integers(-50, 50, n),
            "dept": rng.choice(["eng", "mkt"], n),
        }
    )
    snap_x = df["x"].to_numpy().copy()
    snap_k = df["k"].to_numpy().copy()
    snap_dept = df["dept"].to_numpy().copy()
    hf = HybridFrame.from_pandas(df, copy=False)
    hf.clip(lower=-5, upper=5)
    assert np.array_equal(df["x"].to_numpy(), snap_x)
    assert np.array_equal(df["k"].to_numpy(), snap_k)
    assert (df["dept"].to_numpy() == snap_dept).all()
    out = hf.to_pandas(copy=False)
    _assert_close(out["x"], np.clip(snap_x, -5, 5))
    assert (out["dept"].to_numpy() == snap_dept).all()

    hf2 = HybridFrame.from_pandas(df, copy=False)
    hf2.cumsum()
    assert np.array_equal(df["x"].to_numpy(), snap_x)
    assert np.array_equal(df["k"].to_numpy(), snap_k)
    out2 = hf2.to_pandas(copy=False)
    _assert_close(out2["x"], pd.Series(snap_x).cumsum())
    assert (out2["k"].to_numpy() == pd.Series(snap_k).cumsum().to_numpy()).all()
    assert str(out2["k"].dtype) == str(df["k"].dtype)


def test_clip_cumsum_arrow_dtype_preserved():
    pa = pytest.importorskip("pyarrow")
    df = pd.DataFrame(
        {
            "x": pd.array([1.0, None, 10.0, -2.0], dtype=pd.ArrowDtype(pa.float64())),
            "k": pd.array([3, None, 7, 1], dtype=pd.ArrowDtype(pa.int64())),
        }
    )
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.clip(lower=0, upper=5)
    out = hf.to_pandas(copy=False)
    assert str(out["x"].dtype) == "double[pyarrow]"
    assert str(out["k"].dtype) == "int64[pyarrow]"
    assert out["x"].isna().tolist() == [False, True, False, False]
    assert out["x"].dropna().tolist() == [1.0, 5.0, 0.0]
    assert out["k"].dropna().tolist() == [3, 5, 1]

    hf2 = HybridFrame.from_pandas(df.copy(), copy=False)
    hf2.cumsum()
    out2 = hf2.to_pandas(copy=False)
    expected = df.cumsum()
    assert str(out2["x"].dtype) == "double[pyarrow]"
    assert out2["x"].isna().tolist() == expected["x"].isna().tolist()
    assert out2["x"].dropna().tolist() == expected["x"].dropna().tolist()


def test_cum_ops_nan_skipna_semantics():
    # Regression: kernel cum* must match pandas skipna semantics — NaN
    # positions emit NaN, accumulation resumes after them (previously a
    # single NaN poisoned SUM/PROD forever and MIN/MAX emitted the
    # running extremum at NaN positions).
    vals = [1.0, np.nan, 3.0, 4.0, np.nan, -2.0]
    df = pd.DataFrame({"x": vals})
    for name in ("cumsum", "cumprod", "cummin", "cummax"):
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        getattr(hf, name)()
        _assert_close(hf.to_pandas(copy=False)["x"], getattr(df, name)()["x"])
    # Leading NaNs
    df2 = pd.DataFrame({"x": [np.nan, np.nan, 5.0]})
    for name in ("cumsum", "cumprod", "cummin", "cummax"):
        hf = HybridFrame.from_pandas(df2.copy(), copy=False)
        getattr(hf, name)()
        _assert_close(hf.to_pandas(copy=False)["x"], getattr(df2, name)()["x"])

def test_abs_mixed_frame_numeric_only():
    # Regression: abs() on a mixed frame crashed in its pandas path
    # (whole-frame .abs() over string columns) while the DuckDB path is
    # numeric-only. Non-numeric columns now pass through unchanged.
    df = pd.DataFrame(
        {
            "x": [-1.0, 2.0, -3.0],
            "k": np.array([-4, 5, -6]),
            "s": ["a", "b", "c"],
        }
    )
    hf = HybridFrame.from_pandas(df.copy(), copy=False)
    hf.abs()
    out = hf.to_pandas(copy=False)
    assert out["x"].tolist() == [1.0, 2.0, 3.0]
    assert out["k"].tolist() == [4, 5, 6]
    assert out["s"].tolist() == ["a", "b", "c"]


def test_shallow_detach_ops_leave_caller_unchanged():
    # Assign-only ops (fillna/round/diff/shift/pct_change/abs/rank) take
    # the shallow-detach fast path on copy=False frames; the caller's
    # DataFrame must never be written through shared blocks.
    df = pd.DataFrame(
        {
            "f": [1.0, np.nan, -3.5],
            "i": np.array([15, 25, 149]),
            "s": ["a", None, "c"],
        }
    )
    snap = df.copy(deep=True)
    for fn in (
        lambda h: h.fillna(0),
        lambda h: h.round(-1),
        lambda h: h.round(2),
        lambda h: h.diff(),
        lambda h: h.shift(1),
        lambda h: h.pct_change(),
        lambda h: h.abs(),
        lambda h: h.rank(),
    ):
        hf = HybridFrame.from_pandas(df, copy=False)
        fn(hf)
        pd.testing.assert_frame_equal(df, snap)
    # fillna still fills nulls inside string columns (null-skip fast path
    # only skips columns that provably have no nulls).
    hf = HybridFrame.from_pandas(df, copy=False)
    hf.fillna(0)
    assert hf.to_pandas(copy=False)["s"].tolist() == ["a", 0, "c"]
    # round with negative decimals still rounds integer columns.
    hf = HybridFrame.from_pandas(df, copy=False)
    hf.round(-1)
    out = hf.to_pandas(copy=False)
    assert out["i"].tolist() == [20, 20, 150]
    assert out["s"].tolist() == ["a", None, "c"]


def test_pct_change_pad_fill_nan_semantics():
    # Regression (exposed by always-engage native threading): the Rust
    # pct kernel must implement pandas pad-fill semantics — forward-fill
    # NaNs, then ratio against the filled lag — for all periods,
    # including leading NaNs. Previously one NaN poisoned every later
    # value. Round must also match pandas bit-exactly (divide by the
    # power of ten, not multiply by its inexact reciprocal).
    import warnings as _w

    rng = np.random.default_rng(3)
    for _trial in range(10):
        n = int(rng.integers(2, 200))
        x = rng.standard_normal(n) * 10
        x[rng.random(n) < 0.3] = np.nan
        df = pd.DataFrame({"x": x})
        for per in (0, 1, 2, 5):
            with _w.catch_warnings():
                _w.simplefilter("ignore")
                exp = df.pct_change(periods=per)["x"].to_numpy()
            hf = HybridFrame.from_pandas(df.copy(), copy=False)
            hf.pct_change(periods=per)
            got = hf.to_pandas(copy=False)["x"].to_numpy(dtype=float)
            assert np.allclose(got, exp, equal_nan=True), (per, got, exp)
    for dec in (-2, -1, 0, 1, 2, 6):
        x = rng.standard_normal(2000) * 100
        df = pd.DataFrame({"x": x})
        exp = df.round(dec)["x"].to_numpy()
        hf = HybridFrame.from_pandas(df.copy(), copy=False)
        hf.round(dec)
        got = hf.to_pandas(copy=False)["x"].to_numpy(dtype=float)
        assert np.array_equal(got, exp), dec