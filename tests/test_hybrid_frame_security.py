"""Security/robustness regressions from the exhaustive audit.

C1: filter-expression parser stack overflow (SIGSEGV) — subprocess
crash-regression test plus in-process depth-cap checks.
M3: resample after set_index on a parquet-sourced frame.
M4: set_max_memory_gb validation (no global-state poisoning).
L3: from_pandas(None) / filter(None) raise HybridFrameError.
"""
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

from hybrid_frame import HybridFrame
from hybrid_frame._common import HybridFrameError


def test_filter_deep_nesting_crashes_no_more():
    code = textwrap.dedent(
        """
        import warnings; warnings.filterwarnings("ignore")
        import pandas as pd
        from hybrid_frame import HybridFrame
        df = pd.DataFrame({"a": [1, 2, 3]})
        for make in (lambda: "(" * 200000 + "a > 1" + ")" * 200000,
                     lambda: "NOT " * 100000 + "a > 1",
                     lambda: "ABS(" * 100000 + "a" + ")" * 100000 + " > 1"):
            try:
                HybridFrame.from_pandas(df.copy()).filter(make())
                print("NO-ERROR")
            except Exception as e:
                print("EXC", type(e).__name__)
        """
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(__import__("pathlib").Path(__file__).resolve().parent.parent),
    )
    # A segfault would give a negative returncode; a handled error exits 0.
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.count("EXC HybridFrameError") == 3
    assert "NO-ERROR" not in r.stdout


def test_filter_moderate_nesting_still_works():
    df = pd.DataFrame({"a": [1, 2, 3]})
    expr = "(" * 100 + "a > 1" + ")" * 100
    out = HybridFrame.from_pandas(df.copy()).filter(expr).to_pandas(copy=False)
    assert out["a"].tolist() == [2, 3]


def test_resample_after_set_index_from_parquet(tmp_path):
    p = tmp_path / "r.parquet"
    idx = pd.date_range("2024-01-01", periods=48, freq="h")
    pd.DataFrame({"t": idx, "v": np.arange(48, dtype=float)}).to_parquet(p)
    hf = HybridFrame.from_parquet(p)
    hf.set_index("t")
    got = hf.resample_mean("6h").to_pandas(copy=False)
    assert got["v"].tolist() == [2.5, 8.5, 14.5, 20.5, 26.5, 32.5, 38.5, 44.5]


def test_set_max_memory_gb_validation():
    try:
        HybridFrame.set_max_memory_gb(1.5)
        assert HybridFrame._MAX_MEMORY_GB == 1.5
        HybridFrame.set_max_memory_gb("0.25")
        assert HybridFrame._MAX_MEMORY_GB == 0.25
        for bad in ["1GB'); CREATE TABLE x(a int); --", "abc", -1, float("nan"), float("inf"), None]:
            with pytest.raises(HybridFrameError):
                HybridFrame.set_max_memory_gb(bad)
        # state untouched by rejected values
        assert HybridFrame._MAX_MEMORY_GB == 0.25
    finally:
        HybridFrame.set_max_memory_gb(0.0)


def test_input_validation_none():
    with pytest.raises(HybridFrameError):
        HybridFrame.from_pandas(None)
    with pytest.raises(HybridFrameError):
        HybridFrame.from_pandas(pd.DataFrame({"a": [1]})).filter(None)


def test_filter_strict_mode_rejects_sql_surface():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]})
    out = HybridFrame.from_pandas(df.copy()).filter("a > 1", strict=True)
    assert out.to_pandas(copy=False)["a"].tolist() == [2, 3]
    out = HybridFrame.from_pandas(df.copy()).filter("b IN (10, 30)", strict=True)
    assert out.to_pandas(copy=False)["a"].tolist() == [1, 3]
    for expr in [
        "(a > 1) OR (SELECT 1)=1",
        "a IN (SELECT a FROM t)",
        "a > 1; DROP TABLE t",
        "a > 1 UNION SELECT 1",
    ]:
        with pytest.raises(HybridFrameError):
            HybridFrame.from_pandas(df.copy()).filter(expr, strict=True)


def test_to_pickle_url_never_writes_locally(tmp_path, monkeypatch):
    # Regression: s3://bucket/x.pkl must not succeed as a local
    # ./s3:/bucket/x.pkl write when that directory exists (pandas
    # raises the fsspec ImportError instead).
    monkeypatch.chdir(tmp_path)
    (tmp_path / "s3:" / "bucket").mkdir(parents=True)
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ImportError):
        HybridFrame.from_pandas(df.copy()).to_pickle("s3://bucket/x.pkl")
    assert not (tmp_path / "s3:" / "bucket" / "x.pkl").exists()


def test_parallel_columnar_rejects_invalid_buffers():
    # In-place kernel contract: writable, contiguous, correctly typed,
    # non-aliasing outputs of matching length; invalid op codes rejected.
    core = pytest.importorskip("hybrid_frame._core")
    a = np.array([1.0, 2.0, 3.0])
    ro = np.frombuffer(b"\x00" * 24, dtype=np.float64)
    ro.flags.writeable = False
    with pytest.raises(ValueError):
        core.parallel_columnar(99, [a], [np.empty(3)], [], [])
    with pytest.raises(ValueError):
        core.parallel_columnar(-1, [a], [np.empty(3)], [], [])
    with pytest.raises(ValueError):
        core.parallel_columnar(5, [a], [ro], [], [])
    with pytest.raises(ValueError):
        core.parallel_columnar(5, [a], [a], [], [])  # aliased in/out
    big = np.arange(6, dtype=np.float64)
    with pytest.raises(ValueError):
        core.parallel_columnar(5, [big[:3]], [big[1:4]], [], [])  # overlapping
    with pytest.raises(ValueError):
        core.parallel_columnar(5, [a], [np.empty(3, dtype=np.int32)], [], [])
    with pytest.raises(ValueError):
        core.parallel_columnar(5, [a], [np.empty(3, dtype=np.float32)], [], [])
    with pytest.raises(ValueError):
        core.parallel_columnar(5, [a], [np.empty(2)], [], [])
    with pytest.raises(ValueError):
        core.parallel_columnar(5, [a], [], [], [])
    with pytest.raises(ValueError):
        core.parallel_columnar(5, [a], [np.empty(6)[::2]], [], [])
    out = np.empty(3)
    assert core.parallel_columnar(5, [a], [out], [], []) == ["f64"]
    assert out.tolist() == [1.0, 3.0, 6.0]
    empty_out = np.empty(0)
    assert core.parallel_columnar(5, [np.empty(0)], [empty_out], [], []) == ["f64"]


def test_inplace_kernels_reject_invalid_outputs():
    # rolling2/rolling3/rank/replace write into caller-allocated outputs
    # and share parallel_columnar's validation contract (writable,
    # contiguous, right dtype/length, non-aliasing).
    core = pytest.importorskip("hybrid_frame._core")
    a = np.array([1.0, 2.0, 3.0])
    ai = np.array([1, 2, 3])
    ro = np.frombuffer(b"\x00" * 24, dtype=np.float64)
    ro.flags.writeable = False
    with pytest.raises(ValueError):
        core.parallel_rolling2([a], [ro], 2, 1, 1)
    with pytest.raises(ValueError):
        core.parallel_rolling2([a], [a], 2, 1, 1)  # aliased
    with pytest.raises(ValueError):
        core.parallel_rolling2([a], [np.empty(3, dtype=np.float32)], 2, 1, 1)
    with pytest.raises(ValueError):
        core.parallel_rolling2([a], [np.empty(2)], 2, 1, 1)
    with pytest.raises(ValueError):
        core.parallel_rolling2([a], [np.empty(3)], 0, 1, 1)  # window < 1
    with pytest.raises(ValueError):
        core.parallel_rolling3([a], [np.empty(3)], 1, 0, 1, 99, 1.0)  # bad mode
    with pytest.raises(ValueError):
        core.parallel_rolling3([a], [a], 1, 0, 1, 1, 1.0)  # aliased
    with pytest.raises(ValueError):
        core.parallel_rank([a], [np.empty(3, dtype=np.int64)], True, 0, False)
    with pytest.raises(ValueError):
        core.parallel_rank([a], [a], True, 0, False)  # aliased
    with pytest.raises(ValueError):
        core.parallel_replace([ai], [ai], [1.0], [9.0])  # aliased
    with pytest.raises(ValueError):
        core.parallel_replace([ai], [np.empty(3, dtype=np.float64)], [1.0], [9.0])
    # Happy paths still compute correctly in place.
    out = np.empty(3)
    core.parallel_rolling2([a], [out], 2, 1, 1)
    assert out.tolist()[1:] == [1.5, 2.5]
    rout = np.empty(3)
    core.parallel_rank([np.array([10.0, 30.0, 20.0])], [rout], True, 0, False)
    assert rout.tolist() == [1.0, 3.0, 2.0]
    pout = np.empty(3, dtype=np.int64)
    core.parallel_replace([ai], [pout], [2.0], [99.0])
    assert pout.tolist() == [1, 99, 3]
