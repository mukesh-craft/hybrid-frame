#!/usr/bin/env python3
"""
HybridFrame demo — a quick tour of the current API.

Run:  python demo.py

Shows: chained filter/sort/head, groupby aggregation, outer merge,
resample with a DatetimeIndex result, SQL passthrough, writing Parquet
through the native Rust writer, and a small timing comparison.
No network or credentials needed; Parquet output goes to a temp file.
"""

import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from hybrid_frame import HybridFrame


def header(title):
    print(f"\n{'=' * 60}\n  {title}\n{'=' * 60}\n")


def bench(fn, runs=5):
    """Median wall time of fn() over `runs` calls, in milliseconds."""
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def main():
    rng = np.random.default_rng(42)
    n = 100_000
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "name": rng.choice(["Alice", "Bob", "Charlie", "Diana", "Eve"], n),
            "age": rng.integers(18, 65, n),
            "salary": rng.uniform(30_000, 120_000, n),
            "dept": rng.choice(["Engineering", "Marketing", "Sales", "HR"], n),
        }
    )
    ts_index = pd.date_range("2024-01-01", periods=200, freq="h")
    ts_df = pd.DataFrame(
        {"v": rng.normal(loc=100, scale=15, size=200)}, index=ts_index
    )

    # 1. Chained operations (fused pending-plan on large frames)
    header("1. Chained filter -> sort -> head")
    top = (
        HybridFrame.from_pandas(df.copy())
        .filter("age > 30")
        .sort_values("salary", ascending=False)
        .head(10)
    )
    print(top.to_pandas(copy=False).to_string(index=False))

    # 2. GroupBy aggregation
    header("2. GroupBy aggregation")
    agg = HybridFrame.from_pandas(df.copy()).groupby_agg(
        ["dept"], {"salary": ["sum", "mean", "max"]}
    )
    print(agg.to_pandas(copy=False).to_string(index=False))

    # 3. Outer merge (sorted keys, NA last — pandas semantics)
    header("3. Outer merge")
    left = pd.DataFrame({"k": pd.array([1, 2, None], dtype="Int64"), "a": [1.0, 2.0, 3.0]})
    right = pd.DataFrame({"k": pd.array([2, 3], dtype="Int64"), "b": [4.0, 5.0]})
    merged = HybridFrame.from_pandas(left.copy()).merge(
        HybridFrame.from_pandas(right.copy()), on="k", how="outer"
    )
    print(merged.to_pandas(copy=False).to_string(index=False))

    # 4. Resample (DatetimeIndex result, like pandas)
    header("4. Resample")
    daily = HybridFrame.from_pandas(ts_df.copy()).resample("D").mean()
    print(daily.to_pandas(copy=False).round(2).head(3).to_string())

    # 5. SQL passthrough (frame registered as `self`)
    header("5. SQL passthrough")
    sql_result = HybridFrame.from_pandas(df.copy()).sql(
        """
        SELECT dept, COUNT(*) AS n, ROUND(AVG(salary), 2) AS avg_salary
        FROM self
        WHERE age > 25
        GROUP BY dept
        ORDER BY avg_salary DESC
        """
    )
    print(sql_result.to_pandas(copy=False).to_string(index=False))

    # 6. Native Rust Parquet writer
    header("6. Write Parquet (native Rust writer)")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "demo.parquet"
        HybridFrame.from_pandas(df.copy()).to_parquet(path, compression="zstd")
        back = pd.read_parquet(path)
        try:
            import pyarrow.parquet as pq

            creator = pq.read_metadata(path).created_by
        except Exception:
            creator = "(pyarrow not available to inspect)"
        print(f"wrote {len(back):,} rows to demo.parquet")
        print(f"writer: {creator}")

    # 7. Timing spot-checks (median of 5, 100k rows)
    header("7. Timing spot-checks (median of 5 runs)")
    checks = [
        (
            "clip",
            lambda d: d[["salary"]].clip(lower=-1, upper=1),
            lambda: HybridFrame.from_pandas(df.copy())["salary"].clip(lower=-1, upper=1),
        ),
        (
            "cumsum",
            lambda d: d[["salary"]].cumsum(),
            lambda: HybridFrame.from_pandas(df.copy())[["salary"]].cumsum(),
        ),
    ]
    for name, pandas_fn, hybrid_fn in checks:
        t_pd = bench(lambda: pandas_fn(df))
        t_hf = bench(hybrid_fn)
        print(f"{name:8s} pandas {t_pd:8.2f} ms   HybridFrame {t_hf:8.2f} ms")

    chain_pd = bench(
        lambda: df[df["age"] > 30].sort_values("salary", ascending=False).head(10)
    )
    chain_hf = bench(
        lambda: HybridFrame.from_pandas(df)
        .filter("age > 30")
        .sort_values("salary", ascending=False)
        .head(10)
        .to_pandas(copy=False)
    )
    print(f"{'chain':8s} pandas {chain_pd:8.2f} ms   HybridFrame {chain_hf:8.2f} ms")

    header("Demo complete")
    print("GitHub: https://github.com/mukesh-craft/hybrid-frame")
    print("PyPI:   https://pypi.org/project/hybrid-frame/")


if __name__ == "__main__":
    main()