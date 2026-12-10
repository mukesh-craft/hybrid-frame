# ruff: noqa: E402
"""Reproducible HybridFrame benchmarks.

Usage: python benchmarks/bench.py [rows ...]     (default: 1000 100000 1000000)
Medians of repeated runs; pandas-source and parquet-source reported separately
(the original README table did not distinguish them).
"""
import logging

logging.disable(logging.CRITICAL)
import os
import sys
import tempfile
import time

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybrid_frame import HybridFrame  # noqa: E402
from hybrid_frame.__init__ import _estimate_relation_memory  # noqa: E402


def bench(name, fn, n=7):
    try:
        fn()
    except Exception as e:
        print(f"{name:58s} ERR {e!r:.120s}")
        return
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    print(f"{name:58s} median={ts[len(ts)//2]:8.3f}ms min={ts[0]:8.3f}ms")


def main(sizes):
    for N in sizes:
        print(f"=== N={N} ===")
        rng = np.random.default_rng(0)
        df = pd.DataFrame({
            "id": np.arange(N), "dept": rng.choice(["Eng", "Mkt", "Sales", "HR"], N),
            "age": rng.integers(20, 70, N),
            "salary": rng.integers(30000, 150000, N).astype(float),
            "name": rng.choice([f"user_{i}" for i in range(1000)], N),
        })
        bench("pandas head5", lambda: df.head(5))
        bench("hf(pandas) head5", lambda: HybridFrame.from_pandas(df, copy=False).head(5))
        bench("pandas groupby sum", lambda: df.groupby("dept")["salary"].sum())
        bench("hf(pandas) groupby_agg->to_pandas",
              lambda: HybridFrame.from_pandas(df.copy(), copy=False).groupby_agg(["dept"], {"salary": "sum"}).to_pandas(copy=False))
        bench("pandas filter", lambda: df[df.age > 30])
        bench("hf(pandas) filter->to_pandas",
              lambda: HybridFrame.from_pandas(df.copy(), copy=False).filter("age > 30").to_pandas(copy=False))
        bench("hf _to_duckdb only", lambda: HybridFrame.from_pandas(df, copy=False)._to_duckdb())
        p = os.path.join(tempfile.gettempdir(), f"hf_bench_{N}.parquet")
        df.to_parquet(p)
        bench("hf(parquet) head5", lambda: HybridFrame.from_parquet(p).head(5))
        bench("hf(parquet) to_pandas", lambda: HybridFrame.from_parquet(p).to_pandas(copy=False))
        bench("hf(parquet) groupby->to_pandas",
              lambda: HybridFrame.from_parquet(p).groupby_agg(["dept"], {"salary": "sum"}).to_pandas(copy=False))
        bench("hf(parquet) filter->to_pandas",
              lambda: HybridFrame.from_parquet(p).filter("age > 30").to_pandas(copy=False))
        conn = duckdb.connect()
        rel = conn.sql(f"SELECT * FROM read_parquet('{p}')")
        bench("rel.df()", lambda: rel.df())
        bench("rel ArrowDtype to_pandas",
              lambda: rel.fetch_arrow_table().to_pandas(types_mapper=lambda t: pd.ArrowDtype(t)))
        bench("_estimate_relation_memory", lambda: _estimate_relation_memory(rel))
        hf = HybridFrame.from_parquet(p)
        bench("hf.dtypes", lambda: hf.dtypes)
        bench("hf._get_numeric_columns", lambda: hf._get_numeric_columns())
        if N >= 100000:
            # Pandas-engine multicore kernels (Rust/rayon) vs plain pandas.
            # Threshold raised so groupby/sort stay in the pandas engine.
            _old_thr = HybridFrame._PANDAS_THRESHOLD_ROWS
            HybridFrame.set_pandas_threshold(rows=10**9)
            try:
                bench("pandas select_numeric clip", lambda: df.select_dtypes(include=[np.number]).clip(0, 100000))
                bench("hf(pandas) clip (parallel)", lambda: HybridFrame.from_pandas(df.copy(), copy=False).clip(lower=0, upper=100000))
                bench("pandas cumsum numeric", lambda: df.select_dtypes(include=[np.number]).cumsum())
                bench("hf(pandas) cumsum (parallel)", lambda: HybridFrame.from_pandas(df.copy(), copy=False).cumsum())
                bench("pandas sort salary", lambda: df.sort_values("salary"))
                bench("hf(pandas) sort salary (parallel argsort)", lambda: HybridFrame.from_pandas(df.copy(), copy=False).sort_values("salary"))
                bench("pandas groupby sum (named-agg equivalent)", lambda: df.groupby("dept")[["salary"]].sum())
                bench("hf(pandas) groupby (parallel)", lambda: HybridFrame.from_pandas(df.copy(), copy=False).groupby_agg(["dept"], {"salary": "sum"}))
            finally:
                HybridFrame.set_pandas_threshold(rows=_old_thr)
        os.unlink(p)
        conn.close()


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]] or [1000, 100000, 1000000])
