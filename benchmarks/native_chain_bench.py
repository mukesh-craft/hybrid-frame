import logging; logging.disable(logging.CRITICAL)
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, duckdb, pyarrow as pa
from hybrid_frame import HybridFrame, _core
from hybrid_frame.core import _numeric_numpy_view

def bench(name, fn, reps=5):
    try: fn()
    except Exception as e: print(f"{name:44s} ERR {type(e).__name__}: {str(e)[:100]}"); return
    ts=[]
    for _ in range(reps):
        t0=time.perf_counter(); fn(); ts.append((time.perf_counter()-t0)*1000)
    ts.sort(); print(f"{name:44s} median={ts[len(ts)//2]:8.2f}ms")

def arrow_buffers(series):
    chunked = series.array.__arrow_array__().combine_chunks()
    bufs = chunked.buffers()
    if pa.types.is_large_string(chunked.type):
        off = np.frombuffer(bufs[1], dtype=np.int64).astype(np.int32)
    else:
        off = np.frombuffer(bufs[1], dtype=np.int32)
    off = off[chunked.offset: chunked.offset + len(chunked) + 1]
    data = np.frombuffer(bufs[2], dtype=np.uint8)
    if bufs[0] is None:
        return off, data, np.empty(0, dtype=np.uint8), False, int(chunked.offset)
    return off, data, np.frombuffer(bufs[0], dtype=np.uint8), True, int(chunked.offset)

def native_chain(df_arrow):
    o1, d1, v1, hv1, vo1 = arrow_buffers(df_arrow['dept'])
    o2, d2, v2, hv2, vo2 = arrow_buffers(df_arrow['region'])
    filt = _numeric_numpy_view(df_arrow['age'])
    val = _numeric_numpy_view(df_arrow['salary'])
    out = _core.native_chain_groupby(o1, d1, v1, hv1, vo1, o2, d2, v2, hv2, vo2, filt, 30, val, 5)
    off1_b, data1_b, val1_b, off2_b, data2_b, val2_b, means_b = out
    means = np.frombuffer(means_b, dtype=np.float64)
    k = len(means)
    def keys(off_b, data_b, val_b):
        offs = np.frombuffer(off_b, dtype=np.int32)
        arr = pa.Array.from_buffers(pa.string(), k, [pa.py_buffer(val_b), pa.py_buffer(offs), pa.py_buffer(data_b)])
        return pd.array(arr)
    return pd.DataFrame({'dept': keys(off1_b, data1_b, val1_b), 'region': keys(off2_b, data2_b, val2_b), 'salary_mean': means})

N=100000
rng=np.random.default_rng(0)
df=pd.DataFrame({'id':np.arange(N),'dept':rng.choice(['Eng','Mkt','Sales','HR'],N),'region':rng.choice(['N','S','E','W'],N),'age':rng.integers(20,70,N),'salary':rng.integers(30000,150000,N).astype(float),'name':rng.choice(['user_'+str(i) for i in range(1000)],N)})
df.loc[::997,'salary']=np.nan
pq='/tmp/native_bench.parquet'; df.to_parquet(pq)
df_arrow=df.copy()
df_arrow['dept']=pd.array(df_arrow['dept'],dtype='string[pyarrow]')
df_arrow['region']=pd.array(df_arrow['region'],dtype='string[pyarrow]')
df_arrow['age']=pd.array(df_arrow['age'],dtype='int64[pyarrow]')
print('native result check:')
print(native_chain(df_arrow).to_string(index=False))
print('expected (pandas):')
print(df[df.age>30].groupby(['dept','region'])['salary'].mean().sort_values(ascending=False).head(5).to_string())
bench('native chain (own engine)', lambda: native_chain(df_arrow))
bench('pandas chain', lambda: df[df.age>30].groupby(['dept','region'])['salary'].mean().sort_values(ascending=False).head(5))
conn=duckdb.connect()
bench('duckdb SQL 1-query + Arrow', lambda: conn.sql(f"SELECT dept, region, AVG(salary) AS m FROM read_parquet('{pq}') WHERE age>30 GROUP BY dept,region ORDER BY m DESC LIMIT 5").fetch_arrow_table().to_pandas(types_mapper=lambda t: pd.ArrowDtype(t)))
bench('hybrid chain (from parquet)', lambda: HybridFrame.from_parquet(pq).filter('age > 30').groupby_agg(['dept','region'],{'salary':'mean'}).sort_values('salary_mean',ascending=False).limit(5).to_pandas(copy=False))
try:
    import polars as pl
    bench('polars lazy chain', lambda: pl.read_parquet(pq).lazy().filter(pl.col('age')>30).group_by(['dept','region']).agg(pl.col('salary').mean().alias('m')).sort('m',descending=True).limit(5).collect())
    bench('polars eager chain', lambda: pl.read_parquet(pq).filter(pl.col('age')>30).group_by(['dept','region']).agg(pl.col('salary').mean().alias('m')).sort('m',descending=True).head(5))
except Exception as e:
    print('polars bench failed:', e)
conn.close()
import os; os.unlink(pq)
print('done')