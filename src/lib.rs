//! HybridFrame Rust core (`hybrid_frame._core`).
//!
//! Two responsibilities, deliberately narrow:
//! 1. Engine selector: the single routing policy deciding, per operation,
//!    whether data stays in Pandas, stays in DuckDB, or transitions.
//!    DuckDB/Pandas execution itself stays in their C++ engines — Rust owns
//!    the *decision*, which is branching/threshold logic that must stay
//!    consistent across every public operation.
//! 2. Numeric packing: stack typed numeric columns (often zero-copy NumPy
//!    views over Arrow buffers) into one contiguous float32 matrix for
//!    ML/torch export, in parallel with rayon. Null handling and dtype
//!    conversion stay in Python/pandas before this call.
//!
//! If this extension is unavailable, `hybrid_frame/__init__.py` falls back
//! to a bit-identical Python implementation of `decide` and to
//! `DataFrame.to_numpy` stacking for packing.

// Clippy allows for PyO3-shaped APIs: pyfunction argument lists and
// tuple returns are dictated by the Python-facing API, and
// useless_conversion fires on PyResult returns under pyo3 0.22.
// needless_range_loop: kernels index several raw buffers in parallel
// (offsets/data/validity), where iterator zips would obscure the code.
#![allow(clippy::useless_conversion)]
#![allow(clippy::type_complexity)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use rayon::ThreadPool;
use rayon::ThreadPoolBuilder;
use std::sync::{Arc, Mutex};

/// Engine codes shared with Python (`hybrid_frame.Engine`).
pub const ENG_PANDAS: i64 = 0;
pub const ENG_DUCKDB: i64 = 1;
pub const ENG_NONE: i64 = 2;

/// Operation codes shared with Python.
pub const OP_FILTER: i64 = 0;
pub const OP_GROUPBY: i64 = 1;
pub const OP_SORT: i64 = 2;
pub const OP_DISTINCT: i64 = 3;
pub const OP_JOIN: i64 = 4;
pub const OP_SETOP: i64 = 5;
pub const OP_SAMPLE: i64 = 6;
pub const OP_METADATA: i64 = 7;
pub const OP_PANDAS_ONLY: i64 = 8;
pub const OP_COLUMNAR: i64 = 9;
pub const OP_FILTER_SIMPLE: i64 = 10;

/// Pure routing policy. Kept free of Python objects so it is trivially
/// unit-testable and mirrored exactly by the Python fallback.
///
/// - `current`: ENG_PANDAS / ENG_DUCKDB / ENG_NONE
/// - `rows`: row count if cheaply known (Pandas side), else -1
/// - `nbytes`: estimated bytes if computed, else -1 (ignored)
/// - `thr_rows` / `thr_bytes`: stay-in-Pandas thresholds (<=0 disables bytes check)
/// - `prefer`: engine to use when `current` is ENG_NONE
pub fn decide(
    current: i64,
    op: i64,
    rows: i64,
    nbytes: i64,
    thr_rows: i64,
    thr_bytes: i64,
    prefer: i64,
) -> i64 {
    if current == ENG_NONE {
        if op == OP_PANDAS_ONLY {
            return ENG_PANDAS;
        }
        return prefer;
    }
    match op {
        // select/rename/drop/head/tail/limit: never transition for metadata.
        OP_METADATA => current,
        OP_PANDAS_ONLY => ENG_PANDAS,
        // Dual-engine columnar ops (fillna, clip, astype, ...): stay put.
        OP_COLUMNAR => current,
        _ => {
            if current == ENG_DUCKDB {
                return ENG_DUCKDB;
            }
            // Currently in Pandas. Small-data bypass applies only to ops
            // whose Pandas semantics match the DuckDB path exactly
            // (groupby_agg, sort, distinct). filter() takes a SQL string
            // and sample() has RNG semantics, so they always go DuckDB.
            let bypassable = matches!(op, OP_GROUPBY | OP_SORT | OP_DISTINCT | OP_FILTER_SIMPLE);
            if bypassable
                && rows >= 0
                && rows < thr_rows
                && (thr_bytes <= 0 || nbytes < 0 || nbytes < thr_bytes)
            {
                ENG_PANDAS
            } else {
                ENG_DUCKDB
            }
        }
    }
}

#[pyfunction]
#[pyo3(signature = (current, op, rows, nbytes, thr_rows, thr_bytes, prefer))]
fn select_engine(
    current: i64,
    op: i64,
    rows: i64,
    nbytes: i64,
    thr_rows: i64,
    thr_bytes: i64,
    prefer: i64,
) -> i64 {
    decide(current, op, rows, nbytes, thr_rows, thr_bytes, prefer)
}

/// Full target-engine selection: per-op threshold adjustment
/// (filter/groupby/sort bypass floors when the base threshold was
/// not set explicitly) followed by decide(). Mirrors the former
/// Python _select_target_engine adjustment logic exactly.
#[pyfunction]
#[pyo3(signature = (current, op, rows, nbytes, thr_rows, thr_bytes, filter_bypass_max, groupby_thr, sort_thr, explicit, prefer))]
fn select_target(
    current: i64,
    op: i64,
    rows: i64,
    nbytes: i64,
    thr_rows: i64,
    thr_bytes: i64,
    filter_bypass_max: i64,
    groupby_thr: i64,
    sort_thr: i64,
    explicit: bool,
    prefer: i64,
) -> i64 {
    let mut thr = thr_rows;
    if thr > 0 && !explicit {
        if op == OP_FILTER_SIMPLE {
            thr = thr.max(filter_bypass_max);
        } else if op == OP_GROUPBY {
            thr = thr.max(groupby_thr);
        } else if op == OP_SORT {
            thr = thr.max(sort_thr);
        }
    }
    decide(current, op, rows, nbytes, thr, thr_bytes, prefer)
}

#[pyfunction]
fn policy_version() -> &'static str {
    "rust-selector/1"
}

enum ColBuf {
    F32(PyBuffer<f32>),
    F64(PyBuffer<f64>),
    I64(PyBuffer<i64>),
    I32(PyBuffer<i32>),
    U64(PyBuffer<u64>),
    U32(PyBuffer<u32>),
    I16(PyBuffer<i16>),
    U16(PyBuffer<u16>),
    I8(PyBuffer<i8>),
    U8(PyBuffer<u8>),
}

impl ColBuf {
    fn len(&self) -> usize {
        match self {
            ColBuf::F32(b) => b.shape()[0],
            ColBuf::F64(b) => b.shape()[0],
            ColBuf::I64(b) => b.shape()[0],
            ColBuf::I32(b) => b.shape()[0],
            ColBuf::U64(b) => b.shape()[0],
            ColBuf::U32(b) => b.shape()[0],
            ColBuf::I16(b) => b.shape()[0],
            ColBuf::U16(b) => b.shape()[0],
            ColBuf::I8(b) => b.shape()[0],
            ColBuf::U8(b) => b.shape()[0],
        }
    }
}

#[derive(Clone)]
enum ColSlice<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
    I64(&'a [i64]),
    I32(&'a [i32]),
    U64(&'a [u64]),
    U32(&'a [u32]),
    I16(&'a [i16]),
    U16(&'a [u16]),
    I8(&'a [i8]),
    U8(&'a [u8]),
}

impl ColSlice<'_> {
    fn len(&self) -> usize {
        match self {
            ColSlice::F32(v) => v.len(),
            ColSlice::F64(v) => v.len(),
            ColSlice::I64(v) => v.len(),
            ColSlice::I32(v) => v.len(),
            ColSlice::U64(v) => v.len(),
            ColSlice::U32(v) => v.len(),
            ColSlice::I16(v) => v.len(),
            ColSlice::U16(v) => v.len(),
            ColSlice::I8(v) => v.len(),
            ColSlice::U8(v) => v.len(),
        }
    }
    #[inline]
    fn get_f64(&self, i: usize) -> f64 {
        match self {
            ColSlice::F32(v) => v[i] as f64,
            ColSlice::F64(v) => v[i],
            ColSlice::I64(v) => v[i] as f64,
            ColSlice::I32(v) => v[i] as f64,
            ColSlice::U64(v) => v[i] as f64,
            ColSlice::U32(v) => v[i] as f64,
            ColSlice::I16(v) => v[i] as f64,
            ColSlice::U16(v) => v[i] as f64,
            ColSlice::I8(v) => v[i] as f64,
            ColSlice::U8(v) => v[i] as f64,
        }
    }

    fn get(&self, i: usize) -> f32 {
        match self {
            ColSlice::F32(v) => v[i],
            ColSlice::F64(v) => v[i] as f32,
            ColSlice::I64(v) => v[i] as f32,
            ColSlice::I32(v) => v[i] as f32,
            ColSlice::U64(v) => v[i] as f32,
            ColSlice::U32(v) => v[i] as f32,
            ColSlice::I16(v) => v[i] as f32,
            ColSlice::U16(v) => v[i] as f32,
            ColSlice::I8(v) => v[i] as f32,
            ColSlice::U8(v) => v[i] as f32,
        }
    }
}

fn check_buf<T: pyo3::buffer::Element>(buf: &PyBuffer<T>) -> bool {
    buf.shape().len() == 1 && buf.is_c_contiguous() && buf.item_size() == std::mem::size_of::<T>()
}

fn column_buf(obj: &Bound<'_, PyAny>) -> PyResult<ColBuf> {
    macro_rules! try_t {
        ($t:ty, $variant:path) => {
            if let Ok(buf) = PyBuffer::<$t>::get_bound(obj) {
                if check_buf(&buf) {
                    return Ok($variant(buf));
                }
            }
        };
    }
    try_t!(f32, ColBuf::F32);
    try_t!(f64, ColBuf::F64);
    try_t!(i64, ColBuf::I64);
    try_t!(i32, ColBuf::I32);
    try_t!(u64, ColBuf::U64);
    try_t!(u32, ColBuf::U32);
    try_t!(i16, ColBuf::I16);
    try_t!(u16, ColBuf::U16);
    try_t!(i8, ColBuf::I8);
    try_t!(u8, ColBuf::U8);
    Err(PyValueError::new_err(
        "pack_numeric: unsupported or non-contiguous 1-D numeric array",
    ))
}

fn col_slice<'a>(col: &'a ColBuf) -> ColSlice<'a> {
    // SAFETY: shape/contiguity/item_size were validated in column_buf;
    // the PyBuffer is kept alive in the caller's Vec for the whole pack.
    unsafe {
        match col {
            ColBuf::F32(b) => ColSlice::F32(std::slice::from_raw_parts(
                b.buf_ptr() as *const f32,
                b.shape()[0],
            )),
            ColBuf::F64(b) => ColSlice::F64(std::slice::from_raw_parts(
                b.buf_ptr() as *const f64,
                b.shape()[0],
            )),
            ColBuf::I64(b) => ColSlice::I64(std::slice::from_raw_parts(
                b.buf_ptr() as *const i64,
                b.shape()[0],
            )),
            ColBuf::I32(b) => ColSlice::I32(std::slice::from_raw_parts(
                b.buf_ptr() as *const i32,
                b.shape()[0],
            )),
            ColBuf::U64(b) => ColSlice::U64(std::slice::from_raw_parts(
                b.buf_ptr() as *const u64,
                b.shape()[0],
            )),
            ColBuf::U32(b) => ColSlice::U32(std::slice::from_raw_parts(
                b.buf_ptr() as *const u32,
                b.shape()[0],
            )),
            ColBuf::I16(b) => ColSlice::I16(std::slice::from_raw_parts(
                b.buf_ptr() as *const i16,
                b.shape()[0],
            )),
            ColBuf::U16(b) => ColSlice::U16(std::slice::from_raw_parts(
                b.buf_ptr() as *const u16,
                b.shape()[0],
            )),
            ColBuf::I8(b) => ColSlice::I8(std::slice::from_raw_parts(
                b.buf_ptr() as *const i8,
                b.shape()[0],
            )),
            ColBuf::U8(b) => ColSlice::U8(std::slice::from_raw_parts(
                b.buf_ptr() as *const u8,
                b.shape()[0],
            )),
        }
    }
}

/// Stack 1-D numeric arrays into a contiguous row-major float32 matrix.
/// Returns (raw little-endian float32 bytes, n_rows, n_cols); the caller
/// reshapes with NumPy (`np.frombuffer(...).reshape(...)`).
/// Input arrays are read zero-copy via the buffer protocol (no intermediate
/// per-column copies); packing is parallelised over row chunks with rayon.
#[pyfunction]
fn pack_numeric<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyBytes>, i64, i64)> {
    if arrays.is_empty() {
        return Ok((PyBytes::new_bound(py, &[]), 0, 0));
    }
    let bufs: Vec<ColBuf> = arrays
        .iter()
        .map(column_buf)
        .collect::<PyResult<Vec<ColBuf>>>()?;
    let nrows = bufs[0].len();
    if bufs.iter().any(|c| c.len() != nrows) {
        return Err(PyValueError::new_err(
            "pack_numeric: all columns must have the same length",
        ));
    }
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let ncols = cols.len();
    let mut matrix = alloc_zeroed::<f32>(nrows * ncols);
    if nrows > 0 && ncols > 0 {
        let chunk_rows = 8192usize;
        get_pool().install(|| matrix
            .par_chunks_mut(chunk_rows * ncols)
            .enumerate()
            .for_each(|(ci, chunk)| {
                let r0 = ci * chunk_rows;
                for (ri, row) in chunk.chunks_mut(ncols).enumerate() {
                    let r = r0 + ri;
                    for (c, col) in cols.iter().enumerate() {
                        row[c] = col.get(r);
                    }
                }
            }));
    }
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(matrix.as_ptr() as *const u8, matrix.len() * 4)
    };
    Ok((PyBytes::new_bound(py, bytes), nrows as i64, ncols as i64))
}

// ---------------------------------------------------------------------------
// Parallel pandas-engine kernels (rayon). All operate on zero-copy NumPy
// buffer views (often directly over Arrow buffers). Python gates these by
// size/thread config and falls back to single-threaded pandas per column
// for unsupported dtypes — results (incl. dtype rules) mirror pandas.
// ---------------------------------------------------------------------------

static POOL: Mutex<Option<Arc<ThreadPool>>> = Mutex::new(None);

fn get_pool() -> Arc<ThreadPool> {
    let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let pool = ThreadPoolBuilder::new()
            .build()
            .expect("failed to build rayon pool");
        *guard = Some(Arc::new(pool));
    }
    guard.as_ref().expect("pool just initialized").clone()
}

#[pyfunction]
fn set_thread_count(n: usize) -> bool {
    let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
    match ThreadPoolBuilder::new().num_threads(n).build() {
        Ok(pool) => {
            *guard = Some(Arc::new(pool));
            true
        }
        Err(_) => false,
    }
}

#[allow(dead_code)]
trait KernelScalar: Copy + Default + PartialOrd + Send + Sync + 'static {
    const MAXV: Self;
    const MINV: Self;
    fn is_nan_val(self) -> bool;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn bits_key(self) -> u64;
    fn zero() -> Self;
    fn one() -> Self;
    fn abs_val(self) -> Self;
    fn round_val(self, factor: f64, inv: f64) -> Self;
    fn sub_val(self, other: Self) -> Self;
    fn arith(op: i64, a: Self, b: Self) -> Self;
    fn scan_combine(op: i64, a: Self, b: Self) -> Self;
    fn scan_identity(op: i64) -> Self;
}

macro_rules! impl_float_scalar {
    ($t:ty) => {
        impl KernelScalar for $t {
            const MAXV: Self = <$t>::INFINITY;
            const MINV: Self = <$t>::NEG_INFINITY;
            fn is_nan_val(self) -> bool { self.is_nan() }
            fn from_f64(v: f64) -> Self { v as $t }
            fn to_f64(self) -> f64 { self as f64 }
            fn bits_key(self) -> u64 { self.to_f64().to_bits() }
            fn zero() -> Self { 0.0 }
            fn one() -> Self { 1.0 }
            fn abs_val(self) -> Self { self.abs() }
            fn round_val(self, factor: f64, inv: f64) -> Self {
                ((self.to_f64() * factor).round() * inv) as $t
            }
            fn sub_val(self, other: Self) -> Self { self - other }
            fn arith(op: i64, a: Self, b: Self) -> Self {
                match op {
                    0 => a + b,
                    1 => a - b,
                    2 => a * b,
                    3 => a / b,
                    4 => (a / b).floor(),
                    5 => float_mod(a.to_f64(), b.to_f64()) as $t,
                    _ => a.powf(b),
                }
            }
            fn scan_combine(op: i64, a: Self, b: Self) -> Self {
                match op {
                    0 => a + b,
                    1 => a * b,
                    2 => a.min(b),
                    _ => a.max(b),
                }
            }
            fn scan_identity(op: i64) -> Self {
                match op {
                    0 => 0.0,
                    1 => 1.0,
                    2 => <$t>::INFINITY,
                    _ => <$t>::NEG_INFINITY,
                }
            }
        }
    };
}

macro_rules! impl_int_scalar {
    ($t:ty) => {
        impl KernelScalar for $t {
            const MAXV: Self = <$t>::MAX;
            const MINV: Self = <$t>::MIN;
            fn is_nan_val(self) -> bool { false }
            fn from_f64(v: f64) -> Self { v as $t }
            fn to_f64(self) -> f64 { self as f64 }
            fn bits_key(self) -> u64 { self as i64 as u64 }
            fn zero() -> Self { 0 }
            fn one() -> Self { 1 }
            fn abs_val(self) -> Self { self.wrapping_abs() }
            fn arith(op: i64, a: Self, b: Self) -> Self {
                match op {
                    0 => a.wrapping_add(b),
                    1 => a.wrapping_sub(b),
                    2 => a.wrapping_mul(b),
                    3 => a.wrapping_div(b),
                    4 => if b == 0 { 0 } else { a.div_euclid(b) },
                    5 => if b == 0 { 0 } else { a.rem_euclid(b) },
                    _ => a.wrapping_pow(b as u32),
                }
            }
            fn round_val(self, _factor: f64, _inv: f64) -> Self { self }
            fn sub_val(self, other: Self) -> Self { self.wrapping_sub(other) }
            fn scan_combine(op: i64, a: Self, b: Self) -> Self {
                match op {
                    0 => a.wrapping_add(b),
                    1 => a.wrapping_mul(b),
                    2 => a.min(b),
                    _ => a.max(b),
                }
            }
            fn scan_identity(op: i64) -> Self {
                match op {
                    0 => 0,
                    1 => 1,
                    2 => <$t>::MAX,
                    _ => <$t>::MIN,
                }
            }
        }
    };
}

impl_float_scalar!(f32);
impl_float_scalar!(f64);
impl_int_scalar!(i8);
impl_int_scalar!(i16);
impl_int_scalar!(i32);
impl_int_scalar!(i64);
macro_rules! impl_unsigned_scalar {
    ($t:ty) => {
        impl KernelScalar for $t {
            const MAXV: Self = <$t>::MAX;
            const MINV: Self = <$t>::MIN;
            fn is_nan_val(self) -> bool { false }
            fn from_f64(v: f64) -> Self { v as $t }
            fn to_f64(self) -> f64 { self as f64 }
            fn bits_key(self) -> u64 { self as u64 }
            fn zero() -> Self { 0 }
            fn one() -> Self { 1 }
            fn abs_val(self) -> Self { self }
            fn arith(op: i64, a: Self, b: Self) -> Self {
                match op {
                    0 => a.wrapping_add(b),
                    1 => a.wrapping_sub(b),
                    2 => a.wrapping_mul(b),
                    3 => a.wrapping_div(b),
                    4 => if b == 0 { 0 } else { a.div_euclid(b) },
                    5 => if b == 0 { 0 } else { a.rem_euclid(b) },
                    _ => a.wrapping_pow(b as u32),
                }
            }
            fn round_val(self, _factor: f64, _inv: f64) -> Self { self }
            fn sub_val(self, other: Self) -> Self { self.wrapping_sub(other) }
            fn scan_combine(op: i64, a: Self, b: Self) -> Self {
                match op {
                    0 => a.wrapping_add(b),
                    1 => a.wrapping_mul(b),
                    2 => a.min(b),
                    _ => a.max(b),
                }
            }
            fn scan_identity(op: i64) -> Self {
                match op {
                    0 => 0,
                    1 => 1,
                    2 => <$t>::MAX,
                    _ => <$t>::MIN,
                }
            }
        }
    };
}

impl_unsigned_scalar!(u8);
impl_unsigned_scalar!(u16);
impl_unsigned_scalar!(u32);
impl_unsigned_scalar!(u64);

const KCHUNK: usize = 65_536;

/// Uninitialized allocation: every kernel below writes each element before
/// returning, so the zero-fill pass of vec![zero; n] is wasted work.
fn alloc_zeroed<T: Copy + Default>(n: usize) -> Vec<T> {
    // Zero-initialized: sound even if a kernel path returns early or
    // panics mid-fill (the previous uninit+set_len contract required
    // every element to be written before any read/drop).
    vec![T::default(); n]
}

fn par_unary<T: KernelScalar>(slice: &[T], f: impl Fn(T) -> T + Sync) -> Vec<T> {
    let mut out = alloc_zeroed::<T>(slice.len());
    if slice.len() <= KCHUNK {
        for (o, v) in out.iter_mut().zip(slice.iter()) {
            *o = f(*v);
        }
    } else {
        out.par_chunks_mut(KCHUNK)
            .zip(slice.par_chunks(KCHUNK))
            .for_each(|(oc, ic)| {
                for (o, v) in oc.iter_mut().zip(ic.iter()) {
                    *o = f(*v);
                }
            });
    }
    out
}

fn col_diff_float<T: KernelScalar>(slice: &[T]) -> Vec<T> {
    let mut out = alloc_zeroed::<T>(slice.len());
    if slice.is_empty() {
        return out;
    }
    out[0] = T::from_f64(f64::NAN);
    if slice.len() <= KCHUNK {
        for i in 1..slice.len() {
            out[i] = slice[i].sub_val(slice[i - 1]);
        }
    } else {
        out.par_chunks_mut(KCHUNK)
            .enumerate()
            .zip(slice.par_chunks(KCHUNK))
            .for_each(|((ci, oc), ic)| {
                let r0 = ci * KCHUNK;
                for (ri, o) in oc.iter_mut().enumerate() {
                    let r = r0 + ri;
                    if r == 0 {
                        continue;
                    }
                    *o = ic[ri].sub_val(slice[r - 1]);
                }
            });
    }
    out
}

fn col_diff_int_to_f64<T: KernelScalar>(slice: &[T]) -> Vec<f64> {
    let mut out = vec![0f64; slice.len()];
    if slice.is_empty() {
        return out;
    }
    out[0] = f64::NAN;
    if slice.len() <= KCHUNK {
        for i in 1..slice.len() {
            out[i] = slice[i].sub_val(slice[i - 1]).to_f64();
        }
    } else {
        out.par_chunks_mut(KCHUNK)
            .enumerate()
            .zip(slice.par_chunks(KCHUNK))
            .for_each(|((ci, oc), ic)| {
                let r0 = ci * KCHUNK;
                for (ri, o) in oc.iter_mut().enumerate() {
                    let r = r0 + ri;
                    if r == 0 {
                        continue;
                    }
                    *o = ic[ri].sub_val(slice[r - 1]).to_f64();
                }
            });
    }
    out
}

fn col_scan<T: KernelScalar>(slice: &[T], op: i64) -> Vec<T> {
    let n = slice.len();
    let mut out = alloc_zeroed::<T>(n);
    if n == 0 {
        return out;
    }
    // Blocked parallel inclusive scan: per-block totals (parallel), prefix
    // of totals (serial, few blocks), per-block scan with offset (parallel).
    // Float addition is regrouped vs serial scan — documented divergence.
    let threads = get_pool().current_num_threads().max(1);
    let block = (n / (threads * 8)).clamp(8192, 262_144).max(1);
    let nblocks = n.div_ceil(block);
    let totals: Vec<T> = get_pool().install(|| {
        slice
            .par_chunks(block)
            .map(|chunk| {
                let mut acc = T::scan_identity(op);
                for v in chunk {
                    acc = T::scan_combine(op, acc, *v);
                }
                acc
            })
            .collect::<Vec<T>>()
    });
    let mut offsets = vec![T::scan_identity(op); nblocks];
    let mut running = T::scan_identity(op);
    for i in 0..nblocks {
        offsets[i] = running;
        running = T::scan_combine(op, running, totals[i]);
    }
    get_pool().install(|| {
        out.par_chunks_mut(block)
            .zip(slice.par_chunks(block))
            .enumerate()
            .for_each(|(bi, (oc, ic))| {
                let mut acc = offsets[bi];
                for (o, v) in oc.iter_mut().zip(ic.iter()) {
                    acc = T::scan_combine(op, acc, *v);
                    *o = acc;
                }
            });
    });
    out
}

enum OutBuf {
    Bool(Vec<bool>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    U32(Vec<u32>),
    I16(Vec<i16>),
    U16(Vec<u16>),
    I8(Vec<i8>),
    U8(Vec<u8>),
}

impl OutBuf {
    fn len(&self) -> usize {
        match self {
            OutBuf::Bool(v) => v.len(),
            OutBuf::F32(v) => v.len(),
            OutBuf::F64(v) => v.len(),
            OutBuf::I64(v) => v.len(),
            OutBuf::I32(v) => v.len(),
            OutBuf::U64(v) => v.len(),
            OutBuf::U32(v) => v.len(),
            OutBuf::I16(v) => v.len(),
            OutBuf::U16(v) => v.len(),
            OutBuf::I8(v) => v.len(),
            OutBuf::U8(v) => v.len(),
        }
    }
    fn tag(&self) -> &'static str {
        match self {
            OutBuf::Bool(_) => "bool",
            OutBuf::F32(_) => "f32",
            OutBuf::F64(_) => "f64",
            OutBuf::I64(_) => "i64",
            OutBuf::I32(_) => "i32",
            OutBuf::U64(_) => "u64",
            OutBuf::U32(_) => "u32",
            OutBuf::I16(_) => "i16",
            OutBuf::U16(_) => "u16",
            OutBuf::I8(_) => "i8",
            OutBuf::U8(_) => "u8",
        }
    }
    fn to_pybytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        macro_rules! conv {
            ($v:expr, $t:ty) => {{
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        $v.as_ptr() as *const u8,
                        $v.len() * std::mem::size_of::<$t>(),
                    )
                };
                PyBytes::new_bound(py, bytes)
            }};
        }
        match self {
            OutBuf::Bool(v) => conv!(v, bool),
            OutBuf::F32(v) => conv!(v, f32),
            OutBuf::F64(v) => conv!(v, f64),
            OutBuf::I64(v) => conv!(v, i64),
            OutBuf::I32(v) => conv!(v, i32),
            OutBuf::U64(v) => conv!(v, u64),
            OutBuf::U32(v) => conv!(v, u32),
            OutBuf::I16(v) => conv!(v, i16),
            OutBuf::U16(v) => conv!(v, u16),
            OutBuf::I8(v) => conv!(v, i8),
            OutBuf::U8(v) => conv!(v, u8),
        }
    }
}

// Per-type dispatch helpers (col types are known only at runtime).
fn dispatch_col(
    col: &ColSlice<'_>,
    op: i64,
    a: f64,
    b: f64,
) -> OutBuf {
    match col {
        ColSlice::F32(s) => OutBuf::F32(run_typed::<f32>(s, op, a, b)),
        ColSlice::F64(s) => OutBuf::F64(run_typed::<f64>(s, op, a, b)),
        ColSlice::I64(s) => OutBuf::I64(run_typed::<i64>(s, op, a, b)),
        ColSlice::I32(s) => OutBuf::I32(run_typed::<i32>(s, op, a, b)),
        ColSlice::U64(s) => OutBuf::U64(run_typed::<u64>(s, op, a, b)),
        ColSlice::U32(s) => OutBuf::U32(run_typed::<u32>(s, op, a, b)),
        ColSlice::I16(s) => OutBuf::I16(run_typed::<i16>(s, op, a, b)),
        ColSlice::U16(s) => OutBuf::U16(run_typed::<u16>(s, op, a, b)),
        ColSlice::I8(s) => OutBuf::I8(run_typed::<i8>(s, op, a, b)),
        ColSlice::U8(s) => OutBuf::U8(run_typed::<u8>(s, op, a, b)),
    }
}

fn run_typed<T: KernelScalar>(slice: &[T], op: i64, a: f64, b: f64) -> Vec<T> {
    match op {
        0 => {
            // clip: a=lower (NaN = none), b=upper (NaN = none)
            let lo = if a.is_nan() { T::MINV } else { T::from_f64(a) };
            let hi = if b.is_nan() { T::MAXV } else { T::from_f64(b) };
            par_unary(slice, |v| {
                if v < lo { lo } else if v > hi { hi } else { v }
            })
        }
        1 => {
            let fill = T::from_f64(a);
            par_unary(slice, |v| v_fillna(v, fill))
        }
        2 => par_unary(slice, |v| v.abs_val()),
        3 => {
            let d = a as i32;
            let factor = 10f64.powi(d);
            par_unary(slice, |v| v.round_val(factor, 1.0 / factor))
        }
        4 => {
            // diff handled by caller for int->float64 promotion; here float
            // slices diff in-type. Int slices never reach (see parallel_columnar).
            col_diff_float(slice)
        }
        5..=8 => col_scan(slice, op - 5),
        _ => slice.to_vec(),
    }
}

#[inline]
fn v_fillna<T: KernelScalar>(v: T, fill: T) -> T {
    if v.is_nan_val() { fill } else { v }
}

/// Parallel elementwise/scan columnar kernel over typed NumPy views.
/// op: 0=clip(params_a=lows, params_b=highs; NaN=unbounded) 1=fillna(a=values)
/// 2=abs 3=round(a=[decimals]) 4=diff 5=cumsum 6=cumprod 7=cummin 8=cummax
/// Returns (per-column little-endian bytes, per-column dtype tags).
/// For op=4 (diff) integer inputs are promoted to float64 like pandas.
#[pyfunction]
fn parallel_columnar<'py>(
    py: Python<'py>,
    op: i64,
    arrays: Vec<Bound<'py, PyAny>>,
    params_a: Vec<f64>,
    params_b: Vec<f64>,
) -> PyResult<(Vec<Bound<'py, PyBytes>>, Vec<String>)> {
    let bufs: Vec<ColBuf> = arrays
        .iter()
        .map(column_buf)
        .collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let param = |v: &Vec<f64>, i: usize| -> f64 {
        if i < v.len() { v[i] } else { f64::NAN }
    };
    let outs: Vec<OutBuf> = get_pool().install(|| {
        cols.iter()
            .enumerate()
            .map(|(i, col)| {
                if op == 9 {
                    let periods = param(&params_a, i) as i64;
                    let fillv = param(&params_b, i);
                    let fill = if fillv.is_nan() { None } else { Some(fillv) };
                    match col {
                        ColSlice::F32(s) => OutBuf::F32(shift_typed(s, periods, fill)),
                        ColSlice::F64(s) => OutBuf::F64(shift_typed(s, periods, fill)),
                        ColSlice::I64(s) => OutBuf::F64(shift_int_to_f64(s, periods, fill)),
                        ColSlice::I32(s) => OutBuf::F64(shift_int_to_f64(s, periods, fill)),
                        ColSlice::U64(s) => OutBuf::F64(shift_int_to_f64(s, periods, fill)),
                        ColSlice::U32(s) => OutBuf::F64(shift_int_to_f64(s, periods, fill)),
                        ColSlice::I16(s) => OutBuf::F64(shift_int_to_f64(s, periods, fill)),
                        ColSlice::U16(s) => OutBuf::F64(shift_int_to_f64(s, periods, fill)),
                        ColSlice::I8(s) => OutBuf::F64(shift_int_to_f64(s, periods, fill)),
                        ColSlice::U8(s) => OutBuf::F64(shift_int_to_f64(s, periods, fill)),
                    }
                } else if op == 10 {
                    let periods = param(&params_a, i) as usize;
                    match col {
                        ColSlice::F32(s) => OutBuf::F32(pct_typed(s, periods)),
                        ColSlice::F64(s) => OutBuf::F64(pct_typed(s, periods)),
                        ColSlice::I64(s) => OutBuf::F64(pct_int_to_f64(s, periods)),
                        ColSlice::I32(s) => OutBuf::F64(pct_int_to_f64(s, periods)),
                        ColSlice::U64(s) => OutBuf::F64(pct_int_to_f64(s, periods)),
                        ColSlice::U32(s) => OutBuf::F64(pct_int_to_f64(s, periods)),
                        ColSlice::I16(s) => OutBuf::F64(pct_int_to_f64(s, periods)),
                        ColSlice::U16(s) => OutBuf::F64(pct_int_to_f64(s, periods)),
                        ColSlice::I8(s) => OutBuf::F64(pct_int_to_f64(s, periods)),
                        ColSlice::U8(s) => OutBuf::F64(pct_int_to_f64(s, periods)),
                    }
                } else if op == 4 {
                    // diff: ints promote to float64 (pandas semantics)
                    match col {
                        ColSlice::F32(s) => OutBuf::F32(col_diff_float(s)),
                        ColSlice::F64(s) => OutBuf::F64(col_diff_float(s)),
                        ColSlice::I64(s) => OutBuf::F64(col_diff_int_to_f64(s)),
                        ColSlice::I32(s) => OutBuf::F64(col_diff_int_to_f64(s)),
                        ColSlice::U64(s) => OutBuf::F64(col_diff_int_to_f64(s)),
                        ColSlice::U32(s) => OutBuf::F64(col_diff_int_to_f64(s)),
                        ColSlice::I16(s) => OutBuf::F64(col_diff_int_to_f64(s)),
                        ColSlice::U16(s) => OutBuf::F64(col_diff_int_to_f64(s)),
                        ColSlice::I8(s) => OutBuf::F64(col_diff_int_to_f64(s)),
                        ColSlice::U8(s) => OutBuf::F64(col_diff_int_to_f64(s)),
                    }
                } else {
                    dispatch_col(col, op, param(&params_a, i), param(&params_b, i))
                }
            })
            .collect::<Vec<OutBuf>>()
    });
    let tags: Vec<String> = outs.iter().map(|o| o.tag().to_string()).collect();
    let bytes: Vec<Bound<'py, PyBytes>> =
        outs.iter().map(|o| o.to_pybytes(py)).collect();
    Ok((bytes, tags))
}

#[derive(Clone, Copy, Default)]
struct Acc {
    count: u64,
    sum: f64,
    sumsq: f64,
    min: f64,
    max: f64,
    first: Option<f64>,
    last: Option<f64>,
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Parallel group-by over pre-factorized integer codes.
/// Hash-partitions rows by code into thread shards (per-group accumulation
/// order preserved -> deterministic), aggregates float columns per shard in
/// parallel, then merges into code-indexed outputs.
/// Returns per value column: [count(i64), sum, min, max, sumsq] as f64/i64 bytes.
#[pyfunction]
fn parallel_groupby<'py>(
    py: Python<'py>,
    codes_obj: Bound<'py, PyAny>,
    n_groups: i64,
    values: Vec<Bound<'py, PyAny>>,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    if n_groups < 0 {
        return Err(PyValueError::new_err("parallel_groupby: n_groups < 0"));
    }
    let code_buf = column_buf(&codes_obj)?;
    let owned_codes: Vec<i64>;
    let code_slice: &[i64] = match &code_buf {
        ColBuf::I64(b) => unsafe {
            std::slice::from_raw_parts(b.buf_ptr() as *const i64, b.shape()[0])
        },
        ColBuf::I32(b) => {
            owned_codes = unsafe {
                std::slice::from_raw_parts(b.buf_ptr() as *const i32, b.shape()[0])
            }
            .iter()
            .map(|v| *v as i64)
            .collect();
            &owned_codes
        }
        _ => {
            return Err(PyValueError::new_err(
                "parallel_groupby: codes must be int32/int64",
            ))
        }
    };
    let val_bufs: Vec<ColBuf> = values
        .iter()
        .map(column_buf)
        .collect::<PyResult<Vec<ColBuf>>>()?;
    if val_bufs.iter().any(|b| b.len() != code_slice.len()) {
        return Err(PyValueError::new_err(
            "parallel_groupby: column length mismatch",
        ));
    }
    let val_slices = float_val_slices(&val_bufs)?;
    if code_slice.iter().any(|&c| c < 0 || c as usize >= n_groups as usize) {
        return Err(PyValueError::new_err("parallel_groupby: code out of range"));
    }
    let stats = aggregate_by_codes(code_slice, n_groups as usize, &val_slices);
    Ok(stats_to_pybytes(py, stats))
}

fn aggregate_by_codes(
    codes: &[i64],
    n_groups: usize,
    val_slices: &[ColSlice<'_>],
) -> (
    Vec<Vec<i64>>,
    Vec<Vec<f64>>,
    Vec<Vec<f64>>,
    Vec<Vec<f64>>,
    Vec<Vec<f64>>,
) {
    let n = codes.len();
    let ncols = val_slices.len();
    let mut counts = vec![vec![0i64; n_groups]; ncols];
    let mut sums = vec![vec![0f64; n_groups]; ncols];
    let mut mins = vec![vec![f64::INFINITY; n_groups]; ncols];
    let mut maxs = vec![vec![f64::NEG_INFINITY; n_groups]; ncols];
    let mut sumsqs = vec![vec![0f64; n_groups]; ncols];
    if n == 0 || n_groups == 0 || ncols == 0 {
        return (counts, sums, mins, maxs, sumsqs);
    }
    let pool = get_pool();
    let threads = pool.current_num_threads().max(1);
    let nshards = threads.min(n_groups.max(1)).min(64);
    // Parallel counting partition of rows by code % nshards into a
    // flat index buffer (per-shard slices, rows in original order).
    let nchunks = if n < 65536 { 1 } else { threads * 2 };
    let chunk_len = n.div_ceil(nchunks);
    let chunk_ranges: Vec<(usize, usize)> = (0..nchunks)
        .map(|c| (c * chunk_len, ((c + 1) * chunk_len).min(n)))
        .filter(|&(s, e)| s < e)
        .collect();
    let nch = chunk_ranges.len();
    let mut ch_counts: Vec<Vec<usize>> = vec![vec![0usize; nshards]; nch];
    pool.install(|| {
        ch_counts
            .par_iter_mut()
            .zip(chunk_ranges.par_iter())
            .for_each(|(cnt, &(s, e))| {
                for i in s..e {
                    cnt[(codes[i] % nshards as i64) as usize] += 1;
                }
            });
    });
    let mut shard_tot: Vec<usize> = vec![0; nshards];
    let mut shard_base: Vec<usize> = vec![0; nshards];
    {
        let mut acc = 0usize;
        for s in 0..nshards {
            let mut t = 0usize;
            for c in 0..nch {
                t += ch_counts[c][s];
            }
            shard_tot[s] = t;
            shard_base[s] = acc;
            acc += t;
        }
    }
    let mut offsets: Vec<Vec<usize>> = vec![vec![0usize; nshards]; nch];
    for s in 0..nshards {
        let mut a = shard_base[s];
        for c in 0..nch {
            offsets[c][s] = a;
            a += ch_counts[c][s];
        }
    }
    let mut flat_idx: Vec<u32> = vec![0; n];
    {
        let fptr = flat_idx.as_mut_ptr() as usize;
        pool.install(|| {
            offsets
                .par_iter()
                .zip(chunk_ranges.par_iter())
                .for_each(|(offs, &(s, e))| {
                    let mut cur: Vec<usize> = offs.clone();
                    for i in s..e {
                        let sh = (codes[i] % nshards as i64) as usize;
                        unsafe { *(fptr as *mut u32).add(cur[sh]) = i as u32; }
                        cur[sh] += 1;
                    }
                });
        });
    }
    let direct_ok = (n_groups as u64) * (ncols as u64) <= 65_536;
    if direct_ok {
        // Dense small-group fast path: per-shard direct arrays
        // indexed by code (no hash maps), scatter own codes.
        let init = Acc {
            count: 0,
            sum: 0.0,
            sumsq: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            first: None,
            last: None,
        };
        let col_ptrs: Vec<(usize, usize, usize, usize, usize)> = (0..ncols)
            .map(|ci| {
                (
                    counts[ci].as_mut_ptr() as usize,
                    sums[ci].as_mut_ptr() as usize,
                    mins[ci].as_mut_ptr() as usize,
                    maxs[ci].as_mut_ptr() as usize,
                    sumsqs[ci].as_mut_ptr() as usize,
                )
            })
            .collect();
        pool.install(|| {
            (0..nshards).into_par_iter().for_each(|shard| {
                let rows = &flat_idx[shard_base[shard]..shard_base[shard] + shard_tot[shard]];
                let mut accs: Vec<Acc> = vec![init; n_groups * ncols];
                for &ri in rows {
                    let code = codes[ri as usize] as usize;
                    for ci in 0..ncols {
                        let v = val_slices[ci].get_f64(ri as usize);
                        if v.is_nan() {
                            continue;
                        }
                        let a = &mut accs[code * ncols + ci];
                        a.count += 1;
                        a.sum += v;
                        a.sumsq += v * v;
                        if v < a.min {
                            a.min = v;
                        }
                        if v > a.max {
                            a.max = v;
                        }
                    }
                }
                let mut code = shard;
                while code < n_groups {
                    for ci in 0..ncols {
                        let a = accs[code * ncols + ci];
                        let (cp, sp, mp, xp, sqp) = col_ptrs[ci];
                        unsafe {
                            *(cp as *mut i64).add(code) = a.count as i64;
                            *(sp as *mut f64).add(code) = a.sum;
                            *(mp as *mut f64).add(code) = a.min;
                            *(xp as *mut f64).add(code) = a.max;
                            *(sqp as *mut f64).add(code) = a.sumsq;
                        }
                    }
                    code += nshards;
                }
            });
        });
        return (counts, sums, mins, maxs, sumsqs);
    }
    // General path: per-shard hash maps, assign-merge (each code in
    // exactly one shard by construction).
    let shard_results: Vec<std::collections::HashMap<i64, Vec<Acc>>> = pool.install(|| {
        (0..nshards)
            .into_par_iter()
            .map(|shard| {
                let rows = &flat_idx[shard_base[shard]..shard_base[shard] + shard_tot[shard]];
                let mut map: std::collections::HashMap<i64, Vec<Acc>> =
                    std::collections::HashMap::new();
                for &ri in rows {
                    let code = codes[ri as usize];
                    let accs = map.entry(code).or_insert_with(|| {
                        vec![
                            Acc {
                                count: 0,
                                sum: 0.0,
                                sumsq: 0.0,
                                min: f64::INFINITY,
                                max: f64::NEG_INFINITY,
                                first: None,
                                last: None,
                            };
                            ncols
                        ]
                    });
                    for (ci, vs) in val_slices.iter().enumerate() {
                        let v = vs.get_f64(ri as usize);
                        if v.is_nan() {
                            continue;
                        }
                        let a = &mut accs[ci];
                        a.count += 1;
                        a.sum += v;
                        a.sumsq += v * v;
                        if v < a.min {
                            a.min = v;
                        }
                        if v > a.max {
                            a.max = v;
                        }
                    }
                }
                map
            })
            .collect::<Vec<_>>()
    });
    for shard in &shard_results {
        for (code, accs) in shard {
            let gi = *code as usize;
            if gi >= n_groups {
                continue;
            }
            for ci in 0..ncols {
                let a = accs[ci];
                counts[ci][gi] = a.count as i64;
                sums[ci][gi] = a.sum;
                mins[ci][gi] = a.min;
                maxs[ci][gi] = a.max;
                sumsqs[ci][gi] = a.sumsq;
            }
        }
    }
    (counts, sums, mins, maxs, sumsqs)
}

fn stats_to_pybytes<'py>(
    py: Python<'py>,
    stats: (
        Vec<Vec<i64>>,
        Vec<Vec<f64>>,
        Vec<Vec<f64>>,
        Vec<Vec<f64>>,
        Vec<Vec<f64>>,
    ),
) -> Vec<Bound<'py, PyBytes>> {
    let (counts, sums, mins, maxs, sumsqs) = stats;
    let ncols = counts.len();
    let mut out: Vec<Bound<'py, PyBytes>> = Vec::with_capacity(ncols * 5);
    for ci in 0..ncols {
        for stat in [
            OutBuf::I64(counts[ci].clone()),
            OutBuf::F64(sums[ci].clone()),
            OutBuf::F64(mins[ci].clone()),
            OutBuf::F64(maxs[ci].clone()),
            OutBuf::F64(sumsqs[ci].clone()),
        ] {
            out.push(stat.to_pybytes(py));
        }
    }
    out
}

#[derive(Clone, Copy)]
struct KeyInfo {
    ptr: usize,
    len: usize,
    hash: u64,
    null: bool,
}

impl KeyInfo {
    #[inline]
    fn bytes(&self) -> &[u8] {
        // SAFETY: ptr/len reference live string data (Arrow buffers or
        // Python unicode internals) kept alive by the caller for the
        // duration of the call while the GIL is held.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

fn fxhash(bytes: &[u8]) -> u64 {
    // FNV-1a with final mix — ample for hash partitioning short keys.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= h >> 32;
    h
}

#[derive(Default)]
struct FxHasher {
    hash: u64,
}

impl FxHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl std::hash::Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        // FNV-1a style absorb of the byte string, chunked by 8 bytes.
        let mut i = 0;
        while i + 8 <= bytes.len() {
            self.add(u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap()));
            i += 8;
        }
        let rem = &bytes[i..];
        if !rem.is_empty() {
            let mut buf = [0u8; 8];
            buf[..rem.len()].copy_from_slice(rem);
            self.add(u64::from_le_bytes(buf));
        }
        self.add(bytes.len() as u64);
    }
}

type FastMap<'a, V> = std::collections::HashMap<&'a [u8], V, std::hash::BuildHasherDefault<FxHasher>>;

#[inline]
fn acc_update(accs: &mut [Acc], val_slices: &[ColSlice<'_>], row: usize) {
    for (ci, vs) in val_slices.iter().enumerate() {
        let v = vs.get_f64(row);
        if v.is_nan() {
            continue;
        }
        let a = &mut accs[ci];
        a.count += 1;
        a.sum += v;
        a.sumsq += v * v;
        if v < a.min {
            a.min = v;
        }
        if v > a.max {
            a.max = v;
        }
    }
}

fn empty_accs(ncols: usize) -> Vec<Acc> {
    vec![
        Acc {
            count: 0,
            sum: 0.0,
            sumsq: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
                                first: None,
                                last: None,
        };
        ncols
    ]
}

/// Fused dedupe + aggregate over key infos: hash-partition rows into
/// shards, aggregate per shard in parallel (per-group accumulation order
/// preserved within shards), merge sorted by key bytes.
/// Returns (sorted uniques, has_null, stats tuple).
fn float_val_slices<'a>(bufs: &'a [ColBuf]) -> PyResult<Vec<ColSlice<'a>>> {
    for vb in bufs {
        if !matches!(vb, ColBuf::F32(_) | ColBuf::F64(_)) {
            return Err(PyValueError::new_err(
                "groupby keys: value columns must be float32/float64",
            ));
        }
    }
    Ok(bufs.iter().map(col_slice).collect())
}

fn aggregate_by_infos<'a>(
    infos: &[KeyInfo],
    slices: &[&'a [u8]],
    val_slices: &[ColSlice<'_>],
) -> (
    Vec<&'a [u8]>,
    bool,
    (
        Vec<Vec<i64>>,
        Vec<Vec<f64>>,
        Vec<Vec<f64>>,
        Vec<Vec<f64>>,
        Vec<Vec<f64>>,
    ),
) {
    let n = infos.len();
    let ncols = val_slices.len();
    let pool = get_pool();
    let threads = pool.current_num_threads().max(1);
    let nshards = threads.min(n.max(1)).min(64);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nshards];
    let mut null_idx: Vec<u32> = Vec::new();
    for (i, info) in infos.iter().enumerate() {
        if info.null {
            null_idx.push(i as u32);
        } else {
            buckets[(info.hash % nshards as u64) as usize].push(i as u32);
        }
    }
    let has_null = !null_idx.is_empty();
    let shard_maps: Vec<FastMap<'a, Vec<Acc>>> = pool.install(|| {
        buckets
            .par_iter()
            .map(|bucket| {
                let mut map: FastMap<'a, Vec<Acc>> = FastMap::default();
                for &ri in bucket {
                    let accs = map.entry(slices[ri as usize]).or_insert_with(|| empty_accs(ncols));
                    acc_update(accs, val_slices, ri as usize);
                }
                map
            })
            .collect::<Vec<_>>()
    });
    let mut merged: Vec<(&'a [u8], Vec<Acc>)> = Vec::new();
    for m in &shard_maps {
        for (k, v) in m {
            merged.push((k, v.clone()));
        }
    }
    merged.sort_unstable_by(|a, b| a.0.cmp(b.0));
    let uniques: Vec<&'a [u8]> = merged.iter().map(|(k, _)| *k).collect();
    let n_groups = uniques.len() + if has_null { 1 } else { 0 };
    let mut counts = vec![vec![0i64; n_groups]; ncols];
    let mut sums = vec![vec![0f64; n_groups]; ncols];
    let mut mins = vec![vec![f64::INFINITY; n_groups]; ncols];
    let mut maxs = vec![vec![f64::NEG_INFINITY; n_groups]; ncols];
    let mut sumsqs = vec![vec![0f64; n_groups]; ncols];
    for (gi, (_k, accs)) in merged.iter().enumerate() {
        for ci in 0..ncols {
            let a = accs[ci];
            counts[ci][gi] = a.count as i64;
            sums[ci][gi] = a.sum;
            mins[ci][gi] = a.min;
            maxs[ci][gi] = a.max;
            sumsqs[ci][gi] = a.sumsq;
        }
    }
    if has_null {
        let gi = uniques.len();
        let mut accs = empty_accs(ncols);
        for &ri in &null_idx {
            acc_update(&mut accs, val_slices, ri as usize);
        }
        for ci in 0..ncols {
            let a = accs[ci];
            counts[ci][gi] = a.count as i64;
            sums[ci][gi] = a.sum;
            mins[ci][gi] = a.min;
            maxs[ci][gi] = a.max;
            sumsqs[ci][gi] = a.sumsq;
        }
    }
    (uniques, has_null, (counts, sums, mins, maxs, sumsqs))
}

/// Groupby over Arrow string keys (zero-copy buffers).
/// Returns (uniques_offsets i32 bytes, uniques_data bytes, has_null, stats).
#[pyfunction]
fn groupby_arrow_keys<'py>(
    py: Python<'py>,
    offsets_obj: Bound<'py, PyAny>,
    data_obj: Bound<'py, PyAny>,
    validity_obj: Bound<'py, PyAny>,
    has_validity: bool,
    validity_offset: i64,
    values: Vec<Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, bool, Vec<Bound<'py, PyBytes>>)> {
    let off_buf = PyBuffer::<i32>::get_bound(&offsets_obj)
        .map_err(|_| PyValueError::new_err("groupby_arrow_keys: bad offsets"))?;
    let data_buf = PyBuffer::<u8>::get_bound(&data_obj)
        .map_err(|_| PyValueError::new_err("groupby_arrow_keys: bad data"))?;
    if off_buf.shape().len() != 1 || data_buf.shape().len() != 1 {
        return Err(PyValueError::new_err("groupby_arrow_keys: buffers must be 1-D"));
    }
    let n = off_buf.shape()[0].saturating_sub(1);
    let off_ptr = off_buf.buf_ptr() as *const i32;
    let data_ptr = data_buf.buf_ptr() as *const u8;
    let val_bufs: Vec<ColBuf> = values
        .iter()
        .map(column_buf)
        .collect::<PyResult<Vec<ColBuf>>>()?;
    if val_bufs.iter().any(|b| b.len() != n) {
        return Err(PyValueError::new_err("groupby_arrow_keys: length mismatch"));
    }
    let val_slices = float_val_slices(&val_bufs)?;
    let validity_keepalive;
    let validity_ptr: *const u8;
    if has_validity {
        validity_keepalive = Some(
            PyBuffer::<u8>::get_bound(&validity_obj)
                .map_err(|_| PyValueError::new_err("groupby_arrow_keys: bad validity"))?,
        );
        validity_ptr = validity_keepalive.as_ref().unwrap().buf_ptr() as *const u8;
    } else {
        validity_keepalive = None;
        validity_ptr = std::ptr::null();
    }
    let voff = validity_offset as usize;
    let (off_addr, data_addr, validity_addr) = (
        off_ptr as usize,
        data_ptr as usize,
        validity_ptr as usize,
    );
    let infos: Vec<KeyInfo> = (0..n)
        .into_par_iter()
        .map(|i| {
            let off_ptr = off_addr as *const i32;
            let data_ptr = data_addr as *const u8;
            let validity_ptr = validity_addr as *const u8;
            let start = unsafe { *off_ptr.add(i) } as usize;
            let end = unsafe { *off_ptr.add(i + 1) } as usize;
            let slice = unsafe { std::slice::from_raw_parts(data_ptr.add(start), end - start) };
            let null = if has_validity {
                let bit = voff + i;
                unsafe { (*validity_ptr.add(bit / 8) >> (bit % 8)) & 1 == 0 }
            } else {
                false
            };
            KeyInfo {
                ptr: (data_ptr as usize) + start,
                len: end - start,
                hash: fxhash(slice),
                null,
            }
        })
        .collect();
    let _keep = (&off_buf, &data_buf, &validity_keepalive);
    let slices: Vec<&[u8]> = infos.iter().map(|k| k.bytes()).collect();
    let (uniques, has_null, stats) = aggregate_by_infos(&infos, &slices, &val_slices);
    let mut u_offsets: Vec<i32> = Vec::with_capacity(uniques.len() + 1);
    let mut u_data: Vec<u8> = Vec::new();
    u_offsets.push(0);
    for u in &uniques {
        u_data.extend_from_slice(u);
        u_offsets.push(u_data.len() as i32);
    }
    let ob: &[u8] = unsafe {
        std::slice::from_raw_parts(u_offsets.as_ptr() as *const u8, u_offsets.len() * 4)
    };
    Ok((
        PyBytes::new_bound(py, ob),
        PyBytes::new_bound(py, &u_data),
        has_null,
        stats_to_pybytes(py, stats),
    ))
}

/// Groupby over Python string objects (object-dtype key column).
/// Returns (sorted unique strings sans null group, has_null, stats).
#[pyfunction]
fn groupby_object_keys<'py>(
    py: Python<'py>,
    arr_obj: Bound<'py, PyAny>,
    values: Vec<Bound<'py, PyAny>>,
) -> PyResult<(Vec<String>, bool, Vec<Bound<'py, PyBytes>>)> {
    let n = arr_obj.len()?;
    let val_bufs: Vec<ColBuf> = values
        .iter()
        .map(column_buf)
        .collect::<PyResult<Vec<ColBuf>>>()?;
    if val_bufs.iter().any(|b| b.len() != n) {
        return Err(PyValueError::new_err("groupby_object_keys: length mismatch"));
    }
    let val_slices = float_val_slices(&val_bufs)?;
    // Raw buffer-protocol extraction: read PyObject* per row directly
    // from the object ndarray's buffer (zero-copy), then borrow each
    // unicode string's UTF-8 internals. arr_obj keeps every key string
    // alive for the whole call; PyBuffer_Release runs after extraction
    // (KeyInfos point into string internals, not into the buffer).
    let mut view_uninit = std::mem::MaybeUninit::<pyo3::ffi::Py_buffer>::uninit();
    let rc = unsafe {
        pyo3::ffi::PyObject_GetBuffer(
            arr_obj.as_ptr(),
            view_uninit.as_mut_ptr(),
            pyo3::ffi::PyBUF_SIMPLE,
        )
    };
    if rc != 0 {
        unsafe { pyo3::ffi::PyErr_Clear() };
        return Err(PyValueError::new_err(
            "groupby_object_keys: not an object array",
        ));
    }
    let mut view = unsafe { view_uninit.assume_init() };
    if view.itemsize != std::mem::size_of::<*mut pyo3::ffi::PyObject>() as pyo3::ffi::Py_ssize_t {
        unsafe { pyo3::ffi::PyBuffer_Release(&mut view) };
        return Err(PyValueError::new_err(
            "groupby_object_keys: not a 1-D object array",
        ));
    }
    let ptrs = view.buf as *const *mut pyo3::ffi::PyObject;
    let mut infos: Vec<KeyInfo> = Vec::with_capacity(n);
    for i in 0..n {
        let p = unsafe { *ptrs.add(i) };
        if p.is_null() || p == unsafe { pyo3::ffi::Py_None() } {
            infos.push(KeyInfo { ptr: 0, len: 0, hash: 0, null: true });
            continue;
        }
        if unsafe { pyo3::ffi::PyUnicode_Check(p) } == 1 {
            let mut slen: pyo3::ffi::Py_ssize_t = 0;
            let cstr = unsafe { pyo3::ffi::PyUnicode_AsUTF8AndSize(p, &mut slen) };
            if cstr.is_null() {
                unsafe { pyo3::ffi::PyErr_Clear() };
                unsafe { pyo3::ffi::PyBuffer_Release(&mut view) };
                return Err(PyValueError::new_err(
                    "groupby_object_keys: unencodable string key",
                ));
            }
            let slice =
                unsafe { std::slice::from_raw_parts(cstr as *const u8, slen as usize) };
            infos.push(KeyInfo {
                ptr: cstr as usize,
                len: slen as usize,
                hash: fxhash(slice),
                null: false,
            });
            continue;
        }
        if unsafe { pyo3::ffi::PyFloat_Check(p) } == 1 {
            let v = unsafe { pyo3::ffi::PyFloat_AsDouble(p) };
            if v.is_nan() {
                infos.push(KeyInfo { ptr: 0, len: 0, hash: 0, null: true });
                continue;
            }
            unsafe { pyo3::ffi::PyBuffer_Release(&mut view) };
            return Err(PyValueError::new_err("groupby_object_keys: non-string key"));
        }
        // pd.NA / NaT singletons: type-name check on the rare path only.
        let tp = unsafe { (*p).ob_type };
        let tname = if tp.is_null() {
            ""
        } else {
            let cn = unsafe { (*tp).tp_name };
            if cn.is_null() {
                ""
            } else {
                unsafe { std::ffi::CStr::from_ptr(cn) }.to_str().unwrap_or("")
            }
        };
        if tname == "NAType" || tname == "NaTType" {
            infos.push(KeyInfo { ptr: 0, len: 0, hash: 0, null: true });
        } else {
            unsafe { pyo3::ffi::PyBuffer_Release(&mut view) };
            return Err(PyValueError::new_err("groupby_object_keys: non-string key"));
        }
    }
    unsafe { pyo3::ffi::PyBuffer_Release(&mut view) };
    let _keep = &arr_obj;
    let slices: Vec<&[u8]> = infos.iter().map(|k| k.bytes()).collect();
    let (uniques, has_null, stats) = aggregate_by_infos(&infos, &slices, &val_slices);
    let uniq_strings: Vec<String> = uniques
        .iter()
        .map(|u| String::from_utf8_lossy(u).into_owned())
        .collect();
    Ok((uniq_strings, has_null, stats_to_pybytes(py, stats)))
}impl ColSlice<'_> {
    fn cmp_at(&self, i: usize, j: usize, ascending: bool) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        macro_rules! cmp_num {
            ($s:expr) => {{
                let a = $s[i];
                let b = $s[j];
                let o = a.cmp(&b);
                if ascending { o } else { o.reverse() }
            }};
        }
        macro_rules! cmp_float {
            ($s:expr) => {{
                let a = $s[i];
                let b = $s[j];
                match (a.is_nan(), b.is_nan()) {
                    (true, true) => Ordering::Equal,
                    (true, false) => Ordering::Greater,
                    (false, true) => Ordering::Less,
                    (false, false) => {
                        let o = a.partial_cmp(&b).unwrap_or(Ordering::Equal);
                        if ascending { o } else { o.reverse() }
                    }
                }
            }};
        }
        match self {
            ColSlice::F32(s) => cmp_float!(s),
            ColSlice::F64(s) => cmp_float!(s),
            ColSlice::I64(s) => cmp_num!(s),
            ColSlice::I32(s) => cmp_num!(s),
            ColSlice::U64(s) => cmp_num!(s),
            ColSlice::U32(s) => cmp_num!(s),
            ColSlice::I16(s) => cmp_num!(s),
            ColSlice::U16(s) => cmp_num!(s),
            ColSlice::I8(s) => cmp_num!(s),
            ColSlice::U8(s) => cmp_num!(s),
        }
    }
}

/// Parallel argsort over numeric key columns (NaN always last, like pandas
/// `na_position='last'`). Returns uint32 indices as bytes.
#[pyfunction]
fn parallel_argsort<'py>(
    py: Python<'py>,
    keys: Vec<Bound<'py, PyAny>>,
    ascending: Vec<bool>,
) -> PyResult<Bound<'py, PyBytes>> {
    if keys.is_empty() || keys.len() != ascending.len() {
        return Err(PyValueError::new_err(
            "parallel_argsort: keys/ascending length mismatch",
        ));
    }
    let bufs: Vec<ColBuf> = keys
        .iter()
        .map(column_buf)
        .collect::<PyResult<Vec<ColBuf>>>()?;
    let n = bufs[0].len();
    if bufs.iter().any(|b| b.len() != n) {
        return Err(PyValueError::new_err(
            "parallel_argsort: key length mismatch",
        ));
    }
    if n > u32::MAX as usize {
        return Err(PyValueError::new_err(
            "parallel_argsort: too many rows for uint32 indices",
        ));
    }
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let mut idx: Vec<u32> = (0..n as u32).collect();
    get_pool().install(|| {
        idx.par_sort_unstable_by(|&i, &j| {
            for (col, asc) in cols.iter().zip(ascending.iter()) {
                let o = col.cmp_at(i as usize, j as usize, *asc);
                if o != std::cmp::Ordering::Equal {
                    return o;
                }
            }
            std::cmp::Ordering::Equal
        });
    });
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(idx.as_ptr() as *const u8, idx.len() * 4)
    };
    Ok(PyBytes::new_bound(py, bytes))
}
/// Native fused chain kernel (prototype own-engine path):
/// filter (i64 col > threshold) -> groupby two string keys -> mean of a
/// float value -> top-k by mean descending (NaN means last).
/// Operates directly on Arrow buffers (zero-copy) with rayon parallelism;
/// no pandas/DuckDB materialization until the tiny top-k result.
/// Returns (k1_offsets, k1_data, k1_validity, k2_offsets, k2_data,
/// k2_validity, means) as little-endian bytes.
#[pyfunction]
#[pyo3(signature = (k1_offsets, k1_data, k1_validity, k1_has_validity, k1_voff, k2_offsets, k2_data, k2_validity, k2_has_validity, k2_voff, filter_col, threshold, value_col, limit, agg_code = 0, ascending = false, filter_op = 0, filter_op2 = 6, threshold2 = 0))]
#[allow(clippy::too_many_arguments)]
fn native_chain_groupby<'py>(
    py: Python<'py>,
    k1_offsets: Bound<'py, PyAny>,
    k1_data: Bound<'py, PyAny>,
    k1_validity: Bound<'py, PyAny>,
    k1_has_validity: bool,
    k1_voff: i64,
    k2_offsets: Bound<'py, PyAny>,
    k2_data: Bound<'py, PyAny>,
    k2_validity: Bound<'py, PyAny>,
    k2_has_validity: bool,
    k2_voff: i64,
    filter_col: Bound<'py, PyAny>,
    threshold: i64,
    value_col: Bound<'py, PyAny>,
    limit: usize,
    agg_code: i64,
    ascending: bool,
    filter_op: i64,
    filter_op2: i64,
    threshold2: i64,
) -> PyResult<(
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
)> {
    let off1_buf = PyBuffer::<i32>::get_bound(&k1_offsets)
        .map_err(|_| PyValueError::new_err("native_chain: bad k1 offsets"))?;
    let data1_buf = PyBuffer::<u8>::get_bound(&k1_data)
        .map_err(|_| PyValueError::new_err("native_chain: bad k1 data"))?;
    let off2_buf = PyBuffer::<i32>::get_bound(&k2_offsets)
        .map_err(|_| PyValueError::new_err("native_chain: bad k2 offsets"))?;
    let data2_buf = PyBuffer::<u8>::get_bound(&k2_data)
        .map_err(|_| PyValueError::new_err("native_chain: bad k2 data"))?;
    let filt_buf = PyBuffer::<i64>::get_bound(&filter_col)
        .map_err(|_| PyValueError::new_err("native_chain: bad filter column"))?;
    let val_buf = column_buf(&value_col)?;
    let val_slice = float_val_slices(std::slice::from_ref(&val_buf))?[0].clone();
    if off1_buf.shape().len() != 1 || off2_buf.shape().len() != 1 {
        return Err(PyValueError::new_err("native_chain: buffers must be 1-D"));
    }
    let n = off1_buf.shape()[0].saturating_sub(1);
    if off2_buf.shape()[0].saturating_sub(1) != n
        || filt_buf.shape().len() != 1
        || filt_buf.shape()[0] != n
        || val_buf.len() != n
    {
        return Err(PyValueError::new_err("native_chain: length mismatch"));
    }
    let v1_buf;
    let v1_ptr: *const u8;
    if k1_has_validity {
        v1_buf = Some(
            PyBuffer::<u8>::get_bound(&k1_validity)
                .map_err(|_| PyValueError::new_err("native_chain: bad k1 validity"))?,
        );
        v1_ptr = v1_buf.as_ref().unwrap().buf_ptr() as *const u8;
    } else {
        v1_buf = None;
        v1_ptr = std::ptr::null();
    }
    let v2_buf;
    let v2_ptr: *const u8;
    if k2_has_validity {
        v2_buf = Some(
            PyBuffer::<u8>::get_bound(&k2_validity)
                .map_err(|_| PyValueError::new_err("native_chain: bad k2 validity"))?,
        );
        v2_ptr = v2_buf.as_ref().unwrap().buf_ptr() as *const u8;
    } else {
        v2_buf = None;
        v2_ptr = std::ptr::null();
    }
    let (off1_addr, data1_addr, off2_addr, data2_addr, filt_addr, v1_addr, v2_addr) = (
        off1_buf.buf_ptr() as usize,
        data1_buf.buf_ptr() as usize,
        off2_buf.buf_ptr() as usize,
        data2_buf.buf_ptr() as usize,
        filt_buf.buf_ptr() as usize,
        v1_ptr as usize,
        v2_ptr as usize,
    );
    let (voff1, voff2) = (k1_voff as usize, k2_voff as usize);
    // Phase 1 (parallel): filtered row indices + combined key hashes.
    let pairs: Vec<(u32, u64)> = (0..n)
        .into_par_iter()
        .filter_map(|i| {
            let filt = filt_addr as *const i64;
            let fv = unsafe { *filt.add(i) };
            let keep = match filter_op {
                1 => fv >= threshold,
                2 => fv < threshold,
                3 => fv <= threshold,
                4 => fv == threshold,
                5 => fv != threshold,
                _ => fv > threshold,
            };
            let keep2 = match filter_op2 {
                1 => fv >= threshold2,
                2 => fv < threshold2,
                3 => fv <= threshold2,
                4 => fv == threshold2,
                5 => fv != threshold2,
                6 => true,
                _ => fv > threshold2,
            };
            if !keep || !keep2 {
                return None;
            }
            let o1 = off1_addr as *const i32;
            let d1 = data1_addr as *const u8;
            let o2 = off2_addr as *const i32;
            let d2 = data2_addr as *const u8;
            let (s1, e1) = (unsafe { *o1.add(i) } as usize, unsafe { *o1.add(i + 1) } as usize);
            let (s2, e2) = (unsafe { *o2.add(i) } as usize, unsafe { *o2.add(i + 1) } as usize);
            let b1 = unsafe { std::slice::from_raw_parts(d1.add(s1), e1 - s1) };
            let b2 = unsafe { std::slice::from_raw_parts(d2.add(s2), e2 - s2) };
            let null1 = k1_has_validity
                && unsafe {
                    (*(v1_addr as *const u8).add((voff1 + i) / 8) >> ((voff1 + i) % 8)) & 1 == 0
                };
            let null2 = k2_has_validity
                && unsafe {
                    (*(v2_addr as *const u8).add((voff2 + i) / 8) >> ((voff2 + i) % 8)) & 1 == 0
                };
            let mut h = fxhash(b1) ^ fxhash(b2).rotate_left(17);
            if null1 {
                h ^= 0x9e37_79b9_7f4a_7c15;
            }
            if null2 {
                h ^= 0xc2b2_ae3d_27d4_eb4f;
            }
            Some((i as u32, h))
        })
        .collect();
    // Phase 2 (parallel per shard): hash-aggregate (count,sum) per key pair.
    let pool = get_pool();
    let threads = pool.current_num_threads().max(1);
    let nshards = threads.min(n.max(1)).min(64);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nshards];
    for (idx, h) in &pairs {
        buckets[(*h % nshards as u64) as usize].push(*idx);
    }
    type PairKey<'a> = ((&'a [u8], bool), (&'a [u8], bool));
    let shard_maps: Vec<
        std::collections::HashMap<PairKey<'_>, Acc, std::hash::BuildHasherDefault<FxHasher>>,
    > = pool.install(|| {
        buckets
            .par_iter()
            .map(|bucket| {
                let mut map: std::collections::HashMap<
                    PairKey<'_>,
                    Acc,
                    std::hash::BuildHasherDefault<FxHasher>,
                > = std::collections::HashMap::default();
                for &ri in bucket {
                    let i = ri as usize;
                    let o1 = off1_addr as *const i32;
                    let d1 = data1_addr as *const u8;
                    let o2 = off2_addr as *const i32;
                    let d2 = data2_addr as *const u8;
                    let (s1, e1) =
                        (unsafe { *o1.add(i) } as usize, unsafe { *o1.add(i + 1) } as usize);
                    let (s2, e2) =
                        (unsafe { *o2.add(i) } as usize, unsafe { *o2.add(i + 1) } as usize);
                    let null1 = k1_has_validity
                        && unsafe {
                            (*(v1_addr as *const u8).add((voff1 + i) / 8)
                                >> ((voff1 + i) % 8))
                                & 1
                                == 0
                        };
                    let null2 = k2_has_validity
                        && unsafe {
                            (*(v2_addr as *const u8).add((voff2 + i) / 8)
                                >> ((voff2 + i) % 8))
                                & 1
                                == 0
                        };
                    let b1: &[u8] = if null1 {
                        &[]
                    } else {
                        unsafe { std::slice::from_raw_parts(d1.add(s1), e1 - s1) }
                    };
                    let b2: &[u8] = if null2 {
                        &[]
                    } else {
                        unsafe { std::slice::from_raw_parts(d2.add(s2), e2 - s2) }
                    };
                    let acc = map.entry(((b1, null1), (b2, null2))).or_insert_with(|| Acc {
                        count: 0,
                        sum: 0.0,
                        sumsq: 0.0,
                        min: f64::INFINITY,
                        max: f64::NEG_INFINITY,
                                first: None,
                                last: None,
                    });
                    let v = val_slice.get_f64(i);
                    if !v.is_nan() {
                        acc.count += 1;
                        acc.sum += v;
                        if v < acc.min {
                            acc.min = v;
                        }
                        if v > acc.max {
                            acc.max = v;
                        }
                    }
                }
                map
            })
            .collect::<Vec<_>>()
    });
    let mut merged: Vec<(PairKey<'_>, Acc)> = Vec::new();
    for m in &shard_maps {
        for (k2pair, a) in m {
            merged.push((*k2pair, *a));
        }
    }
    let mean_of = |a: &Acc| -> f64 {
        match agg_code {
            1 => {
                if a.count > 0 {
                    a.sum
                } else {
                    0.0
                }
            }
            2 => a.count as f64,
            3 => {
                if a.count > 0 {
                    a.min
                } else {
                    f64::NAN
                }
            }
            4 => {
                if a.count > 0 {
                    a.max
                } else {
                    f64::NAN
                }
            }
            _ => {
                if a.count > 0 {
                    a.sum / a.count as f64
                } else {
                    f64::NAN
                }
            }
        }
    };
    merged.sort_by(|x, y| {
        let (ma, mb) = (mean_of(&x.1), mean_of(&y.1));
        match (ma.is_nan(), mb.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => {
                if ascending {
                    ma.partial_cmp(&mb).unwrap_or(std::cmp::Ordering::Equal)
                } else {
                    mb.partial_cmp(&ma).unwrap_or(std::cmp::Ordering::Equal)
                }
            }
        }
    });
    merged.truncate(limit);
    // Serialize top-k groups as Arrow buffers + means.
    let mut offs1: Vec<i32> = vec![0];
    let mut data1: Vec<u8> = Vec::new();
    let mut val1: Vec<u8> = vec![0u8; merged.len().div_ceil(8)];
    let mut offs2: Vec<i32> = vec![0];
    let mut data2: Vec<u8> = Vec::new();
    let mut val2: Vec<u8> = vec![0u8; merged.len().div_ceil(8)];
    let mut means: Vec<f64> = Vec::with_capacity(merged.len());
    for (gi, ((b1, null1), (b2, null2), acc)) in merged.iter().map(|(k, a)| (k.0, k.1, a)).enumerate() {
        data1.extend_from_slice(b1);
        offs1.push(data1.len() as i32);
        if !null1 {
            val1[gi / 8] |= 1 << (gi % 8);
        }
        data2.extend_from_slice(b2);
        offs2.push(data2.len() as i32);
        if !null2 {
            val2[gi / 8] |= 1 << (gi % 8);
        }
        means.push(mean_of(acc));
    }
    let _keep = (
        &off1_buf, &data1_buf, &off2_buf, &data2_buf, &filt_buf, &v1_buf, &v2_buf,
    );
    Ok((
        OutBuf::I32(offs1).to_pybytes(py),
        PyBytes::new_bound(py, &data1),
        PyBytes::new_bound(py, &val1),
        OutBuf::I32(offs2).to_pybytes(py),
        PyBytes::new_bound(py, &data2),
        PyBytes::new_bound(py, &val2),
        OutBuf::F64(means).to_pybytes(py),
    ))
}
fn arrow_infos(
    off_buf: &PyBuffer<i32>,
    data_buf: &PyBuffer<u8>,
    val_buf: Option<&PyBuffer<u8>>,
    voff: usize,
) -> Vec<KeyInfo> {
    let n = off_buf.shape()[0].saturating_sub(1);
    let (off_addr, data_addr) = (off_buf.buf_ptr() as usize, data_buf.buf_ptr() as usize);
    let val_addr = val_buf.map(|b| b.buf_ptr() as usize).unwrap_or(0);
    let has_val = val_buf.is_some();
    (0..n)
        .into_par_iter()
        .map(|i| {
            let off_ptr = off_addr as *const i32;
            let data_ptr = data_addr as *const u8;
            let start = unsafe { *off_ptr.add(i) } as usize;
            let end = unsafe { *off_ptr.add(i + 1) } as usize;
            let slice = unsafe { std::slice::from_raw_parts(data_ptr.add(start), end - start) };
            let null = has_val
                && unsafe {
                    (*(val_addr as *const u8).add((voff + i) / 8) >> ((voff + i) % 8)) & 1 == 0
                };
            KeyInfo {
                ptr: (data_ptr as usize) + start,
                len: end - start,
                hash: fxhash(slice),
                null,
            }
        })
        .collect()
}

struct KeyBufs {
    off: PyBuffer<i32>,
    data: PyBuffer<u8>,
    val: Option<PyBuffer<u8>>,
    voff: usize,
}

fn parse_key_bufs(
    specs: &[(Bound<'_, PyAny>, Bound<'_, PyAny>, Bound<'_, PyAny>, bool, i64)],
) -> PyResult<Vec<KeyBufs>> {
    let mut out = Vec::with_capacity(specs.len());
    for (off_o, data_o, val_o, has, voff) in specs {
        let off = PyBuffer::<i32>::get_bound(off_o)
            .map_err(|_| PyValueError::new_err("hash_join: bad offsets"))?;
        let data = PyBuffer::<u8>::get_bound(data_o)
            .map_err(|_| PyValueError::new_err("hash_join: bad data"))?;
        if off.shape().len() != 1 || data.shape().len() != 1 {
            return Err(PyValueError::new_err("hash_join: buffers must be 1-D"));
        }
        let val = if *has {
            Some(PyBuffer::<u8>::get_bound(val_o).map_err(|_| PyValueError::new_err("hash_join: bad validity"))?)
        } else {
            None
        };
        out.push(KeyBufs { off, data, val, voff: *voff as usize });
    }
    Ok(out)
}

fn combined_hash(infos_row: &[KeyInfo]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (idx, info) in infos_row.iter().enumerate() {
        h ^= info.hash.rotate_left(17 * (idx as u32 + 1));
        if info.null {
            h ^= 0x9e37_79b9_7f4a_7c15u64.rotate_left(idx as u32);
        }
    }
    h
}

/// Hash equi-join over Arrow string key buffers (any number of key
/// columns). how: 0=inner, 1=left, 2=right, 3=full. NULL keys never
/// match. Returns (left_take_idx, right_take_idx) as i64 bytes with
/// -1 for unmatched sides.
#[pyfunction]
fn hash_join_indices<'py>(
    py: Python<'py>,
    left_keys: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>, bool, i64)>,
    right_keys: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>, bool, i64)>,
    how: i64,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    if left_keys.is_empty() || left_keys.len() != right_keys.len() {
        return Err(PyValueError::new_err("hash_join: key count mismatch"));
    }
    if !(0..=3).contains(&how) {
        return Err(PyValueError::new_err("hash_join: bad how"));
    }
    let lbufs = parse_key_bufs(&left_keys)?;
    let rbufs = parse_key_bufs(&right_keys)?;
    let l_infos: Vec<Vec<KeyInfo>> = lbufs
        .iter()
        .map(|b| arrow_infos(&b.off, &b.data, b.val.as_ref(), b.voff))
        .collect();
    let r_infos: Vec<Vec<KeyInfo>> = rbufs
        .iter()
        .map(|b| arrow_infos(&b.off, &b.data, b.val.as_ref(), b.voff))
        .collect();
    let _keep = (&lbufs, &rbufs);
    let nl = l_infos[0].len();
    let nr = r_infos[0].len();
    if l_infos.iter().any(|v| v.len() != nl) || r_infos.iter().any(|v| v.len() != nr) {
        return Err(PyValueError::new_err("hash_join: key length mismatch"));
    }
    if nl > u32::MAX as usize || nr > u32::MAX as usize {
        return Err(PyValueError::new_err("hash_join_indices: too many rows"));
    }
    let swapped = how == 2;
    let (build_infos, probe_infos, nbuild, nprobe) = if swapped {
        (&l_infos, &r_infos, nl, nr)
    } else {
        (&r_infos, &l_infos, nr, nl)
    };
    let nkeys = l_infos.len();
    let pool = get_pool();
    let threads = pool.current_num_threads().max(1);
    let nshards = threads.min(nbuild.max(1)).min(64);
    fn join_row_key(infos: &[Vec<KeyInfo>], i: usize, nkeys: usize) -> Vec<(&[u8], bool)> {
        (0..nkeys)
            .map(|k| {
                let info = &infos[k][i];
                if info.null {
                    (&[][..], true)
                } else {
                    (info.bytes(), false)
                }
            })
            .collect()
    }
    let row_hash = |infos: &Vec<Vec<KeyInfo>>, i: usize| -> u64 {
        combined_hash(&(0..nkeys).map(|k| infos[k][i]).collect::<Vec<_>>())
    };
    // Build side buckets (skip rows with any NULL key)
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nshards];
    for i in 0..nbuild {
        if (0..nkeys).any(|k| build_infos[k][i].null) {
            continue;
        }
        let h = row_hash(build_infos, i);
        buckets[(h % nshards as u64) as usize].push(i as u32);
    }
    let build_maps: Vec<
        std::collections::HashMap<Vec<(&[u8], bool)>, Vec<u32>, std::hash::BuildHasherDefault<FxHasher>>,
    > = pool.install(|| {
        buckets
            .par_iter()
            .map(|bucket| {
                let mut map: std::collections::HashMap<
                    Vec<(&[u8], bool)>,
                    Vec<u32>,
                    std::hash::BuildHasherDefault<FxHasher>,
                > = std::collections::HashMap::default();
                for &bi in bucket {
                    map.entry(join_row_key(build_infos, bi as usize, nkeys)).or_default().push(bi);
                }
                map
            })
            .collect::<Vec<_>>()
    });
    let track_matched = how == 3;
    let matched: Vec<std::sync::atomic::AtomicBool> = (0..nbuild)
        .map(|_| std::sync::atomic::AtomicBool::new(false))
        .collect();
    // Probe side in ordered chunks: (probe_idx, build_idx or -1)
    let chunks_out: Vec<Vec<(i64, i64)>> = pool.install(|| {
        (0..nprobe as u32)
            .collect::<Vec<u32>>()
            .par_chunks(8192)
            .map(|rows| {
                let mut out: Vec<(i64, i64)> = Vec::new();
                for &pi in rows {
                    let i = pi as usize;
                    if (0..nkeys).any(|k| probe_infos[k][i].null) {
                        if how != 0 {
                            out.push((i as i64, -1));
                        }
                        continue;
                    }
                    let shard = (row_hash(probe_infos, i) % nshards as u64) as usize;
                    let key = join_row_key(probe_infos, i, nkeys);
                    match build_maps[shard].get(&key) {
                        Some(matches) => {
                            for &bi in matches {
                                if track_matched {
                                    matched[bi as usize].store(true, std::sync::atomic::Ordering::Relaxed);
                                }
                                out.push((i as i64, bi as i64));
                            }
                        }
                        None => {
                            if how != 0 {
                                out.push((i as i64, -1));
                            }
                        }
                    }
                }
                out
            })
            .collect::<Vec<_>>()
    });
    let mut left_idx: Vec<i64> = Vec::new();
    let mut right_idx: Vec<i64> = Vec::new();
    for ch in &chunks_out {
        for &(p, b) in ch {
            if swapped {
                left_idx.push(b);
                right_idx.push(p);
            } else {
                left_idx.push(p);
                right_idx.push(b);
            }
        }
    }
    if how == 3 {
        // Append unmatched build (right) rows: (-1, build_idx)
        for bi in 0..nbuild {
            if !matched[bi].load(std::sync::atomic::Ordering::Relaxed) {
                left_idx.push(-1);
                right_idx.push(bi as i64);
            }
        }
    }
    Ok((
        OutBuf::I64(left_idx).to_pybytes(py),
        OutBuf::I64(right_idx).to_pybytes(py),
    ))
}
/// Count distinct non-null values of an Arrow string column.
#[pyfunction]
fn count_distinct_arrow(
    offsets_obj: Bound<'_, PyAny>,
    data_obj: Bound<'_, PyAny>,
    validity_obj: Bound<'_, PyAny>,
    has_validity: bool,
    validity_offset: i64,
) -> PyResult<i64> {
    let off_buf = PyBuffer::<i32>::get_bound(&offsets_obj)
        .map_err(|_| PyValueError::new_err("count_distinct: bad offsets"))?;
    let data_buf = PyBuffer::<u8>::get_bound(&data_obj)
        .map_err(|_| PyValueError::new_err("count_distinct: bad data"))?;
    let val_buf = if has_validity {
        Some(PyBuffer::<u8>::get_bound(&validity_obj).map_err(|_| PyValueError::new_err("count_distinct: bad validity"))?)
    } else {
        None
    };
    let infos = arrow_infos(&off_buf, &data_buf, val_buf.as_ref(), validity_offset as usize);
    let _keep = (&off_buf, &data_buf, &val_buf);
    let pool = get_pool();
    let threads = pool.current_num_threads().max(1);
    let nshards = threads.min(infos.len().max(1)).min(64);
    let counts: Vec<usize> = pool.install(|| {
        (0..nshards)
            .into_par_iter()
            .map(|shard| {
                let mut set: std::collections::HashSet<&[u8], std::hash::BuildHasherDefault<FxHasher>> =
                    std::collections::HashSet::default();
                for info in infos.iter().filter(|k| !k.null) {
                    if info.hash % nshards as u64 == shard as u64 {
                        set.insert(info.bytes());
                    }
                }
                set.len()
            })
            .collect::<Vec<_>>()
    });
    Ok(counts.iter().sum::<usize>() as i64)
}

fn like_match(text: &[u8], pat: &[u8]) -> bool {
    // ASCII fast path: byte-wise wildcard match (% = any seq, _ = any byte).
    // Non-ASCII falls back to char-wise matching.
    if text.is_ascii() && pat.is_ascii() {
        let (mut ti, mut pi) = (0usize, 0usize);
        let (mut star_p, mut star_t): (Option<usize>, usize) = (None, 0);
        while ti < text.len() {
            if pi < pat.len() && (pat[pi] == b'_' || pat[pi] == text[ti]) {
                ti += 1;
                pi += 1;
            } else if pi < pat.len() && pat[pi] == b'%' {
                star_p = Some(pi);
                star_t = ti;
                pi += 1;
            } else if let Some(sp) = star_p {
                pi = sp + 1;
                star_t += 1;
                ti = star_t;
            } else {
                return false;
            }
        }
        while pi < pat.len() && pat[pi] == b'%' {
            pi += 1;
        }
        return pi == pat.len();
    }
    let text_str = std::str::from_utf8(text).unwrap_or("");
    let pat_str = std::str::from_utf8(pat).unwrap_or("");
    let t: Vec<char> = text_str.chars().collect();
    let p: Vec<char> = pat_str.chars().collect();
    let (mut ti, mut pi) = (0usize, 0usize);
    let (mut star_p, mut star_t): (Option<usize>, usize) = (None, 0);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '_' || p[pi] == t[ti]) {
            ti += 1;
            pi += 1;
        } else if pi < p.len() && p[pi] == '%' {
            star_p = Some(pi);
            star_t = ti;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '%' {
        pi += 1;
    }
    pi == p.len()
}

/// Parallel SQL LIKE mask over an Arrow string column.
/// Pattern uses % (any sequence) and _ (any single character); no escape.
#[pyfunction]
fn filter_like_mask<'py>(
    py: Python<'py>,
    offsets_obj: Bound<'py, PyAny>,
    data_obj: Bound<'py, PyAny>,
    validity_obj: Bound<'py, PyAny>,
    has_validity: bool,
    validity_offset: i64,
    pattern: Vec<u8>,
) -> PyResult<Bound<'py, PyBytes>> {
    let off_buf = PyBuffer::<i32>::get_bound(&offsets_obj)
        .map_err(|_| PyValueError::new_err("like: bad offsets"))?;
    let data_buf = PyBuffer::<u8>::get_bound(&data_obj)
        .map_err(|_| PyValueError::new_err("like: bad data"))?;
    let val_buf = if has_validity {
        Some(PyBuffer::<u8>::get_bound(&validity_obj).map_err(|_| PyValueError::new_err("like: bad validity"))?)
    } else {
        None
    };
    let infos = arrow_infos(&off_buf, &data_buf, val_buf.as_ref(), validity_offset as usize);
    let _keep = (&off_buf, &data_buf, &val_buf);
    let mut mask = vec![0u8; infos.len()];
    get_pool().install(|| {
        mask.par_chunks_mut(8192).enumerate().for_each(|(ci, chunk)| {
            for (ri, out) in chunk.iter_mut().enumerate() {
                let info = &infos[ci * 8192 + ri];
                *out = if !info.null && like_match(info.bytes(), &pattern) { 1 } else { 0 };
            }
        });
    });
    Ok(PyBytes::new_bound(py, &mask))
}
fn replace_typed<T: KernelScalar>(slice: &[T], froms: &[f64], tos: &[f64]) -> Vec<T> {
    let mut map: std::collections::HashMap<u64, T> = std::collections::HashMap::new();
    for (f, t) in froms.iter().zip(tos.iter()) {
        map.insert(T::from_f64(*f).bits_key(), T::from_f64(*t));
    }
    par_unary(slice, |v| match map.get(&v.bits_key()) {
        Some(rep) => *rep,
        None => v,
    })
}

/// Parallel value replacement for numeric columns (exact-bit matching;
/// replacement values cast through f64 like the other kernels).
/// Returns (per-column bytes, per-column dtype tags) like parallel_columnar.
#[pyfunction]
fn parallel_replace<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    from_values: Vec<f64>,
    to_values: Vec<f64>,
) -> PyResult<(Vec<Bound<'py, PyBytes>>, Vec<String>)> {
    if from_values.is_empty() || from_values.len() != to_values.len() {
        return Err(PyValueError::new_err(
            "parallel_replace: from/to length mismatch",
        ));
    }
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let outs: Vec<OutBuf> = get_pool().install(|| {
        cols.iter()
            .map(|col| match col {
                ColSlice::F32(s) => OutBuf::F32(replace_typed(s, &from_values, &to_values)),
                ColSlice::F64(s) => OutBuf::F64(replace_typed(s, &from_values, &to_values)),
                ColSlice::I64(s) => OutBuf::I64(replace_typed(s, &from_values, &to_values)),
                ColSlice::I32(s) => OutBuf::I32(replace_typed(s, &from_values, &to_values)),
                ColSlice::U64(s) => OutBuf::U64(replace_typed(s, &from_values, &to_values)),
                ColSlice::U32(s) => OutBuf::U32(replace_typed(s, &from_values, &to_values)),
                ColSlice::I16(s) => OutBuf::I16(replace_typed(s, &from_values, &to_values)),
                ColSlice::U16(s) => OutBuf::U16(replace_typed(s, &from_values, &to_values)),
                ColSlice::I8(s) => OutBuf::I8(replace_typed(s, &from_values, &to_values)),
                ColSlice::U8(s) => OutBuf::U8(replace_typed(s, &from_values, &to_values)),
            })
            .collect::<Vec<OutBuf>>()
    });
    let tags: Vec<String> = outs.iter().map(|o| o.tag().to_string()).collect();
    let bytes: Vec<Bound<'py, PyBytes>> = outs.iter().map(|o| o.to_pybytes(py)).collect();
    Ok((bytes, tags))
}

/// Parallel exact-match string replacement over Arrow buffers.
/// NULL rows stay NULL (callers gate out None mapping keys).
/// Returns (offsets i32 bytes, data bytes, validity packed-bits bytes).
#[pyfunction]
fn replace_arrow_strings<'py>(
    py: Python<'py>,
    offsets_obj: Bound<'py, PyAny>,
    data_obj: Bound<'py, PyAny>,
    validity_obj: Bound<'py, PyAny>,
    has_validity: bool,
    validity_offset: i64,
    from_strs: Vec<String>,
    to_strs: Vec<String>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    if from_strs.len() != to_strs.len() || from_strs.is_empty() {
        return Err(PyValueError::new_err("replace_arrow_strings: length mismatch"));
    }
    let off_buf = PyBuffer::<i32>::get_bound(&offsets_obj)
        .map_err(|_| PyValueError::new_err("replace_arrow_strings: bad offsets"))?;
    let data_buf = PyBuffer::<u8>::get_bound(&data_obj)
        .map_err(|_| PyValueError::new_err("replace_arrow_strings: bad data"))?;
    let val_buf = if has_validity {
        Some(PyBuffer::<u8>::get_bound(&validity_obj).map_err(|_| PyValueError::new_err("replace_arrow_strings: bad validity"))?)
    } else {
        None
    };
    let infos = arrow_infos(&off_buf, &data_buf, val_buf.as_ref(), validity_offset as usize);
    let _keep = (&off_buf, &data_buf, &val_buf);
    let map: std::collections::HashMap<&[u8], &[u8]> = from_strs
        .iter()
        .zip(to_strs.iter())
        .map(|(f, t)| (f.as_bytes(), t.as_bytes()))
        .collect();
    let chunks: Vec<(Vec<i32>, Vec<u8>, Vec<bool>)> = infos
        .par_chunks(8192)
        .map(|chunk| {
            let mut offs: Vec<i32> = Vec::with_capacity(chunk.len() + 1);
            offs.push(0);
            let mut data: Vec<u8> = Vec::new();
            let mut valids: Vec<bool> = Vec::with_capacity(chunk.len());
            for info in chunk {
                if info.null {
                    valids.push(false);
                } else {
                    valids.push(true);
                    let b = info.bytes();
                    let chosen: &[u8] = match map.get(b) {
                        Some(rep) => rep,
                        None => b,
                    };
                    data.extend_from_slice(chosen);
                }
                offs.push(data.len() as i32);
            }
            (offs, data, valids)
        })
        .collect();
    let total_rows: usize = chunks.iter().map(|c| c.2.len()).sum();
    let mut out_offs: Vec<i32> = Vec::with_capacity(total_rows + 1);
    out_offs.push(0);
    let mut out_data: Vec<u8> = Vec::new();
    let mut out_valid = vec![0u8; total_rows.div_ceil(8)];
    let mut row_cursor = 0usize;
    for (offs, data, valids) in &chunks {
        let base = out_data.len() as i32;
        for &o in &offs[1..] {
            out_offs.push(base + o);
        }
        out_data.extend_from_slice(data);
        for &v in valids {
            if v {
                out_valid[row_cursor / 8] |= 1 << (row_cursor % 8);
            }
            row_cursor += 1;
        }
    }
    Ok((
        OutBuf::I32(out_offs).to_pybytes(py),
        PyBytes::new_bound(py, &out_data),
        PyBytes::new_bound(py, &out_valid),
    ))
}
fn slice_bits_key(col: &ColSlice<'_>, i: usize) -> u64 {
    // Normalized bits for join keys: -0.0 and 0.0 collapse (SQL equality).
    match col {
        ColSlice::F32(s) => {
            let f = s[i] as f64;
            if f == 0.0 { 0 } else { f.to_bits() }
        }
        ColSlice::F64(s) => {
            let f = s[i];
            if f == 0.0 { 0 } else { f.to_bits() }
        }
        ColSlice::I64(s) => s[i].bits_key(),
        ColSlice::I32(s) => s[i].bits_key(),
        ColSlice::U64(s) => s[i].bits_key(),
        ColSlice::U32(s) => s[i].bits_key(),
        ColSlice::I16(s) => s[i].bits_key(),
        ColSlice::U16(s) => s[i].bits_key(),
        ColSlice::I8(s) => s[i].bits_key(),
        ColSlice::U8(s) => s[i].bits_key(),
    }
}

fn slice_is_null(col: &ColSlice<'_>, i: usize) -> bool {
    match col {
        ColSlice::F32(s) => s[i].is_nan(),
        ColSlice::F64(s) => s[i].is_nan(),
        _ => false,
    }
}

/// Hash equi-join over numeric key columns (typed NumPy views).
/// how: 0=inner, 1=left, 2=right, 3=full. NaN keys never match.
/// Returns (left_take_idx, right_take_idx) as i64 bytes, -1 = unmatched.
#[pyfunction]
fn hash_join_numeric<'py>(
    py: Python<'py>,
    left_keys: Vec<Bound<'py, PyAny>>,
    right_keys: Vec<Bound<'py, PyAny>>,
    how: i64,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    if left_keys.is_empty() || left_keys.len() != right_keys.len() || !(0..=3).contains(&how) {
        return Err(PyValueError::new_err("hash_join_numeric: bad arguments"));
    }
    let lbufs: Vec<ColBuf> = left_keys.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let rbufs: Vec<ColBuf> = right_keys.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let lslices: Vec<ColSlice<'_>> = lbufs.iter().map(col_slice).collect();
    let rslices: Vec<ColSlice<'_>> = rbufs.iter().map(col_slice).collect();
    let nl = lslices[0].len();
    let nr = rslices[0].len();
    if lslices.iter().any(|s| s.len() != nl) || rslices.iter().any(|s| s.len() != nr) {
        return Err(PyValueError::new_err("hash_join_numeric: length mismatch"));
    }
    if nl > u32::MAX as usize || nr > u32::MAX as usize {
        return Err(PyValueError::new_err("hash_join_numeric: too many rows"));
    }
    let nkeys = lslices.len();
    let swapped = how == 2;
    let (build_slices, probe_slices, nbuild, nprobe) = if swapped {
        (&lslices, &rslices, nl, nr)
    } else {
        (&rslices, &lslices, nr, nl)
    };
    let row_bits = |slices: &[ColSlice<'_>], i: usize| -> Vec<u64> {
        (0..nkeys).map(|k| slice_bits_key(&slices[k], i)).collect()
    };
    let row_null = |slices: &[ColSlice<'_>], i: usize| -> bool {
        (0..nkeys).any(|k| slice_is_null(&slices[k], i))
    };
    let row_hash = |slices: &[ColSlice<'_>], i: usize| -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for k in 0..nkeys {
            h ^= slice_bits_key(&slices[k], i).rotate_left(17 * (k as u32 + 1));
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    };
    let pool = get_pool();
    let threads = pool.current_num_threads().max(1);
    let nshards = threads.min(nbuild.max(1)).min(64);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nshards];
    for i in 0..nbuild {
        if row_null(build_slices, i) {
            continue;
        }
        buckets[(row_hash(build_slices, i) % nshards as u64) as usize].push(i as u32);
    }
    let build_maps: Vec<
        std::collections::HashMap<Vec<u64>, Vec<u32>, std::hash::BuildHasherDefault<FxHasher>>,
    > = pool.install(|| {
        buckets
            .par_iter()
            .map(|bucket| {
                let mut map: std::collections::HashMap<
                    Vec<u64>,
                    Vec<u32>,
                    std::hash::BuildHasherDefault<FxHasher>,
                > = std::collections::HashMap::default();
                for &bi in bucket {
                    map.entry(row_bits(build_slices, bi as usize)).or_default().push(bi);
                }
                map
            })
            .collect::<Vec<_>>()
    });
    let track_matched = how == 3;
    let matched: Vec<std::sync::atomic::AtomicBool> = (0..nbuild)
        .map(|_| std::sync::atomic::AtomicBool::new(false))
        .collect();
    let chunks_out: Vec<Vec<(i64, i64)>> = pool.install(|| {
        (0..nprobe as u32)
            .collect::<Vec<u32>>()
            .par_chunks(8192)
            .map(|rows| {
                let mut out: Vec<(i64, i64)> = Vec::new();
                for &pi in rows {
                    let i = pi as usize;
                    if row_null(probe_slices, i) {
                        if how != 0 {
                            out.push((i as i64, -1));
                        }
                        continue;
                    }
                    let shard = (row_hash(probe_slices, i) % nshards as u64) as usize;
                    let key = row_bits(probe_slices, i);
                    match build_maps[shard].get(&key) {
                        Some(matches) => {
                            for &bi in matches {
                                if track_matched {
                                    matched[bi as usize]
                                        .store(true, std::sync::atomic::Ordering::Relaxed);
                                }
                                out.push((i as i64, bi as i64));
                            }
                        }
                        None => {
                            if how != 0 {
                                out.push((i as i64, -1));
                            }
                        }
                    }
                }
                out
            })
            .collect::<Vec<_>>()
    });
    let mut left_idx: Vec<i64> = Vec::new();
    let mut right_idx: Vec<i64> = Vec::new();
    for ch in &chunks_out {
        for &(p, b) in ch {
            if swapped {
                left_idx.push(b);
                right_idx.push(p);
            } else {
                left_idx.push(p);
                right_idx.push(b);
            }
        }
    }
    if how == 3 {
        for bi in 0..nbuild {
            if !matched[bi].load(std::sync::atomic::Ordering::Relaxed) {
                left_idx.push(-1);
                right_idx.push(bi as i64);
            }
        }
    }
    Ok((
        OutBuf::I64(left_idx).to_pybytes(py),
        OutBuf::I64(right_idx).to_pybytes(py),
    ))
}
#[derive(PartialEq, Eq, Hash)]
enum JoinKeyPart<'a> {
    S(&'a [u8], bool),
    N(u64),
}

enum PosInfo<'a> {
    Str(Vec<KeyInfo>),
    Num(Vec<ColSlice<'a>>),
}

fn pos_is_null(pos: &PosInfo<'_>, i: usize) -> bool {
    match pos {
        PosInfo::Str(infos) => infos[i].null,
        PosInfo::Num(slices) => slice_is_null(&slices[0], i),
    }
}

fn pos_part<'a>(pos: &'a PosInfo<'a>, i: usize) -> JoinKeyPart<'a> {
    match pos {
        PosInfo::Str(infos) => {
            if infos[i].null {
                JoinKeyPart::S(&[], true)
            } else {
                JoinKeyPart::S(infos[i].bytes(), false)
            }
        }
        PosInfo::Num(slices) => JoinKeyPart::N(slice_bits_key(&slices[0], i)),
    }
}

fn pos_hash(pos: &PosInfo<'_>, i: usize) -> u64 {
    match pos {
        PosInfo::Str(infos) => {
            let mut h = infos[i].hash;
            if infos[i].null {
                h ^= 0x9e37_79b9_7f4a_7c15;
            }
            h
        }
        PosInfo::Num(slices) => slice_bits_key(&slices[0], i),
    }
}

/// Hash equi-join over mixed key types (string-arrow and numeric key
/// columns in any combination). how: 0=inner 1=left 2=right 3=full.
/// Returns (left_take_idx, right_take_idx) i64 bytes, -1 = unmatched.
fn mk_pos_infos<'a>(str_bufs: &'a [KeyBufs], num_bufs: &'a [ColBuf], modes: &[i64]) -> Vec<PosInfo<'a>> {
    let mut si = str_bufs.iter();
    let mut ni = num_bufs.iter();
    modes.iter().map(|&m| {
        if m == 0 {
            let b = si.next().unwrap();
            PosInfo::Str(arrow_infos(&b.off, &b.data, b.val.as_ref(), b.voff))
        } else {
            let b = ni.next().unwrap();
            PosInfo::Num(vec![col_slice(b)])
        }
    }).collect()
}

fn mixed_row_key<'a>(infos: &'a [PosInfo<'a>], i: usize, nkeys: usize) -> Vec<JoinKeyPart<'a>> {
    (0..nkeys).map(|k| pos_part(&infos[k], i)).collect()
}

#[pyfunction]
fn hash_join_mixed<'py>(
    py: Python<'py>,
    left_str: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>, bool, i64)>,
    left_num: Vec<Bound<'py, PyAny>>,
    right_str: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>, bool, i64)>,
    right_num: Vec<Bound<'py, PyAny>>,
    modes: Vec<i64>,
    how: i64,
    ord_outer: bool,
    ord_limit: i64,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let nkeys = modes.len();
    let nstr = modes.iter().filter(|&&m| m == 0).count();
    let nnum = modes.iter().filter(|&&m| m == 1).count();
    if nkeys == 0
        || nstr + nnum != nkeys
        || left_str.len() != nstr
        || right_str.len() != nstr
        || left_num.len() != nnum
        || right_num.len() != nnum
        || !(0..=3).contains(&how)
    {
        return Err(PyValueError::new_err("hash_join_mixed: bad arguments"));
    }
    let lstr_bufs = parse_key_bufs(&left_str)?;
    let rstr_bufs = parse_key_bufs(&right_str)?;
    let lnum_bufs: Vec<ColBuf> = left_num.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let rnum_bufs: Vec<ColBuf> = right_num.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let l_infos = mk_pos_infos(&lstr_bufs, &lnum_bufs, &modes);
    let r_infos = mk_pos_infos(&rstr_bufs, &rnum_bufs, &modes);
    let _keep = (&lstr_bufs, &rstr_bufs, &lnum_bufs, &rnum_bufs);
    let nl = match &l_infos[0] {
        PosInfo::Str(v) => v.len(),
        PosInfo::Num(s) => s[0].len(),
    };
    let nr = match &r_infos[0] {
        PosInfo::Str(v) => v.len(),
        PosInfo::Num(s) => s[0].len(),
    };
    if nl > u32::MAX as usize || nr > u32::MAX as usize {
        return Err(PyValueError::new_err("hash_join_mixed: too many rows"));
    }
    let swapped = how == 2;
    let (build_infos, probe_infos, nbuild, nprobe) = if swapped {
        (&l_infos, &r_infos, nl, nr)
    } else {
        (&r_infos, &l_infos, nr, nl)
    };
    let row_hash = |infos: &Vec<PosInfo<'_>>, i: usize| -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for k in 0..nkeys {
            h ^= pos_hash(&infos[k], i).rotate_left(17 * (k as u32 + 1));
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    };
    let row_null = |infos: &Vec<PosInfo<'_>>, i: usize| -> bool {
        (0..nkeys).any(|k| pos_is_null(&infos[k], i))
    };
    let pool = get_pool();
    let threads = pool.current_num_threads().max(1);
    let nshards = threads.min(nbuild.max(1)).min(64);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nshards];
    for i in 0..nbuild {
        if row_null(build_infos, i) {
            continue;
        }
        buckets[(row_hash(build_infos, i) % nshards as u64) as usize].push(i as u32);
    }
    // Single-key joins use borrowed JoinKeyPart keys directly
    // (Copy, no per-row Vec allocation); multi-key keeps Vec keys.
    let single_key = nkeys == 1;
    let build_mapsv: Vec<
        std::collections::HashMap<Vec<JoinKeyPart<'_>>, Vec<u32>, std::hash::BuildHasherDefault<FxHasher>>,
    > = if single_key {
        Vec::new()
    } else {
        pool.install(|| {
            buckets
                .par_iter()
                .map(|bucket| {
                    let mut map: std::collections::HashMap<
                        Vec<JoinKeyPart<'_>>,
                        Vec<u32>,
                        std::hash::BuildHasherDefault<FxHasher>,
                    > = std::collections::HashMap::default();
                    for &bi in bucket {
                        map.entry(mixed_row_key(build_infos, bi as usize, nkeys)).or_default().push(bi);
                    }
                    map
                })
                .collect::<Vec<_>>()
        })
    };
    let build_maps1: Vec<
        std::collections::HashMap<JoinKeyPart<'_>, Vec<u32>, std::hash::BuildHasherDefault<FxHasher>>,
    > = if !single_key {
        Vec::new()
    } else {
        pool.install(|| {
            buckets
                .par_iter()
                .map(|bucket| {
                    let mut map: std::collections::HashMap<
                        JoinKeyPart<'_>,
                        Vec<u32>,
                        std::hash::BuildHasherDefault<FxHasher>,
                    > = std::collections::HashMap::default();
                    for &bi in bucket {
                        map.entry(pos_part(&build_infos[0], bi as usize)).or_default().push(bi);
                    }
                    map
                })
                .collect::<Vec<_>>()
        })
    };
    // Distinct-key groups (for outer ordering): gid per build row
    // plus a representative build row per group.
    let mut build_gid: Vec<i64> = vec![-1; nbuild];
    let mut group_reps: Vec<usize> = Vec::new();
    if ord_outer {
        // Parallel gid assignment: per-shard prefix bases, then
        // disjoint fills of group_reps segments and build_gid.
        let shard_counts: Vec<usize> = if single_key {
            build_maps1.iter().map(|m| m.len()).collect()
        } else {
            build_mapsv.iter().map(|m| m.len()).collect()
        };
        let mut shard_bases: Vec<usize> = Vec::with_capacity(shard_counts.len());
        let mut acc_g = 0usize;
        for c in &shard_counts {
            shard_bases.push(acc_g);
            acc_g += *c;
        }
        group_reps = vec![0usize; acc_g];
        let bg_ptr = build_gid.as_mut_ptr() as usize;
        let gr_ptr = group_reps.as_mut_ptr() as usize;
        if single_key {
            pool.install(|| {
                build_maps1
                    .par_iter()
                    .zip(shard_bases.par_iter())
                    .for_each(|(shard, &base)| {
                        for (local, rows) in shard.values().enumerate() {
                            let gid = (base + local) as i64;
                            unsafe {
                                *(gr_ptr as *mut usize).add(base + local) = rows[0] as usize;
                                for &bi in rows {
                                    *(bg_ptr as *mut i64).add(bi as usize) = gid;
                                }
                            }
                        }
                    });
            });
        } else {
            pool.install(|| {
                build_mapsv
                    .par_iter()
                    .zip(shard_bases.par_iter())
                    .for_each(|(shard, &base)| {
                        for (local, rows) in shard.values().enumerate() {
                            let gid = (base + local) as i64;
                            unsafe {
                                *(gr_ptr as *mut usize).add(base + local) = rows[0] as usize;
                                for &bi in rows {
                                    *(bg_ptr as *mut i64).add(bi as usize) = gid;
                                }
                            }
                        }
                    });
            });
        }
    }
    let track_matched = how == 3;
    let matched: Vec<std::sync::atomic::AtomicBool> = (0..nbuild)
        .map(|_| std::sync::atomic::AtomicBool::new(false))
        .collect();
    let mut matched_probe: Vec<u8> = if ord_outer { vec![0u8; nprobe] } else { Vec::new() };
    let matched_probe_ptr = matched_probe.as_mut_ptr() as usize;
    let chunks_out: Vec<(Vec<(i64, i64, i64)>, Vec<u64>)> = pool.install(|| {
        (0..nprobe as u32)
            .collect::<Vec<u32>>()
            .par_chunks(8192)
            .map(|rows| {
                let mut out: Vec<(i64, i64, i64)> = Vec::new();
                let mut hashes: Vec<u64> = Vec::with_capacity(rows.len());
                for &pi in rows {
                    let i = pi as usize;
                    if row_null(probe_infos, i) {
                        hashes.push(0);
                        if how != 0 {
                            out.push((i as i64, -1, -2));
                        }
                        continue;
                    }
                    let h = row_hash(probe_infos, i);
                    hashes.push(h);
                    let shard = (h % nshards as u64) as usize;
                    let found: Option<&Vec<u32>> = if single_key {
                        let k1 = pos_part(&probe_infos[0], i);
                        build_maps1[shard].get(&k1)
                    } else {
                        let key = mixed_row_key(probe_infos, i, nkeys);
                        build_mapsv[shard].get(&key)
                    };
                    match found {
                        Some(matches) => {
                            for &bi in matches {
                                if ord_outer {
                                    unsafe { *(matched_probe_ptr as *mut u8).add(i) = 1; }
                                }
                                if track_matched {
                                    matched[bi as usize]
                                        .store(true, std::sync::atomic::Ordering::Relaxed);
                                }
                                out.push((i as i64, bi as i64, if ord_outer { build_gid[bi as usize] } else { 0 }));
                            }
                        }
                        None => {
                            if how != 0 {
                                out.push((i as i64, -1, -1));
                            }
                        }
                    }
                }
                (out, hashes)
            })
            .collect::<Vec<_>>()
    });
    let matched_pairs_len: usize = chunks_out.iter().map(|c| c.0.len()).sum();
    let mut pairs: Vec<(i64, i64, i64)> = vec![(0, 0, 0); matched_pairs_len];
    {
        let mut offs: Vec<usize> = Vec::with_capacity(chunks_out.len());
        let mut acc_o = 0usize;
        for ch in &chunks_out {
            offs.push(acc_o);
            acc_o += ch.0.len();
        }
        let pairs_ptr = pairs.as_mut_ptr() as usize;
        pool.install(|| {
            chunks_out
                .par_iter()
                .zip(offs.par_iter())
                .for_each(|((ch, _hashes), &off)| {
                    for (k, &(pp, bb, g)) in ch.iter().enumerate() {
                        let v = if swapped { (bb, pp, g) } else { (pp, bb, g) };
                        unsafe { *(pairs_ptr as *mut (i64, i64, i64)).add(off + k) = v; }
                    }
                });
        });
    }
    if how == 3 {
        for bi in 0..nbuild {
            if !matched[bi].load(std::sync::atomic::Ordering::Relaxed) {
                let g = if ord_outer { build_gid[bi] } else { 0 };
                pairs.push((-1, bi as i64, g));
            }
        }
    }
    if ord_outer && how == 3 && ord_limit > 0 && pairs.len() as i64 > ord_limit {
        return Err(PyValueError::new_err("hash_join_mixed: outer result too large"));
    }
    if ord_outer && how == 3 {
        // Reorder pairs by coalesced join keys (pandas outer-merge
        // order): rank distinct keys (build groups, probe-only
        // groups, null group last) with a typed comparator, then
        // counting-sort pairs by rank (stable within groups).
        let mut reps: Vec<(u8, usize)> = group_reps.iter().map(|&r| (0u8, r)).collect();
        let mut probe_gid: Vec<i64> = vec![-1; nprobe];
        if nprobe > 0 {
            // Parallel sharded distinct-key collection for
            // probe-only groups (hash sharding keeps keys disjoint).
            let mut pbuckets: Vec<Vec<u32>> = vec![Vec::new(); nshards];
            {
                // Parallel unmatched scan per probe chunk (hashes
                // cached from the probe pass), serial partition.
                let chunk_unmatched: Vec<Vec<(u32, u64)>> = pool.install(|| {
                    chunks_out
                        .par_iter()
                        .enumerate()
                        .map(|(ci, (_pairs_c, hashes_c))| {
                            let start = ci * 8192;
                            let mut outv: Vec<(u32, u64)> = Vec::new();
                            for (k, &h) in hashes_c.iter().enumerate() {
                                let i = start + k;
                                if matched_probe[i] == 0 && !row_null(probe_infos, i) {
                                    outv.push((i as u32, h));
                                }
                            }
                            outv
                        })
                        .collect::<Vec<_>>()
                });
                for chunk in &chunk_unmatched {
                    for &(row, h) in chunk {
                        pbuckets[(h % nshards as u64) as usize].push(row);
                    }
                }
            }
            let assigns: Vec<Vec<(usize, i64)>> = if single_key {
                let mut shard_maps1: Vec<
                    std::collections::HashMap<JoinKeyPart<'_>, (i64, usize), std::hash::BuildHasherDefault<FxHasher>>,
                > = pool.install(|| {
                    pbuckets
                        .par_iter()
                        .map(|bucket| {
                            let mut m: std::collections::HashMap<
                                JoinKeyPart<'_>,
                                (i64, usize),
                                std::hash::BuildHasherDefault<FxHasher>,
                            > = std::collections::HashMap::default();
                            for &bi in bucket {
                                m.entry(pos_part(&probe_infos[0], bi as usize))
                                    .or_insert((-1i64, bi as usize));
                            }
                            m
                        })
                        .collect::<Vec<_>>()
                });
                for m in shard_maps1.iter_mut() {
                    for v in m.values_mut() {
                        let g = reps.len() as i64;
                        reps.push((1u8, v.1));
                        v.0 = g;
                    }
                }
                pool.install(|| {
                    pbuckets
                        .par_iter()
                        .zip(shard_maps1.par_iter())
                        .map(|(bucket, m)| {
                            let mut out: Vec<(usize, i64)> = Vec::with_capacity(bucket.len());
                            for &bi in bucket {
                                let key = pos_part(&probe_infos[0], bi as usize);
                                out.push((bi as usize, m[&key].0));
                            }
                            out
                        })
                        .collect::<Vec<_>>()
                })
            } else {
                let mut shard_maps: Vec<
                    std::collections::HashMap<Vec<JoinKeyPart<'_>>, (i64, usize), std::hash::BuildHasherDefault<FxHasher>>,
                > = pool.install(|| {
                    pbuckets
                        .par_iter()
                        .map(|bucket| {
                            let mut m: std::collections::HashMap<
                                Vec<JoinKeyPart<'_>>,
                                (i64, usize),
                                std::hash::BuildHasherDefault<FxHasher>,
                            > = std::collections::HashMap::default();
                            for &bi in bucket {
                                let key = mixed_row_key(probe_infos, bi as usize, nkeys);
                                m.entry(key).or_insert((-1i64, bi as usize));
                            }
                            m
                        })
                        .collect::<Vec<_>>()
                });
                for m in shard_maps.iter_mut() {
                    for v in m.values_mut() {
                        let g = reps.len() as i64;
                        reps.push((1u8, v.1));
                        v.0 = g;
                    }
                }
                pool.install(|| {
                    pbuckets
                        .par_iter()
                        .zip(shard_maps.par_iter())
                        .map(|(bucket, m)| {
                            let mut out: Vec<(usize, i64)> = Vec::with_capacity(bucket.len());
                            for &bi in bucket {
                                let key = mixed_row_key(probe_infos, bi as usize, nkeys);
                                out.push((bi as usize, m[&key].0));
                            }
                            out
                        })
                        .collect::<Vec<_>>()
                })
            };
            for shard_assigns in &assigns {
                for &(row, g) in shard_assigns {
                    probe_gid[row] = g;
                }
            }
        }
        let null_gid = reps.len() as i64;
        reps.push((2u8, 0usize));
        for pr in pairs.iter_mut() {
            if pr.2 == -1 {
                pr.2 = probe_gid[pr.0 as usize];
            } else if pr.2 == -2 {
                pr.2 = null_gid;
            }
        }
        fn cmp_num(a: &ColSlice<'_>, i: usize, b: &ColSlice<'_>, j: usize) -> std::cmp::Ordering {
            fn as_i128(c: &ColSlice<'_>, i: usize) -> Option<i128> {
                match c {
                    ColSlice::I64(v) => Some(v[i] as i128),
                    ColSlice::U64(v) => Some(v[i] as i128),
                    ColSlice::I32(v) => Some(v[i] as i128),
                    ColSlice::U32(v) => Some(v[i] as i128),
                    ColSlice::I16(v) => Some(v[i] as i128),
                    ColSlice::U16(v) => Some(v[i] as i128),
                    ColSlice::I8(v) => Some(v[i] as i128),
                    ColSlice::U8(v) => Some(v[i] as i128),
                    _ => None,
                }
            }
            if let (Some(x), Some(y)) = (as_i128(a, i), as_i128(b, j)) {
                return x.cmp(&y);
            }
            a.get_f64(i).total_cmp(&b.get_f64(j))
        }
        let n_nonnull = reps.len() - 1;
        let mut gids: Vec<usize> = (0..n_nonnull).collect();
        if nkeys == 1 {
            // Fast paths: extract sort keys once, then sort indices
            // by plain scalar compares.
            let mut done = false;
            match (&build_infos[0], &probe_infos[0]) {
                (PosInfo::Num(bs), PosInfo::Num(ps)) => {
                    let bcol = &bs[0];
                    let pcol = &ps[0];
                    let key_of = |g: usize| -> (bool, i128, f64) {
                        let (side, row) = reps[g];
                        let c = if side == 0 { bcol } else { pcol };
                        match c {
                            ColSlice::I64(v) => (true, v[row] as i128, 0.0),
                            ColSlice::U64(v) => (true, v[row] as i128, 0.0),
                            ColSlice::I32(v) => (true, v[row] as i128, 0.0),
                            ColSlice::U32(v) => (true, v[row] as i128, 0.0),
                            ColSlice::I16(v) => (true, v[row] as i128, 0.0),
                            ColSlice::U16(v) => (true, v[row] as i128, 0.0),
                            ColSlice::I8(v) => (true, v[row] as i128, 0.0),
                            ColSlice::U8(v) => (true, v[row] as i128, 0.0),
                            _ => (false, 0, c.get_f64(row)),
                        }
                    };
                    let keys: Vec<(bool, i128, f64)> = (0..n_nonnull).map(key_of).collect();
                    let all_int = keys.iter().all(|k| k.0);
                    if all_int {
                        pool.install(|| gids.par_sort_unstable_by_key(|&g| keys[g].1));
                    } else {
                        pool.install(|| {
                            gids.par_sort_unstable_by(|&ga, &gb| keys[ga].2.total_cmp(&keys[gb].2))
                        });
                    }
                    done = true;
                }
                (PosInfo::Str(binfos), PosInfo::Str(pinfos)) => {
                    pool.install(|| gids.par_sort_unstable_by(|&ga, &gb| {
                        let (sa, ra) = reps[ga];
                        let (sb, rb) = reps[gb];
                        let ba: &[u8] = if sa == 0 { binfos[ra].bytes() } else { pinfos[ra].bytes() };
                        let bb: &[u8] = if sb == 0 { binfos[rb].bytes() } else { pinfos[rb].bytes() };
                        ba.cmp(bb)
                    }));
                    done = true;
                }
                _ => {}
            }
            if !done {
                pool.install(|| gids.par_sort_unstable_by(|&ga, &gb| {
                    use std::cmp::Ordering::*;
                    let (sa, ra) = reps[ga];
                    let (sb, rb) = reps[gb];
                    let infos_a: &Vec<PosInfo<'_>> = if sa == 0 { build_infos } else { probe_infos };
                    let infos_b: &Vec<PosInfo<'_>> = if sb == 0 { build_infos } else { probe_infos };
                    match (&infos_a[0], &infos_b[0]) {
                        (PosInfo::Str(x), PosInfo::Str(y)) => x[ra].bytes().cmp(y[rb].bytes()),
                        (PosInfo::Num(x), PosInfo::Num(y)) => cmp_num(&x[0], ra, &y[0], rb),
                        _ => Equal,
                    }
                }));
            }
        } else {
            pool.install(|| gids.par_sort_unstable_by(|&ga, &gb| {
                use std::cmp::Ordering::*;
                let (sa, ra) = reps[ga];
                let (sb, rb) = reps[gb];
                let infos_a: &Vec<PosInfo<'_>> = if sa == 0 { build_infos } else { probe_infos };
                let infos_b: &Vec<PosInfo<'_>> = if sb == 0 { build_infos } else { probe_infos };
                for k in 0..nkeys {
                    let ord = match (&infos_a[k], &infos_b[k]) {
                        (PosInfo::Str(x), PosInfo::Str(y)) => match (x[ra].null, y[rb].null) {
                            (true, true) => Equal,
                            (true, false) => Greater,
                            (false, true) => Less,
                            (false, false) => x[ra].bytes().cmp(y[rb].bytes()),
                        },
                        (PosInfo::Num(x), PosInfo::Num(y)) => cmp_num(&x[0], ra, &y[0], rb),
                        _ => Equal,
                    };
                    if ord != Equal {
                        return ord;
                    }
                }
                Equal
            }));
        }
        gids.push(null_gid as usize);
        let mut rank: Vec<i64> = vec![0; reps.len()];
        for (r, &g) in gids.iter().enumerate() {
            rank[g] = r as i64;
        }
        let d = reps.len();
        let p_len = pairs.len();
        if p_len > 0 {
            // Parallel counting sort: per-chunk rank counts, serial
            // prefix over (chunk, rank) starts, parallel scatter.
            let mut sorted_pairs: Vec<(i64, i64, i64)> = vec![(0, 0, 0); p_len];
            if d > 262_144 {
                // Serial counting sort: O(d) auxiliary memory. The
                // parallel per-chunk count/start tables would use
                // nchunks x d entries, which explodes when the
                // distinct-key count is large.
                let mut cursor: Vec<usize> = vec![0; d];
                for pr in &pairs {
                    cursor[rank[pr.2 as usize] as usize] += 1;
                }
                let mut acc_c = 0usize;
                for c in cursor.iter_mut() {
                    let t = *c;
                    *c = acc_c;
                    acc_c += t;
                }
                let sp_ptr = sorted_pairs.as_mut_ptr() as usize;
                for &pr in &pairs {
                    let r = rank[pr.2 as usize] as usize;
                    unsafe {
                        *(sp_ptr as *mut (i64, i64, i64)).add(cursor[r]) = pr;
                    }
                    cursor[r] += 1;
                }
            } else {
                let nch: usize = if p_len < 65536 {
                    1
                } else {
                    pool.current_num_threads().max(1) * 2
                };
                let chunk_len = p_len.div_ceil(nch);
                let nch = p_len.div_ceil(chunk_len);
                let mut counts: Vec<Vec<usize>> = vec![vec![0usize; d]; nch];
                pool.install(|| {
                    counts
                        .par_iter_mut()
                        .zip(pairs.par_chunks(chunk_len))
                        .for_each(|(cnt, chunk)| {
                            for pr in chunk {
                                cnt[rank[pr.2 as usize] as usize] += 1;
                            }
                        });
                });
                let mut rank_off: Vec<usize> = vec![0; d];
                {
                    // Row-major accumulation (counts rows are chunk-major;
                    // column-major reads thrash cache).
                    let mut tot: Vec<usize> = vec![0; d];
                    for c in 0..nch {
                        for r in 0..d {
                            tot[r] += counts[c][r];
                        }
                    }
                    let mut acc_r = 0usize;
                    for r in 0..d {
                        rank_off[r] = acc_r;
                        acc_r += tot[r];
                    }
                }
                let mut starts: Vec<Vec<usize>> = vec![vec![0usize; d]; nch];
                {
                    let row_ptrs: Vec<usize> = starts.iter().map(|r| r.as_ptr() as usize).collect();
                    pool.install(|| {
                        (0..d).into_par_iter().for_each(|r| {
                            let mut acc_s = rank_off[r];
                            for c in 0..nch {
                                unsafe { *(row_ptrs[c] as *mut usize).add(r) = acc_s; }
                                acc_s += counts[c][r];
                            }
                        });
                    });
                }
                let sp_ptr = sorted_pairs.as_mut_ptr() as usize;
                pool.install(|| {
                    starts
                        .par_iter_mut()
                        .zip(pairs.par_chunks(chunk_len))
                        .for_each(|(cursor, chunk)| {
                            for &pr in chunk {
                                let r = rank[pr.2 as usize] as usize;
                                unsafe {
                                    *(sp_ptr as *mut (i64, i64, i64)).add(cursor[r]) = pr;
                                }
                                cursor[r] += 1;
                            }
                        });
                });
            }
            pairs = sorted_pairs;
        }
    }
    let mut left_idx: Vec<i64> = Vec::with_capacity(pairs.len());
    let mut right_idx: Vec<i64> = Vec::with_capacity(pairs.len());
    for &(l, r, _g) in &pairs {
        left_idx.push(l);
        right_idx.push(r);
    }
    Ok((
        OutBuf::I64(left_idx).to_pybytes(py),
        OutBuf::I64(right_idx).to_pybytes(py),
    ))
}

fn rolling_typed<T: KernelScalar>(
    slice: &[T],
    window: usize,
    min_periods: usize,
    mean: bool,
) -> Vec<f64> {
    let n = slice.len();
    let mut filled: Vec<f64> = Vec::with_capacity(n);
    let mut valid: Vec<f64> = Vec::with_capacity(n);
    for v in slice {
        let f = v.to_f64();
        if f.is_nan() {
            filled.push(0.0);
            valid.push(0.0);
        } else {
            filled.push(f);
            valid.push(1.0);
        }
    }
    let psum = col_scan::<f64>(&filled, 0);
    let pcnt = col_scan::<f64>(&valid, 0);
    let mut out = vec![f64::NAN; n];
    out.par_chunks_mut(8192).enumerate().for_each(|(ci, chunk)| {
        let r0 = ci * 8192;
        for (ri, o) in chunk.iter_mut().enumerate() {
            let i = r0 + ri;
            let lo = i + 1 - window.min(i + 1);
            let s = psum[i] - if lo > 0 { psum[lo - 1] } else { 0.0 };
            let c = pcnt[i] - if lo > 0 { pcnt[lo - 1] } else { 0.0 };
            if c >= min_periods as f64 {
                *o = if mean { s / c } else { s };
            }
        }
    });
    out
}

/// Parallel rolling sum/mean (pandas semantics: NaN-skipping,
/// min_periods on non-NaN count, float64 output) via prefix scans.
#[pyfunction]
fn parallel_rolling<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    window: i64,
    min_periods: i64,
    mean: bool,
) -> PyResult<(Vec<Bound<'py, PyBytes>>, Vec<String>)> {
    if window < 1 || min_periods < 1 {
        return Err(PyValueError::new_err("parallel_rolling: bad window/min_periods"));
    }
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let outs: Vec<OutBuf> = get_pool().install(|| {
        cols.iter()
            .map(|col| {
                let v: Vec<f64> = match col {
                    ColSlice::F32(s) => rolling_typed(s, window as usize, min_periods as usize, mean),
                    ColSlice::F64(s) => rolling_typed(s, window as usize, min_periods as usize, mean),
                    ColSlice::I64(s) => rolling_typed(s, window as usize, min_periods as usize, mean),
                    ColSlice::I32(s) => rolling_typed(s, window as usize, min_periods as usize, mean),
                    ColSlice::U64(s) => rolling_typed(s, window as usize, min_periods as usize, mean),
                    ColSlice::U32(s) => rolling_typed(s, window as usize, min_periods as usize, mean),
                    ColSlice::I16(s) => rolling_typed(s, window as usize, min_periods as usize, mean),
                    ColSlice::U16(s) => rolling_typed(s, window as usize, min_periods as usize, mean),
                    ColSlice::I8(s) => rolling_typed(s, window as usize, min_periods as usize, mean),
                    ColSlice::U8(s) => rolling_typed(s, window as usize, min_periods as usize, mean),
                };
                OutBuf::F64(v)
            })
            .collect::<Vec<OutBuf>>()
    });
    let tags: Vec<String> = outs.iter().map(|o| o.tag().to_string()).collect();
    let bytes: Vec<Bound<'py, PyBytes>> = outs.iter().map(|o| o.to_pybytes(py)).collect();
    Ok((bytes, tags))
}
fn shift_typed<T: KernelScalar>(slice: &[T], periods: i64, fill: Option<f64>) -> Vec<T> {
    let n = slice.len();
    let mut out = alloc_zeroed::<T>(n);
    let fillv = fill.map(T::from_f64).unwrap_or_else(|| T::from_f64(f64::NAN));
    if periods >= 0 {
        let p = periods as usize;
        for i in 0..n {
            out[i] = if i >= p { slice[i - p] } else { fillv };
        }
    } else {
        let p = (-periods) as usize;
        for i in 0..n {
            out[i] = if i + p < n { slice[i + p] } else { fillv };
        }
    }
    out
}

fn shift_int_to_f64<T: KernelScalar>(slice: &[T], periods: i64, fill: Option<f64>) -> Vec<f64> {
    let n = slice.len();
    let mut out = vec![f64::NAN; n];
    let fv = fill.unwrap_or(f64::NAN);
    if periods >= 0 {
        let p = periods as usize;
        for i in 0..n {
            out[i] = if i >= p { slice[i - p].to_f64() } else { fv };
        }
    } else {
        let p = (-periods) as usize;
        for i in 0..n {
            out[i] = if i + p < n { slice[i + p].to_f64() } else { fv };
        }
    }
    out
}

fn pct_typed<T: KernelScalar>(slice: &[T], periods: usize) -> Vec<T> {
    let n = slice.len();
    let mut out = alloc_zeroed::<T>(n);
    for i in 0..n {
        out[i] = if i >= periods {
            let cur = slice[i].to_f64();
            let prev = slice[i - periods].to_f64();
            T::from_f64((cur - prev) / prev)
        } else {
            T::from_f64(f64::NAN)
        };
    }
    out
}

fn pct_int_to_f64<T: KernelScalar>(slice: &[T], periods: usize) -> Vec<f64> {
    let n = slice.len();
    let mut out = vec![f64::NAN; n];
    for i in periods..n {
        let cur = slice[i].to_f64();
        let prev = slice[i - periods].to_f64();
        out[i] = (cur - prev) / prev;
    }
    out
}



struct Agg {
    count: u64,
    sum: f64,
    sumsq: f64,
    min: f64,
    max: f64,
    prod: f64,
    isum: i64,
    iprod: i64,
}

fn agg_one<T: KernelScalar>(slice: &[T]) -> Agg {
    let mut a = Agg {
        count: 0,
        sum: 0.0,
        sumsq: 0.0,
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
        prod: 1.0,
        isum: 0,
        iprod: 1,
    };
    for v in slice {
        let f = v.to_f64();
        if f.is_nan() {
            continue;
        }
        a.count += 1;
        a.sum += f;
        a.sumsq += f * f;
        if f < a.min {
            a.min = f;
        }
        if f > a.max {
            a.max = f;
        }
        a.prod *= f;
        let iv = f as i64;
        a.isum = a.isum.wrapping_add(iv);
        a.iprod = a.iprod.wrapping_mul(iv);
    }
    a
}

fn agg_merge(dst: &mut Agg, src: &Agg) {
    if src.count == 0 {
        return;
    }
    if dst.count == 0 {
        dst.count = src.count;
        dst.sum = src.sum;
        dst.sumsq = src.sumsq;
        dst.min = src.min;
        dst.max = src.max;
        dst.prod = src.prod;
        dst.isum = src.isum;
        dst.iprod = src.iprod;
        return;
    }
    dst.count += src.count;
    dst.sum += src.sum;
    dst.sumsq += src.sumsq;
    if src.min < dst.min {
        dst.min = src.min;
    }
    if src.max > dst.max {
        dst.max = src.max;
    }
    dst.prod *= src.prod;
    dst.isum = dst.isum.wrapping_add(src.isum);
    dst.iprod = dst.iprod.wrapping_mul(src.iprod);
}

fn mom_sum_one<T: KernelScalar>(slice: &[T]) -> (u64, f64, bool, bool) {
    let mut count: u64 = 0;
    let mut sum = 0.0f64;
    let mut any = false;
    let mut all = true;
    for v in slice {
        let f = v.to_f64();
        if f.is_nan() {
            continue;
        }
        count += 1;
        sum += f;
        if f != 0.0 {
            any = true;
        } else {
            all = false;
        }
    }
    (count, sum, any, all)
}

fn mom_centered_one<T: KernelScalar>(slice: &[T], mean: f64) -> (f64, f64, f64) {
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    for v in slice {
        let f = v.to_f64();
        if f.is_nan() {
            continue;
        }
        let d = f - mean;
        let d2 = d * d;
        s2 += d2;
        s3 += d2 * d;
        s4 += d2 * d2;
    }
    (s2, s3, s4)
}

fn mom_finish(v: f64, is_f32: bool) -> OutBuf {
    if is_f32 { OutBuf::F32(vec![v as f32]) } else { OutBuf::F64(vec![v]) }
}

fn reduce_col(col: &ColSlice<'_>, func: i64) -> OutBuf {
    let is_int = matches!(
        col,
        ColSlice::I64(_) | ColSlice::I32(_) | ColSlice::U64(_) | ColSlice::U32(_)
            | ColSlice::I16(_) | ColSlice::U16(_) | ColSlice::I8(_) | ColSlice::U8(_)
    );
    let is_f32 = matches!(col, ColSlice::F32(_));
    if func >= 9 {
        // any/all/sem/skew/kurtosis: pass 1 count+sum+any/all, pass 2
        // centered moments (two-pass keeps accuracy for offset data).
        let (mut count, mut sum, mut any, mut all) = (0u64, 0.0f64, false, true);
        match col {
            ColSlice::F32(s) => {
                for (c, sm, a, al) in s.par_chunks(65536).map(mom_sum_one).collect::<Vec<_>>() {
                    count += c; sum += sm; any |= a; all &= al;
                }
            }
            ColSlice::F64(s) => {
                for (c, sm, a, al) in s.par_chunks(65536).map(mom_sum_one).collect::<Vec<_>>() {
                    count += c; sum += sm; any |= a; all &= al;
                }
            }
            ColSlice::I64(s) => {
                for (c, sm, a, al) in s.par_chunks(65536).map(mom_sum_one).collect::<Vec<_>>() {
                    count += c; sum += sm; any |= a; all &= al;
                }
            }
            ColSlice::I32(s) => {
                for (c, sm, a, al) in s.par_chunks(65536).map(mom_sum_one).collect::<Vec<_>>() {
                    count += c; sum += sm; any |= a; all &= al;
                }
            }
            ColSlice::U64(s) => {
                for (c, sm, a, al) in s.par_chunks(65536).map(mom_sum_one).collect::<Vec<_>>() {
                    count += c; sum += sm; any |= a; all &= al;
                }
            }
            ColSlice::U32(s) => {
                for (c, sm, a, al) in s.par_chunks(65536).map(mom_sum_one).collect::<Vec<_>>() {
                    count += c; sum += sm; any |= a; all &= al;
                }
            }
            ColSlice::I16(s) => {
                for (c, sm, a, al) in s.par_chunks(65536).map(mom_sum_one).collect::<Vec<_>>() {
                    count += c; sum += sm; any |= a; all &= al;
                }
            }
            ColSlice::U16(s) => {
                for (c, sm, a, al) in s.par_chunks(65536).map(mom_sum_one).collect::<Vec<_>>() {
                    count += c; sum += sm; any |= a; all &= al;
                }
            }
            ColSlice::I8(s) => {
                for (c, sm, a, al) in s.par_chunks(65536).map(mom_sum_one).collect::<Vec<_>>() {
                    count += c; sum += sm; any |= a; all &= al;
                }
            }
            ColSlice::U8(s) => {
                for (c, sm, a, al) in s.par_chunks(65536).map(mom_sum_one).collect::<Vec<_>>() {
                    count += c; sum += sm; any |= a; all &= al;
                }
            }
        }
        match func {
            9 => return OutBuf::Bool(vec![any]),
            10 => return OutBuf::Bool(vec![all]),
            _ => {}
        }
        if count == 0 {
            return mom_finish(f64::NAN, is_f32);
        }
        let mean = sum / count as f64;
        let nf = count as f64;
        let (mut s2, mut s3, mut s4) = (0.0f64, 0.0f64, 0.0f64);
        macro_rules! centered_pass {
            ($s:expr) => {{
                for (a, b, c) in $s.par_chunks(65536).map(|c| mom_centered_one(c, mean)).collect::<Vec<_>>() {
                    s2 += a; s3 += b; s4 += c;
                }
            }};
        }
        match col {
            ColSlice::F32(s) => centered_pass!(s),
            ColSlice::F64(s) => centered_pass!(s),
            ColSlice::I64(s) => centered_pass!(s),
            ColSlice::I32(s) => centered_pass!(s),
            ColSlice::U64(s) => centered_pass!(s),
            ColSlice::U32(s) => centered_pass!(s),
            ColSlice::I16(s) => centered_pass!(s),
            ColSlice::U16(s) => centered_pass!(s),
            ColSlice::I8(s) => centered_pass!(s),
            ColSlice::U8(s) => centered_pass!(s),
        }
        let v = match func {
            11 => {
                // skew (bias-adjusted Fisher-Pearson, pandas semantics);
                // constant series (s2 == 0, n > 2) yield 0.0 in pandas.
                if count <= 2 {
                    f64::NAN
                } else if s2 == 0.0 {
                    0.0
                } else {
                    let m2 = s2 / nf;
                    let m3 = s3 / nf;
                    ((nf * (nf - 1.0)).sqrt() / (nf - 2.0)) * (m3 / m2.powf(1.5))
                }
            }
            12 => {
                // kurtosis (bias-adjusted excess, pandas semantics);
                // constant series (s2 == 0, n > 3) yield 0.0 in pandas.
                if count <= 3 {
                    f64::NAN
                } else if s2 == 0.0 {
                    0.0
                } else {
                    let m2 = s2 / nf;
                    let m4 = s4 / nf;
                    let excess = m4 / (m2 * m2) - 3.0;
                    ((nf - 1.0) / ((nf - 2.0) * (nf - 3.0))) * ((nf + 1.0) * excess + 6.0)
                }
            }
            _ => {
                // sem (13): std(ddof=1) / sqrt(count)
                if count < 2 {
                    f64::NAN
                } else {
                    (s2 / (nf * (nf - 1.0))).sqrt()
                }
            }
        };
        return mom_finish(v, is_f32);
    }
    if func == 8 {
        // median: extract non-NaN f64, parallel sort, pick/interpolate
        let mut vals: Vec<f64> = (0..col.len()).map(|i| col.get_f64(i)).filter(|v| !v.is_nan()).collect();
        vals.par_sort_by(f64::total_cmp);
        let v = if vals.is_empty() {
            f64::NAN
        } else if vals.len() % 2 == 1 {
            vals[vals.len() / 2]
        } else {
            (vals[vals.len() / 2 - 1] + vals[vals.len() / 2]) / 2.0
        };
        return if is_f32 { OutBuf::F32(vec![v as f32]) } else { OutBuf::F64(vec![v]) };
    }
    // Chunked partial accumulation (deterministic merge order).
    let partials: Vec<Agg> = match col {
        ColSlice::F32(s) => s.par_chunks(65536).map(agg_one).collect(),
        ColSlice::F64(s) => s.par_chunks(65536).map(agg_one).collect(),
        ColSlice::I64(s) => s.par_chunks(65536).map(agg_one).collect(),
        ColSlice::I32(s) => s.par_chunks(65536).map(agg_one).collect(),
        ColSlice::U64(s) => s.par_chunks(65536).map(agg_one).collect(),
        ColSlice::U32(s) => s.par_chunks(65536).map(agg_one).collect(),
        ColSlice::I16(s) => s.par_chunks(65536).map(agg_one).collect(),
        ColSlice::U16(s) => s.par_chunks(65536).map(agg_one).collect(),
        ColSlice::I8(s) => s.par_chunks(65536).map(agg_one).collect(),
        ColSlice::U8(s) => s.par_chunks(65536).map(agg_one).collect(),
    };
    let mut acc = Agg {
        count: 0,
        sum: 0.0,
        sumsq: 0.0,
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
        prod: 1.0,
        isum: 0,
        iprod: 1,
    };
    for p in &partials {
        agg_merge(&mut acc, p);
    }
    match func {
        4 => OutBuf::I64(vec![acc.count as i64]),
        0 => {
            if is_int {
                OutBuf::I64(vec![acc.isum])
            } else if is_f32 {
                OutBuf::F32(vec![acc.sum as f32])
            } else {
                OutBuf::F64(vec![acc.sum])
            }
        }
        5 => {
            if is_int {
                OutBuf::I64(vec![acc.iprod])
            } else if is_f32 {
                OutBuf::F32(vec![acc.prod as f32])
            } else {
                OutBuf::F64(vec![acc.prod])
            }
        }
        2 => {
            if acc.count == 0 {
                if is_int { OutBuf::I64(vec![0]) } else { OutBuf::F64(vec![f64::NAN]) }
            } else if is_f32 {
                OutBuf::F32(vec![acc.min as f32])
            } else if is_int {
                OutBuf::I64(vec![acc.min as i64])
            } else {
                OutBuf::F64(vec![acc.min])
            }
        }
        3 => {
            if acc.count == 0 {
                if is_int { OutBuf::I64(vec![0]) } else { OutBuf::F64(vec![f64::NAN]) }
            } else if is_f32 {
                OutBuf::F32(vec![acc.max as f32])
            } else if is_int {
                OutBuf::I64(vec![acc.max as i64])
            } else {
                OutBuf::F64(vec![acc.max])
            }
        }
        1 => {
            let v = if acc.count > 0 { acc.sum / acc.count as f64 } else { f64::NAN };
            if is_f32 { OutBuf::F32(vec![v as f32]) } else { OutBuf::F64(vec![v]) }
        }
        6 | 7 => {
            let v = if acc.count >= 2 {
                let var = ((acc.sumsq - acc.sum * acc.sum / acc.count as f64)
                    / (acc.count - 1) as f64)
                    .max(0.0);
                if func == 6 { var.sqrt() } else { var }
            } else {
                f64::NAN
            };
            if is_f32 { OutBuf::F32(vec![v as f32]) } else { OutBuf::F64(vec![v]) }
        }
        _ => OutBuf::F64(vec![f64::NAN]),
    }
}
/// Parallel reductions. func: 0=sum 1=mean 2=min 3=max 4=count 5=prod
/// 6=std 7=var 8=median 9=any 10=all 11=skew 12=kurtosis 13=sem.
/// axis=0 per-column (one output per input col),
/// axis=1 per-row across cols (sum/mean/min/max/count only).
#[pyfunction]
fn parallel_reduce<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    func: i64,
    axis: i64,
) -> PyResult<(Vec<Bound<'py, PyBytes>>, Vec<String>)> {
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let extract = |c: &ColSlice<'_>| -> Vec<f64> {
        (0..c.len()).map(|i| c.get_f64(i)).collect()
    };
    let mut outs: Vec<OutBuf> = Vec::new();
    if axis == 0 {
        let reduced: Vec<OutBuf> = get_pool().install(|| {
            cols.par_iter().map(|col| reduce_col(col, func)).collect::<Vec<OutBuf>>()
        });
        outs.extend(reduced);
    } else if axis == 1 {
        let nrows = cols.first().map(|c| c.len()).unwrap_or(0);
        if cols.iter().any(|c| c.len() != nrows) {
            return Err(PyValueError::new_err("parallel_reduce: length mismatch"));
        }
        if func == 9 || func == 10 {
            // any/all per row (skipna): NaN is falsy for any and
            // ignored for all (all-NaN row: any=false, all=true).
            let outv: Vec<bool> = get_pool().install(|| {
                (0..nrows)
                    .into_par_iter()
                    .map(|i| {
                        if func == 9 {
                            cols.iter().any(|c| {
                                let v = c.get_f64(i);
                                !v.is_nan() && v != 0.0
                            })
                        } else {
                            cols.iter().all(|c| {
                                let v = c.get_f64(i);
                                v.is_nan() || v != 0.0
                            })
                        }
                    })
                    .collect::<Vec<bool>>()
            });
            outs.push(OutBuf::Bool(outv));
            let tags: Vec<String> = outs.iter().map(|o| o.tag().to_string()).collect();
            let bytes: Vec<Bound<'py, PyBytes>> = outs.iter().map(|o| o.to_pybytes(py)).collect();
            return Ok((bytes, tags));
        }
        if func == 5 {
            // prod per row (skipna; all-NaN row -> 1). Typed:
            // all-f32 accumulates in f32, any float in f64,
            // all-int in i64 with wrapping (numpy semantics).
            let all_f32 = cols.iter().all(|c| matches!(c, ColSlice::F32(_)));
            let any_float = cols
                .iter()
                .any(|c| matches!(c, ColSlice::F32(_) | ColSlice::F64(_)));
            if !cols.is_empty() && all_f32 {
                let outv: Vec<f32> = get_pool().install(|| {
                    (0..nrows)
                        .into_par_iter()
                        .map(|i| {
                            let mut p: f32 = 1.0;
                            for c in &cols {
                                if let ColSlice::F32(sv) = c {
                                    let v = sv[i];
                                    if !v.is_nan() {
                                        p *= v;
                                    }
                                }
                            }
                            p
                        })
                        .collect::<Vec<f32>>()
                });
                outs.push(OutBuf::F32(outv));
            } else if any_float {
                let outv: Vec<f64> = get_pool().install(|| {
                    (0..nrows)
                        .into_par_iter()
                        .map(|i| {
                            let mut p: f64 = 1.0;
                            for c in &cols {
                                let v = c.get_f64(i);
                                if !v.is_nan() {
                                    p *= v;
                                }
                            }
                            p
                        })
                        .collect::<Vec<f64>>()
                });
                outs.push(OutBuf::F64(outv));
            } else {
                let iconvs: Vec<Vec<i64>> = cols.iter().map(col_to_i64s).collect();
                let outv: Vec<i64> = get_pool().install(|| {
                    (0..nrows)
                        .into_par_iter()
                        .map(|i| {
                            let mut p: i64 = 1;
                            for cv in &iconvs {
                                p = p.wrapping_mul(cv[i]);
                            }
                            p
                        })
                        .collect::<Vec<i64>>()
                });
                outs.push(OutBuf::I64(outv));
            }
            let tags: Vec<String> = outs.iter().map(|o| o.tag().to_string()).collect();
            let bytes: Vec<Bound<'py, PyBytes>> = outs.iter().map(|o| o.to_pybytes(py)).collect();
            return Ok((bytes, tags));
        }
        if !(0..=4).contains(&func) {
            return Err(PyValueError::new_err("parallel_reduce: axis=1 func unsupported"));
        }
        let mut vals: Vec<f64> = vec![0.0; nrows];
        let mut counts: Vec<i64> = vec![0; nrows];
        for col in &cols {
            let v = extract(col);
            for i in 0..nrows {
                if !v[i].is_nan() {
                    counts[i] += 1;
                    match func {
                        0 | 1 => vals[i] += v[i],
                        2 => {
                            if counts[i] == 1 || v[i] < vals[i] {
                                vals[i] = v[i];
                            }
                        }
                        3
                            if (counts[i] == 1 || v[i] > vals[i]) => {
                                vals[i] = v[i];
                            }
                        _ => {}
                    }
                }
            }
        }
        let out = match func {
            4 => OutBuf::I64(counts),
            1 => {
                let m: Vec<f64> = vals
                    .iter()
                    .zip(counts.iter())
                    .map(|(s, c)| if *c > 0 { s / *c as f64 } else { f64::NAN })
                    .collect();
                OutBuf::F64(m)
            }
            2 | 3 => {
                let m: Vec<f64> = vals
                    .iter()
                    .zip(counts.iter())
                    .map(|(s, c)| if *c > 0 { *s } else { f64::NAN })
                    .collect();
                OutBuf::F64(m)
            }
            _ => OutBuf::F64(vals),
        };
        outs.push(out);
    } else {
        return Err(PyValueError::new_err("parallel_reduce: bad axis"));
    }
    let tags: Vec<String> = outs.iter().map(|o| o.tag().to_string()).collect();
    let bytes: Vec<Bound<'py, PyBytes>> = outs.iter().map(|o| o.to_pybytes(py)).collect();
    Ok((bytes, tags))
}

/// Parallel per-column ranking (float columns; NaN -> NaN).
/// method: 0=average 1=min 2=max 3=first 4=dense. pct: rank / count.
#[pyfunction]
fn parallel_rank<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    ascending: bool,
    method: i64,
    pct: bool,
) -> PyResult<(Vec<Bound<'py, PyBytes>>, Vec<String>)> {
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let outs: Vec<OutBuf> = get_pool().install(|| {
        cols.iter()
            .map(|col| {
                let n = col.len();
                let mut vals: Vec<f64> = (0..n).map(|i| {
                    let v = col.get_f64(i);
                    if v == 0.0 { 0.0 } else { v }
                }).collect();
                let mut idx: Vec<u32> = (0..n as u32)
                    .filter(|&i| !vals[i as usize].is_nan())
                    .collect();
                let cnt = idx.len() as f64;
                idx.par_sort_unstable_by(|&a, &b| {
                    let (va, vb) = (vals[a as usize], vals[b as usize]);
                    let ord = va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal);
                    let ord = if ascending { ord } else { ord.reverse() };
                    if ord == std::cmp::Ordering::Equal {
                        a.cmp(&b)
                    } else {
                        ord
                    }
                });
                let mut ranks = vec![f64::NAN; n];
                let mut i = 0usize;
                let mut dense_rank = 0usize;
                while i < idx.len() {
                    let mut j = i + 1;
                    while j < idx.len() && vals[idx[j] as usize] == vals[idx[i] as usize] {
                        j += 1;
                    }
                    dense_rank += 1;
                    for t in i..j {
                        let r = match method {
                            0 => (i + j - 1) as f64 / 2.0 + 1.0,
                            1 => i as f64 + 1.0,
                            2 => j as f64,
                            3 => t as f64 + 1.0,
                            _ => dense_rank as f64,
                        };
                        ranks[idx[t] as usize] = if pct && cnt > 0.0 { r / cnt } else { r };
                    }
                    i = j;
                }
                let _ = &mut vals;
                OutBuf::F64(ranks)
            })
            .collect::<Vec<OutBuf>>()
    });
    let tags: Vec<String> = outs.iter().map(|o| o.tag().to_string()).collect();
    let bytes: Vec<Bound<'py, PyBytes>> = outs.iter().map(|o| o.to_pybytes(py)).collect();
    Ok((bytes, tags))
}
fn col_is_int_kind(col: &ColSlice<'_>) -> bool {
    matches!(
        col,
        ColSlice::I64(_) | ColSlice::I32(_) | ColSlice::U64(_) | ColSlice::U32(_)
            | ColSlice::I16(_) | ColSlice::U16(_) | ColSlice::I8(_) | ColSlice::U8(_)
    )
}

fn col_to_f64s(col: &ColSlice<'_>) -> Vec<f64> {
    (0..col.len()).map(|i| col.get_f64(i)).collect()
}

fn col_to_i64s(col: &ColSlice<'_>) -> Vec<i64> {
    match col {
        ColSlice::I64(s) => s.to_vec(),
        ColSlice::I32(s) => s.iter().map(|v| *v as i64).collect(),
        ColSlice::U64(s) => s.iter().map(|v| *v as i64).collect(),
        ColSlice::U32(s) => s.iter().map(|v| *v as i64).collect(),
        ColSlice::I16(s) => s.iter().map(|v| *v as i64).collect(),
        ColSlice::U16(s) => s.iter().map(|v| *v as i64).collect(),
        ColSlice::I8(s) => s.iter().map(|v| *v as i64).collect(),
        ColSlice::U8(s) => s.iter().map(|v| *v as i64).collect(),
        _ => (0..col.len()).map(|i| col.get_f64(i) as i64).collect(),
    }
}

fn col_to_f32s(col: &ColSlice<'_>) -> Vec<f32> {
    (0..col.len()).map(|i| col.get(i)).collect()
}

fn float_mod(a: f64, b: f64) -> f64 {
    // NumPy/pandas modulo: sign follows divisor (Python semantics)
    a - (a / b).floor() * b
}

/// Parallel binary arithmetic/comparison over numeric columns.
/// op: 0 add 1 sub 2 mul 3 truediv 4 floordiv 5 mod 6 pow
///     10 eq 11 ne 12 lt 13 le 14 gt 15 ge
/// Right operand: per-column arrays, or one scalar per column
/// (use_scalars=true, right_scalars has one entry per column).
fn arith_pair<T: KernelScalar + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<Output = T> + std::ops::Div<Output = T>>(l: &[T], r: &[T], op: i64) -> Vec<T> {
    fn fill<T: KernelScalar + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<Output = T> + std::ops::Div<Output = T>>(l: &[T], r: &[T], f: impl Fn(T, T) -> T + Sync) -> Vec<T> {
        let mut out = alloc_zeroed::<T>(l.len());
        out.par_chunks_mut(65536)
            .zip(l.par_chunks(65536))
            .zip(r.par_chunks(65536))
            .for_each(|((oc, lc), rc)| {
                for ((o, &a), &b) in oc.iter_mut().zip(lc.iter()).zip(rc.iter()) {
                    *o = f(a, b);
                }
            });
        out
    }
    match op {
        0 => fill(l, r, |a, b| a + b),
        1 => fill(l, r, |a, b| a - b),
        2 => fill(l, r, |a, b| a * b),
        3 => fill(l, r, |a, b| a / b),
        _ => fill(l, r, |a, b| T::arith(op, a, b)),
    }
}

fn arith_scalar<T: KernelScalar + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<Output = T> + std::ops::Div<Output = T>>(l: &[T], s: T, op: i64) -> Vec<T> {
    fn fill<T: KernelScalar + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<Output = T> + std::ops::Div<Output = T>>(l: &[T], s: T, f: impl Fn(T, T) -> T + Sync) -> Vec<T> {
        let mut out = alloc_zeroed::<T>(l.len());
        out.par_chunks_mut(65536)
            .zip(l.par_chunks(65536))
            .for_each(|(oc, lc)| {
                for (o, &a) in oc.iter_mut().zip(lc.iter()) {
                    *o = f(a, s);
                }
            });
        out
    }
    match op {
        0 => fill(l, s, |a, b| a + b),
        1 => fill(l, s, |a, b| a - b),
        2 => fill(l, s, |a, b| a * b),
        3 => fill(l, s, |a, b| a / b),
        _ => fill(l, s, |a, b| T::arith(op, a, b)),
    }
}

fn cmp_pair<T: KernelScalar>(l: &[T], r: &[T], op: i64) -> Vec<bool> {
    fn fill<T: KernelScalar>(l: &[T], r: &[T], f: impl Fn(T, T) -> bool + Sync) -> Vec<bool> {
        let mut out = vec![false; l.len()];
        out.par_chunks_mut(65536)
            .zip(l.par_chunks(65536))
            .zip(r.par_chunks(65536))
            .for_each(|((oc, lc), rc)| {
                for ((o, &a), &b) in oc.iter_mut().zip(lc.iter()).zip(rc.iter()) {
                    *o = f(a, b);
                }
            });
        out
    }
    match op {
        10 => fill(l, r, |a, b| a == b),
        11 => fill(l, r, |a, b| a != b),
        12 => fill(l, r, |a, b| a < b),
        13 => fill(l, r, |a, b| a <= b),
        14 => fill(l, r, |a, b| a > b),
        _ => fill(l, r, |a, b| a >= b),
    }
}

fn cmp_scalar<T: KernelScalar>(l: &[T], s: T, op: i64) -> Vec<bool> {
    fn fill<T: KernelScalar>(l: &[T], s: T, f: impl Fn(T, T) -> bool + Sync) -> Vec<bool> {
        let mut out = vec![false; l.len()];
        out.par_chunks_mut(65536)
            .zip(l.par_chunks(65536))
            .for_each(|(oc, lc)| {
                for (o, &a) in oc.iter_mut().zip(lc.iter()) {
                    *o = f(a, s);
                }
            });
        out
    }
    match op {
        10 => fill(l, s, |a, b| a == b),
        11 => fill(l, s, |a, b| a != b),
        12 => fill(l, s, |a, b| a < b),
        13 => fill(l, s, |a, b| a <= b),
        14 => fill(l, s, |a, b| a > b),
        _ => fill(l, s, |a, b| a >= b),
    }
}

fn same_type_dispatch(
    lcol: &ColSlice<'_>,
    rcol: Option<&ColSlice<'_>>,
    scalar: Option<f64>,
    op: i64,
    is_cmp: bool,
) -> Option<OutBuf> {
    // Scalar guard rails: int columns need integral scalars (and
    // non-negative pow exponents); otherwise fall back to f64 compute.
    let is_int_col = col_is_int_kind(lcol);
    if let Some(sv) = scalar {
        if is_int_col && sv.fract() != 0.0 {
            return None;
        }
        if op == 6 && is_int_col && sv < 0.0 {
            return None;
        }
    }
    macro_rules! try_same {
        ($variant:ident, $t:ty, $out:ident) => {{
            if let ColSlice::$variant(l) = lcol {
                if is_cmp {
                    return Some(match rcol {
                        Some(ColSlice::$variant(r)) => OutBuf::Bool(cmp_pair::<$t>(l, r, op)),
                        _ => OutBuf::Bool(cmp_scalar::<$t>(
                            l,
                            <$t>::from_f64(scalar.unwrap()),
                            op,
                        )),
                    });
                }
                let is_float_t = std::any::TypeId::of::<$t>() == std::any::TypeId::of::<f64>()
                    || std::any::TypeId::of::<$t>() == std::any::TypeId::of::<f32>();
                if op == 3 && !is_float_t {
                    return None; // int truediv -> f64 path
                }
                return Some(match rcol {
                    Some(ColSlice::$variant(r)) => OutBuf::$out(arith_pair::<$t>(l, r, op)),
                    _ => OutBuf::$out(arith_scalar::<$t>(
                        l,
                        <$t>::from_f64(scalar.unwrap()),
                        op,
                    )),
                });
            }
        }};
    }
    try_same!(F32, f32, F32);
    try_same!(F64, f64, F64);
    try_same!(I64, i64, I64);
    try_same!(I32, i32, I32);
    try_same!(U64, u64, U64);
    try_same!(U32, u32, U32);
    try_same!(I16, i16, I16);
    try_same!(U16, u16, U16);
    try_same!(I8, i8, I8);
    try_same!(U8, u8, U8);
    None
}

#[pyfunction]
fn parallel_binary<'py>(
    py: Python<'py>,
    op: i64,
    left: Vec<Bound<'py, PyAny>>,
    right_arrays: Vec<Bound<'py, PyAny>>,
    right_scalars: Vec<f64>,
    use_scalars: bool,
) -> PyResult<(Vec<Bound<'py, PyBytes>>, Vec<String>)> {
    let lbufs: Vec<ColBuf> = left.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let lcols: Vec<ColSlice<'_>> = lbufs.iter().map(col_slice).collect();
    let rbufs: Vec<ColBuf> = if use_scalars {
        Vec::new()
    } else {
        right_arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?
    };
    let rcols: Vec<ColSlice<'_>> = rbufs.iter().map(col_slice).collect();
    if !use_scalars && rcols.len() != lcols.len() {
        return Err(PyValueError::new_err("parallel_binary: length mismatch"));
    }
    if use_scalars && right_scalars.len() != lcols.len() {
        return Err(PyValueError::new_err("parallel_binary: scalar count mismatch"));
    }
    let is_cmp = op >= 10;
    let outs: Vec<OutBuf> = get_pool().install(|| {
        lcols
            .iter()
            .enumerate()
            .map(|(ci, lcol)| {
                let scalar = if use_scalars { Some(right_scalars[ci]) } else { None };
                let rcol: Option<&ColSlice<'_>> = if use_scalars { None } else { Some(&rcols[ci]) };
                if let Some(out) = same_type_dispatch(lcol, rcol, scalar, op, is_cmp) {
                    return out;
                }
                let l_int = col_is_int_kind(lcol);
                let r_int = match rcol {
                    Some(rc) => col_is_int_kind(rc),
                    None => scalar.map(|sv| sv.fract() == 0.0).unwrap_or(false),
                };
                let both_int = l_int && r_int;
                if is_cmp {
                    let bools: Vec<bool> = if both_int {
                        let lv = col_to_i64s(lcol);
                        match rcol {
                            Some(rc) => {
                                let rv = col_to_i64s(rc);
                                lv.par_iter()
                                    .zip(rv.par_iter())
                                    .map(|(a, b)| cmp_op(op, *a, *b))
                                    .collect()
                            }
                            None => {
                                let sv = scalar.unwrap() as i64;
                                lv.par_iter().map(|a| cmp_op(op, *a, sv)).collect()
                            }
                        }
                    } else {
                        let lv = col_to_f64s(lcol);
                        match rcol {
                            Some(rc) => {
                                let rv = col_to_f64s(rc);
                                lv.par_iter()
                                    .zip(rv.par_iter())
                                    .map(|(a, b)| cmp_op(op, *a, *b))
                                    .collect()
                            }
                            None => {
                                let sv = scalar.unwrap();
                                lv.par_iter().map(|a| cmp_op(op, *a, sv)).collect()
                            }
                        }
                    };
                    OutBuf::Bool(bools)
                } else if both_int && op != 3 {
                    // Integer arithmetic in i64 (wrapping). pow with a
                    // negative exponent falls through to f64 below.
                    let neg_pow = op == 6
                        && match rcol {
                            Some(rc) => col_to_i64s(rc).iter().any(|v| *v < 0),
                            None => scalar.unwrap() < 0.0,
                        };
                    if neg_pow {
                        let lv = col_to_f64s(lcol);
                        let rv: Vec<f64> = match rcol {
                            Some(rc) => col_to_f64s(rc),
                            None => vec![scalar.unwrap(); lv.len()],
                        };
                        let out: Vec<f64> = lv
                            .par_iter()
                            .zip(rv.par_iter())
                            .map(|(a, b)| arith_f64(op, *a, *b))
                            .collect();
                        OutBuf::F64(out)
                    } else if op == 6 {
                        let lv = col_to_i64s(lcol);
                        let out: Vec<i64> = match rcol {
                            Some(rc) => {
                                let rv = col_to_i64s(rc);
                                lv.par_iter()
                                    .zip(rv.par_iter())
                                    .map(|(a, b)| a.wrapping_pow(*b as u32))
                                    .collect()
                            }
                            None => {
                                let sv = scalar.unwrap() as u32;
                                lv.par_iter().map(|a| a.wrapping_pow(sv)).collect()
                            }
                        };
                        OutBuf::I64(out)
                    } else {
                        let lv = col_to_i64s(lcol);
                        let out: Vec<i64> = match rcol {
                            Some(rc) => {
                                let rv = col_to_i64s(rc);
                                lv.par_iter()
                                    .zip(rv.par_iter())
                                    .map(|(a, b)| arith_i64(op, *a, *b))
                                    .collect()
                            }
                            None => {
                                let sv = scalar.unwrap() as i64;
                                lv.par_iter().map(|a| arith_i64(op, *a, sv)).collect()
                            }
                        };
                        OutBuf::I64(out)
                    }
                } else if matches!(lcol, ColSlice::F32(_))
                    && (rcol.map(|rc| matches!(rc, ColSlice::F32(_))).unwrap_or(true))
                {
                    // float32-preserving path (scalar or f32 columns)
                    let lv = col_to_f32s(lcol);
                    let out: Vec<f32> = match rcol {
                        Some(rc) => {
                            let rv = col_to_f32s(rc);
                            lv.par_iter()
                                .zip(rv.par_iter())
                                .map(|(a, b)| arith_f32(op, *a, *b))
                                .collect()
                        }
                        None => {
                            let sv = scalar.unwrap() as f32;
                            lv.par_iter().map(|a| arith_f32(op, *a, sv)).collect()
                        }
                    };
                    OutBuf::F32(out)
                } else {
                    let lv = col_to_f64s(lcol);
                    let out: Vec<f64> = match rcol {
                        Some(rc) => {
                            let rv = col_to_f64s(rc);
                            lv.par_iter()
                                .zip(rv.par_iter())
                                .map(|(a, b)| arith_f64(op, *a, *b))
                                .collect()
                        }
                        None => {
                            let sv = scalar.unwrap();
                            lv.par_iter().map(|a| arith_f64(op, *a, sv)).collect()
                        }
                    };
                    OutBuf::F64(out)
                }
            })
            .collect::<Vec<OutBuf>>()
    });
    let tags: Vec<String> = outs.iter().map(|o| o.tag().to_string()).collect();
    let bytes: Vec<Bound<'py, PyBytes>> = outs.iter().map(|o| o.to_pybytes(py)).collect();
    Ok((bytes, tags))
}

#[inline]
fn arith_i64(op: i64, a: i64, b: i64) -> i64 {
    match op {
        0 => a.wrapping_add(b),
        1 => a.wrapping_sub(b),
        2 => a.wrapping_mul(b),
        4 => {
            if b == 0 {
                0
            } else {
                a.div_euclid(b)
            }
        }
        5 => {
            if b == 0 {
                0
            } else {
                a.rem_euclid(b)
            }
        }
        _ => a,
    }
}

#[inline]
fn arith_f64(op: i64, a: f64, b: f64) -> f64 {
    match op {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 => a / b,
        4 => (a / b).floor(),
        5 => float_mod(a, b),
        6 => a.powf(b),
        _ => a,
    }
}

#[inline]
fn arith_f32(op: i64, a: f32, b: f32) -> f32 {
    match op {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 => a / b,
        4 => (a / b).floor(),
        5 => {
            let (a64, b64) = (a as f64, b as f64);
            float_mod(a64, b64) as f32
        }
        6 => a.powf(b),
        _ => a,
    }
}

#[inline]
fn cmp_op<T: PartialOrd>(op: i64, a: T, b: T) -> bool {
    match op {
        10 => a == b,
        11 => a != b,
        12 => a < b,
        13 => a <= b,
        14 => a > b,
        _ => a >= b,
    }
}

fn rolling_typed2<T: KernelScalar>(
    slice: &[T],
    window: usize,
    min_periods: usize,
    mode: i64,
) -> Vec<f64> {
    let n = slice.len();
    let mut filled: Vec<f64> = Vec::with_capacity(n);
    let mut valid: Vec<f64> = Vec::with_capacity(n);
    for v in slice {
        let f = v.to_f64();
        if f.is_nan() {
            filled.push(0.0);
            valid.push(0.0);
        } else {
            filled.push(f);
            valid.push(1.0);
        }
    }
    let psum = col_scan::<f64>(&filled, 0);
    let pcnt = col_scan::<f64>(&valid, 0);
    let psumsq: Vec<f64> = if mode == 2 {
        let sq: Vec<f64> = filled.iter().map(|v| v * v).collect();
        col_scan::<f64>(&sq, 0)
    } else {
        Vec::new()
    };
    let mut out = vec![f64::NAN; n];
    if mode == 3 || mode == 4 {
        // Sliding window min/max via monotonic deque (serial per column;
        // columns themselves are processed in parallel by the caller).
        let filled_vals: Vec<f64> = slice.iter().map(|v| v.to_f64()).collect();
        let mut deque: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        for i in 0..n {
            while deque
                .front()
                .map(|&f| f + window <= i)
                .unwrap_or(false)
            {
                deque.pop_front();
            }
            let v = filled_vals[i];
            if !v.is_nan() {
                if mode == 3 {
                    while deque
                        .back()
                        .map(|&b| filled_vals[b] >= v)
                        .unwrap_or(false)
                    {
                        deque.pop_back();
                    }
                } else {
                    while deque
                        .back()
                        .map(|&b| filled_vals[b] <= v)
                        .unwrap_or(false)
                    {
                        deque.pop_back();
                    }
                }
                deque.push_back(i);
            }
            let lo = i + 1 - window.min(i + 1);
            let cnt = pcnt[i] - if lo > 0 { pcnt[lo - 1] } else { 0.0 };
            if cnt >= min_periods as f64 {
                if let Some(&f) = deque.front() {
                    out[i] = filled_vals[f];
                }
            }
        }
        return out;
    }
    out.par_chunks_mut(8192).enumerate().for_each(|(ci, chunk)| {
        let r0 = ci * 8192;
        for (ri, o) in chunk.iter_mut().enumerate() {
            let i = r0 + ri;
            let lo = i + 1 - window.min(i + 1);
            let s = psum[i] - if lo > 0 { psum[lo - 1] } else { 0.0 };
            let c = pcnt[i] - if lo > 0 { pcnt[lo - 1] } else { 0.0 };
            if c >= min_periods as f64 {
                *o = match mode {
                    0 => s,
                    1 => s / c,
                    _ => {
                        if c >= 2.0 {
                            let ss = psumsq[i] - if lo > 0 { psumsq[lo - 1] } else { 0.0 };
                            let var = ((ss - s * s / c) / (c - 1.0)).max(0.0);
                            var.sqrt()
                        } else {
                            f64::NAN
                        }
                    }
                };
            }
        }
    });
    out
}

/// Parallel rolling aggregations (pandas semantics: NaN-skipping,
/// min_periods on non-NaN count, float64 output).
/// mode: 0=sum 1=mean 2=std(ddof=1) 3=min 4=max
#[pyfunction]
fn parallel_rolling2<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    window: i64,
    min_periods: i64,
    mode: i64,
) -> PyResult<(Vec<Bound<'py, PyBytes>>, Vec<String>)> {
    if window < 1 || min_periods < 1 || !(0..=4).contains(&mode) {
        return Err(PyValueError::new_err("parallel_rolling2: bad args"));
    }
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let outs: Vec<OutBuf> = get_pool().install(|| {
        cols.iter()
            .map(|col| {
                let v: Vec<f64> = match col {
                    ColSlice::F32(s) => rolling_typed2(s, window as usize, min_periods as usize, mode),
                    ColSlice::F64(s) => rolling_typed2(s, window as usize, min_periods as usize, mode),
                    ColSlice::I64(s) => rolling_typed2(s, window as usize, min_periods as usize, mode),
                    ColSlice::I32(s) => rolling_typed2(s, window as usize, min_periods as usize, mode),
                    ColSlice::U64(s) => rolling_typed2(s, window as usize, min_periods as usize, mode),
                    ColSlice::U32(s) => rolling_typed2(s, window as usize, min_periods as usize, mode),
                    ColSlice::I16(s) => rolling_typed2(s, window as usize, min_periods as usize, mode),
                    ColSlice::U16(s) => rolling_typed2(s, window as usize, min_periods as usize, mode),
                    ColSlice::I8(s) => rolling_typed2(s, window as usize, min_periods as usize, mode),
                    ColSlice::U8(s) => rolling_typed2(s, window as usize, min_periods as usize, mode),
                };
                OutBuf::F64(v)
            })
            .collect::<Vec<OutBuf>>()
    });
    let tags: Vec<String> = outs.iter().map(|o| o.tag().to_string()).collect();
    let bytes: Vec<Bound<'py, PyBytes>> = outs.iter().map(|o| o.to_pybytes(py)).collect();
    Ok((bytes, tags))
}
fn ewm_col_adjust_false<T: KernelScalar>(
    slice: &[T],
    alpha: f64,
    ignore_na: bool,
    min_periods: usize,
    mode: i64,
    bias: bool,
) -> Vec<f64> {
    // pandas adjust=False recurrence (ignore_na=False default):
    // normalized weights evolve as y_new = f*y_prev + wn*x_new with
    // f = W/(W+1), wn = 1/(W+1); W resets to (1-alpha)/alpha after each
    // valid observation and decays by (1-alpha) per skipped NaN.
    // Bias variance state S updates as S = f*(S + wn*(x-y_prev)^2);
    // Q tracks sum of squared normalized weights so the unbiased
    // variance is S/(1-Q). Verified against pandas on randomized
    // patterns (mean/var/std, bias both ways, ignore_na both ways).
    let n = slice.len();
    let mut out = vec![f64::NAN; n];
    let decay = 1.0 - alpha;
    let w_reset = if alpha > 0.0 { decay / alpha } else { 0.0 };
    let mut y = f64::NAN;
    let mut s_bias = 0.0f64;
    let mut q = 1.0f64;
    let mut w = w_reset;
    let mut started = false;
    let mut cnt: usize = 0;
    for i in 0..n {
        let v = slice[i].to_f64();
        if v.is_nan() {
            if started && !ignore_na {
                w *= decay;
            }
        } else {
            cnt += 1;
            if !started {
                y = v;
                s_bias = 0.0;
                q = 1.0;
                started = true;
                w = w_reset;
            } else {
                let denom = w + 1.0;
                let f = w / denom;
                let wn = 1.0 / denom;
                let delta = v - y;
                s_bias = f * (s_bias + wn * delta * delta);
                q = f * f * q + wn * wn;
                y = f * y + wn * v;
                w = w_reset;
            }
        }
        if started && cnt >= min_periods {
            out[i] = match mode {
                0 => y,
                _ => {
                    let var = if bias {
                        s_bias.max(0.0)
                    } else {
                        let den = 1.0 - q;
                        if den > 0.0 { (s_bias / den).max(0.0) } else { f64::NAN }
                    };
                    if mode == 2 { var.sqrt() } else { var }
                }
            };
        }
    }
    out
}

fn ewm_col<T: KernelScalar>(
    slice: &[T],
    alpha: f64,
    adjust: bool,
    ignore_na: bool,
    min_periods: usize,
    mode: i64,
    bias: bool,
) -> Vec<f64> {
    let n = slice.len();
    let mut out = vec![f64::NAN; n];
    if !adjust {
        return ewm_col_adjust_false(slice, alpha, ignore_na, min_periods, mode, bias);
    }
    let decay = 1.0 - alpha;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut ss = 0.0f64;
    let mut wsq = 0.0f64;
    let mut cnt: usize = 0;
    let mut last_out = f64::NAN;
    for i in 0..n {
        let v = slice[i].to_f64();
        if !v.is_nan() {
            cnt += 1;
            num = decay * num + v;
            den = decay * den + 1.0;
            ss = decay * ss + v * v;
            wsq = decay * decay * wsq + 1.0;
        } else if !ignore_na {
            num *= decay;
            den *= decay;
            ss *= decay;
            wsq *= decay * decay;
        }
        if den == 0.0 && cnt > 0 && cnt >= min_periods {
            // alpha=1 (or den underflow after NaNs): pandas holds the
            // previous output at NaN positions.
            out[i] = last_out;
        } else if cnt >= min_periods && den > 0.0 {
            let mean = num / den;
            out[i] = match mode {
                0 => mean,
                _ => {
                    let num_ss = ss - num * num / den;
                    if bias {
                        if den > 0.0 { (num_ss / den).max(0.0) } else { f64::NAN }
                    } else {
                        let denom = den - wsq / den;
                        if denom > 0.0 {
                            (num_ss / denom).max(0.0)
                        } else {
                            f64::NAN
                        }
                    }
                }
            };
            if mode == 2 {
                out[i] = out[i].sqrt();
            }
            last_out = out[i];
        }
    }
    out
}

/// Parallel exponentially-weighted mean/var/std for both adjust modes
/// (NaN-skipping; ignore_na selects absolute vs relative positions).
/// mode: 0=mean 1=var 2=std.
#[pyfunction]
fn parallel_ewm<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    alpha: f64,
    min_periods: i64,
    mode: i64,
    bias: bool,
    adjust: bool,
    ignore_na: bool,
) -> PyResult<(Vec<Bound<'py, PyBytes>>, Vec<String>)> {
    if !(alpha > 0.0 && alpha <= 1.0) || min_periods < 0 || !(0..=2).contains(&mode) {
        return Err(PyValueError::new_err("parallel_ewm: bad args"));
    }
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let outs: Vec<OutBuf> = get_pool().install(|| {
        cols.iter()
            .map(|col| {
                let v: Vec<f64> = match col {
                    ColSlice::F32(s) => ewm_col(s, alpha, adjust, ignore_na, min_periods as usize, mode, bias),
                    ColSlice::F64(s) => ewm_col(s, alpha, adjust, ignore_na, min_periods as usize, mode, bias),
                    ColSlice::I64(s) => ewm_col(s, alpha, adjust, ignore_na, min_periods as usize, mode, bias),
                    ColSlice::I32(s) => ewm_col(s, alpha, adjust, ignore_na, min_periods as usize, mode, bias),
                    ColSlice::U64(s) => ewm_col(s, alpha, adjust, ignore_na, min_periods as usize, mode, bias),
                    ColSlice::U32(s) => ewm_col(s, alpha, adjust, ignore_na, min_periods as usize, mode, bias),
                    ColSlice::I16(s) => ewm_col(s, alpha, adjust, ignore_na, min_periods as usize, mode, bias),
                    ColSlice::U16(s) => ewm_col(s, alpha, adjust, ignore_na, min_periods as usize, mode, bias),
                    ColSlice::I8(s) => ewm_col(s, alpha, adjust, ignore_na, min_periods as usize, mode, bias),
                    ColSlice::U8(s) => ewm_col(s, alpha, adjust, ignore_na, min_periods as usize, mode, bias),
                };
                OutBuf::F64(v)
            })
            .collect::<Vec<OutBuf>>()
    });
    let tags: Vec<String> = outs.iter().map(|o| o.tag().to_string()).collect();
    let bytes: Vec<Bound<'py, PyBytes>> = outs.iter().map(|o| o.to_pybytes(py)).collect();
    Ok((bytes, tags))
}

fn expanding_col<T: KernelScalar>(slice: &[T], min_periods: usize, mode: i64) -> Vec<f64> {
    let n = slice.len();
    let mut filled: Vec<f64> = Vec::with_capacity(n);
    let mut valid: Vec<f64> = Vec::with_capacity(n);
    for v in slice {
        let f = v.to_f64();
        if f.is_nan() {
            filled.push(0.0);
            valid.push(0.0);
        } else {
            filled.push(f);
            valid.push(1.0);
        }
    }
    let psum = col_scan::<f64>(&filled, 0);
    let pcnt = col_scan::<f64>(&valid, 0);
    let psumsq: Vec<f64> = if mode >= 2 {
        let sq: Vec<f64> = filled.iter().map(|v| v * v).collect();
        col_scan::<f64>(&sq, 0)
    } else {
        Vec::new()
    };
    let mut out = vec![f64::NAN; n];
    for i in 0..n {
        let c = pcnt[i];
        if c >= min_periods as f64 {
            out[i] = match mode {
                0 => psum[i] / c,
                1 => psum[i],
                _ => {
                    if c >= 2.0 {
                        let var = ((psumsq[i] - psum[i] * psum[i] / c) / (c - 1.0)).max(0.0);
                        if mode == 2 { var.sqrt() } else { var }
                    } else {
                        f64::NAN
                    }
                }
            };
        }
    }
    out
}

/// Parallel expanding aggregations via prefix scans.
/// mode: 0=mean 1=sum 2=std(ddof=1) 3=var(ddof=1)
#[pyfunction]
fn parallel_expanding<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    min_periods: i64,
    mode: i64,
) -> PyResult<(Vec<Bound<'py, PyBytes>>, Vec<String>)> {
    if min_periods < 0 || !(0..=3).contains(&mode) {
        return Err(PyValueError::new_err("parallel_expanding: bad args"));
    }
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let outs: Vec<OutBuf> = get_pool().install(|| {
        cols.iter()
            .map(|col| {
                let v: Vec<f64> = match col {
                    ColSlice::F32(s) => expanding_col(s, min_periods as usize, mode),
                    ColSlice::F64(s) => expanding_col(s, min_periods as usize, mode),
                    ColSlice::I64(s) => expanding_col(s, min_periods as usize, mode),
                    ColSlice::I32(s) => expanding_col(s, min_periods as usize, mode),
                    ColSlice::U64(s) => expanding_col(s, min_periods as usize, mode),
                    ColSlice::U32(s) => expanding_col(s, min_periods as usize, mode),
                    ColSlice::I16(s) => expanding_col(s, min_periods as usize, mode),
                    ColSlice::U16(s) => expanding_col(s, min_periods as usize, mode),
                    ColSlice::I8(s) => expanding_col(s, min_periods as usize, mode),
                    ColSlice::U8(s) => expanding_col(s, min_periods as usize, mode),
                };
                OutBuf::F64(v)
            })
            .collect::<Vec<OutBuf>>()
    });
    let tags: Vec<String> = outs.iter().map(|o| o.tag().to_string()).collect();
    let bytes: Vec<Bound<'py, PyBytes>> = outs.iter().map(|o| o.to_pybytes(py)).collect();
    Ok((bytes, tags))
}

/// Resample aggregation over sorted int64-nanosecond timestamps.
/// Buckets are floor((t - origin) / width); empty bins are emitted
/// (sum=0, count=0, others NaN) matching pandas resample on monotonic
/// time series. mode: 0=sum 1=mean 2=std 3=min 4=max 5=count
/// Returns (bucket_starts i64 bytes, per-column value bytes, tags).
#[pyfunction]
fn resample_agg<'py>(
    py: Python<'py>,
    times_obj: Bound<'py, PyAny>,
    values: Vec<Bound<'py, PyAny>>,
    width: i64,
    origin: i64,
    mode: i64,
) -> PyResult<(Bound<'py, PyBytes>, Vec<Bound<'py, PyBytes>>, Vec<String>)> {
    if width < 1 || !(0..=8).contains(&mode) || values.is_empty() {
        return Err(PyValueError::new_err("resample_agg: bad args"));
    }
    let tbuf = PyBuffer::<i64>::get_bound(&times_obj)
        .map_err(|_| PyValueError::new_err("resample_agg: bad times"))?;
    if tbuf.shape().len() != 1 {
        return Err(PyValueError::new_err("resample_agg: times must be 1-D"));
    }
    let n = tbuf.shape()[0];
    let tptr = tbuf.buf_ptr() as *const i64;
    let times: &[i64] = unsafe { std::slice::from_raw_parts(tptr, n) };
    let _keep = &tbuf;
    let vbufs: Vec<ColBuf> = values.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let vcols: Vec<ColSlice<'_>> = vbufs.iter().map(col_slice).collect();
    if vcols.iter().any(|c| c.len() != n) {
        return Err(PyValueError::new_err("resample_agg: length mismatch"));
    }
    if n == 0 {
        let empty = PyBytes::new_bound(py, &[]);
        let tags: Vec<String> = vcols.iter().map(|_| "f64".to_string()).collect();
        let cols: Vec<Bound<'py, PyBytes>> = vcols.iter().map(|_| PyBytes::new_bound(py, &[])).collect();
        return Ok((empty, cols, tags));
    }
    let bucket_of = |t: i64| -> i64 { (t - origin).div_euclid(width) };
    let first_b = bucket_of(times[0]);
    let last_b = bucket_of(times[n - 1]);
    let nbins = (last_b - first_b + 1) as usize;
    let ncols = vcols.len();
    // Run-length accumulation over sorted times (single serial pass;
    // columns are independent and each pass is O(n) with tiny constants).
    let mut per_col: Vec<Vec<f64>> = vec![Vec::with_capacity(nbins); ncols];
    let mut per_col_count: Vec<Vec<i64>> = if mode == 5 {
        vec![Vec::with_capacity(nbins); ncols]
    } else {
        Vec::new()
    };
    let mut cur_bucket = first_b;
    let mut accs: Vec<Acc> = (0..ncols).map(|_| Acc { count: 0, sum: 0.0, sumsq: 0.0, min: f64::INFINITY, max: f64::NEG_INFINITY, first: None, last: None }).collect();
    let mut cur_vals: Vec<Vec<f64>> = vec![Vec::new(); ncols];
    let emit = |bucket: i64, accs: &Vec<Acc>, per_col: &mut Vec<Vec<f64>>, per_col_count: &mut Vec<Vec<i64>>, cur_vals: &mut Vec<Vec<f64>>| {
        let _ = bucket;
        for ci in 0..ncols {
            let a = &accs[ci];
            let v = match mode {
                0 => {
                    if a.count > 0 { a.sum } else { 0.0 }
                }
                1 => {
                    if a.count > 0 { a.sum / a.count as f64 } else { f64::NAN }
                }
                2 => {
                    if a.count >= 2 {
                        let var = ((a.sumsq - a.sum * a.sum / a.count as f64)
                            / (a.count - 1) as f64)
                            .max(0.0);
                        var.sqrt()
                    } else {
                        f64::NAN
                    }
                }
                3 => {
                    if a.count > 0 { a.min } else { f64::NAN }
                }
                4 => {
                    if a.count > 0 { a.max } else { f64::NAN }
                }
                6 => {
                    let bin = &mut cur_vals[ci];
                    if bin.is_empty() {
                        f64::NAN
                    } else {
                        bin.sort_by(|x, y| x.total_cmp(y));
                        let m = bin.len();
                        if m % 2 == 1 { bin[m / 2] } else { (bin[m / 2 - 1] + bin[m / 2]) / 2.0 }
                    }
                }
                7 => a.first.unwrap_or(f64::NAN),
                8 => a.last.unwrap_or(f64::NAN),
                _ => a.count as f64,
            };
            per_col[ci].push(v);
            if mode == 6 {
                cur_vals[ci].clear();
            }
            if mode == 5 {
                per_col_count[ci].push(a.count as i64);
            }
        }
    };
    let mut row = 0usize;
    while cur_bucket <= last_b {
        // Accumulate all rows in this bucket (times sorted -> contiguous)
        while row < n && bucket_of(times[row]) == cur_bucket {
            for ci in 0..ncols {
                let v = vcols[ci].get_f64(row);
                if !v.is_nan() {
                    let a = &mut accs[ci];
                    a.count += 1;
                    a.sum += v;
                    a.sumsq += v * v;
                    if v < a.min {
                        a.min = v;
                    }
                    if v > a.max {
                        a.max = v;
                    }
                    if a.first.is_none() {
                        a.first = Some(v);
                    }
                    a.last = Some(v);
                    if mode == 6 {
                        cur_vals[ci].push(v);
                    }
                }
            }
            row += 1;
        }
        emit(cur_bucket, &accs, &mut per_col, &mut per_col_count, &mut cur_vals);
        accs = (0..ncols).map(|_| Acc { count: 0, sum: 0.0, sumsq: 0.0, min: f64::INFINITY, max: f64::NEG_INFINITY, first: None, last: None }).collect();
        cur_bucket += 1;
    }
    let starts: Vec<i64> = (0..nbins).map(|i| origin + (first_b + i as i64) * width).collect();
    let mut tags: Vec<String> = Vec::new();
    let mut col_bytes: Vec<Bound<'py, PyBytes>> = Vec::new();
    for ci in 0..ncols {
        if mode == 5 {
            tags.push("i64".to_string());
            col_bytes.push(OutBuf::I64(per_col_count[ci].clone()).to_pybytes(py));
        } else {
            tags.push("f64".to_string());
            col_bytes.push(OutBuf::F64(per_col[ci].clone()).to_pybytes(py));
        }
    }
    Ok((OutBuf::I64(starts).to_pybytes(py), col_bytes, tags))
}
/// Resample aggregation over variable-width buckets defined by sorted
/// boundary starts (len = nbins + 1, last is the end sentinel).
/// mode: 0=sum 1=mean 2=std 3=min 4=max 5=count. Returns per-column
/// (bytes, tags) with float64 values (i64 for count).
#[pyfunction]
fn resample_agg_var<'py>(
    py: Python<'py>,
    times_obj: Bound<'py, PyAny>,
    bounds_obj: Bound<'py, PyAny>,
    values: Vec<Bound<'py, PyAny>>,
    mode: i64,
) -> PyResult<(Vec<Bound<'py, PyBytes>>, Vec<String>)> {
    if !(0..=8).contains(&mode) || values.is_empty() {
        return Err(PyValueError::new_err("resample_agg_var: bad args"));
    }
    let tbuf = PyBuffer::<i64>::get_bound(&times_obj)
        .map_err(|_| PyValueError::new_err("resample_agg_var: bad times"))?;
    let bbuf = PyBuffer::<i64>::get_bound(&bounds_obj)
        .map_err(|_| PyValueError::new_err("resample_agg_var: bad bounds"))?;
    if tbuf.shape().len() != 1 || bbuf.shape().len() != 1 || bbuf.shape()[0] < 1 {
        return Err(PyValueError::new_err("resample_agg_var: bad shapes"));
    }
    let n = tbuf.shape()[0];
    let nbins = bbuf.shape()[0] - 1;
    let tptr = tbuf.buf_ptr() as *const i64;
    let bptr = bbuf.buf_ptr() as *const i64;
    let times: &[i64] = unsafe { std::slice::from_raw_parts(tptr, n) };
    let bounds: &[i64] = unsafe { std::slice::from_raw_parts(bptr, nbins + 1) };
    let _keep = (&tbuf, &bbuf);
    let vbufs: Vec<ColBuf> = values.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let vcols: Vec<ColSlice<'_>> = vbufs.iter().map(col_slice).collect();
    if vcols.iter().any(|c| c.len() != n) {
        return Err(PyValueError::new_err("resample_agg_var: length mismatch"));
    }
    let ncols = vcols.len();
    let mut per_col: Vec<Vec<f64>> = vec![Vec::with_capacity(nbins); ncols];
    let mut per_col_count: Vec<Vec<i64>> = if mode == 5 {
        vec![Vec::with_capacity(nbins); ncols]
    } else {
        Vec::new()
    };
    if n == 0 || nbins == 0 {
        let tags: Vec<String> = (0..ncols)
            .map(|_| if mode == 5 { "i64".into() } else { "f64".into() })
            .collect();
        let cols: Vec<Bound<'py, PyBytes>> = (0..ncols)
            .map(|_| PyBytes::new_bound(py, &[]))
            .collect();
        return Ok((cols, tags));
    }
    let bucket_of = |t: i64| -> usize {
        // bounds are sorted starts; bucket = last start <= t
        bounds.partition_point(|&b| b <= t).saturating_sub(1)
    };
    let mut accs: Vec<Acc> = (0..ncols)
        .map(|_| Acc { count: 0, sum: 0.0, sumsq: 0.0, min: f64::INFINITY, max: f64::NEG_INFINITY, first: None, last: None })
        .collect();
    let mut cur_vals: Vec<Vec<f64>> = vec![Vec::new(); ncols];
    let mut row = 0usize;
    for b in 0..nbins {
        while row < n && bucket_of(times[row]) == b {
            for ci in 0..ncols {
                let v = vcols[ci].get_f64(row);
                if !v.is_nan() {
                    let a = &mut accs[ci];
                    a.count += 1;
                    a.sum += v;
                    a.sumsq += v * v;
                    if v < a.min {
                        a.min = v;
                    }
                    if v > a.max {
                        a.max = v;
                    }
                    if a.first.is_none() {
                        a.first = Some(v);
                    }
                    a.last = Some(v);
                    if mode == 6 {
                        cur_vals[ci].push(v);
                    }
                }
            }
            row += 1;
        }
        // Rows before first boundary (bucket_of saturates at 0) belong to
        // bucket 0 by construction of the caller's boundaries.
        for ci in 0..ncols {
            let a = &accs[ci];
            let v = match mode {
                0 => {
                    if a.count > 0 { a.sum } else { 0.0 }
                }
                1 => {
                    if a.count > 0 { a.sum / a.count as f64 } else { f64::NAN }
                }
                2 => {
                    if a.count >= 2 {
                        let var = ((a.sumsq - a.sum * a.sum / a.count as f64)
                            / (a.count - 1) as f64)
                            .max(0.0);
                        var.sqrt()
                    } else {
                        f64::NAN
                    }
                }
                3 => {
                    if a.count > 0 { a.min } else { f64::NAN }
                }
                4 => {
                    if a.count > 0 { a.max } else { f64::NAN }
                }
                6 => {
                    let bin = &mut cur_vals[ci];
                    if bin.is_empty() {
                        f64::NAN
                    } else {
                        bin.sort_by(|x, y| x.total_cmp(y));
                        let m = bin.len();
                        if m % 2 == 1 { bin[m / 2] } else { (bin[m / 2 - 1] + bin[m / 2]) / 2.0 }
                    }
                }
                7 => a.first.unwrap_or(f64::NAN),
                8 => a.last.unwrap_or(f64::NAN),
                _ => a.count as f64,
            };
            per_col[ci].push(v);
            if mode == 6 {
                cur_vals[ci].clear();
            }
            if mode == 5 {
                per_col_count[ci].push(a.count as i64);
            }
        }
        accs = (0..ncols)
            .map(|_| Acc { count: 0, sum: 0.0, sumsq: 0.0, min: f64::INFINITY, max: f64::NEG_INFINITY, first: None, last: None })
            .collect();
    }
    let mut tags: Vec<String> = Vec::new();
    let mut col_bytes: Vec<Bound<'py, PyBytes>> = Vec::new();
    for ci in 0..ncols {
        if mode == 5 {
            tags.push("i64".to_string());
            col_bytes.push(OutBuf::I64(per_col_count[ci].clone()).to_pybytes(py));
        } else {
            tags.push("f64".to_string());
            col_bytes.push(OutBuf::F64(per_col[ci].clone()).to_pybytes(py));
        }
    }
    Ok((col_bytes, tags))
}

fn decimal_infos(
    data_ptr: usize,
    val_ptr: usize,
    has_val: bool,
    voff: usize,
    n: usize,
) -> Vec<(i128, bool)> {
    (0..n)
        .into_par_iter()
        .map(|i| {
            let base = data_ptr + i * 16;
            let bytes: [u8; 16] = unsafe { std::ptr::read(base as *const [u8; 16]) };
            let v = i128::from_le_bytes(bytes);
            let null = has_val
                && unsafe {
                    (*(val_ptr as *const u8).add((voff + i) / 8) >> ((voff + i) % 8)) & 1 == 0
                };
            (v, null)
        })
        .collect()
}

/// Groupby over decimal128 keys (fixed-width 16-byte slots + validity).
/// Returns (uniques i128 bytes, has_null, stats like parallel_groupby).
#[pyfunction]
fn groupby_decimal_keys<'py>(
    py: Python<'py>,
    data_obj: Bound<'py, PyAny>,
    validity_obj: Bound<'py, PyAny>,
    has_validity: bool,
    validity_offset: i64,
    values: Vec<Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyBytes>, bool, Vec<Bound<'py, PyBytes>>)> {
    let data_buf = PyBuffer::<u8>::get_bound(&data_obj)
        .map_err(|_| PyValueError::new_err("groupby_decimal_keys: bad data"))?;
    let val_buf: Option<PyBuffer<u8>> = if has_validity {
        Some(PyBuffer::<u8>::get_bound(&validity_obj).map_err(|_| PyValueError::new_err("groupby_decimal_keys: bad validity"))?)
    } else {
        None
    };
    if data_buf.shape().len() != 1 || data_buf.shape()[0] % 16 != 0 {
        return Err(PyValueError::new_err("groupby_decimal_keys: bad data shape"));
    }
    let n = data_buf.shape()[0] / 16;
    let vbufs: Vec<ColBuf> = values.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    if vbufs.iter().any(|b| b.len() != n) {
        return Err(PyValueError::new_err("groupby_decimal_keys: length mismatch"));
    }
    let val_slices = float_val_slices(&vbufs)?;
    let infos = decimal_infos(
        data_buf.buf_ptr() as usize,
        val_buf.as_ref().map(|b| b.buf_ptr() as usize).unwrap_or(0),
        has_validity,
        validity_offset as usize,
        n,
    );
    let _keep = (&data_buf, &val_buf);
    // Shard by hash of i128, aggregate per shard, merge sorted by key.
    let pool = get_pool();
    let threads = pool.current_num_threads().max(1);
    let nshards = threads.min(n.max(1)).min(64);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nshards];
    let mut null_idx: Vec<u32> = Vec::new();
    for (i, (v, null)) in infos.iter().enumerate() {
        if *null {
            null_idx.push(i as u32);
        } else {
            let h = splitmix64((*v as u128 ^ (*v as u128) >> 64) as u64 ^ (*v as u64));
            buckets[(h % nshards as u64) as usize].push(i as u32);
        }
    }
    let has_null = !null_idx.is_empty();
    let ncols = val_slices.len();
    let shard_maps: Vec<std::collections::HashMap<i128, Vec<Acc>, std::hash::BuildHasherDefault<FxHasher>>> =
        pool.install(|| {
            buckets
                .par_iter()
                .map(|bucket| {
                    let mut map: std::collections::HashMap<i128, Vec<Acc>, std::hash::BuildHasherDefault<FxHasher>> =
                        std::collections::HashMap::default();
                    for &ri in bucket {
                        let accs = map
                            .entry(infos[ri as usize].0)
                            .or_insert_with(|| empty_accs(ncols));
                        acc_update(accs, &val_slices, ri as usize);
                    }
                    map
                })
                .collect::<Vec<_>>()
        });
    let mut merged: Vec<(i128, Vec<Acc>)> = Vec::new();
    for m in &shard_maps {
        for (k, v) in m {
            merged.push((*k, v.clone()));
        }
    }
    merged.sort_unstable_by_key(|(k, _)| *k);
    let n_groups = merged.len() + if has_null { 1 } else { 0 };
    let mut counts = vec![vec![0i64; n_groups]; ncols];
    let mut sums = vec![vec![0f64; n_groups]; ncols];
    let mut mins = vec![vec![f64::INFINITY; n_groups]; ncols];
    let mut maxs = vec![vec![f64::NEG_INFINITY; n_groups]; ncols];
    let mut sumsqs = vec![vec![0f64; n_groups]; ncols];
    for (gi, (_k, accs)) in merged.iter().enumerate() {
        for ci in 0..ncols {
            let a = accs[ci];
            counts[ci][gi] = a.count as i64;
            sums[ci][gi] = a.sum;
            mins[ci][gi] = a.min;
            maxs[ci][gi] = a.max;
            sumsqs[ci][gi] = a.sumsq;
        }
    }
    if has_null {
        let gi = merged.len();
        let mut accs = empty_accs(ncols);
        for &ri in &null_idx {
            acc_update(&mut accs, &val_slices, ri as usize);
        }
        for ci in 0..ncols {
            let a = accs[ci];
            counts[ci][gi] = a.count as i64;
            sums[ci][gi] = a.sum;
            mins[ci][gi] = a.min;
            maxs[ci][gi] = a.max;
            sumsqs[ci][gi] = a.sumsq;
        }
    }
    let mut uniq_bytes: Vec<u8> = Vec::with_capacity(merged.len() * 16);
    for (k, _) in &merged {
        uniq_bytes.extend_from_slice(&k.to_le_bytes());
    }
    Ok((
        PyBytes::new_bound(py, &uniq_bytes),
        has_null,
        stats_to_pybytes(py, (counts, sums, mins, maxs, sumsqs)),
    ))
}

/// Hash equi-join over decimal128 keys (single key). how: 0=inner
/// 1=left 2=right 3=full. Returns (left_idx, right_idx) i64 bytes.
#[pyfunction]
fn hash_join_decimal<'py>(
    py: Python<'py>,
    ldata_obj: Bound<'py, PyAny>,
    lval_obj: Bound<'py, PyAny>,
    lhas: bool,
    lvoff: i64,
    rdata_obj: Bound<'py, PyAny>,
    rval_obj: Bound<'py, PyAny>,
    rhas: bool,
    rvoff: i64,
    how: i64,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    if !(0..=3).contains(&how) {
        return Err(PyValueError::new_err("hash_join_decimal: bad how"));
    }
    let (ldbuf, rdbuf) = (
        PyBuffer::<u8>::get_bound(&ldata_obj).map_err(|_| PyValueError::new_err("hash_join_decimal: bad left data"))?,
        PyBuffer::<u8>::get_bound(&rdata_obj).map_err(|_| PyValueError::new_err("hash_join_decimal: bad right data"))?,
    );
    let (lvbuf, rvbuf): (Option<PyBuffer<u8>>, Option<PyBuffer<u8>>) = (
        if lhas { Some(PyBuffer::<u8>::get_bound(&lval_obj).map_err(|_| PyValueError::new_err("hash_join_decimal: bad left validity"))?) } else { None },
        if rhas { Some(PyBuffer::<u8>::get_bound(&rval_obj).map_err(|_| PyValueError::new_err("hash_join_decimal: bad right validity"))?) } else { None },
    );
    if ldbuf.shape().len() != 1 || rdbuf.shape().len() != 1
        || ldbuf.shape()[0] % 16 != 0 || rdbuf.shape()[0] % 16 != 0
    {
        return Err(PyValueError::new_err("hash_join_decimal: bad shapes"));
    }
    let l_infos = decimal_infos(
        ldbuf.buf_ptr() as usize,
        lvbuf.as_ref().map(|b| b.buf_ptr() as usize).unwrap_or(0),
        lhas,
        lvoff as usize,
        ldbuf.shape()[0] / 16,
    );
    let r_infos = decimal_infos(
        rdbuf.buf_ptr() as usize,
        rvbuf.as_ref().map(|b| b.buf_ptr() as usize).unwrap_or(0),
        rhas,
        rvoff as usize,
        rdbuf.shape()[0] / 16,
    );
    let _keep = (&ldbuf, &rdbuf, &lvbuf, &rvbuf);
    let nl = l_infos.len();
    let nr = r_infos.len();
    if nl > u32::MAX as usize || nr > u32::MAX as usize {
        return Err(PyValueError::new_err("hash_join_decimal: too many rows"));
    }
    let swapped = how == 2;
    let (build_infos, probe_infos, nbuild, nprobe) = if swapped {
        (&l_infos, &r_infos, nl, nr)
    } else {
        (&r_infos, &l_infos, nr, nl)
    };
    let dhash = |v: i128| -> u64 { splitmix64((v as u128 ^ (v as u128) >> 64) as u64 ^ (v as u64)) };
    let pool = get_pool();
    let threads = pool.current_num_threads().max(1);
    let nshards = threads.min(nbuild.max(1)).min(64);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nshards];
    for (i, (v, null)) in build_infos.iter().enumerate() {
        if *null {
            continue;
        }
        buckets[(dhash(*v) % nshards as u64) as usize].push(i as u32);
    }
    let build_maps: Vec<std::collections::HashMap<i128, Vec<u32>, std::hash::BuildHasherDefault<FxHasher>>> =
        pool.install(|| {
            buckets
                .par_iter()
                .map(|bucket| {
                    let mut map: std::collections::HashMap<i128, Vec<u32>, std::hash::BuildHasherDefault<FxHasher>> =
                        std::collections::HashMap::default();
                    for &bi in bucket {
                        map.entry(build_infos[bi as usize].0).or_default().push(bi);
                    }
                    map
                })
                .collect::<Vec<_>>()
        });
    let track_matched = how == 3;
    let matched: Vec<std::sync::atomic::AtomicBool> = (0..nbuild)
        .map(|_| std::sync::atomic::AtomicBool::new(false))
        .collect();
    let chunks_out: Vec<Vec<(i64, i64)>> = pool.install(|| {
        (0..nprobe as u32)
            .collect::<Vec<u32>>()
            .par_chunks(8192)
            .map(|rows| {
                let mut out: Vec<(i64, i64)> = Vec::new();
                for &pi in rows {
                    let (v, null) = probe_infos[pi as usize];
                    if null {
                        if how != 0 {
                            out.push((pi as i64, -1));
                        }
                        continue;
                    }
                    let shard = (dhash(v) % nshards as u64) as usize;
                    match build_maps[shard].get(&v) {
                        Some(matches) => {
                            for &bi in matches {
                                if track_matched {
                                    matched[bi as usize].store(true, std::sync::atomic::Ordering::Relaxed);
                                }
                                out.push((pi as i64, bi as i64));
                            }
                        }
                        None => {
                            if how != 0 {
                                out.push((pi as i64, -1));
                            }
                        }
                    }
                }
                out
            })
            .collect::<Vec<_>>()
    });
    let mut left_idx: Vec<i64> = Vec::new();
    let mut right_idx: Vec<i64> = Vec::new();
    for ch in &chunks_out {
        for &(p, b) in ch {
            if swapped {
                left_idx.push(b);
                right_idx.push(p);
            } else {
                left_idx.push(p);
                right_idx.push(b);
            }
        }
    }
    if how == 3 {
        for bi in 0..nbuild {
            if !matched[bi].load(std::sync::atomic::Ordering::Relaxed) {
                left_idx.push(-1);
                right_idx.push(bi as i64);
            }
        }
    }
    Ok((
        OutBuf::I64(left_idx).to_pybytes(py),
        OutBuf::I64(right_idx).to_pybytes(py),
    ))
}

fn dec_row_hash(vals: &[i128]) -> u64 {
    let mut h: u64 = 0x243f_6a88_85a3_08d3;
    for &v in vals {
        let hi = ((v as u128) >> 64) as u64;
        h = splitmix64(h ^ (v as u64) ^ hi.rotate_left(23));
    }
    h
}

/// Hash equi-join over multiple decimal128 keys (all keys decimal).
/// Buffers are passed as parallel lists (one entry per key column).
/// how: 0=inner 1=left 2=right 3=full. Rows with any NULL key never match.
#[pyfunction]
fn hash_join_decimal_multi<'py>(
    py: Python<'py>,
    ldata: Vec<Bound<'py, PyAny>>,
    lvalidity: Vec<Bound<'py, PyAny>>,
    lhas: Vec<bool>,
    lvoff: Vec<i64>,
    rdata: Vec<Bound<'py, PyAny>>,
    rvalidity: Vec<Bound<'py, PyAny>>,
    rhas: Vec<bool>,
    rvoff: Vec<i64>,
    how: i64,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let nk = ldata.len();
    if nk == 0 || rdata.len() != nk || lvalidity.len() != nk || rvalidity.len() != nk
        || lhas.len() != nk || rhas.len() != nk || lvoff.len() != nk || rvoff.len() != nk
        || !(0..=3).contains(&how)
    {
        return Err(PyValueError::new_err("hash_join_decimal_multi: bad args"));
    }
    // Collect per-key (value, is_null) columns for each side.
    let collect = |datas: &Vec<Bound<'py, PyAny>>, vals: &Vec<Bound<'py, PyAny>>, hass: &Vec<bool>, voffs: &Vec<i64>| -> PyResult<(Vec<i128>, Vec<bool>, usize)> {
        let mut flat: Vec<i128> = Vec::new();
        let mut rownull: Vec<bool> = Vec::new();
        let mut nrows: Option<usize> = None;
        for k in 0..nk {
            let dbuf = PyBuffer::<u8>::get_bound(&datas[k])
                .map_err(|_| PyValueError::new_err("hash_join_decimal_multi: bad data"))?;
            if dbuf.shape().len() != 1 || dbuf.shape()[0] % 16 != 0 {
                return Err(PyValueError::new_err("hash_join_decimal_multi: bad data shape"));
            }
            let buf_v: Option<PyBuffer<u8>> = if hass[k] {
                Some(PyBuffer::<u8>::get_bound(&vals[k])
                    .map_err(|_| PyValueError::new_err("hash_join_decimal_multi: bad validity"))?)
            } else {
                None
            };
            let n = dbuf.shape()[0] / 16;
            match nrows {
                None => {
                    nrows = Some(n);
                    rownull = vec![false; n];
                }
                Some(prev) if prev != n => {
                    return Err(PyValueError::new_err("hash_join_decimal_multi: length mismatch"));
                }
                _ => {}
            }
            let infos = decimal_infos(
                dbuf.buf_ptr() as usize,
                buf_v.as_ref().map(|b| b.buf_ptr() as usize).unwrap_or(0),
                hass[k],
                voffs[k] as usize,
                n,
            );
            if k == 0 {
                flat = Vec::with_capacity(n * nk);
            }
            for (i, (v, null)) in infos.into_iter().enumerate() {
                if null {
                    rownull[i] = true;
                }
                flat.push(v);
            }
            // flat is column-major so far; transpose handled below by
            // rebuilding row-major from per-column blocks.
            let _ = &dbuf;
        }
        // flat currently column-major (key-major blocks of n). Transpose
        // to row-major (row * nk + key).
        let n = nrows.unwrap_or(0);
        let mut rowmajor: Vec<i128> = vec![0; n * nk];
        for k in 0..nk {
            for i in 0..n {
                rowmajor[i * nk + k] = flat[k * n + i];
            }
        }
        Ok((rowmajor, rownull, n))
    };
    let (lkeys, lnull, nl) = collect(&ldata, &lvalidity, &lhas, &lvoff)?;
    let (rkeys, rnull, nr) = collect(&rdata, &rvalidity, &rhas, &rvoff)?;
    if nl > u32::MAX as usize || nr > u32::MAX as usize {
        return Err(PyValueError::new_err("hash_join_decimal_multi: too many rows"));
    }
    let swapped = how == 2;
    let (build_keys, build_null, probe_keys, probe_null, nbuild, nprobe) = if swapped {
        (&lkeys, &lnull, &rkeys, &rnull, nl, nr)
    } else {
        (&rkeys, &rnull, &lkeys, &lnull, nr, nl)
    };
    let pool = get_pool();
    let threads = pool.current_num_threads().max(1);
    let nshards = threads.min(nbuild.max(1)).min(64);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nshards];
    for i in 0..nbuild {
        if build_null[i] {
            continue;
        }
        let row = &build_keys[i * nk..(i + 1) * nk];
        buckets[(dec_row_hash(row) % nshards as u64) as usize].push(i as u32);
    }
    type DecKey = Vec<i128>;
    let build_maps: Vec<std::collections::HashMap<DecKey, Vec<u32>, std::hash::BuildHasherDefault<FxHasher>>> =
        pool.install(|| {
            buckets
                .par_iter()
                .map(|bucket| {
                    let mut map: std::collections::HashMap<DecKey, Vec<u32>, std::hash::BuildHasherDefault<FxHasher>> =
                        std::collections::HashMap::default();
                    for &bi in bucket {
                        let row = &build_keys[bi as usize * nk..(bi as usize + 1) * nk];
                        map.entry(row.to_vec()).or_default().push(bi);
                    }
                    map
                })
                .collect::<Vec<_>>()
        });
    let track_matched = how == 3;
    let matched: Vec<std::sync::atomic::AtomicBool> = (0..nbuild)
        .map(|_| std::sync::atomic::AtomicBool::new(false))
        .collect();
    let chunks_out: Vec<Vec<(i64, i64)>> = pool.install(|| {
        (0..nprobe as u32)
            .collect::<Vec<u32>>()
            .par_chunks(8192)
            .map(|rows| {
                let mut out: Vec<(i64, i64)> = Vec::new();
                for &pi in rows {
                    let pi_us = pi as usize;
                    if probe_null[pi_us] {
                        if how != 0 {
                            out.push((pi as i64, -1));
                        }
                        continue;
                    }
                    let row = &probe_keys[pi_us * nk..(pi_us + 1) * nk];
                    let shard = (dec_row_hash(row) % nshards as u64) as usize;
                    match build_maps[shard].get(row) {
                        Some(matches) => {
                            for &bi in matches {
                                if track_matched {
                                    matched[bi as usize].store(true, std::sync::atomic::Ordering::Relaxed);
                                }
                                out.push((pi as i64, bi as i64));
                            }
                        }
                        None => {
                            if how != 0 {
                                out.push((pi as i64, -1));
                            }
                        }
                    }
                }
                out
            })
            .collect::<Vec<_>>()
    });
    let mut left_idx: Vec<i64> = Vec::new();
    let mut right_idx: Vec<i64> = Vec::new();
    for ch in &chunks_out {
        for &(p, b) in ch {
            if swapped {
                left_idx.push(b);
                right_idx.push(p);
            } else {
                left_idx.push(p);
                right_idx.push(b);
            }
        }
    }
    if how == 3 {
        for bi in 0..nbuild {
            if !matched[bi].load(std::sync::atomic::Ordering::Relaxed) {
                left_idx.push(-1);
                right_idx.push(bi as i64);
            }
        }
    }
    Ok((
        OutBuf::I64(left_idx).to_pybytes(py),
        OutBuf::I64(right_idx).to_pybytes(py),
    ))
}


fn col_to_f64_exact(col: &ColSlice<'_>) -> Vec<f64> {
    match col {
        ColSlice::F32(s) => s.iter().map(|v| *v as f64).collect(),
        ColSlice::F64(s) => s.to_vec(),
        ColSlice::I64(s) => s.iter().map(|v| *v as f64).collect(),
        ColSlice::I32(s) => s.iter().map(|v| *v as f64).collect(),
        ColSlice::U64(s) => s.iter().map(|v| *v as f64).collect(),
        ColSlice::U32(s) => s.iter().map(|v| *v as f64).collect(),
        ColSlice::I16(s) => s.iter().map(|v| *v as f64).collect(),
        ColSlice::U16(s) => s.iter().map(|v| *v as f64).collect(),
        ColSlice::I8(s) => s.iter().map(|v| *v as f64).collect(),
        ColSlice::U8(s) => s.iter().map(|v| *v as f64).collect(),
    }
}

fn select_typed<T: Copy + Send + Sync + Default + 'static>(
    cond: &[u8],
    a: &[T],
    b: &[T],
) -> Vec<T> {
    if cond.len() < 262144 {
        return cond
            .iter()
            .zip(a.iter())
            .zip(b.iter())
            .map(|((&m, &x), &y)| if m != 0 { x } else { y })
            .collect();
    }
    let mut out: Vec<T> = vec![T::default(); cond.len()];
    get_pool().install(|| {
        out.par_chunks_mut(8192)
            .zip(cond.par_chunks(8192))
            .zip(a.par_chunks(8192))
            .zip(b.par_chunks(8192))
            .for_each(|(((oc, c), aa), bb)| {
                for ((o, &m), (&x, &y)) in oc.iter_mut().zip(c.iter()).zip(aa.iter().zip(bb.iter())) {
                    *o = if m != 0 { x } else { y };
                }
            })
    });
    out
}

fn select_f64_from(cond: &[u8], a: &ColSlice<'_>, b: &ColSlice<'_>) -> Vec<f64> {
    let av = col_to_f64_exact(a);
    let bv = col_to_f64_exact(b);
    select_typed::<f64>(cond, &av, &bv)
}

fn col_is_u64(col: &ColSlice<'_>) -> bool {
    matches!(col, ColSlice::U64(_))
}

fn col_is_signed_int(col: &ColSlice<'_>) -> bool {
    matches!(
        col,
        ColSlice::I64(_) | ColSlice::I32(_) | ColSlice::I16(_) | ColSlice::I8(_)
    )
}

/// CASE blend: out[i] = then[i] if cond[i] != 0 else else[i], computed
/// in parallel over typed numeric/bool-as-u8 buffers. Same-type inputs
/// keep their exact type (zero-copy conversion); mismatched int types
/// promote to i64 (u64) and any float involvement promotes to f64.
/// Returns (bytes, tag).
#[pyfunction]
fn select_mask<'py>(
    py: Python<'py>,
    cond_obj: Bound<'py, PyAny>,
    then_obj: Bound<'py, PyAny>,
    else_obj: Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyBytes>, String)> {
    let cbuf = PyBuffer::<u8>::get_bound(&cond_obj)
        .map_err(|_| PyValueError::new_err("select_mask: bad cond"))?;
    if cbuf.shape().len() != 1 || !cbuf.is_c_contiguous() {
        return Err(PyValueError::new_err("select_mask: bad cond shape"));
    }
    let n = cbuf.shape()[0];
    let cond: &[u8] = unsafe { std::slice::from_raw_parts(cbuf.buf_ptr() as *const u8, n) };
    let tbuf = column_buf(&then_obj)?;
    let ebuf = column_buf(&else_obj)?;
    if tbuf.len() != n || ebuf.len() != n {
        return Err(PyValueError::new_err("select_mask: length mismatch"));
    }
    let tcol = col_slice(&tbuf);
    let ecol = col_slice(&ebuf);
    let _keep = (&cbuf, &tbuf, &ebuf);
    let out: OutBuf = match (&tcol, &ecol) {
        (ColSlice::F32(a), ColSlice::F32(b)) => OutBuf::F32(select_typed::<f32>(cond, a, b)),
        (ColSlice::F64(a), ColSlice::F64(b)) => OutBuf::F64(select_typed::<f64>(cond, a, b)),
        (ColSlice::I64(a), ColSlice::I64(b)) => OutBuf::I64(select_typed::<i64>(cond, a, b)),
        (ColSlice::I32(a), ColSlice::I32(b)) => OutBuf::I32(select_typed::<i32>(cond, a, b)),
        (ColSlice::U64(a), ColSlice::U64(b)) => OutBuf::U64(select_typed::<u64>(cond, a, b)),
        (ColSlice::U32(a), ColSlice::U32(b)) => OutBuf::U32(select_typed::<u32>(cond, a, b)),
        (ColSlice::I16(a), ColSlice::I16(b)) => OutBuf::I16(select_typed::<i16>(cond, a, b)),
        (ColSlice::U16(a), ColSlice::U16(b)) => OutBuf::U16(select_typed::<u16>(cond, a, b)),
        (ColSlice::I8(a), ColSlice::I8(b)) => OutBuf::I8(select_typed::<i8>(cond, a, b)),
        (ColSlice::U8(a), ColSlice::U8(b)) => OutBuf::U8(select_typed::<u8>(cond, a, b)),
        _ => {
            let t_int = col_is_int_kind(&tcol);
            let e_int = col_is_int_kind(&ecol);
            if t_int && e_int {
                let u64_mix = col_is_u64(&tcol) || col_is_u64(&ecol);
                let signed_mix = col_is_signed_int(&tcol) || col_is_signed_int(&ecol);
                if u64_mix && signed_mix {
                    OutBuf::F64(select_f64_from(cond, &tcol, &ecol))
                } else if u64_mix {
                    // Convert via exact match on the unsigned values.
                    let conv = |c: &ColSlice<'_>| -> Vec<u64> {
                        match c {
                            ColSlice::U64(s) => s.to_vec(),
                            ColSlice::U32(s) => s.iter().map(|v| *v as u64).collect(),
                            ColSlice::U16(s) => s.iter().map(|v| *v as u64).collect(),
                            ColSlice::U8(s) => s.iter().map(|v| *v as u64).collect(),
                            _ => col_to_i64s(c).iter().map(|v| *v as u64).collect(),
                        }
                    };
                    let av = conv(&tcol);
                    let bv = conv(&ecol);
                    OutBuf::U64(select_typed::<u64>(cond, &av, &bv))
                } else {
                    let av = col_to_i64s(&tcol);
                    let bv = col_to_i64s(&ecol);
                    OutBuf::I64(select_typed::<i64>(cond, &av, &bv))
                }
            } else {
                OutBuf::F64(select_f64_from(cond, &tcol, &ecol))
            }
        }
    };
    let tag = out.tag().to_string();
    Ok((out.to_pybytes(py), tag))
}


fn f64_from_ord_key(ord: u64) -> f64 {
    let bits = if ord >> 63 == 1 { ord ^ (1u64 << 63) } else { !ord };
    f64::from_bits(bits)
}

struct MedianWindow {
    low: std::collections::BinaryHeap<u64>,
    high: std::collections::BinaryHeap<std::cmp::Reverse<u64>>,
    delayed: std::collections::HashMap<u64, i32>,
    low_size: usize,
    high_size: usize,
}

impl MedianWindow {
    fn new() -> Self {
        MedianWindow {
            low: std::collections::BinaryHeap::new(),
            high: std::collections::BinaryHeap::new(),
            delayed: std::collections::HashMap::new(),
            low_size: 0,
            high_size: 0,
        }
    }

    fn prune_low(&mut self) {
        while let Some(&top) = self.low.peek() {
            match self.delayed.get(&top) {
                Some(&c) if c > 0 => {
                    self.low.pop();
                    if c == 1 {
                        self.delayed.remove(&top);
                    } else {
                        self.delayed.insert(top, c - 1);
                    }
                }
                _ => break,
            }
        }
    }

    fn prune_high(&mut self) {
        while let Some(&std::cmp::Reverse(top)) = self.high.peek() {
            match self.delayed.get(&top) {
                Some(&c) if c > 0 => {
                    self.high.pop();
                    if c == 1 {
                        self.delayed.remove(&top);
                    } else {
                        self.delayed.insert(top, c - 1);
                    }
                }
                _ => break,
            }
        }
    }

    fn balance(&mut self) {
        self.prune_low();
        self.prune_high();
        if self.low_size > self.high_size + 1 {
            if let Some(v) = self.low.pop() {
                self.high.push(std::cmp::Reverse(v));
                self.low_size -= 1;
                self.high_size += 1;
            }
            self.prune_low();
        } else if self.low_size < self.high_size {
            if let Some(std::cmp::Reverse(v)) = self.high.pop() {
                self.low.push(v);
                self.high_size -= 1;
                self.low_size += 1;
            }
            self.prune_high();
        }
    }

    fn add(&mut self, v: u64) {
        self.prune_low();
        match self.low.peek() {
            Some(&top) if v <= top => {
                self.low.push(v);
                self.low_size += 1;
            }
            Some(_) => {
                self.high.push(std::cmp::Reverse(v));
                self.high_size += 1;
            }
            None => {
                self.low.push(v);
                self.low_size += 1;
            }
        }
        self.balance();
    }

    fn remove(&mut self, v: u64) {
        // Decide the side from the cleaned tops BEFORE marking the
        // lazy deletion, or pruning a delayed duplicate top would
        // corrupt the size accounting.
        self.prune_low();
        self.prune_high();
        let in_low = match self.low.peek() {
            Some(&top) => v <= top,
            None => false,
        };
        *self.delayed.entry(v).or_insert(0) += 1;
        if in_low {
            self.low_size -= 1;
        } else {
            self.high_size -= 1;
        }
        self.prune_low();
        self.prune_high();
        self.balance();
    }

    fn median(&mut self) -> f64 {
        self.prune_low();
        self.prune_high();
        let lo_top = f64_from_ord_key(*self.low.peek().unwrap());
        if self.low_size > self.high_size {
            lo_top
        } else {
            let hi_top = f64_from_ord_key(self.high.peek().unwrap().0);
            (lo_top + hi_top) / 2.0
        }
    }

    fn len(&self) -> usize {
        self.low_size + self.high_size
    }
}

fn rolling_median_sorted(
    vals: &[f64],
    left: usize,
    right: usize,
    min_periods: usize,
) -> Vec<f64> {
    // Sorted-Vec sliding median: O(w) memmove per step but tiny
    // constants; best for narrow windows.
    let n = vals.len();
    let mut out = vec![f64::NAN; n];
    let mut sorted: Vec<f64> = Vec::new();
    let mut lo = 0usize;
    let mut hi_excl = 0usize;
    for i in 0..n {
        let want_lo = i.saturating_sub(left);
        let want_hi = (i + right + 1).min(n);
        while hi_excl < want_hi {
            let v = vals[hi_excl];
            if !v.is_nan() {
                let pos = sorted.partition_point(|&x| x < v);
                sorted.insert(pos, v);
            }
            hi_excl += 1;
        }
        while lo < want_lo {
            let v = vals[lo];
            if !v.is_nan() {
                let pos = sorted.partition_point(|&x| x < v);
                if pos < sorted.len() && sorted[pos] == v {
                    sorted.remove(pos);
                }
            }
            lo += 1;
        }
        let c = sorted.len();
        if c >= min_periods {
            out[i] = if c % 2 == 1 {
                sorted[c / 2]
            } else {
                (sorted[c / 2 - 1] + sorted[c / 2]) / 2.0
            };
        }
    }
    out
}

fn rolling_median_heap(
    vals: &[f64],
    left: usize,
    right: usize,
    min_periods: usize,
) -> Vec<f64> {
    let n = vals.len();
    let mut out = vec![f64::NAN; n];
    let mut window = MedianWindow::new();
    let mut lo = 0usize;
    let mut hi_excl = 0usize;
    // Reserve roughly the window width to avoid early reallocations.
    let cap = (left + right + 1).min(n.max(1));
    window.low.reserve(cap);
    window.high.reserve(cap);
    for i in 0..n {
        let want_lo = i.saturating_sub(left);
        let want_hi = (i + right + 1).min(n);
        while lo < want_lo {
            let v = vals[lo];
            if !v.is_nan() {
                window.remove(float_norm_key(v, true).1);
            }
            lo += 1;
        }
        while hi_excl < want_hi {
            let v = vals[hi_excl];
            if !v.is_nan() {
                window.add(float_norm_key(v, true).1);
            }
            hi_excl += 1;
        }
        if window.len() >= min_periods {
            out[i] = window.median();
        }
    }
    out
}
fn rolling_typed3<T: KernelScalar>(
    slice: &[T],
    left: usize,
    right: usize,
    min_periods: usize,
    mode: i64,
    ddof: f64,
) -> Vec<f64> {
    let n = slice.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 {
        return out;
    }
    let vals: Vec<f64> = slice.iter().map(|v| v.to_f64()).collect();
    if mode == 7 {
        // Narrow windows: sorted-Vec memmove wins on constants.
        // Wide windows: two-heap O(n log w) wins asymptotically.
        return if left + right < 1024 {
            rolling_median_sorted(&vals, left, right, min_periods)
        } else {
            rolling_median_heap(&vals, left, right, min_periods)
        };
    }
    if mode == 2 || mode == 6 {
        // Sliding Welford (add/remove) avoids prefix-sum cancellation
        // that would turn exactly-zero variances into ~1e-7 stds.
        let mut cnt = 0.0f64;
        let mut mean = 0.0f64;
        let mut m2 = 0.0f64;
        let mut lo = 0usize;
        let mut hi_excl = 0usize;
        for i in 0..n {
            let want_lo = i.saturating_sub(left);
            let want_hi = (i + right + 1).min(n);
            // Remove leaving values before adding entering ones so
            // single-element windows keep an exactly-zero M2.
            while lo < want_lo {
                let v = vals[lo];
                if !v.is_nan() {
                    if cnt <= 1.0 {
                        cnt = 0.0;
                        mean = 0.0;
                        m2 = 0.0;
                    } else {
                        let new_mean = (mean * cnt - v) / (cnt - 1.0);
                        m2 -= (v - mean) * (v - new_mean);
                        if m2 < 0.0 && m2 > -1e-12 {
                            m2 = 0.0;
                        }
                        mean = new_mean;
                        cnt -= 1.0;
                        if cnt == 1.0 {
                            m2 = 0.0;
                        }
                    }
                }
                lo += 1;
            }
            while hi_excl < want_hi {
                let v = vals[hi_excl];
                if !v.is_nan() {
                    cnt += 1.0;
                    let delta = v - mean;
                    mean += delta / cnt;
                    m2 += delta * (v - mean);
                }
                hi_excl += 1;
            }
            if cnt >= min_periods as f64 {
                let den = cnt - ddof;
                if den > 0.0 {
                    let var = (m2 / den).max(0.0);
                    out[i] = if mode == 2 { var.sqrt() } else { var };
                }
            }
        }
        return out;
    }
    let mut filled: Vec<f64> = Vec::with_capacity(n);
    let mut valid: Vec<f64> = Vec::with_capacity(n);
    for &f in &vals {
        if f.is_nan() {
            filled.push(0.0);
            valid.push(0.0);
        } else {
            filled.push(f);
            valid.push(1.0);
        }
    }
    let psum = col_scan::<f64>(&filled, 0);
    let pcnt = col_scan::<f64>(&valid, 0);
    let range_sum = |p: &[f64], lo: usize, hi: usize| -> f64 {
        p[hi] - if lo > 0 { p[lo - 1] } else { 0.0 }
    };
    if mode == 3 || mode == 4 {
        let mut deque: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        let mut hi_excl = 0usize;
        for i in 0..n {
            let lo = i.saturating_sub(left);
            let want_hi = (i + right + 1).min(n);
            while hi_excl < want_hi {
                let idx = hi_excl;
                let v = vals[idx];
                if !v.is_nan() {
                    if mode == 3 {
                        while deque.back().map(|&b| vals[b] >= v).unwrap_or(false) {
                            deque.pop_back();
                        }
                    } else {
                        while deque.back().map(|&b| vals[b] <= v).unwrap_or(false) {
                            deque.pop_back();
                        }
                    }
                    deque.push_back(idx);
                }
                hi_excl += 1;
            }
            while deque.front().map(|&f| f < lo).unwrap_or(false) {
                deque.pop_front();
            }
            let c = range_sum(&pcnt, lo, want_hi - 1);
            if c >= min_periods as f64 {
                if let Some(&f) = deque.front() {
                    out[i] = vals[f];
                }
            }
        }
        return out;
    }
    out.par_chunks_mut(8192).enumerate().for_each(|(ci, chunk)| {
        let r0 = ci * 8192;
        for (ri, o) in chunk.iter_mut().enumerate() {
            let i = r0 + ri;
            let lo = i.saturating_sub(left);
            let hi = (i + right).min(n - 1);
            let s = range_sum(&psum, lo, hi);
            let c = range_sum(&pcnt, lo, hi);
            if mode == 5 {
                // pandas count masks on window row count (incl. NaNs),
                // not on the valid count.
                if (hi - lo + 1) >= min_periods {
                    *o = c;
                }
            } else if c >= min_periods as f64 {
                *o = match mode {
                    0 => s,
                    1 => s / c,
                    _ => f64::NAN,
                };
            }
        }
    });
    out
}

/// Generalized rolling aggregations over [i-left, i+right] extents
/// (trailing: right=0; centered: left=window//2, right=window-1-left;
/// expanding: left>=n). Pandas semantics: NaN-skipping, min_periods on
/// the non-NaN count, float64 output (NaN below min_periods).
/// mode: 0=sum 1=mean 2=std 3=min 4=max 5=count 6=var 7=median
#[pyfunction]
fn parallel_rolling3<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    left: i64,
    right: i64,
    min_periods: i64,
    mode: i64,
    ddof: f64,
) -> PyResult<(Vec<Bound<'py, PyBytes>>, Vec<String>)> {
    if left < 0 || right < 0 || min_periods < 1 || !(0..=7).contains(&mode) || ddof.is_nan() || ddof < 0.0 {
        return Err(PyValueError::new_err("parallel_rolling3: bad args"));
    }
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let (left_u, right_u, mp_u) = (left as usize, right as usize, min_periods as usize);
    let outs: Vec<OutBuf> = get_pool().install(|| {
        cols.iter()
            .map(|col| {
                let v: Vec<f64> = match col {
                    ColSlice::F32(s) => rolling_typed3(s, left_u, right_u, mp_u, mode, ddof),
                    ColSlice::F64(s) => rolling_typed3(s, left_u, right_u, mp_u, mode, ddof),
                    ColSlice::I64(s) => rolling_typed3(s, left_u, right_u, mp_u, mode, ddof),
                    ColSlice::I32(s) => rolling_typed3(s, left_u, right_u, mp_u, mode, ddof),
                    ColSlice::U64(s) => rolling_typed3(s, left_u, right_u, mp_u, mode, ddof),
                    ColSlice::U32(s) => rolling_typed3(s, left_u, right_u, mp_u, mode, ddof),
                    ColSlice::I16(s) => rolling_typed3(s, left_u, right_u, mp_u, mode, ddof),
                    ColSlice::U16(s) => rolling_typed3(s, left_u, right_u, mp_u, mode, ddof),
                    ColSlice::I8(s) => rolling_typed3(s, left_u, right_u, mp_u, mode, ddof),
                    ColSlice::U8(s) => rolling_typed3(s, left_u, right_u, mp_u, mode, ddof),
                };
                OutBuf::F64(v)
            })
            .collect::<Vec<OutBuf>>()
    });
    let tags: Vec<String> = outs.iter().map(|o| o.tag().to_string()).collect();
    let bytes: Vec<Bound<'py, PyBytes>> = outs.iter().map(|o| o.to_pybytes(py)).collect();
    Ok((bytes, tags))
}


fn ewm_times_col<T: KernelScalar>(
    slice: &[T],
    times: &[i64],
    base: f64,
    halflife_ns: f64,
    ignore_na: bool,
    min_periods: usize,
) -> Vec<f64> {
    // pandas ewm(times=...) mean, adjust=True: per-step decay
    // base^(dt/halflife) with base = 1-alpha_param (0.5 if halflife
    // alone). ignore_na=False decays state at every step by the
    // step dt; ignore_na=True decays only on valid steps by the dt
    // since the previous valid observation.
    let n = slice.len();
    let mut out = vec![f64::NAN; n];
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut cnt: usize = 0;
    let mut prev_t: i64 = 0;
    let mut started = false;
    for i in 0..n {
        let v = slice[i].to_f64();
        let t = times[i];
        if ignore_na {
            if !v.is_nan() {
                if started {
                    // pandas precomputes per-step alphas from consecutive
                    // row times; ignore_na only skips decaying on NaN
                    // rows themselves, it does not accumulate dt.
                    let d = base.powf((t - prev_t) as f64 / halflife_ns);
                    num *= d;
                    den *= d;
                }
                num += v;
                den += 1.0;
                cnt += 1;
                started = true;
            }
            prev_t = t;
        } else {
            if i > 0 {
                let d = base.powf((t - prev_t) as f64 / halflife_ns);
                num *= d;
                den *= d;
            }
            prev_t = t;
            if !v.is_nan() {
                num += v;
                den += 1.0;
                cnt += 1;
                started = true;
            }
        }
        if started && cnt >= min_periods && den > 0.0 {
            out[i] = num / den;
        }
    }
    out
}

/// Parallel irregular-spacing EWM mean (adjust=True semantics).
#[pyfunction]
fn parallel_ewm_times<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    times_obj: Bound<'py, PyAny>,
    base: f64,
    halflife_ns: f64,
    min_periods: i64,
    ignore_na: bool,
) -> PyResult<(Vec<Bound<'py, PyBytes>>, Vec<String>)> {
    if base.is_nan() || base < 0.0 || base > 1.0 || halflife_ns.is_nan() || (halflife_ns <= 0.0) || min_periods < 0 {
        return Err(PyValueError::new_err("parallel_ewm_times: bad args"));
    }
    let tbuf = PyBuffer::<i64>::get_bound(&times_obj)
        .map_err(|_| PyValueError::new_err("parallel_ewm_times: bad times"))?;
    if tbuf.shape().len() != 1 {
        return Err(PyValueError::new_err("parallel_ewm_times: bad times shape"));
    }
    let n = tbuf.shape()[0];
    let times: &[i64] = unsafe { std::slice::from_raw_parts(tbuf.buf_ptr() as *const i64, n) };
    let _keep_t = &tbuf;
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    if cols.iter().any(|c| c.len() != n) {
        return Err(PyValueError::new_err("parallel_ewm_times: length mismatch"));
    }
    let outs: Vec<OutBuf> = get_pool().install(|| {
        cols.iter()
            .map(|col| {
                let v: Vec<f64> = match col {
                    ColSlice::F32(s) => ewm_times_col(s, times, base, halflife_ns, ignore_na, min_periods as usize),
                    ColSlice::F64(s) => ewm_times_col(s, times, base, halflife_ns, ignore_na, min_periods as usize),
                    ColSlice::I64(s) => ewm_times_col(s, times, base, halflife_ns, ignore_na, min_periods as usize),
                    ColSlice::I32(s) => ewm_times_col(s, times, base, halflife_ns, ignore_na, min_periods as usize),
                    ColSlice::U64(s) => ewm_times_col(s, times, base, halflife_ns, ignore_na, min_periods as usize),
                    ColSlice::U32(s) => ewm_times_col(s, times, base, halflife_ns, ignore_na, min_periods as usize),
                    ColSlice::I16(s) => ewm_times_col(s, times, base, halflife_ns, ignore_na, min_periods as usize),
                    ColSlice::U16(s) => ewm_times_col(s, times, base, halflife_ns, ignore_na, min_periods as usize),
                    ColSlice::I8(s) => ewm_times_col(s, times, base, halflife_ns, ignore_na, min_periods as usize),
                    ColSlice::U8(s) => ewm_times_col(s, times, base, halflife_ns, ignore_na, min_periods as usize),
                };
                OutBuf::F64(v)
            })
            .collect::<Vec<OutBuf>>()
    });
    let tags: Vec<String> = outs.iter().map(|o| o.tag().to_string()).collect();
    let bytes: Vec<Bound<'py, PyBytes>> = outs.iter().map(|o| o.to_pybytes(py)).collect();
    Ok((bytes, tags))
}


struct StrSide {
    off_ptr: usize,
    data_ptr: usize,
    val_ptr: usize,
    has_val: bool,
    voff: usize,
    bcast: bool,
    scalar_ptr: usize,
    scalar_len: usize,
}

impl StrSide {
    #[inline]
    fn slice(&self, i: usize) -> (usize, usize, bool) {
        if self.bcast {
            return (self.scalar_ptr, self.scalar_len, false);
        }
        let start = unsafe { *(self.off_ptr as *const i32).add(i) } as usize;
        let end = unsafe { *(self.off_ptr as *const i32).add(i + 1) } as usize;
        let null = self.has_val
            && unsafe {
                (*(self.val_ptr as *const u8).add((self.voff + i) / 8) >> ((self.voff + i) % 8)) & 1 == 0
            };
        (self.data_ptr + start, end - start, null)
    }
}

/// CASE blend over Arrow string buffers: out[i] is the then-slice if
/// cond[i] != 0 else the else-slice; either side may instead be a
/// broadcast scalar string. Validity follows the chosen side.
/// Returns (offsets i32 bytes, data bytes, validity bytes, has_validity).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn select_mask_strings<'py>(
    py: Python<'py>,
    cond_obj: Bound<'py, PyAny>,
    t_off_obj: Bound<'py, PyAny>,
    t_data_obj: Bound<'py, PyAny>,
    t_val_obj: Bound<'py, PyAny>,
    t_has: bool,
    t_voff: i64,
    e_off_obj: Bound<'py, PyAny>,
    e_data_obj: Bound<'py, PyAny>,
    e_val_obj: Bound<'py, PyAny>,
    e_has: bool,
    e_voff: i64,
    t_bcast: bool,
    e_bcast: bool,
    t_scalar: Vec<u8>,
    e_scalar: Vec<u8>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, bool)> {
    let cbuf = PyBuffer::<u8>::get_bound(&cond_obj)
        .map_err(|_| PyValueError::new_err("select_mask_strings: bad cond"))?;
    if cbuf.shape().len() != 1 || !cbuf.is_c_contiguous() {
        return Err(PyValueError::new_err("select_mask_strings: bad cond shape"));
    }
    let n = cbuf.shape()[0];
    let cond: &[u8] = unsafe { std::slice::from_raw_parts(cbuf.buf_ptr() as *const u8, n) };
    macro_rules! get_side {
        ($off:expr, $data:expr, $val:expr, $has:expr, $voff:expr, $bcast:expr, $scalar:expr) => {{
            let off_buf = PyBuffer::<i32>::get_bound(&$off)
                .map_err(|_| PyValueError::new_err("select_mask_strings: bad offsets"))?;
            let data_buf = PyBuffer::<u8>::get_bound(&$data)
                .map_err(|_| PyValueError::new_err("select_mask_strings: bad data"))?;
            let val_buf: Option<PyBuffer<u8>> = if $has && !$bcast {
                Some(
                    PyBuffer::<u8>::get_bound(&$val)
                        .map_err(|_| PyValueError::new_err("select_mask_strings: bad validity"))?,
                )
            } else {
                None
            };
            if !$bcast && (off_buf.shape().len() != 1 || off_buf.shape()[0] != n + 1) {
                return Err(PyValueError::new_err("select_mask_strings: length mismatch"));
            }
            let side = StrSide {
                off_ptr: off_buf.buf_ptr() as usize,
                data_ptr: data_buf.buf_ptr() as usize,
                val_ptr: val_buf.as_ref().map(|b| b.buf_ptr() as usize).unwrap_or(0),
                has_val: val_buf.is_some(),
                voff: $voff as usize,
                bcast: $bcast,
                scalar_ptr: $scalar.as_ptr() as usize,
                scalar_len: $scalar.len(),
            };
            (side, off_buf, data_buf, val_buf)
        }};
    }
    let (tside, t_off_buf, t_data_buf, t_val_buf) =
        get_side!(t_off_obj, t_data_obj, t_val_obj, t_has, t_voff, t_bcast, t_scalar);
    let (eside, e_off_buf, e_data_buf, e_val_buf) =
        get_side!(e_off_obj, e_data_obj, e_val_obj, e_has, e_voff, e_bcast, e_scalar);
    let _keep = (
        &cbuf, &t_off_buf, &t_data_buf, &t_val_buf, &e_off_buf, &e_data_buf, &e_val_buf,
        &t_scalar, &e_scalar,
    );
    // Chosen (ptr, len, null) per row.
    let chosen: Vec<(usize, usize, bool)> = (0..n)
        .map(|i| {
            if cond[i] != 0 {
                tside.slice(i)
            } else {
                eside.slice(i)
            }
        })
        .collect();
    let mut offsets: Vec<i32> = Vec::with_capacity(n + 1);
    offsets.push(0);
    let mut total: i64 = 0;
    for &(_, len, null) in &chosen {
        if !null {
            total += len as i64;
        }
        if total > i32::MAX as i64 {
            return Err(PyValueError::new_err("select_mask_strings: output too large"));
        }
        offsets.push(total as i32);
    }
    let has_validity = (tside.has_val && !t_bcast) || (eside.has_val && !e_bcast);
    let mut validity: Vec<u8> = if has_validity {
        vec![0u8; n.div_ceil(8)]
    } else {
        Vec::new()
    };
    if has_validity {
        for (i, &(_, _, null)) in chosen.iter().enumerate() {
            if !null {
                validity[i / 8] |= 1u8 << (i % 8);
            }
        }
    }
    let mut data: Vec<u8> = vec![0u8; total as usize];
    if total > 0 {
        let data_ptr = data.as_mut_ptr() as usize;
        // Ranges are disjoint (offsets are monotonic), so parallel
        // row-wise copies through the raw pointer do not race.
        get_pool().install(|| {
            chosen.par_iter().enumerate().for_each(|(i, &(ptr, len, null))| {
                if null || len == 0 {
                    return;
                }
                let dst = data_ptr + offsets[i] as usize;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        ptr as *const u8,
                        dst as *mut u8,
                        len,
                    );
                }
            })
        });
    }
    let to_bytes = |v: &[u8]| PyBytes::new_bound(py, v);
    let off_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            offsets.as_ptr() as *const u8,
            offsets.len() * std::mem::size_of::<i32>(),
        )
    };
    Ok((
        to_bytes(off_bytes),
        to_bytes(&data),
        to_bytes(&validity),
        has_validity,
    ))
}


fn float_norm_key(v: f64, asc: bool) -> (bool, u64) {
    if v.is_nan() {
        return (true, 0);
    }
    let bits = v.to_bits();
    let ord = if bits >> 63 == 1 { !bits } else { bits | (1u64 << 63) };
    (false, if asc { ord } else { !ord })
}

fn sort_norm_key(col: &ColSlice<'_>, i: usize, asc: bool, nat_last: bool) -> (bool, u64) {
    macro_rules! signed {
        ($v:expr) => {{
            let o = ($v as u64) ^ (1u64 << 63);
            (false, if asc { o } else { !o })
        }};
    }
    macro_rules! unsigned {
        ($v:expr) => {{
            let o = $v as u64;
            (false, if asc { o } else { !o })
        }};
    }
    match col {
        ColSlice::F32(s) => float_norm_key(s[i] as f64, asc),
        ColSlice::F64(s) => float_norm_key(s[i], asc),
        ColSlice::I64(s) => {
            let v = s[i];
            if nat_last && v == i64::MIN {
                (true, 0)
            } else {
                signed!(v)
            }
        }
        ColSlice::I32(s) => signed!(s[i] as i64),
        ColSlice::U64(s) => unsigned!(s[i]),
        ColSlice::U32(s) => unsigned!(s[i]),
        ColSlice::I16(s) => signed!(s[i] as i64),
        ColSlice::U16(s) => unsigned!(s[i]),
        ColSlice::I8(s) => signed!(s[i] as i64),
        ColSlice::U8(s) => unsigned!(s[i]),
    }
}

#[derive(Eq, PartialEq)]
struct MergeItem {
    keys: Vec<(bool, u64)>,
    idx: u64,
    run: usize,
}

impl Ord for MergeItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        for ((an, av), (bn, bv)) in self.keys.iter().zip(other.keys.iter()) {
            match (an, bn) {
                (true, false) => return std::cmp::Ordering::Greater,
                (false, true) => return std::cmp::Ordering::Less,
                _ => match av.cmp(bv) {
                    std::cmp::Ordering::Equal => continue,
                    o => return o,
                },
            }
        }
        self.run.cmp(&other.run).then(self.idx.cmp(&other.idx))
    }
}

impl PartialOrd for MergeItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Out-of-core external merge sort over numeric keys: sorts indices in
/// chunk_rows-sized runs spilled to temp files, then k-way merges them
/// with a heap (one record per run held in memory). NaN/NaT keys sort
/// last in both directions. Returns (i64 indices bytes, bytes written).
#[pyfunction]
fn external_argsort<'py>(
    py: Python<'py>,
    keys: Vec<Bound<'py, PyAny>>,
    ascending: Vec<bool>,
    nat_last: Vec<bool>,
    chunk_rows: i64,
    tmp_dir: String,
) -> PyResult<(Bound<'py, PyBytes>, i64)> {
    use std::collections::BinaryHeap;
    use std::io::{BufReader, BufWriter, Read, Write};
    if keys.is_empty()
        || keys.len() != ascending.len()
        || keys.len() != nat_last.len()
        || chunk_rows < 1
    {
        return Err(PyValueError::new_err("external_argsort: bad args"));
    }
    let bufs: Vec<ColBuf> = keys
        .iter()
        .map(column_buf)
        .collect::<PyResult<Vec<ColBuf>>>()?;
    let n = bufs[0].len();
    if bufs.iter().any(|b| b.len() != n) {
        return Err(PyValueError::new_err("external_argsort: key length mismatch"));
    }
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let nk = cols.len();
    let chunk = chunk_rows as usize;
    let rec_size = 8 + nk * 9;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut run_paths: Vec<std::path::PathBuf> = Vec::new();
    let mut run_counts: Vec<usize> = Vec::new();
    let mut written: u64 = 0;
    let cleanup = |paths: &Vec<std::path::PathBuf>| {
        for pth in paths {
            let _ = std::fs::remove_file(pth);
        }
    };
    // Generate runs.
    let gen_result: Result<(), String> = (|| {
        let mut start = 0usize;
        let mut run_no = 0usize;
        while start < n {
            let end = (start + chunk).min(n);
            let mut idx: Vec<u64> = (start..end).map(|i| i as u64).collect();
            idx.sort_unstable_by(|&i, &j| {
                for ((col, asc), nat) in
                    cols.iter().zip(ascending.iter()).zip(nat_last.iter())
                {
                    let (an, av) = sort_norm_key(col, i as usize, *asc, *nat);
                    let (bn, bv) = sort_norm_key(col, j as usize, *asc, *nat);
                    match (an, bn) {
                        (true, false) => return std::cmp::Ordering::Greater,
                        (false, true) => return std::cmp::Ordering::Less,
                        _ => match av.cmp(&bv) {
                            std::cmp::Ordering::Equal => continue,
                            o => return o,
                        },
                    }
                }
                i.cmp(&j)
            });
            let path = std::path::Path::new(&tmp_dir).join(format!(
                "hf_extsort_{}_{}_{}.bin",
                std::process::id(),
                stamp,
                run_no
            ));
            run_paths.push(path.clone());
            run_counts.push(idx.len());
            let file = std::fs::File::create(&path)
                .map_err(|e| format!("external_argsort: create run: {e}"))?;
            let mut w = BufWriter::with_capacity(1 << 20, file);
            let mut rec: Vec<u8> = Vec::with_capacity(rec_size);
            for &row in &idx {
                rec.clear();
                rec.extend_from_slice(&row.to_le_bytes());
                for ((col, asc), nat) in cols.iter().zip(ascending.iter()).zip(nat_last.iter()) {
                    let (is_nan, norm) = sort_norm_key(col, row as usize, *asc, *nat);
                    rec.push(if is_nan { 1 } else { 0 });
                    rec.extend_from_slice(&norm.to_le_bytes());
                }
                w.write_all(&rec)
                    .map_err(|e| format!("external_argsort: write run: {e}"))?;
                written += rec.len() as u64;
            }
            w.flush()
                .map_err(|e| format!("external_argsort: flush run: {e}"))?;
            start = end;
            run_no += 1;
        }
        Ok(())
    })();
    if let Err(e) = gen_result {
        cleanup(&run_paths);
        return Err(PyValueError::new_err(e));
    }
    // K-way merge.
    let merge_result: Result<Vec<i64>, String> = (|| {
        let mut readers: Vec<BufReader<std::fs::File>> = Vec::new();
        for pth in &run_paths {
            let f = std::fs::File::open(pth)
                .map_err(|e| format!("external_argsort: open run: {e}"))?;
            readers.push(BufReader::with_capacity(1 << 20, f));
        }
        let mut remaining: Vec<usize> = run_counts.clone();
        let mut heap: BinaryHeap<std::cmp::Reverse<MergeItem>> = BinaryHeap::new();
        let mut buf: Vec<u8> = vec![0u8; rec_size];
        let read_next = |run: usize,
                             readers: &mut Vec<BufReader<std::fs::File>>,
                             remaining: &mut Vec<usize>,
                             buf: &mut Vec<u8>|
         -> Result<Option<MergeItem>, String> {
            if remaining[run] == 0 {
                return Ok(None);
            }
            readers[run]
                .read_exact(buf)
                .map_err(|e| format!("external_argsort: read run: {e}"))?;
            remaining[run] -= 1;
            let idx = u64::from_le_bytes(buf[0..8].try_into().unwrap());
            let mut keys_v: Vec<(bool, u64)> = Vec::with_capacity(nk);
            for k in 0..nk {
                let base = 8 + k * 9;
                let is_nan = buf[base] != 0;
                let norm = u64::from_le_bytes(buf[base + 1..base + 9].try_into().unwrap());
                keys_v.push((is_nan, norm));
            }
            Ok(Some(MergeItem { keys: keys_v, idx, run }))
        };
        for run in 0..readers.len() {
            if let Some(item) = read_next(run, &mut readers, &mut remaining, &mut buf)? {
                heap.push(std::cmp::Reverse(item));
            }
        }
        let mut out: Vec<i64> = Vec::with_capacity(n);
        while let Some(std::cmp::Reverse(item)) = heap.pop() {
            out.push(item.idx as i64);
            let run = item.run;
            if let Some(next) = read_next(run, &mut readers, &mut remaining, &mut buf)? {
                heap.push(std::cmp::Reverse(next));
            }
        }
        Ok(out)
    })();
    cleanup(&run_paths);
    let out = merge_result.map_err(PyValueError::new_err)?;
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * 8)
    };
    Ok((PyBytes::new_bound(py, bytes), written as i64))
}


trait AsofKey: Copy + PartialOrd + Send + Sync + 'static {
    fn nan_key(self) -> bool;
    fn dist(self, other: Self) -> f64;
}

impl AsofKey for i64 {
    fn nan_key(self) -> bool {
        false
    }
    fn dist(self, other: Self) -> f64 {
        (self as i128 - other as i128).unsigned_abs() as f64
    }
}

impl AsofKey for f64 {
    fn nan_key(self) -> bool {
        self.is_nan()
    }
    fn dist(self, other: Self) -> f64 {
        (self - other).abs()
    }
}

fn asof_typed<T: AsofKey + ZeroKey>(
    probe: &[T],
    by: &[T],
    probe_groups: &[i32],
    by_groups: &[i32],
    direction: i64,
    tol: Option<T>,
) -> Vec<i64> {
    // Group ranges over the (group-sorted) by rows.
    let grouped = !by_groups.is_empty();
    let mut ranges: std::collections::HashMap<i32, (usize, usize)> =
        std::collections::HashMap::new();
    if grouped {
        let mut start = 0usize;
        while start < by_groups.len() {
            let code = by_groups[start];
            let mut end = start + 1;
            while end < by_groups.len() && by_groups[end] == code {
                end += 1;
            }
            if code >= 0 {
                ranges.insert(code, (start, end));
            }
            start = end;
        }
    }
    let find_range = |i: usize| -> Option<(usize, usize)> {
        if !grouped {
            return Some((0, by.len()));
        }
        let code = probe_groups[i];
        if code < 0 {
            return None;
        }
        ranges.get(&code).copied()
    };
    let le = |a: &T, b: &T| -> bool {
        if a.nan_key() {
            false
        } else {
            a <= b
        }
    };
    let lt = |a: &T, b: &T| -> bool {
        if a.nan_key() {
            false
        } else {
            a < b
        }
    };
    probe
        .par_iter()
        .enumerate()
        .map(|(i, &pk)| {
            if pk.nan_key() {
                return -1;
            }
            let Some((rs, re)) = find_range(i) else {
                return -1;
            };
            if rs >= re {
                return -1;
            }
            let seg = &by[rs..re];
            let within_tol = |cand: &T| -> bool {
                match tol {
                    None => true,
                    Some(t) => pk.dist(*cand) <= t.dist(T::zero_key()),
                }
            };
            let back_pos = seg.partition_point(|k| le(k, &pk));
            let back_idx: Option<usize> = if back_pos > 0 {
                Some(back_pos - 1)
            } else {
                None
            };
            let fwd_pos = seg.partition_point(|k| lt(k, &pk));
            let fwd_idx: Option<usize> = if fwd_pos < seg.len() {
                Some(fwd_pos)
            } else {
                None
            };
            let chosen: Option<usize> = match direction {
                0 => back_idx.filter(|&p| within_tol(&seg[p])),
                1 => fwd_idx.filter(|&p| within_tol(&seg[p])),
                _ => {
                    // nearest: closer wins, ties go to the backward side
                    let b_ok = back_idx.filter(|&p| within_tol(&seg[p]));
                    let f_ok = fwd_idx.filter(|&p| within_tol(&seg[p]));
                    match (b_ok, f_ok) {
                        (Some(b), Some(f)) => {
                            if pk.dist(seg[b]) <= pk.dist(seg[f]) {
                                Some(b)
                            } else {
                                Some(f)
                            }
                        }
                        (Some(b), None) => Some(b),
                        (None, Some(f)) => Some(f),
                        (None, None) => None,
                    }
                }
            };
            chosen.map(|p| (rs + p) as i64).unwrap_or(-1)
        })
        .collect()
}

trait ZeroKey {
    fn zero_key() -> Self;
}

impl ZeroKey for i64 {
    fn zero_key() -> Self {
        0
    }
}

impl ZeroKey for f64 {
    fn zero_key() -> Self {
        0.0
    }
}

/// Asof join indices: for each probe key, the index into the sorted
/// by-keys (direction: 0=backward, 1=forward, 2=nearest; ties prefer
/// backward), optionally restricted to a group code and a tolerance
/// distance. -1 when no candidate qualifies. Keys for probe/by must
/// share a type (both i64 or both f64); int64 covers datetime-ns.
#[pyfunction]
fn asof_indices<'py>(
    py: Python<'py>,
    probe_obj: Bound<'py, PyAny>,
    by_obj: Bound<'py, PyAny>,
    probe_groups_obj: Bound<'py, PyAny>,
    by_groups_obj: Bound<'py, PyAny>,
    direction: i64,
    has_tol: bool,
    tol_i64: i64,
    tol_f64: f64,
) -> PyResult<Bound<'py, PyBytes>> {
    if !(0..=2).contains(&direction) {
        return Err(PyValueError::new_err("asof_indices: bad direction"));
    }
    let pbuf = column_buf(&probe_obj)?;
    let bbuf = column_buf(&by_obj)?;
    let read_groups = |obj: &Bound<'py, PyAny>| -> PyResult<Vec<i32>> {
        let gbuf = PyBuffer::<i32>::get_bound(obj)
            .map_err(|_| PyValueError::new_err("asof_indices: bad groups"))?;
        if gbuf.shape().len() != 1 {
            return Err(PyValueError::new_err("asof_indices: bad groups shape"));
        }
        let slice: &[i32] = unsafe {
            std::slice::from_raw_parts(gbuf.buf_ptr() as *const i32, gbuf.shape()[0])
        };
        Ok(slice.to_vec())
    };
    let probe_groups = read_groups(&probe_groups_obj)?;
    let by_groups = read_groups(&by_groups_obj)?;
    if !probe_groups.is_empty() && probe_groups.len() != pbuf.len() {
        return Err(PyValueError::new_err("asof_indices: probe group length mismatch"));
    }
    if !by_groups.is_empty() && by_groups.len() != bbuf.len() {
        return Err(PyValueError::new_err("asof_indices: by group length mismatch"));
    }
    let pcol = col_slice(&pbuf);
    let bcol = col_slice(&bbuf);
    let _keep = (&pbuf, &bbuf);
    let out: Vec<i64> = match (&pcol, &bcol) {
        (ColSlice::F64(p), ColSlice::F64(b)) => asof_typed::<f64>(
            p,
            b,
            &probe_groups,
            &by_groups,
            direction,
            if has_tol { Some(tol_f64) } else { None },
        ),
        (ColSlice::I64(p), ColSlice::I64(b)) => asof_typed::<i64>(
            p,
            b,
            &probe_groups,
            &by_groups,
            direction,
            if has_tol { Some(tol_i64) } else { None },
        ),
        _ => {
            return Err(PyValueError::new_err(
                "asof_indices: probe/by keys must both be i64 or both f64",
            ))
        }
    };
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * 8)
    };
    Ok(PyBytes::new_bound(py, bytes))
}

fn cmp_at_nat(
    col: &ColSlice<'_>,
    i: usize,
    j: usize,
    asc: bool,
    nat_last: bool,
) -> std::cmp::Ordering {
    if nat_last {
        if let ColSlice::I64(s) = col {
            let a = s[i];
            let b = s[j];
            match (a == i64::MIN, b == i64::MIN) {
                (true, true) => return std::cmp::Ordering::Equal,
                (true, false) => return std::cmp::Ordering::Greater,
                (false, true) => return std::cmp::Ordering::Less,
                (false, false) => {}
            }
        }
    }
    col.cmp_at(i, j, asc)
}

/// Parallel argsort with per-key NaT-last handling (i64::MIN sentinel
/// sorts last for flagged keys; float NaN already sorts last).
/// Returns uint32 indices as bytes.
#[pyfunction]
fn parallel_argsort2<'py>(
    py: Python<'py>,
    keys: Vec<Bound<'py, PyAny>>,
    ascending: Vec<bool>,
    nat_last: Vec<bool>,
) -> PyResult<Bound<'py, PyBytes>> {
    if keys.is_empty() || keys.len() != ascending.len() || keys.len() != nat_last.len() {
        return Err(PyValueError::new_err(
            "parallel_argsort2: keys/ascending/nat_last length mismatch",
        ));
    }
    let bufs: Vec<ColBuf> = keys
        .iter()
        .map(column_buf)
        .collect::<PyResult<Vec<ColBuf>>>()?;
    let n = bufs[0].len();
    if bufs.iter().any(|b| b.len() != n) {
        return Err(PyValueError::new_err("parallel_argsort2: key length mismatch"));
    }
    if n > u32::MAX as usize {
        return Err(PyValueError::new_err(
            "parallel_argsort2: too many rows for uint32 indices",
        ));
    }
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let mut idx: Vec<u32> = (0..n as u32).collect();
    get_pool().install(|| {
        idx.par_sort_unstable_by(|&i, &j| {
            for ((col, asc), nat) in cols
                .iter()
                .zip(ascending.iter())
                .zip(nat_last.iter())
            {
                let o = cmp_at_nat(col, i as usize, j as usize, *asc, *nat);
                if o != std::cmp::Ordering::Equal {
                    return o;
                }
            }
            std::cmp::Ordering::Equal
        });
    });
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(idx.as_ptr() as *const u8, idx.len() * 4)
    };
    Ok(PyBytes::new_bound(py, bytes))
}
fn interpolate_col<T: KernelScalar>(
    slice: &[T],
    limit: i64,
    direction: i64,
    area: i64,
) -> Vec<f64> {
    // pandas linear interpolation (position-based): interior runs are
    // linearly interpolated between bracketing valid values; leading
    // runs fill with the first valid value (backward/both only) and
    // trailing runs with the last valid value (forward/both only).
    // limit caps consecutive fills from the direction's side; area
    // restricts to inside (between first/last valid) or outside.
    let n = slice.len();
    let mut out: Vec<f64> = slice.iter().map(|v| v.to_f64()).collect();
    let valid: Vec<usize> = (0..n).filter(|&i| !out[i].is_nan()).collect();
    if valid.is_empty() {
        return out;
    }
    let first = valid[0];
    let last = valid[valid.len() - 1];
    let lim = |run_len: usize| -> usize {
        if limit < 0 {
            run_len
        } else {
            run_len.min(limit as usize)
        }
    };
    if area != 1 {
        // leading run [0, first)
        if (direction == 1 || direction == 2) && first > 0 {
            let cnt = lim(first);
            for p in (first - cnt)..first {
                out[p] = out[first];
            }
        }
        // trailing run (last, n)
        if (direction == 0 || direction == 2) && last + 1 < n {
            let cnt = lim(n - 1 - last);
            for p in (last + 1)..(last + 1 + cnt) {
                out[p] = out[last];
            }
        }
    }
    if area != 2 {
        for w in valid.windows(2) {
            let (a, b) = (w[0], w[1]);
            if b <= a + 1 {
                continue;
            }
            let va = out[a];
            let vb = out[b];
            let span = (b - a) as f64;
            for p in (a + 1)..b {
                let off = p - a;
                let fill_fwd = (direction == 0 || direction == 2)
                    && (limit < 0 || off <= limit as usize);
                let fill_bwd = (direction == 1 || direction == 2)
                    && (limit < 0 || (b - p) <= limit as usize);
                if fill_fwd || fill_bwd {
                    out[p] = va + (vb - va) * (off as f64 / span);
                }
            }
        }
    }
    out
}

/// Parallel linear interpolation of NaNs (pandas semantics).
/// limit: -1 = unlimited. direction: 0=forward 1=backward 2=both.
/// area: 0=none 1=inside 2=outside.
#[pyfunction]
fn parallel_interpolate<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    limit: i64,
    direction: i64,
    area: i64,
) -> PyResult<(Vec<Bound<'py, PyBytes>>, Vec<String>)> {
    if limit < -1 || !(0..=2).contains(&direction) || !(0..=2).contains(&area) {
        return Err(PyValueError::new_err("parallel_interpolate: bad args"));
    }
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let outs: Vec<OutBuf> = get_pool().install(|| {
        cols.iter()
            .map(|col| {
                let v: Vec<f64> = match col {
                    ColSlice::F32(s) => interpolate_col(s, limit, direction, area),
                    ColSlice::F64(s) => interpolate_col(s, limit, direction, area),
                    ColSlice::I64(s) => interpolate_col(s, limit, direction, area),
                    ColSlice::I32(s) => interpolate_col(s, limit, direction, area),
                    ColSlice::U64(s) => interpolate_col(s, limit, direction, area),
                    ColSlice::U32(s) => interpolate_col(s, limit, direction, area),
                    ColSlice::I16(s) => interpolate_col(s, limit, direction, area),
                    ColSlice::U16(s) => interpolate_col(s, limit, direction, area),
                    ColSlice::I8(s) => interpolate_col(s, limit, direction, area),
                    ColSlice::U8(s) => interpolate_col(s, limit, direction, area),
                };
                OutBuf::F64(v)
            })
            .collect::<Vec<OutBuf>>()
    });
    let tags: Vec<String> = outs.iter().map(|o| o.tag().to_string()).collect();
    let bytes: Vec<Bound<'py, PyBytes>> = outs.iter().map(|o| o.to_pybytes(py)).collect();
    Ok((bytes, tags))
}
fn make_np_array<'py>(np: &Bound<'py, pyo3::types::PyModule>, n: usize, dtype_name: &str) -> PyResult<Bound<'py, PyAny>> {
    let dt = np.getattr(dtype_name)?;
    np.getattr("empty")?.call1((n, dt))
}

fn fill_chunk_pair<T: KernelScalar + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<Output = T> + std::ops::Div<Output = T>>(
    out: &mut [T],
    l: &[T],
    r: &[T],
    op: i64,
) {
    match op {
        0 => {
            for ((o, &a), &b) in out.iter_mut().zip(l.iter()).zip(r.iter()) {
                *o = a + b;
            }
        }
        1 => {
            for ((o, &a), &b) in out.iter_mut().zip(l.iter()).zip(r.iter()) {
                *o = a - b;
            }
        }
        2 => {
            for ((o, &a), &b) in out.iter_mut().zip(l.iter()).zip(r.iter()) {
                *o = a * b;
            }
        }
        3 => {
            for ((o, &a), &b) in out.iter_mut().zip(l.iter()).zip(r.iter()) {
                *o = a / b;
            }
        }
        _ => {
            for ((o, &a), &b) in out.iter_mut().zip(l.iter()).zip(r.iter()) {
                *o = T::arith(op, a, b);
            }
        }
    }
}

fn fill_chunk_scalar<T: KernelScalar + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<Output = T> + std::ops::Div<Output = T>>(
    out: &mut [T],
    l: &[T],
    s: T,
    op: i64,
) {
    match op {
        0 => {
            for (o, &a) in out.iter_mut().zip(l.iter()) {
                *o = a + s;
            }
        }
        1 => {
            for (o, &a) in out.iter_mut().zip(l.iter()) {
                *o = a - s;
            }
        }
        2 => {
            for (o, &a) in out.iter_mut().zip(l.iter()) {
                *o = a * s;
            }
        }
        3 => {
            for (o, &a) in out.iter_mut().zip(l.iter()) {
                *o = a / s;
            }
        }
        _ => {
            for (o, &a) in out.iter_mut().zip(l.iter()) {
                *o = T::arith(op, a, s);
            }
        }
    }
}

fn fill_chunk_cmp_pair<T: KernelScalar>(out: &mut [u8], l: &[T], r: &[T], op: i64) {
    match op {
        10 => {
            for ((o, &a), &b) in out.iter_mut().zip(l.iter()).zip(r.iter()) {
                *o = if a == b { 1 } else { 0 };
            }
        }
        11 => {
            for ((o, &a), &b) in out.iter_mut().zip(l.iter()).zip(r.iter()) {
                *o = if a != b { 1 } else { 0 };
            }
        }
        12 => {
            for ((o, &a), &b) in out.iter_mut().zip(l.iter()).zip(r.iter()) {
                *o = if a < b { 1 } else { 0 };
            }
        }
        13 => {
            for ((o, &a), &b) in out.iter_mut().zip(l.iter()).zip(r.iter()) {
                *o = if a <= b { 1 } else { 0 };
            }
        }
        14 => {
            for ((o, &a), &b) in out.iter_mut().zip(l.iter()).zip(r.iter()) {
                *o = if a > b { 1 } else { 0 };
            }
        }
        _ => {
            for ((o, &a), &b) in out.iter_mut().zip(l.iter()).zip(r.iter()) {
                *o = if a >= b { 1 } else { 0 };
            }
        }
    }
}

fn fill_chunk_cmp_scalar<T: KernelScalar>(out: &mut [u8], l: &[T], s: T, op: i64) {
    match op {
        10 => {
            for (o, &a) in out.iter_mut().zip(l.iter()) {
                *o = if a == s { 1 } else { 0 };
            }
        }
        11 => {
            for (o, &a) in out.iter_mut().zip(l.iter()) {
                *o = if a != s { 1 } else { 0 };
            }
        }
        12 => {
            for (o, &a) in out.iter_mut().zip(l.iter()) {
                *o = if a < s { 1 } else { 0 };
            }
        }
        13 => {
            for (o, &a) in out.iter_mut().zip(l.iter()) {
                *o = if a <= s { 1 } else { 0 };
            }
        }
        14 => {
            for (o, &a) in out.iter_mut().zip(l.iter()) {
                *o = if a > s { 1 } else { 0 };
            }
        }
        _ => {
            for (o, &a) in out.iter_mut().zip(l.iter()) {
                *o = if a >= s { 1 } else { 0 };
            }
        }
    }
}

enum BinCol<'a> {
    F64(&'a [f64], Option<&'a [f64]>, Option<f64>),
    F32(&'a [f32], Option<&'a [f32]>, Option<f64>),
    I64(&'a [i64], Option<&'a [i64]>, Option<f64>),
    I32(&'a [i32], Option<&'a [i32]>, Option<f64>),
    U64(&'a [u64], Option<&'a [u64]>, Option<f64>),
    U32(&'a [u32], Option<&'a [u32]>, Option<f64>),
    I16(&'a [i16], Option<&'a [i16]>, Option<f64>),
    U16(&'a [u16], Option<&'a [u16]>, Option<f64>),
    I8(&'a [i8], Option<&'a [i8]>, Option<f64>),
    U8(&'a [u8], Option<&'a [u8]>, Option<f64>),
}
/// Binary arithmetic/comparison writing directly into freshly
/// allocated NumPy arrays (no bytes round-trip). Same-type pair and
/// scalar cases only; errors otherwise (caller falls back). All
/// output arrays are allocated up front, then filled under a single
/// pool install so multi-column frames pay one scheduling round.
#[pyfunction]
fn parallel_binary_np<'py>(
    py: Python<'py>,
    op: i64,
    left: Vec<Bound<'py, PyAny>>,
    right_arrays: Vec<Bound<'py, PyAny>>,
    right_scalars: Vec<f64>,
    use_scalars: bool,
) -> PyResult<(Vec<Bound<'py, PyAny>>, Vec<String>)> {
    #[allow(dead_code)]
    enum Owner {
        F64(PyBuffer<f64>),
        F32(PyBuffer<f32>),
        I64(PyBuffer<i64>),
        I32(PyBuffer<i32>),
        U64(PyBuffer<u64>),
        U32(PyBuffer<u32>),
        I16(PyBuffer<i16>),
        U16(PyBuffer<u16>),
        I8(PyBuffer<i8>),
        U8(PyBuffer<u8>),
    }
    let lbufs: Vec<ColBuf> = left.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let lcols: Vec<ColSlice<'_>> = lbufs.iter().map(col_slice).collect();
    let rbufs: Vec<ColBuf> = if use_scalars {
        Vec::new()
    } else {
        right_arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?
    };
    let rcols: Vec<ColSlice<'_>> = rbufs.iter().map(col_slice).collect();
    if !use_scalars && rcols.len() != lcols.len() {
        return Err(PyValueError::new_err("parallel_binary_np: length mismatch"));
    }
    if use_scalars && right_scalars.len() != lcols.len() {
        return Err(PyValueError::new_err("parallel_binary_np: scalar count mismatch"));
    }
    let is_cmp = op >= 10;
    if !is_cmp && !(0..=6).contains(&op) {
        return Err(PyValueError::new_err("parallel_binary_np: bad op"));
    }
    if is_cmp && !(10..=15).contains(&op) {
        return Err(PyValueError::new_err("parallel_binary_np: bad cmp op"));
    }
    let n = if lcols.is_empty() { 0 } else { lcols[0].len() };
    if lcols.iter().any(|c| c.len() != n) || rcols.iter().any(|c| c.len() != n) {
        return Err(PyValueError::new_err("parallel_binary_np: row mismatch"));
    }
    // kind codes: 0 f64 1 f32 2 i64 3 i32 4 u64 5 u32 6 i16 7 u16 8 i8 9 u8 (data) 10 cmp-u8
    let np_mod = pyo3::types::PyModule::import_bound(py, "numpy")?;
    let mut owners: Vec<(Owner, Bound<'py, PyAny>)> = Vec::with_capacity(lcols.len());
    let mut descs: Vec<(usize, u8)> = Vec::with_capacity(lcols.len());
    let mut tags: Vec<String> = Vec::with_capacity(lcols.len());
    for (ci, lcol) in lcols.iter().enumerate() {
        let scalar: Option<f64> = if use_scalars {
            Some(right_scalars[ci])
        } else {
            None
        };
        if let Some(sv) = scalar {
            if col_is_int_kind(lcol) && sv.fract() != 0.0 {
                return Err(PyValueError::new_err(
                    "parallel_binary_np: non-integral scalar for int column",
                ));
            }
            if op == 6 && col_is_int_kind(lcol) && sv < 0.0 {
                return Err(PyValueError::new_err(
                    "parallel_binary_np: negative pow exponent for int column",
                ));
            }
        }
        if op == 3 && !is_cmp && col_is_int_kind(lcol) {
            return Err(PyValueError::new_err(
                "parallel_binary_np: int truediv unsupported",
            ));
        }
        let rcol_opt: Option<&ColSlice<'_>> =
            if use_scalars { None } else { Some(&rcols[ci]) };
        if !use_scalars {
            let same = matches!(
                (lcol, rcol_opt),
                (ColSlice::F64(_), Some(ColSlice::F64(_)))
                    | (ColSlice::F32(_), Some(ColSlice::F32(_)))
                    | (ColSlice::I64(_), Some(ColSlice::I64(_)))
                    | (ColSlice::I32(_), Some(ColSlice::I32(_)))
                    | (ColSlice::U64(_), Some(ColSlice::U64(_)))
                    | (ColSlice::U32(_), Some(ColSlice::U32(_)))
                    | (ColSlice::I16(_), Some(ColSlice::I16(_)))
                    | (ColSlice::U16(_), Some(ColSlice::U16(_)))
                    | (ColSlice::I8(_), Some(ColSlice::I8(_)))
                    | (ColSlice::U8(_), Some(ColSlice::U8(_)))
            );
            if !same {
                return Err(PyValueError::new_err(
                    "parallel_binary_np: mismatched operand types",
                ));
            }
        }
        macro_rules! alloc_case {
            ($variant:ident, $t:ty, $owner:ident, $dt:literal, $tag:literal, $code:expr) => {{
                let arr = make_np_array(&np_mod, n, $dt)?;
                let buf = PyBuffer::<$t>::get_bound(&arr)
                    .map_err(|_| PyValueError::new_err("parallel_binary_np: bad array"))?;
                descs.push((buf.buf_ptr() as usize, $code));
                owners.push((Owner::$owner(buf), arr));
                $tag.to_string()
            }};
        }
        let tag: String = if is_cmp {
            let arr = make_np_array(&np_mod, n, "uint8")?;
            let buf = PyBuffer::<u8>::get_bound(&arr)
                .map_err(|_| PyValueError::new_err("parallel_binary_np: bad cmp array"))?;
            descs.push((buf.buf_ptr() as usize, 10u8));
            owners.push((Owner::U8(buf), arr));
            match lcol {
                ColSlice::F64(_) => "f64",
                ColSlice::F32(_) => "f32",
                ColSlice::I64(_) => "i64",
                ColSlice::I32(_) => "i32",
                ColSlice::U64(_) => "u64",
                ColSlice::U32(_) => "u32",
                ColSlice::I16(_) => "i16",
                ColSlice::U16(_) => "u16",
                ColSlice::I8(_) => "i8",
                ColSlice::U8(_) => "u8",
            }
            .to_string()
        } else {
            match lcol {
                ColSlice::F64(_) => alloc_case!(F64, f64, F64, "float64", "f64", 0u8),
                ColSlice::F32(_) => alloc_case!(F32, f32, F32, "float32", "f32", 1u8),
                ColSlice::I64(_) => alloc_case!(I64, i64, I64, "int64", "i64", 2u8),
                ColSlice::I32(_) => alloc_case!(I32, i32, I32, "int32", "i32", 3u8),
                ColSlice::U64(_) => alloc_case!(U64, u64, U64, "uint64", "u64", 4u8),
                ColSlice::U32(_) => alloc_case!(U32, u32, U32, "uint32", "u32", 5u8),
                ColSlice::I16(_) => alloc_case!(I16, i16, I16, "int16", "i16", 6u8),
                ColSlice::U16(_) => alloc_case!(U16, u16, U16, "uint16", "u16", 7u8),
                ColSlice::I8(_) => alloc_case!(I8, i8, I8, "int8", "i8", 8u8),
                ColSlice::U8(_) => alloc_case!(U8, u8, U8, "uint8", "u8", 9u8),
            }
        };
        tags.push(tag);
    }
    // Flattened (column, chunk) schedule: one task list across all
    // columns under a single parallel iterator.
    let mut colins: Vec<BinCol<'_>> = Vec::with_capacity(lcols.len());
    for ci in 0..lcols.len() {
        let rcol_opt: Option<&ColSlice<'_>> = if use_scalars { None } else { Some(&rcols[ci]) };
        let scalar: Option<f64> = if use_scalars { Some(right_scalars[ci]) } else { None };
        colins.push(match &lcols[ci] {
            ColSlice::F64(l) => BinCol::F64(l, match rcol_opt { Some(ColSlice::F64(r)) => Some(*r), None => None, _ => return Err(PyValueError::new_err("parallel_binary_np: mismatched operand types")) }, scalar),
            ColSlice::F32(l) => BinCol::F32(l, match rcol_opt { Some(ColSlice::F32(r)) => Some(*r), None => None, _ => return Err(PyValueError::new_err("parallel_binary_np: mismatched operand types")) }, scalar),
            ColSlice::I64(l) => BinCol::I64(l, match rcol_opt { Some(ColSlice::I64(r)) => Some(*r), None => None, _ => return Err(PyValueError::new_err("parallel_binary_np: mismatched operand types")) }, scalar),
            ColSlice::I32(l) => BinCol::I32(l, match rcol_opt { Some(ColSlice::I32(r)) => Some(*r), None => None, _ => return Err(PyValueError::new_err("parallel_binary_np: mismatched operand types")) }, scalar),
            ColSlice::U64(l) => BinCol::U64(l, match rcol_opt { Some(ColSlice::U64(r)) => Some(*r), None => None, _ => return Err(PyValueError::new_err("parallel_binary_np: mismatched operand types")) }, scalar),
            ColSlice::U32(l) => BinCol::U32(l, match rcol_opt { Some(ColSlice::U32(r)) => Some(*r), None => None, _ => return Err(PyValueError::new_err("parallel_binary_np: mismatched operand types")) }, scalar),
            ColSlice::I16(l) => BinCol::I16(l, match rcol_opt { Some(ColSlice::I16(r)) => Some(*r), None => None, _ => return Err(PyValueError::new_err("parallel_binary_np: mismatched operand types")) }, scalar),
            ColSlice::U16(l) => BinCol::U16(l, match rcol_opt { Some(ColSlice::U16(r)) => Some(*r), None => None, _ => return Err(PyValueError::new_err("parallel_binary_np: mismatched operand types")) }, scalar),
            ColSlice::I8(l) => BinCol::I8(l, match rcol_opt { Some(ColSlice::I8(r)) => Some(*r), None => None, _ => return Err(PyValueError::new_err("parallel_binary_np: mismatched operand types")) }, scalar),
            ColSlice::U8(l) => BinCol::U8(l, match rcol_opt { Some(ColSlice::U8(r)) => Some(*r), None => None, _ => return Err(PyValueError::new_err("parallel_binary_np: mismatched operand types")) }, scalar),
        });
    }
    let chunk = 65536usize;
    let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
    for ci in 0..lcols.len() {
        let mut start = 0usize;
        while start < n {
            let len = chunk.min(n - start);
            tasks.push((ci, start, len));
            start += len;
        }
    }
    get_pool().install(|| {
        tasks.par_iter().for_each(|&(ci, start, len)| {
            let (out_ptr, _code) = descs[ci];
            let out_u8: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut u8, len) };
            let _ = out_u8;
            match &colins[ci] {
        BinCol::F64(l, r, scalar) => {
            let out: &mut [f64] = unsafe { std::slice::from_raw_parts_mut((out_ptr + start * std::mem::size_of::<f64>()) as *mut f64, len) };
            let lc = &l[start..start + len];
            if is_cmp { match r {
                Some(r) => fill_chunk_cmp_pair(out_u8, lc, &r[start..start + len], op),
                None => fill_chunk_cmp_scalar(out_u8, lc, <f64>::from_f64(scalar.unwrap()), op),
            } } else { match r {
                Some(r) => fill_chunk_pair(out, lc, &r[start..start + len], op),
                None => fill_chunk_scalar(out, lc, <f64>::from_f64(scalar.unwrap()), op),
            } }
        }
        BinCol::F32(l, r, scalar) => {
            let out: &mut [f32] = unsafe { std::slice::from_raw_parts_mut((out_ptr + start * std::mem::size_of::<f32>()) as *mut f32, len) };
            let lc = &l[start..start + len];
            if is_cmp { match r {
                Some(r) => fill_chunk_cmp_pair(out_u8, lc, &r[start..start + len], op),
                None => fill_chunk_cmp_scalar(out_u8, lc, <f32>::from_f64(scalar.unwrap()), op),
            } } else { match r {
                Some(r) => fill_chunk_pair(out, lc, &r[start..start + len], op),
                None => fill_chunk_scalar(out, lc, <f32>::from_f64(scalar.unwrap()), op),
            } }
        }
        BinCol::I64(l, r, scalar) => {
            let out: &mut [i64] = unsafe { std::slice::from_raw_parts_mut((out_ptr + start * std::mem::size_of::<i64>()) as *mut i64, len) };
            let lc = &l[start..start + len];
            if is_cmp { match r {
                Some(r) => fill_chunk_cmp_pair(out_u8, lc, &r[start..start + len], op),
                None => fill_chunk_cmp_scalar(out_u8, lc, <i64>::from_f64(scalar.unwrap()), op),
            } } else { match r {
                Some(r) => fill_chunk_pair(out, lc, &r[start..start + len], op),
                None => fill_chunk_scalar(out, lc, <i64>::from_f64(scalar.unwrap()), op),
            } }
        }
        BinCol::I32(l, r, scalar) => {
            let out: &mut [i32] = unsafe { std::slice::from_raw_parts_mut((out_ptr + start * std::mem::size_of::<i32>()) as *mut i32, len) };
            let lc = &l[start..start + len];
            if is_cmp { match r {
                Some(r) => fill_chunk_cmp_pair(out_u8, lc, &r[start..start + len], op),
                None => fill_chunk_cmp_scalar(out_u8, lc, <i32>::from_f64(scalar.unwrap()), op),
            } } else { match r {
                Some(r) => fill_chunk_pair(out, lc, &r[start..start + len], op),
                None => fill_chunk_scalar(out, lc, <i32>::from_f64(scalar.unwrap()), op),
            } }
        }
        BinCol::U64(l, r, scalar) => {
            let out: &mut [u64] = unsafe { std::slice::from_raw_parts_mut((out_ptr + start * std::mem::size_of::<u64>()) as *mut u64, len) };
            let lc = &l[start..start + len];
            if is_cmp { match r {
                Some(r) => fill_chunk_cmp_pair(out_u8, lc, &r[start..start + len], op),
                None => fill_chunk_cmp_scalar(out_u8, lc, <u64>::from_f64(scalar.unwrap()), op),
            } } else { match r {
                Some(r) => fill_chunk_pair(out, lc, &r[start..start + len], op),
                None => fill_chunk_scalar(out, lc, <u64>::from_f64(scalar.unwrap()), op),
            } }
        }
        BinCol::U32(l, r, scalar) => {
            let out: &mut [u32] = unsafe { std::slice::from_raw_parts_mut((out_ptr + start * std::mem::size_of::<u32>()) as *mut u32, len) };
            let lc = &l[start..start + len];
            if is_cmp { match r {
                Some(r) => fill_chunk_cmp_pair(out_u8, lc, &r[start..start + len], op),
                None => fill_chunk_cmp_scalar(out_u8, lc, <u32>::from_f64(scalar.unwrap()), op),
            } } else { match r {
                Some(r) => fill_chunk_pair(out, lc, &r[start..start + len], op),
                None => fill_chunk_scalar(out, lc, <u32>::from_f64(scalar.unwrap()), op),
            } }
        }
        BinCol::I16(l, r, scalar) => {
            let out: &mut [i16] = unsafe { std::slice::from_raw_parts_mut((out_ptr + start * std::mem::size_of::<i16>()) as *mut i16, len) };
            let lc = &l[start..start + len];
            if is_cmp { match r {
                Some(r) => fill_chunk_cmp_pair(out_u8, lc, &r[start..start + len], op),
                None => fill_chunk_cmp_scalar(out_u8, lc, <i16>::from_f64(scalar.unwrap()), op),
            } } else { match r {
                Some(r) => fill_chunk_pair(out, lc, &r[start..start + len], op),
                None => fill_chunk_scalar(out, lc, <i16>::from_f64(scalar.unwrap()), op),
            } }
        }
        BinCol::U16(l, r, scalar) => {
            let out: &mut [u16] = unsafe { std::slice::from_raw_parts_mut((out_ptr + start * std::mem::size_of::<u16>()) as *mut u16, len) };
            let lc = &l[start..start + len];
            if is_cmp { match r {
                Some(r) => fill_chunk_cmp_pair(out_u8, lc, &r[start..start + len], op),
                None => fill_chunk_cmp_scalar(out_u8, lc, <u16>::from_f64(scalar.unwrap()), op),
            } } else { match r {
                Some(r) => fill_chunk_pair(out, lc, &r[start..start + len], op),
                None => fill_chunk_scalar(out, lc, <u16>::from_f64(scalar.unwrap()), op),
            } }
        }
        BinCol::I8(l, r, scalar) => {
            let out: &mut [i8] = unsafe { std::slice::from_raw_parts_mut((out_ptr + start * std::mem::size_of::<i8>()) as *mut i8, len) };
            let lc = &l[start..start + len];
            if is_cmp { match r {
                Some(r) => fill_chunk_cmp_pair(out_u8, lc, &r[start..start + len], op),
                None => fill_chunk_cmp_scalar(out_u8, lc, <i8>::from_f64(scalar.unwrap()), op),
            } } else { match r {
                Some(r) => fill_chunk_pair(out, lc, &r[start..start + len], op),
                None => fill_chunk_scalar(out, lc, <i8>::from_f64(scalar.unwrap()), op),
            } }
        }
        BinCol::U8(l, r, scalar) => {
            let out: &mut [u8] = unsafe { std::slice::from_raw_parts_mut((out_ptr + start * std::mem::size_of::<u8>()) as *mut u8, len) };
            let lc = &l[start..start + len];
            if is_cmp { match r {
                Some(r) => fill_chunk_cmp_pair(out_u8, lc, &r[start..start + len], op),
                None => fill_chunk_cmp_scalar(out_u8, lc, <u8>::from_f64(scalar.unwrap()), op),
            } } else { match r {
                Some(r) => fill_chunk_pair(out, lc, &r[start..start + len], op),
                None => fill_chunk_scalar(out, lc, <u8>::from_f64(scalar.unwrap()), op),
            } }
        }
            }
        })
    });
    let outs: Vec<Bound<'py, PyAny>> = owners.into_iter().map(|(_, arr)| arr).collect();
    Ok((outs, tags))
}
fn mode_typed<T: KernelScalar>(slice: &[T]) -> Vec<T> {
    let mut vals: Vec<T> = slice
        .iter()
        .copied()
        .filter(|v| !v.is_nan_val())
        .collect();
    vals.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if vals.is_empty() {
        return Vec::new();
    }
    let mut best: usize = 1;
    let mut run: usize = 1;
    for i in 1..vals.len() {
        if vals[i] == vals[i - 1] {
            run += 1;
            if run > best {
                best = run;
            }
        } else {
            run = 1;
        }
    }
    let mut modes: Vec<T> = Vec::new();
    let mut start = 0usize;
    while start < vals.len() {
        let mut end = start + 1;
        while end < vals.len() && vals[end] == vals[start] {
            end += 1;
        }
        if end - start == best {
            modes.push(vals[start]);
        }
        start = end;
    }
    modes
}

/// Parallel per-column mode (most frequent non-NaN values, sorted).
/// Returns (value bytes per column, dtype tags, mode counts).
#[pyfunction]
fn parallel_mode<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
) -> PyResult<(Vec<Bound<'py, PyBytes>>, Vec<String>, Vec<i64>)> {
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let outs: Vec<OutBuf> = get_pool().install(|| {
        cols.iter()
            .map(|col| match col {
                ColSlice::F32(s) => OutBuf::F32(mode_typed(s)),
                ColSlice::F64(s) => OutBuf::F64(mode_typed(s)),
                ColSlice::I64(s) => OutBuf::I64(mode_typed(s)),
                ColSlice::I32(s) => OutBuf::I32(mode_typed(s)),
                ColSlice::U64(s) => OutBuf::U64(mode_typed(s)),
                ColSlice::U32(s) => OutBuf::U32(mode_typed(s)),
                ColSlice::I16(s) => OutBuf::I16(mode_typed(s)),
                ColSlice::U16(s) => OutBuf::U16(mode_typed(s)),
                ColSlice::I8(s) => OutBuf::I8(mode_typed(s)),
                ColSlice::U8(s) => OutBuf::U8(mode_typed(s)),
            })
            .collect::<Vec<OutBuf>>()
    });
    let mut tags: Vec<String> = Vec::with_capacity(outs.len());
    let mut counts: Vec<i64> = Vec::with_capacity(outs.len());
    let mut bytes: Vec<Bound<'py, PyBytes>> = Vec::with_capacity(outs.len());
    for o in &outs {
        tags.push(o.tag().to_string());
        counts.push(o.len() as i64);
        bytes.push(o.to_pybytes(py));
    }
    Ok((bytes, tags, counts))
}
fn quantile_select_many(
    vals: &mut [f64],
    base: usize,
    targets: &[usize],
    out: &mut Vec<(usize, f64)>,
) {
    if targets.is_empty() {
        return;
    }
    let mid_pos = targets.len() / 2;
    let mid = targets[mid_pos];
    let (left, pivot, right) = vals.select_nth_unstable_by(mid - base, |a, b| a.total_cmp(b));
    let pivot_val = *pivot;
    out.push((mid, pivot_val));
    quantile_select_many(left, base, &targets[..mid_pos], out);
    quantile_select_many(right, mid + 1, &targets[mid_pos + 1..], out);
}

fn quantile_col<T: KernelScalar>(slice: &[T], qs: &[f64], method: i64) -> Vec<f64> {
    let mut vals: Vec<f64> = slice
        .iter()
        .map(|v| v.to_f64())
        .filter(|v| !v.is_nan())
        .collect();
    let n = vals.len();
    if n == 0 {
        return vec![f64::NAN; qs.len()];
    }
    let mut needed: Vec<usize> = Vec::new();
    for &q in qs {
        let pos = q * (n - 1) as f64;
        if method == 4 {
            needed.push((pos.round_ties_even() as usize).min(n - 1));
        } else {
            needed.push(pos.floor() as usize);
            needed.push(pos.ceil() as usize);
        }
    }
    needed.sort_unstable();
    needed.dedup();
    let mut selected: Vec<(usize, f64)> = Vec::with_capacity(needed.len());
    quantile_select_many(&mut vals, 0, &needed, &mut selected);
    selected.sort_unstable_by_key(|&(i, _)| i);
    let at = |idx: usize| -> f64 {
        match selected.binary_search_by_key(&idx, |&(i, _)| i) {
            Ok(p) => selected[p].1,
            Err(_) => f64::NAN,
        }
    };
    qs.iter()
        .map(|&q| {
            let pos = q * (n - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            match method {
                0 => {
                    let frac = pos - lo as f64;
                    if frac == 0.0 || lo == hi {
                        at(lo)
                    } else {
                        at(lo) + (at(hi) - at(lo)) * frac
                    }
                }
                1 => at(lo),
                2 => at(hi),
                3 => (at(lo) + at(hi)) / 2.0,
                _ => at((pos.round_ties_even() as usize).min(n - 1)),
            }
        })
        .collect()
}

/// Parallel per-column quantiles (pandas linear-interpolation
/// semantics). method: 0=linear 1=lower 2=higher 3=midpoint 4=nearest.
/// Returns per-column f64 bytes (one value per q, in q order).
#[pyfunction]
fn parallel_quantile<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    qs: Vec<f64>,
    method: i64,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    if qs.is_empty() || !(0..=4).contains(&method) || qs.iter().any(|q| !(0.0..=1.0).contains(q)) {
        return Err(PyValueError::new_err("parallel_quantile: bad args"));
    }
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let outs: Vec<Vec<f64>> = get_pool().install(|| {
        cols.par_iter()
            .map(|col| match col {
                ColSlice::F32(s) => quantile_col(s, &qs, method),
                ColSlice::F64(s) => quantile_col(s, &qs, method),
                ColSlice::I64(s) => quantile_col(s, &qs, method),
                ColSlice::I32(s) => quantile_col(s, &qs, method),
                ColSlice::U64(s) => quantile_col(s, &qs, method),
                ColSlice::U32(s) => quantile_col(s, &qs, method),
                ColSlice::I16(s) => quantile_col(s, &qs, method),
                ColSlice::U16(s) => quantile_col(s, &qs, method),
                ColSlice::I8(s) => quantile_col(s, &qs, method),
                ColSlice::U8(s) => quantile_col(s, &qs, method),
            })
            .collect::<Vec<Vec<f64>>>()
    });
    Ok(outs
        .iter()
        .map(|v| {
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8)
            };
            PyBytes::new_bound(py, bytes)
        })
        .collect())
}
/// Parallel membership test over numeric columns against a set of
/// f64 bit patterns (-0.0 normalized to 0.0). NaN entries match only
/// when nan_in_values is set. Returns per-column boolean bytes.
#[pyfunction]
fn parallel_isin_numeric<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    values: Vec<f64>,
    nan_in_values: bool,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let set: std::collections::HashSet<u64, std::hash::BuildHasherDefault<FxHasher>> = values
        .iter()
        .map(|v| {
            let z = if *v == 0.0 { 0.0 } else { *v };
            z.to_bits()
        })
        .collect();
    let outs: Vec<Vec<u8>> = get_pool().install(|| {
        cols.par_iter()
            .map(|col| {
                let n = col.len();
                let mut out = vec![0u8; n];
                out.par_chunks_mut(65536).enumerate().for_each(|(ci, chunk)| {
                    let base = ci * 65536;
                    for (ri, o) in chunk.iter_mut().enumerate() {
                        let f = col.get_f64(base + ri);
                        let m = if f.is_nan() {
                            nan_in_values
                        } else {
                            let z = if f == 0.0 { 0.0 } else { f };
                            set.contains(&z.to_bits())
                        };
                        *o = if m { 1 } else { 0 };
                    }
                });
                out
            })
            .collect::<Vec<Vec<u8>>>()
    });
    Ok(outs
        .iter()
        .map(|v| PyBytes::new_bound(py, v))
        .collect())
}

/// Parallel membership test over one Arrow string column against a
/// set of byte strings. Null entries match only when null_in_values.
#[pyfunction]
fn parallel_isin_strings<'py>(
    py: Python<'py>,
    off_obj: Bound<'py, PyAny>,
    data_obj: Bound<'py, PyAny>,
    val_obj: Bound<'py, PyAny>,
    has_validity: bool,
    validity_offset: i64,
    values: Vec<Vec<u8>>,
    null_in_values: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let off_buf = PyBuffer::<i32>::get_bound(&off_obj)
        .map_err(|_| PyValueError::new_err("isin_strings: bad offsets"))?;
    let data_buf = PyBuffer::<u8>::get_bound(&data_obj)
        .map_err(|_| PyValueError::new_err("isin_strings: bad data"))?;
    let val_buf = if has_validity {
        Some(PyBuffer::<u8>::get_bound(&val_obj)
            .map_err(|_| PyValueError::new_err("isin_strings: bad validity"))?)
    } else {
        None
    };
    let infos = arrow_infos(&off_buf, &data_buf, val_buf.as_ref(), validity_offset as usize);
    let _keep = (&off_buf, &data_buf, &val_buf);
    let set: std::collections::HashSet<Vec<u8>, std::hash::BuildHasherDefault<FxHasher>> =
        values.into_iter().collect();
    let mut out = vec![0u8; infos.len()];
    get_pool().install(|| {
        out.par_chunks_mut(65536).enumerate().for_each(|(ci, chunk)| {
            for (ri, o) in chunk.iter_mut().enumerate() {
                let info = &infos[ci * 65536 + ri];
                let m = if info.null {
                    null_in_values
                } else {
                    set.contains(info.bytes())
                };
                *o = if m { 1 } else { 0 };
            }
        });
    });
    Ok(PyBytes::new_bound(py, &out))
}
/// Parallel cut codes via binary search over bin edges (pandas
/// semantics): right=True -> side='left' searchsorted minus 1,
/// right=False -> side='right' minus 1; out-of-range/NaN -> -1;
/// include_lowest assigns the first edge value to bin 0.
#[pyfunction]
fn parallel_cut_codes<'py>(
    py: Python<'py>,
    values_obj: Bound<'py, PyAny>,
    edges: Vec<f64>,
    right: bool,
    include_lowest: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    if edges.len() < 2 {
        return Err(PyValueError::new_err("parallel_cut_codes: need >= 2 edges"));
    }
    let buf = column_buf(&values_obj)?;
    let col = col_slice(&buf);
    let _keep = &buf;
    let n = col.len();
    let mut out: Vec<i64> = vec![0i64; n];
    get_pool().install(|| {
        out.par_chunks_mut(65536).enumerate().for_each(|(ci, chunk)| {
            for (ri, o) in chunk.iter_mut().enumerate() {
                let v = col.get_f64(ci * 65536 + ri);
                if v.is_nan() {
                    *o = -1;
                    continue;
                }
                if include_lowest && v == edges[0] {
                    *o = 0;
                    continue;
                }
                let ids = if right {
                    edges.partition_point(|&e| e < v)
                } else {
                    edges.partition_point(|&e| e <= v)
                };
                // searchsorted side: right=True uses side='left'
                // (first edge >= v), right=False uses side='right'
                // (first edge > v); ids-1 is the bin code.
                let code = ids as i64 - 1;
                *o = if ids == 0 || ids == edges.len() { -1 } else { code };
            }
        });
    });
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * 8)
    };
    Ok(PyBytes::new_bound(py, bytes))
}
/// Unstack scatter: out[row * n_cols + col] = value, missing entries
/// keep fill (NaN when has_fill is false). Returns (per-column f64
/// row-major matrices, duplicate_detected).
#[pyfunction]
fn parallel_unstack<'py>(
    py: Python<'py>,
    row_codes_obj: Bound<'py, PyAny>,
    col_codes_obj: Bound<'py, PyAny>,
    values: Vec<Bound<'py, PyAny>>,
    n_rows: i64,
    n_cols: i64,
    fill_value: f64,
    has_fill: bool,
) -> PyResult<(Vec<Bound<'py, PyBytes>>, bool)> {
    use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
    if n_rows < 0 || n_cols < 0 {
        return Err(PyValueError::new_err("parallel_unstack: bad shape"));
    }
    let rc_buf = PyBuffer::<i32>::get_bound(&row_codes_obj)
        .map_err(|_| PyValueError::new_err("parallel_unstack: bad row codes"))?;
    let cc_buf = PyBuffer::<i32>::get_bound(&col_codes_obj)
        .map_err(|_| PyValueError::new_err("parallel_unstack: bad col codes"))?;
    let n = rc_buf.shape()[0];
    if cc_buf.shape().len() != 1 || cc_buf.shape()[0] != n {
        return Err(PyValueError::new_err("parallel_unstack: length mismatch"));
    }
    let row_codes: &[i32] =
        unsafe { std::slice::from_raw_parts(rc_buf.buf_ptr() as *const i32, n) };
    let col_codes: &[i32] =
        unsafe { std::slice::from_raw_parts(cc_buf.buf_ptr() as *const i32, n) };
    let _keep_codes = (&rc_buf, &cc_buf);
    let vbufs: Vec<ColBuf> = values.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let vcols: Vec<ColSlice<'_>> = vbufs.iter().map(col_slice).collect();
    if vcols.iter().any(|c| c.len() != n) {
        return Err(PyValueError::new_err("parallel_unstack: value length mismatch"));
    }
    let nr = n_rows as usize;
    let nc = n_cols as usize;
    let fill = if has_fill { fill_value } else { f64::NAN };
    let dup = AtomicBool::new(false);
    let mut outs: Vec<Bound<'py, PyBytes>> = Vec::with_capacity(vcols.len());
    for vcol in &vcols {
        let mut matrix: Vec<f64> = vec![fill; nr * nc];
        let seen: Vec<AtomicU8> = (0..nr * nc).map(|_| AtomicU8::new(0)).collect();
        let out_ptr = matrix.as_mut_ptr() as usize;
        get_pool().install(|| {
            (0..n).into_par_iter().for_each(|i| {
                let r = row_codes[i] as usize;
                let c = col_codes[i] as usize;
                let pos = r * nc + c;
                if seen[pos].fetch_or(1, Ordering::Relaxed) == 1 {
                    dup.store(true, Ordering::Relaxed);
                }
                let v = vcol.get_f64(i);
                unsafe {
                    *(out_ptr as *mut f64).add(pos) = v;
                }
            });
        });
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(matrix.as_ptr() as *const u8, matrix.len() * 8)
        };
        outs.push(PyBytes::new_bound(py, bytes));
    }
    Ok((outs, dup.into_inner()))
}
struct GramPartial {
    cnt: Vec<u32>,
    sx: Vec<f64>,
    sxx: Vec<f64>,
    sxy: Vec<f64>,
}

/// corr (mode 0) / cov (mode 1) over pairwise-complete observations.
/// Chunked Gram partials (count/sums/products per pair) merged
/// additively. Returns the k x k f64 matrix (row-major).
#[pyfunction]
fn parallel_corr_cov<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    mode: i64,
    min_periods: i64,
    ddof: f64,
) -> PyResult<Bound<'py, PyBytes>> {
    if !(0..=1).contains(&mode) || min_periods < 0 || ddof.is_nan() || ddof < 0.0 {
        return Err(PyValueError::new_err("parallel_corr_cov: bad args"));
    }
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let k = cols.len();
    if k == 0 {
        return Err(PyValueError::new_err("parallel_corr_cov: no columns"));
    }
    let n = cols[0].len();
    if cols.iter().any(|c| c.len() != n) {
        return Err(PyValueError::new_err("parallel_corr_cov: length mismatch"));
    }
    let extracted: Vec<Vec<f64>> = get_pool().install(|| {
        cols.par_iter()
            .map(|c| (0..n).map(|i| c.get_f64(i)).collect::<Vec<f64>>())
            .collect::<Vec<Vec<f64>>>()
    });
    let chunk_rows = 8192usize;
    let nchunks = n.div_ceil(chunk_rows.max(1));
    let partials: Vec<GramPartial> = get_pool().install(|| {
        (0..nchunks)
            .into_par_iter()
            .map(|ci| {
                let start = ci * chunk_rows;
                let end = ((ci + 1) * chunk_rows).min(n);
                let mut part = GramPartial {
                    cnt: vec![0u32; k * k],
                    sx: vec![0.0f64; k * k],
                    sxx: vec![0.0f64; k * k],
                    sxy: vec![0.0f64; k * k],
                };
                let mut row_vals = vec![0.0f64; k];
                for r in start..end {
                    for i in 0..k {
                        row_vals[i] = extracted[i][r];
                    }
                    for i in 0..k {
                        let xi = row_vals[i];
                        if xi.is_nan() {
                            continue;
                        }
                        for j in i..k {
                            let xj = row_vals[j];
                            if xj.is_nan() {
                                continue;
                            }
                            let p = i * k + j;
                            part.cnt[p] += 1;
                            part.sx[p] += xi;
                            part.sxx[p] += xi * xi;
                            part.sxy[p] += xi * xj;
                            if j != i {
                                let q = j * k + i;
                                part.cnt[q] += 1;
                                part.sx[q] += xj;
                                part.sxx[q] += xj * xj;
                                part.sxy[q] += xi * xj;
                            }
                        }
                    }
                }
                part
            })
            .collect::<Vec<GramPartial>>()
    });
    // Merge partials additively (deterministic order).
    let mut cnt = vec![0u64; k * k];
    let mut sx = vec![0.0f64; k * k];
    let mut sxx = vec![0.0f64; k * k];
    let mut sxy = vec![0.0f64; k * k];
    for part in &partials {
        for p in 0..k * k {
            cnt[p] += part.cnt[p] as u64;
            sx[p] += part.sx[p];
            sxx[p] += part.sxx[p];
            sxy[p] += part.sxy[p];
        }
    }
    let mut out = vec![f64::NAN; k * k];
    for i in 0..k {
        for j in 0..k {
            let p = i * k + j;
            let nij = cnt[p] as f64;
            if cnt[p] < min_periods.max(1) as u64 {
                continue;
            }
            if mode == 1 {
                let den = nij - ddof;
                if den > 0.0 {
                    out[p] = (sxy[p] - sx[p] * sx[j * k + i] / nij) / den;
                }
            } else {
                let den_i = sxx[p] - sx[p] * sx[p] / nij;
                let q = j * k + i;
                let den_j = sxx[q] - sx[q] * sx[q] / nij;
                if den_i > 0.0 && den_j > 0.0 {
                    out[p] = (sxy[p] - sx[p] * sx[j * k + i] / nij)
                        / (den_i * den_j).sqrt();
                }
            }
        }
    }
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * 8)
    };
    Ok(PyBytes::new_bound(py, bytes))
}
enum StataCol<'a> {
    F64(&'a [f64]),
    F32(&'a [f32]),
    I32(&'a [i32]),
    I16(&'a [i16]),
    I8(&'a [i8]),
    Str {
        off: &'a [i32],
        data: &'a [u8],
        val: Option<(&'a [u8], usize)>,
        width: usize,
    },
    Strl {
        idx: &'a [i32],
    },
}

struct CountingWriter {
    inner: std::io::BufWriter<std::fs::File>,
    pos: u64,
}

impl std::io::Write for CountingWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.pos += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn stata_tag(w: &mut CountingWriter, tag: &str, content: &[u8]) -> Result<(), String> {
    use std::io::Write;
    w.write_all(format!("<{tag}>").as_bytes())
        .map_err(|e| format!("write_stata: {e}"))?;
    w.write_all(content)
        .map_err(|e| format!("write_stata: {e}"))?;
    w.write_all(format!("</{tag}>").as_bytes())
        .map_err(|e| format!("write_stata: {e}"))?;
    Ok(())
}

/// Scoped Stata dta-118 writer (little-endian): numeric and
/// fixed-width string columns, no strl/value labels. Missing
/// numerics arrive pre-replaced with Stata sentinels.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn write_stata<'py>(
    py: Python<'py>,
    path: String,
    col_names: Vec<String>,
    type_codes: Vec<i64>,
    fmts: Vec<String>,
    label: String,
    timestamp: String,
    num_arrays: Vec<Bound<'py, PyAny>>,
    num_positions: Vec<i64>,
    str_offs: Vec<Bound<'py, PyAny>>,
    str_datas: Vec<Bound<'py, PyAny>>,
    str_vals: Vec<Bound<'py, PyAny>>,
    str_has: Vec<bool>,
    str_voffs: Vec<i64>,
    str_widths: Vec<i64>,
    str_positions: Vec<i64>,
    var_labels: Vec<String>,
    strl_blobs: Vec<Bound<'py, PyBytes>>,
    strl_arrays: Vec<Bound<'py, PyAny>>,
    strl_positions: Vec<i64>,
) -> PyResult<()> {
    use std::io::{Seek, SeekFrom, Write};
    let _ = py;
    let err = |m: &str| PyValueError::new_err(format!("write_stata: {m}"));
    let nvar = col_names.len();
    if nvar == 0 || type_codes.len() != nvar || fmts.len() != nvar {
        return Err(err("bad metadata"));
    }
    if !var_labels.is_empty() && var_labels.len() != nvar {
        return Err(err("bad variable labels"));
    }
    let mut lbufs: Vec<PyBuffer<i32>> = Vec::new();
    for a in &strl_arrays {
        lbufs.push(
            PyBuffer::<i32>::get_bound(a).map_err(|_| err("bad strl indices"))?,
        );
    }
    let strl_blob_bytes: Vec<Vec<u8>> = strl_blobs
        .iter()
        .map(|b| b.as_bytes().to_vec())
        .collect();
    // Numeric column buffers (kept alive for the whole write).
    let nbufs: Vec<ColBuf> = num_arrays
        .iter()
        .map(column_buf)
        .collect::<PyResult<Vec<ColBuf>>>()?;
    // String buffers.
    let mut sbufs: Vec<(PyBuffer<i32>, PyBuffer<u8>, Option<PyBuffer<u8>>)> = Vec::new();
    for i in 0..str_offs.len() {
        let off = PyBuffer::<i32>::get_bound(&str_offs[i])
            .map_err(|_| err("bad string offsets"))?;
        let data = PyBuffer::<u8>::get_bound(&str_datas[i])
            .map_err(|_| err("bad string data"))?;
        let val = if str_has[i] {
            Some(
                PyBuffer::<u8>::get_bound(&str_vals[i])
                    .map_err(|_| err("bad string validity"))?,
            )
        } else {
            None
        };
        sbufs.push((off, data, val));
    }
    // Assemble per-column descriptors in column order.
    let mut cols: Vec<StataCol<'_>> = Vec::with_capacity(nvar);
    for pos in 0..nvar {
        if let Some(k) = num_positions.iter().position(|&x| x == pos as i64) {
            let buf = &nbufs[k];
            let slice = col_slice(buf);
            cols.push(match slice {
                ColSlice::F64(s) => StataCol::F64(s),
                ColSlice::F32(s) => StataCol::F32(s),
                ColSlice::I32(s) => StataCol::I32(s),
                ColSlice::I16(s) => StataCol::I16(s),
                ColSlice::I8(s) => StataCol::I8(s),
                _ => return Err(err("numeric column must be f64/f32/i32/i16/i8")),
            });
        } else if let Some(k) = str_positions.iter().position(|&x| x == pos as i64) {
            let (off_buf, data_buf, val_buf) = &sbufs[k];
            let off: &[i32] = unsafe {
                std::slice::from_raw_parts(
                    off_buf.buf_ptr() as *const i32,
                    off_buf.shape()[0],
                )
            };
            let data: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    data_buf.buf_ptr() as *const u8,
                    data_buf.shape()[0],
                )
            };
            let val = val_buf.as_ref().map(|b| {
                let sl: &[u8] = unsafe {
                    std::slice::from_raw_parts(b.buf_ptr() as *const u8, b.shape()[0])
                };
                (sl, str_voffs[k] as usize)
            });
            cols.push(StataCol::Str {
                off,
                data,
                val,
                width: str_widths[k] as usize,
            });
        } else if let Some(k) = strl_positions.iter().position(|&x| x == pos as i64) {
            let buf = &lbufs[k];
            let idx: &[i32] = unsafe {
                std::slice::from_raw_parts(buf.buf_ptr() as *const i32, buf.shape()[0])
            };
            cols.push(StataCol::Strl { idx });
        } else {
            return Err(err("column missing numeric/string descriptor"));
        }
    }
    let nobs = cols.first().map(|c| match c {
        StataCol::F64(s) => s.len(),
        StataCol::F32(s) => s.len(),
        StataCol::I32(s) => s.len(),
        StataCol::I16(s) => s.len(),
        StataCol::I8(s) => s.len(),
        StataCol::Str { off, .. } => off.len().saturating_sub(1),
        StataCol::Strl { idx } => idx.len(),
    }).unwrap_or(0);
    let file = std::fs::File::create(&path).map_err(|e| err(&format!("create: {e}")))?;
    let mut w = CountingWriter {
        inner: std::io::BufWriter::with_capacity(1 << 20, file),
        pos: 0,
    };
    let wr = |w: &mut CountingWriter, bytes: &[u8]| -> Result<(), String> {
        w.write_all(bytes).map_err(|e| format!("write_stata: {e}"))
    };
    let run = |w: &mut CountingWriter| -> Result<(), String> {
        // Map positions in pandas' order.
        let mut map_pos = [0u64; 14];
        wr(w, b"<stata_dta>")?;
        // header
        let mut hdr: Vec<u8> = Vec::new();
        let tag = |hdr: &mut Vec<u8>, name: &str, content: &[u8]| {
            hdr.extend_from_slice(format!("<{name}>").as_bytes());
            hdr.extend_from_slice(content);
            hdr.extend_from_slice(format!("</{name}>").as_bytes());
        };
        tag(&mut hdr, "release", b"118");
        tag(&mut hdr, "byteorder", b"LSF");
        tag(&mut hdr, "K", &(nvar as u16).to_le_bytes());
        tag(&mut hdr, "N", &(nobs as u64).to_le_bytes());
        let mut label_content: Vec<u8> = Vec::new();
        label_content.extend_from_slice(&(label.len() as u16).to_le_bytes());
        label_content.extend_from_slice(label.as_bytes());
        tag(&mut hdr, "label", &label_content);
        let mut ts_content: Vec<u8> = vec![0x11u8];
        ts_content.extend_from_slice(timestamp.as_bytes());
        tag(&mut hdr, "timestamp", &ts_content);
        stata_tag(w, "header", &hdr)?;
        // map placeholder (filled in at the end)
        map_pos[1] = w.pos;
        stata_tag(w, "map", &[0u8; 14 * 8])?;
        // variable_types
        map_pos[2] = w.pos;
        let mut vt: Vec<u8> = Vec::with_capacity(nvar * 2);
        for &code in &type_codes {
            vt.extend_from_slice(&(code as u16).to_le_bytes());
        }
        stata_tag(w, "variable_types", &vt)?;
        // varnames: 129 bytes each (name truncated to 32 chars)
        map_pos[3] = w.pos;
        let mut vn: Vec<u8> = Vec::with_capacity(nvar * 129);
        for name in &col_names {
            let truncated: String = name.chars().take(32).collect();
            let mut field = vec![0u8; 129];
            let b = truncated.as_bytes();
            let take = b.len().min(128);
            field[..take].copy_from_slice(&b[..take]);
            vn.extend_from_slice(&field);
        }
        stata_tag(w, "varnames", &vn)?;
        // sortlist: u16 zeros (nvar + 1)
        map_pos[4] = w.pos;
        stata_tag(w, "sortlist", &vec![0u8; 2 * (nvar + 1)])?;
        // formats: 57 bytes each
        map_pos[5] = w.pos;
        let mut fm: Vec<u8> = Vec::with_capacity(nvar * 57);
        for f in &fmts {
            let mut field = vec![0u8; 57];
            let b = f.as_bytes();
            let take = b.len().min(57);
            field[..take].copy_from_slice(&b[..take]);
            fm.extend_from_slice(&field);
        }
        stata_tag(w, "formats", &fm)?;
        // value_label_names: 129 zero bytes each
        map_pos[6] = w.pos;
        stata_tag(w, "value_label_names", &vec![0u8; nvar * 129])?;
        // variable_labels: 321 bytes each (label + NUL padding)
        map_pos[7] = w.pos;
        let mut vlab: Vec<u8> = Vec::with_capacity(nvar * 321);
        for vi in 0..nvar {
            let mut field = vec![0u8; 321];
            if vi < var_labels.len() {
                let b = var_labels[vi].as_bytes();
                let take = b.len().min(320);
                field[..take].copy_from_slice(&b[..take]);
            }
            vlab.extend_from_slice(&field);
        }
        stata_tag(w, "variable_labels", &vlab)?;
        // characteristics: empty
        map_pos[8] = w.pos;
        stata_tag(w, "characteristics", &[])?;
        // data records
        map_pos[9] = w.pos;
        wr(w, b"<data>")?;
        let mut rec: Vec<u8> = Vec::new();
        for r in 0..nobs {
            rec.clear();
            for col in &cols {
                match col {
                    StataCol::F64(s) => rec.extend_from_slice(&s[r].to_le_bytes()),
                    StataCol::F32(s) => rec.extend_from_slice(&s[r].to_le_bytes()),
                    StataCol::I32(s) => rec.extend_from_slice(&s[r].to_le_bytes()),
                    StataCol::I16(s) => rec.extend_from_slice(&s[r].to_le_bytes()),
                    StataCol::I8(s) => rec.extend_from_slice(&s[r].to_le_bytes()),
                    StataCol::Strl { idx } => {
                        let g = idx[r] as u32;
                        if g == 0 {
                            rec.extend_from_slice(&[0u8; 8]);
                        } else {
                            rec.extend_from_slice(&[2u8, 0]);
                            rec.extend_from_slice(&g.to_le_bytes());
                            rec.extend_from_slice(&[0u8, 0]);
                        }
                    }
                    StataCol::Str { off, data, val, width } => {
                        let (ptr, len, null) = match val {
                            Some((vbytes, voff)) => {
                                let bit = (vbytes[(voff + r) / 8] >> ((voff + r) % 8)) & 1;
                                (
                                    off[r] as usize,
                                    (off[r + 1] - off[r]) as usize,
                                    bit == 0,
                                )
                            }
                            None => (off[r] as usize, (off[r + 1] - off[r]) as usize, false),
                        };
                        let wlen = (*width).min(len);
                        if null {
                            rec.extend_from_slice(&vec![0u8; *width]);
                        } else {
                            rec.extend_from_slice(&data[ptr..ptr + wlen]);
                            rec.resize(rec.len() + (*width - wlen), 0);
                        }
                    }
                }
            }
            wr(w, &rec)?;
        }
        wr(w, b"</data>")?;
        // strls: GSO blobs (global index order); value_labels empty
        map_pos[10] = w.pos;
        let mut strls: Vec<u8> = Vec::new();
        for (bi, blob) in strl_blob_bytes.iter().enumerate() {
            strls.extend_from_slice(b"GSO");
            strls.extend_from_slice(&2u32.to_le_bytes());
            strls.extend_from_slice(&((bi + 1) as u32).to_le_bytes());
            strls.extend_from_slice(&0u32.to_le_bytes());
            strls.push(0x82u8);
            strls.extend_from_slice(&((blob.len() + 1) as u32).to_le_bytes());
            strls.extend_from_slice(blob);
            strls.push(0);
        }
        stata_tag(w, "strls", &strls)?;
        map_pos[11] = w.pos;
        stata_tag(w, "value_labels", &[])?;
        map_pos[12] = w.pos;
        wr(w, b"</stata_dta>")?;
        map_pos[13] = w.pos;
        // Rewrite the map with final positions.
        w.flush().map_err(|e| format!("write_stata: {e}"))?;
        w.inner
            .seek(SeekFrom::Start(map_pos[1] + 5))
            .map_err(|e| format!("write_stata: {e}"))?;
        for v in map_pos {
            w.inner
                .write_all(&v.to_le_bytes())
                .map_err(|e| format!("write_stata: {e}"))?;
        }
        w.pos = map_pos[13];
        Ok(())
    };
    match run(&mut w) {
        Ok(()) => {
            drop(w);
            Ok(())
        }
        Err(e) => {
            drop(w);
            let _ = std::fs::remove_file(&path);
            Err(PyValueError::new_err(e))
        }
    }
}
fn value_counts_typed<T: KernelScalar>(
    slice: &[T],
    sort_mode: i64,
) -> (Vec<T>, Vec<i64>, i64, i64) {
    use std::collections::HashMap;
    let mut map: HashMap<u64, usize, std::hash::BuildHasherDefault<FxHasher>> =
        HashMap::default();
    let mut uniques: Vec<T> = Vec::new();
    let mut counts: Vec<i64> = Vec::new();
    let mut firsts: Vec<i64> = Vec::new();
    let mut nan_count: i64 = 0;
    let mut nan_first: i64 = -1;
    for (i, &v) in slice.iter().enumerate() {
        if v.is_nan_val() {
            if nan_first < 0 {
                nan_first = i as i64;
            }
            nan_count += 1;
            continue;
        }
        let key: u64 = if v.to_f64() == 0.0 {
            T::zero().bits_key()
        } else {
            v.bits_key()
        };
        match map.get(&key) {
            Some(&pos) => counts[pos] += 1,
            None => {
                map.insert(key, uniques.len());
                uniques.push(v);
                counts.push(1);
                firsts.push(i as i64);
            }
        }
    }
    let mut order: Vec<usize> = (0..uniques.len()).collect();
    match sort_mode {
        1 => order.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then(firsts[a].cmp(&firsts[b]))),
        2 => order.sort_by(|&a, &b| counts[a].cmp(&counts[b]).then(firsts[a].cmp(&firsts[b]))),
        _ => {}
    }
    let uniques_sorted: Vec<T> = order.iter().map(|&i| uniques[i]).collect();
    let counts_sorted: Vec<i64> = order.iter().map(|&i| counts[i]).collect();
    (uniques_sorted, counts_sorted, nan_count, nan_first)
}

/// Single-column value counts (numeric). sort_mode: 0=appearance,
/// 1=count desc, 2=count asc (ties by first appearance).
/// Returns (uniques bytes, tag, counts i64 bytes, nan_count, nan_first).
#[pyfunction]
fn value_counts_numeric<'py>(
    py: Python<'py>,
    array: Bound<'py, PyAny>,
    sort_mode: i64,
) -> PyResult<(Bound<'py, PyBytes>, String, Bound<'py, PyBytes>, i64, i64)> {
    if !(0..=2).contains(&sort_mode) {
        return Err(PyValueError::new_err("value_counts_numeric: bad sort_mode"));
    }
    let buf = column_buf(&array)?;
    let col = col_slice(&buf);
    let _keep = &buf;
    let (bytes_out, tag, counts_out, nan_count, nan_first): (OutBuf, String, Vec<i64>, i64, i64) =
        match &col {
            ColSlice::F64(s) => {
                let (u, c, nc, nf) = value_counts_typed(s, sort_mode);
                (OutBuf::F64(u), "f64".to_string(), c, nc, nf)
            }
            ColSlice::F32(s) => {
                let (u, c, nc, nf) = value_counts_typed(s, sort_mode);
                (OutBuf::F32(u), "f32".to_string(), c, nc, nf)
            }
            ColSlice::I64(s) => {
                let (u, c, nc, nf) = value_counts_typed(s, sort_mode);
                (OutBuf::I64(u), "i64".to_string(), c, nc, nf)
            }
            ColSlice::I32(s) => {
                let (u, c, nc, nf) = value_counts_typed(s, sort_mode);
                (OutBuf::I32(u), "i32".to_string(), c, nc, nf)
            }
            ColSlice::U64(s) => {
                let (u, c, nc, nf) = value_counts_typed(s, sort_mode);
                (OutBuf::U64(u), "u64".to_string(), c, nc, nf)
            }
            ColSlice::U32(s) => {
                let (u, c, nc, nf) = value_counts_typed(s, sort_mode);
                (OutBuf::U32(u), "u32".to_string(), c, nc, nf)
            }
            ColSlice::I16(s) => {
                let (u, c, nc, nf) = value_counts_typed(s, sort_mode);
                (OutBuf::I16(u), "i16".to_string(), c, nc, nf)
            }
            ColSlice::U16(s) => {
                let (u, c, nc, nf) = value_counts_typed(s, sort_mode);
                (OutBuf::U16(u), "u16".to_string(), c, nc, nf)
            }
            ColSlice::I8(s) => {
                let (u, c, nc, nf) = value_counts_typed(s, sort_mode);
                (OutBuf::I8(u), "i8".to_string(), c, nc, nf)
            }
            ColSlice::U8(s) => {
                let (u, c, nc, nf) = value_counts_typed(s, sort_mode);
                (OutBuf::U8(u), "u8".to_string(), c, nc, nf)
            }
        };
    let cbytes: &[u8] = unsafe {
        std::slice::from_raw_parts(counts_out.as_ptr() as *const u8, counts_out.len() * 8)
    };
    Ok((
        bytes_out.to_pybytes(py),
        tag,
        PyBytes::new_bound(py, cbytes),
        nan_count,
        nan_first,
    ))
}

/// Single-column value counts over Arrow strings. Nulls excluded
/// (nan_count/nan_first reported separately). Uniques are returned
/// in final display order as fresh offsets+data buffers.
#[pyfunction]
fn value_counts_strings<'py>(
    py: Python<'py>,
    off_obj: Bound<'py, PyAny>,
    data_obj: Bound<'py, PyAny>,
    val_obj: Bound<'py, PyAny>,
    has_validity: bool,
    validity_offset: i64,
    sort_mode: i64,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, i64, i64)> {
    if !(0..=2).contains(&sort_mode) {
        return Err(PyValueError::new_err("value_counts_strings: bad sort_mode"));
    }
    let off_buf = PyBuffer::<i32>::get_bound(&off_obj)
        .map_err(|_| PyValueError::new_err("value_counts_strings: bad offsets"))?;
    let data_buf = PyBuffer::<u8>::get_bound(&data_obj)
        .map_err(|_| PyValueError::new_err("value_counts_strings: bad data"))?;
    let val_buf = if has_validity {
        Some(PyBuffer::<u8>::get_bound(&val_obj)
            .map_err(|_| PyValueError::new_err("value_counts_strings: bad validity"))?)
    } else {
        None
    };
    let infos = arrow_infos(&off_buf, &data_buf, val_buf.as_ref(), validity_offset as usize);
    let _keep = (&off_buf, &data_buf, &val_buf);
    let mut map: std::collections::HashMap<&[u8], usize, std::hash::BuildHasherDefault<FxHasher>> =
        std::collections::HashMap::default();
    let mut uniques: Vec<&[u8]> = Vec::new();
    let mut counts: Vec<i64> = Vec::new();
    let mut firsts: Vec<i64> = Vec::new();
    let mut nan_count: i64 = 0;
    let mut nan_first: i64 = -1;
    for (i, info) in infos.iter().enumerate() {
        if info.null {
            if nan_first < 0 {
                nan_first = i as i64;
            }
            nan_count += 1;
            continue;
        }
        let key = info.bytes();
        match map.get(key) {
            Some(&pos) => counts[pos] += 1,
            None => {
                map.insert(key, uniques.len());
                uniques.push(key);
                counts.push(1);
                firsts.push(i as i64);
            }
        }
    }
    let mut order: Vec<usize> = (0..uniques.len()).collect();
    match sort_mode {
        1 => order.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then(firsts[a].cmp(&firsts[b]))),
        2 => order.sort_by(|&a, &b| counts[a].cmp(&counts[b]).then(firsts[a].cmp(&firsts[b]))),
        _ => {}
    }
    let mut offsets: Vec<i32> = Vec::with_capacity(order.len() + 1);
    offsets.push(0);
    let mut data: Vec<u8> = Vec::new();
    let mut counts_sorted: Vec<i64> = Vec::with_capacity(order.len());
    for &oi in &order {
        data.extend_from_slice(uniques[oi]);
        offsets.push(data.len() as i32);
        counts_sorted.push(counts[oi]);
    }
    let ob: &[u8] = unsafe {
        std::slice::from_raw_parts(offsets.as_ptr() as *const u8, offsets.len() * 4)
    };
    let cb: &[u8] = unsafe {
        std::slice::from_raw_parts(counts_sorted.as_ptr() as *const u8, counts_sorted.len() * 8)
    };
    Ok((
        PyBytes::new_bound(py, ob),
        PyBytes::new_bound(py, &data),
        PyBytes::new_bound(py, cb),
        nan_count,
        nan_first,
    ))
}
/// Melt value gather: concatenates numeric columns block-by-block
/// (all rows of column 0, then column 1, ...) into one typed output.
/// out_i64 selects i64 output (all-int inputs) vs f64 output.
#[pyfunction]
fn parallel_melt_values<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    out_i64: bool,
) -> PyResult<(Bound<'py, PyBytes>, String)> {
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let n = cols.first().map(|c| c.len()).unwrap_or(0);
    if cols.iter().any(|c| c.len() != n) {
        return Err(PyValueError::new_err("parallel_melt_values: length mismatch"));
    }
    if out_i64 {
        let mut out: Vec<i64> = vec![0; n * cols.len()];
        let out_ptr = out.as_mut_ptr() as usize;
        get_pool().install(|| {
            cols.par_iter().enumerate().for_each(|(bi, col)| {
                let base_ptr = out_ptr + bi * n * 8;
                let dst: &mut [i64] =
                    unsafe { std::slice::from_raw_parts_mut(base_ptr as *mut i64, n) };
                match col {
                    ColSlice::I64(s) => dst.copy_from_slice(s),
                    ColSlice::I32(s) => {
                        for (o, &v) in dst.iter_mut().zip(s.iter()) {
                            *o = v as i64;
                        }
                    }
                    ColSlice::U64(s) => {
                        for (o, &v) in dst.iter_mut().zip(s.iter()) {
                            *o = v as i64;
                        }
                    }
                    ColSlice::U32(s) => {
                        for (o, &v) in dst.iter_mut().zip(s.iter()) {
                            *o = v as i64;
                        }
                    }
                    ColSlice::I16(s) => {
                        for (o, &v) in dst.iter_mut().zip(s.iter()) {
                            *o = v as i64;
                        }
                    }
                    ColSlice::U16(s) => {
                        for (o, &v) in dst.iter_mut().zip(s.iter()) {
                            *o = v as i64;
                        }
                    }
                    ColSlice::I8(s) => {
                        for (o, &v) in dst.iter_mut().zip(s.iter()) {
                            *o = v as i64;
                        }
                    }
                    ColSlice::U8(s) => {
                        for (o, &v) in dst.iter_mut().zip(s.iter()) {
                            *o = v as i64;
                        }
                    }
                    ColSlice::F64(s) => {
                        for (o, &v) in dst.iter_mut().zip(s.iter()) {
                            *o = v as i64;
                        }
                    }
                    ColSlice::F32(s) => {
                        for (o, &v) in dst.iter_mut().zip(s.iter()) {
                            *o = v as i64;
                        }
                    }
                }
            });
        });
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * 8)
        };
        Ok((PyBytes::new_bound(py, bytes), "i64".to_string()))
    } else {
        let mut out: Vec<f64> = vec![0.0; n * cols.len()];
        let out_ptr = out.as_mut_ptr() as usize;
        get_pool().install(|| {
            cols.par_iter().enumerate().for_each(|(bi, col)| {
                let base_ptr = out_ptr + bi * n * 8;
                let dst: &mut [f64] =
                    unsafe { std::slice::from_raw_parts_mut(base_ptr as *mut f64, n) };
                macro_rules! conv {
                    ($s:expr) => {
                        dst.par_chunks_mut(65536)
                            .zip($s.par_chunks(65536))
                            .for_each(|(oc, ic)| {
                                for (o, &v) in oc.iter_mut().zip(ic.iter()) {
                                    *o = v as f64;
                                }
                            })
                    };
                }
                match col {
                    ColSlice::F64(s) => conv!(s),
                    ColSlice::F32(s) => conv!(s),
                    ColSlice::I64(s) => conv!(s),
                    ColSlice::I32(s) => conv!(s),
                    ColSlice::U64(s) => conv!(s),
                    ColSlice::U32(s) => conv!(s),
                    ColSlice::I16(s) => conv!(s),
                    ColSlice::U16(s) => conv!(s),
                    ColSlice::I8(s) => conv!(s),
                    ColSlice::U8(s) => conv!(s),
                }
            });
        });
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * 8)
        };
        Ok((PyBytes::new_bound(py, bytes), "f64".to_string()))
    }
}
/// Per-group median over factorized codes (NaN values skipped,
/// empty groups -> NaN). Returns per-column f64 bytes (n_groups each).
#[pyfunction]
fn parallel_groupby_median<'py>(
    py: Python<'py>,
    codes_obj: Bound<'py, PyAny>,
    n_groups: i64,
    arrays: Vec<Bound<'py, PyAny>>,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    if n_groups < 0 {
        return Err(PyValueError::new_err("parallel_groupby_median: bad n_groups"));
    }
    let cbuf = PyBuffer::<i64>::get_bound(&codes_obj)
        .map_err(|_| PyValueError::new_err("parallel_groupby_median: bad codes"))?;
    let n = cbuf.shape()[0];
    let codes: &[i64] =
        unsafe { std::slice::from_raw_parts(cbuf.buf_ptr() as *const i64, n) };
    let _keep_codes = &cbuf;
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    if cols.iter().any(|c| c.len() != n) {
        return Err(PyValueError::new_err("parallel_groupby_median: length mismatch"));
    }
    let ng = n_groups as usize;
    let outs: Vec<Vec<f64>> = get_pool().install(|| {
        cols.par_iter()
            .map(|col| {
                let mut pairs: Vec<(i64, f64)> = Vec::with_capacity(n);
                for i in 0..n {
                    let v = col.get_f64(i);
                    if !v.is_nan() && codes[i] >= 0 {
                        pairs.push((codes[i], v));
                    }
                }
                pairs.par_sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
                let mut out = vec![f64::NAN; ng.max(1)];
                // Segment boundaries over the sorted pairs.
                let mut bounds: Vec<(i64, usize, usize)> = Vec::new();
                let mut start = 0usize;
                while start < pairs.len() {
                    let code = pairs[start].0;
                    let mut end = start + 1;
                    while end < pairs.len() && pairs[end].0 == code {
                        end += 1;
                    }
                    bounds.push((code, start, end));
                    start = end;
                }
                let out_ptr = out.as_mut_ptr() as usize;
                bounds.par_iter().for_each(|&(code, s, e)| {
                    let m = e - s;
                    let v = if m % 2 == 1 {
                        pairs[s + m / 2].1
                    } else {
                        (pairs[s + m / 2 - 1].1 + pairs[s + m / 2].1) / 2.0
                    };
                    unsafe {
                        *(out_ptr as *mut f64).add(code as usize) = v;
                    }
                });
                out.truncate(ng);
                out
            })
            .collect::<Vec<Vec<f64>>>()
    });
    Ok(outs
        .iter()
        .map(|v| {
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8)
            };
            PyBytes::new_bound(py, bytes)
        })
        .collect())
}
fn explode_typed<T: KernelScalar, Out: Copy + Send + Sync + 'static>(
    offsets: &[i32],
    parent_val: Option<(&[u8], usize)>,
    child: &[T],
    convert: impl Fn(T) -> Out + Sync,
) -> (Vec<i64>, Vec<Out>, Vec<u8>) {
    let n = offsets.len().saturating_sub(1);
    let mut out_offsets: Vec<i64> = Vec::with_capacity(n + 1);
    out_offsets.push(0);
    let mut total: i64 = 0;
    let mut out_lens: Vec<i64> = Vec::with_capacity(n);
    for i in 0..n {
        let is_null = match parent_val {
            Some((vb, voff)) => (vb[(voff + i) / 8] >> ((voff + i) % 8)) & 1 == 0,
            None => false,
        };
        let len = if is_null {
            0
        } else {
            (offsets[i + 1] - offsets[i]).max(0) as i64
        };
        let olen = len.max(1);
        out_lens.push(olen);
        total += olen;
        out_offsets.push(total);
    }
    let total_us = total.max(0) as usize;
    let mut row_idx: Vec<i64> = vec![0; total_us];
    let mut values: Vec<Out> = vec![convert(T::zero()); total_us];
    let mut valid: Vec<u8> = vec![0u8; total_us];
    let row_ptr = row_idx.as_mut_ptr() as usize;
    let val_ptr = values.as_mut_ptr() as usize;
    let valid_ptr = valid.as_mut_ptr() as usize;
    get_pool().install(|| {
        (0..n).into_par_iter().for_each(|i| {
            let len = out_lens[i];
            let start = out_offsets[i] as usize;
            for k in 0..len as usize {
                unsafe {
                    *(row_ptr as *mut i64).add(start + k) = i as i64;
                }
            }
            let real_len = match parent_val {
                Some((vb, voff)) if (vb[(voff + i) / 8] >> ((voff + i) % 8)) & 1 == 0 => 0,
                _ => (offsets[i + 1] - offsets[i]).max(0) as usize,
            };
            if real_len > 0 {
                let coff = offsets[i] as usize;
                for k in 0..real_len {
                    unsafe {
                        *(val_ptr as *mut Out).add(start + k) = convert(child[coff + k]);
                        *(valid_ptr as *mut u8).add(start + k) = 1;
                    }
                }
            }
        });
    });
    (row_idx, values, valid)
}

/// Explode gather over Arrow list buffers: returns (row indices i64,
/// values bytes, validity bytes, tag). Empty/null lists produce one
/// invalid (null) output row.
#[pyfunction]
fn parallel_explode<'py>(
    py: Python<'py>,
    off_obj: Bound<'py, PyAny>,
    child_obj: Bound<'py, PyAny>,
    val_obj: Bound<'py, PyAny>,
    has_validity: bool,
    validity_offset: i64,
    out_i64: bool,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, String)> {
    let off_buf = PyBuffer::<i32>::get_bound(&off_obj)
        .map_err(|_| PyValueError::new_err("parallel_explode: bad offsets"))?;
    let val_buf: Option<PyBuffer<u8>> = if has_validity {
        Some(
            PyBuffer::<u8>::get_bound(&val_obj)
                .map_err(|_| PyValueError::new_err("parallel_explode: bad validity"))?,
        )
    } else {
        None
    };
    if off_buf.shape().len() != 1 || off_buf.shape()[0] == 0 {
        return Err(PyValueError::new_err("parallel_explode: bad offsets shape"));
    }
    let offsets: &[i32] = unsafe {
        std::slice::from_raw_parts(off_buf.buf_ptr() as *const i32, off_buf.shape()[0])
    };
    let parent_val: Option<(Vec<u8>, usize)> = val_buf.as_ref().map(|b| {
        let sl: &[u8] = unsafe {
            std::slice::from_raw_parts(b.buf_ptr() as *const u8, b.shape()[0])
        };
        (sl.to_vec(), validity_offset as usize)
    });
    let _keep_off = &off_buf;
    let cbuf = column_buf(&child_obj)?;
    let ccol = col_slice(&cbuf);
    let _keep_child = &cbuf;
    let parent_ref = parent_val.as_ref().map(|(vb, voff)| (vb.as_slice(), *voff));
    macro_rules! run {
        ($variant:ident, $t:ty) => {{
            match &ccol {
                ColSlice::$variant(s) => {
                    if out_i64 {
                        let (ri, vals, valid) = explode_typed::<$t, i64>(
                            offsets,
                            parent_ref,
                            s,
                            |v: $t| v.to_f64() as i64,
                        );
                        let rb: &[u8] = unsafe {
                            std::slice::from_raw_parts(ri.as_ptr() as *const u8, ri.len() * 8)
                        };
                        let vb: &[u8] = unsafe {
                            std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 8)
                        };
                        (
                            PyBytes::new_bound(py, rb),
                            PyBytes::new_bound(py, vb),
                            PyBytes::new_bound(py, &valid),
                            "i64".to_string(),
                        )
                    } else {
                        let (ri, vals, valid) =
                            explode_typed::<$t, f64>(offsets, parent_ref, s, |v: $t| v.to_f64());
                        let rb: &[u8] = unsafe {
                            std::slice::from_raw_parts(ri.as_ptr() as *const u8, ri.len() * 8)
                        };
                        let vb: &[u8] = unsafe {
                            std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 8)
                        };
                        (
                            PyBytes::new_bound(py, rb),
                            PyBytes::new_bound(py, vb),
                            PyBytes::new_bound(py, &valid),
                            "f64".to_string(),
                        )
                    }
                }
                _ => unreachable!(),
            }
        }};
    }
    let out = match &ccol {
        ColSlice::F64(_) => run!(F64, f64),
        ColSlice::F32(_) => run!(F32, f32),
        ColSlice::I64(_) => run!(I64, i64),
        ColSlice::I32(_) => run!(I32, i32),
        ColSlice::U64(_) => run!(U64, u64),
        ColSlice::U32(_) => run!(U32, u32),
        ColSlice::I16(_) => run!(I16, i16),
        ColSlice::U16(_) => run!(U16, u16),
        ColSlice::I8(_) => run!(I8, i8),
        ColSlice::U8(_) => run!(U8, u8),
    };
    Ok(out)
}
/// Explode gather for string items: returns (row indices i64,
/// out offsets i32, out data bytes, validity u8). Empty/null parent
/// lists produce one null output row.
#[pyfunction]
fn parallel_explode_strings<'py>(
    py: Python<'py>,
    off_obj: Bound<'py, PyAny>,
    data_obj: Bound<'py, PyAny>,
    val_obj: Bound<'py, PyAny>,
    has_validity: bool,
    validity_offset: i64,
    coff_obj: Bound<'py, PyAny>,
    cdata_obj: Bound<'py, PyAny>,
    cval_obj: Bound<'py, PyAny>,
    child_has_validity: bool,
    child_validity_offset: i64,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let off_buf = PyBuffer::<i32>::get_bound(&off_obj)
        .map_err(|_| PyValueError::new_err("parallel_explode_strings: bad offsets"))?;
    let data_buf = PyBuffer::<u8>::get_bound(&data_obj)
        .map_err(|_| PyValueError::new_err("parallel_explode_strings: bad data"))?;
    let val_buf: Option<PyBuffer<u8>> = if has_validity {
        Some(PyBuffer::<u8>::get_bound(&val_obj).map_err(|_| PyValueError::new_err("parallel_explode_strings: bad validity"))?)
    } else {
        None
    };
    let coff_buf = PyBuffer::<i32>::get_bound(&coff_obj)
        .map_err(|_| PyValueError::new_err("parallel_explode_strings: bad child offsets"))?;
    let cdata_buf = PyBuffer::<u8>::get_bound(&cdata_obj)
        .map_err(|_| PyValueError::new_err("parallel_explode_strings: bad child data"))?;
    let cval_buf: Option<PyBuffer<u8>> = if child_has_validity {
        Some(PyBuffer::<u8>::get_bound(&cval_obj).map_err(|_| PyValueError::new_err("parallel_explode_strings: bad child validity"))?)
    } else {
        None
    };
    let _keep = (&off_buf, &data_buf, &val_buf, &coff_buf, &cdata_buf, &cval_buf);
    let n = off_buf.shape()[0].saturating_sub(1);
    let offsets: &[i32] = unsafe {
        std::slice::from_raw_parts(off_buf.buf_ptr() as *const i32, off_buf.shape()[0])
    };
    let coffsets: &[i32] = unsafe {
        std::slice::from_raw_parts(coff_buf.buf_ptr() as *const i32, coff_buf.shape()[0])
    };
    let _data_ptr = data_buf.buf_ptr() as usize;
    let cdata_ptr = cdata_buf.buf_ptr() as usize;
    let voff = validity_offset as usize;
    let cvoff = child_validity_offset as usize;
    let parent_null = |i: usize| -> bool {
        match &val_buf {
            Some(b) => {
                let vb = b.buf_ptr() as *const u8;
                unsafe { (*vb.add((voff + i) / 8) >> ((voff + i) % 8)) & 1 == 0 }
            }
            None => false,
        }
    };
    let child_null = |pos: usize| -> bool {
        match &cval_buf {
            Some(b) => {
                let vb = b.buf_ptr() as *const u8;
                unsafe { (*vb.add((cvoff + pos) / 8) >> ((cvoff + pos) % 8)) & 1 == 0 }
            }
            None => false,
        }
    };
    //_', out_offsets (i32), total_out
    let mut total_out: i64 = 0;
    let mut out_lens: Vec<i64> = Vec::with_capacity(n);
    let mut total_bytes: i64 = 0;
    for i in 0..n {
        let len = if parent_null(i) {
            0
        } else {
            (offsets[i + 1] - offsets[i]).max(0) as i64
        };
        let olen = len.max(1);
        out_lens.push(olen);
        total_out += olen;
        if len > 0 {
            total_bytes += len;
            // byte length is handled below via child offsets; placeholder
            let _ = total_bytes;
        }
    }
    // Byte-length prefix over output elements.
    let mut byte_total: i64 = 0;
    let mut elem_lens: Vec<i64> = Vec::with_capacity(total_out.max(0) as usize);
    for i in 0..n {
        let is_null_parent = parent_null(i);
        let llen = if is_null_parent { 0 } else { (offsets[i + 1] - offsets[i]).max(0) as i64 };
        if llen == 0 {
            elem_lens.push(0);
        } else {
            let coff = offsets[i] as usize;
            for k in 0..llen as usize {
                let pos = coff + k;
                let blen = if child_null(pos) {
                    0
                } else {
                    (coffsets[pos + 1] - coffsets[pos]).max(0) as i64
                };
                elem_lens.push(blen);
                byte_total += blen;
                if byte_total > i32::MAX as i64 {
                    return Err(PyValueError::new_err("parallel_explode_strings: output too large"));
                }
            }
        }
    }
    let mut out_offsets: Vec<i32> = vec![0; elem_lens.len() + 1];
    let mut running: i64 = 0;
    for (oi, &blen) in elem_lens.iter().enumerate() {
        running += blen;
        out_offsets[oi + 1] = running as i32;
    }
    let total_us = total_out.max(0) as usize;
    let mut row_idx: Vec<i64> = vec![0; total_us];
    let mut out_data: Vec<u8> = vec![0u8; byte_total.max(0) as usize];
    let mut valid: Vec<u8> = vec![0u8; total_us];
    let mut elem_starts: Vec<i64> = Vec::with_capacity(n + 1);
    elem_starts.push(0);
    for &l in &out_lens {
        elem_starts.push(elem_starts.last().unwrap() + l);
    }
    let row_ptr2 = row_idx.as_mut_ptr() as usize;
    let data_ptr2 = out_data.as_mut_ptr() as usize;
    let valid_ptr2 = valid.as_mut_ptr() as usize;
    let out_offsets_snapshot = out_offsets.clone();
    get_pool().install(|| {
        (0..n).into_par_iter().for_each(|i| {
            let estart = elem_starts[i] as usize;
            let olen = out_lens[i] as usize;
            for k in 0..olen {
                unsafe {
                    *(row_ptr2 as *mut i64).add(estart + k) = i as i64;
                }
            }
            if parent_null(i) {
                return;
            }
            let llen = (offsets[i + 1] - offsets[i]).max(0) as usize;
            let coff = offsets[i] as usize;
            for k in 0..llen {
                let epos = estart + k;
                let pos = coff + k;
                if !child_null(pos) {
                    let cs = coffsets[pos] as usize;
                    let clen = (coffsets[pos + 1] - coffsets[pos]).max(0) as usize;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (cdata_ptr + cs) as *const u8,
                            (data_ptr2 + out_offsets_snapshot[epos] as usize) as *mut u8,
                            clen,
                        );
                        *(valid_ptr2 as *mut u8).add(epos) = 1;
                    }
                }
            }
        });
    });
    let rb: &[u8] = unsafe {
        std::slice::from_raw_parts(row_idx.as_ptr() as *const u8, row_idx.len() * 8)
    };
    let ob: &[u8] = unsafe {
        std::slice::from_raw_parts(out_offsets.as_ptr() as *const u8, out_offsets.len() * 4)
    };
    Ok((
        PyBytes::new_bound(py, rb),
        PyBytes::new_bound(py, ob),
        PyBytes::new_bound(py, &out_data),
        PyBytes::new_bound(py, &valid),
    ))
}

fn write_py_float(out: &mut Vec<u8>, v: f64) {
    if v.is_nan() {
        return;
    }
    if v.is_infinite() {
        out.extend_from_slice(if v > 0.0 { b"inf" } else { b"-inf" });
        return;
    }
    if v == 0.0 {
        out.extend_from_slice(if v.is_sign_negative() { b"-0.0" } else { b"0.0" });
        return;
    }
    // Shortest round-trip digits via LowerExp, then re-emit following
    // Python repr rules: fixed notation for -4 <= exp10 < 16, else
    // scientific with signed, >=2-digit exponent.
    let s = format!("{:e}", v);
    let Some((mantissa, exp_part)) = s.split_once('e') else {
        out.extend_from_slice(s.as_bytes());
        return;
    };
    let exp10: i32 = exp_part.parse().unwrap_or(0);
    let neg = mantissa.starts_with('-');
    let mant = mantissa.trim_start_matches('-');
    let digits: Vec<u8> = mant.bytes().filter(|b| *b != b'.').collect();
    if neg {
        out.push(b'-');
    }
    if (-4..16).contains(&exp10) {
        let point = exp10 + 1;
        if point <= 0 {
            out.extend_from_slice(b"0.");
            for _ in 0..(-point) {
                out.push(b'0');
            }
            out.extend_from_slice(&digits);
        } else if (point as usize) >= digits.len() {
            out.extend_from_slice(&digits);
            for _ in digits.len()..point as usize {
                out.push(b'0');
            }
            out.extend_from_slice(b".0");
        } else {
            out.extend_from_slice(&digits[..point as usize]);
            out.push(b'.');
            out.extend_from_slice(&digits[point as usize..]);
        }
    } else {
        out.push(digits[0]);
        if digits.len() > 1 {
            out.push(b'.');
            out.extend_from_slice(&digits[1..]);
        }
        out.push(b'e');
        if exp10 >= 0 {
            out.push(b'+');
        } else {
            out.push(b'-');
        }
        let ae = exp10.unsigned_abs();
        if ae < 10 {
            out.push(b'0');
        }
        let mut tmp = [0u8; 10];
        let mut n = 0;
        let mut x = ae;
        if x == 0 {
            tmp[n] = b'0';
            n += 1;
        }
        while x > 0 {
            tmp[n] = b'0' + (x % 10) as u8;
            n += 1;
            x /= 10;
        }
        for i in (0..n).rev() {
            out.push(tmp[i]);
        }
    }
}

fn write_quoted(out: &mut Vec<u8>, cell: &[u8], sep: u8) {
    let needs = cell.iter().any(|&b| b == sep || b == b'"' || b == b'\n' || b == b'\r');
    if !needs {
        out.extend_from_slice(cell);
        return;
    }
    out.push(b'"');
    for &b in cell {
        if b == b'"' {
            out.push(b'"');
        }
        out.push(b);
    }
    out.push(b'"');
}

/// Format a whole TSV table (pandas to_csv/to_clipboard semantics for
/// numeric/bool/string columns, QUOTE_MINIMAL, NaN -> empty).
/// Column spec: kinds 0=float 1=int 2=bool (numeric arrays in order),
/// 3=string (Arrow buffers in order); positions map them into the
/// output column order.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn format_tsv<'py>(
    py: Python<'py>,
    sep: u8,
    header: bool,
    index_mode: i64,
    index_name: String,
    col_names: Vec<String>,
    col_kinds: Vec<i64>,
    num_arrays: Vec<Bound<'py, PyAny>>,
    num_kinds: Vec<i64>,
    str_offs: Vec<Bound<'py, PyAny>>,
    str_datas: Vec<Bound<'py, PyAny>>,
    str_vals: Vec<Bound<'py, PyAny>>,
    str_has: Vec<bool>,
    str_voffs: Vec<i64>,
) -> PyResult<Bound<'py, PyBytes>> {
    use std::io::Write as _;
    let ncols = col_names.len();
    if col_kinds.len() != ncols {
        return Err(PyValueError::new_err("format_tsv: bad col_kinds"));
    }
    let nbufs: Vec<ColBuf> = num_arrays
        .iter()
        .map(column_buf)
        .collect::<PyResult<Vec<ColBuf>>>()?;
    let ncols_slices: Vec<ColSlice<'_>> = nbufs.iter().map(col_slice).collect();
    let mut sbufs: Vec<(PyBuffer<i32>, PyBuffer<u8>, Option<PyBuffer<u8>>)> = Vec::new();
    for i in 0..str_offs.len() {
        let off = PyBuffer::<i32>::get_bound(&str_offs[i])
            .map_err(|_| PyValueError::new_err("format_tsv: bad string offsets"))?;
        let data = PyBuffer::<u8>::get_bound(&str_datas[i])
            .map_err(|_| PyValueError::new_err("format_tsv: bad string data"))?;
        let val = if str_has[i] {
            Some(PyBuffer::<u8>::get_bound(&str_vals[i]).map_err(|_| PyValueError::new_err("format_tsv: bad string validity"))?)
        } else {
            None
        };
        sbufs.push((off, data, val));
    }
    let n = ncols_slices
        .first()
        .map(|c| c.len())
        .unwrap_or_else(|| {
            sbufs
                .first()
                .map(|(o, _, _)| o.shape()[0].saturating_sub(1))
                .unwrap_or(0)
        });
    // Format each column into (blob, cell_offsets) in parallel.
    let formatted: Vec<(Vec<u8>, Vec<i64>)> = get_pool().install(|| {
        let mut num_i = 0usize;
        let mut str_i = 0usize;
        let mut out: Vec<(Vec<u8>, Vec<i64>)> = Vec::with_capacity(ncols);
        for &kind in &col_kinds {
            match kind {
                0..=2 => {
                    let col = &ncols_slices[num_i];
                    let nkind = num_kinds[num_i];
                    num_i += 1;
                    let mut blob: Vec<u8> = Vec::new();
                    let mut offs: Vec<i64> = Vec::with_capacity(n + 1);
                    offs.push(0);
                    for r in 0..n {
                        match nkind {
                            0 => write_py_float(&mut blob, col.get_f64(r)),
                            2 => {
                                let is_true = col.get_f64(r) != 0.0;
                                blob.extend_from_slice(if is_true { b"True" } else { b"False" });
                            }
                            _ => {
                                let _ = write!(blob_sink(&mut blob), "{}", col.get_f64(r) as i64);
                            }
                        }
                        offs.push(blob.len() as i64);
                    }
                    out.push((blob, offs));
                }
                3 => {
                    let (off_buf, data_buf, val_buf) = &sbufs[str_i];
                    let voff = str_voffs[str_i] as usize;
                    str_i += 1;
                    let offs_arr: &[i32] = unsafe {
                        std::slice::from_raw_parts(
                            off_buf.buf_ptr() as *const i32,
                            off_buf.shape()[0],
                        )
                    };
                    let data_arr: &[u8] = unsafe {
                        std::slice::from_raw_parts(
                            data_buf.buf_ptr() as *const u8,
                            data_buf.shape()[0],
                        )
                    };
                    let mut blob: Vec<u8> = Vec::new();
                    let mut offs: Vec<i64> = Vec::with_capacity(n + 1);
                    offs.push(0);
                    for r in 0..n {
                        let is_null = match val_buf {
                            Some(b) => {
                                let vb = b.buf_ptr() as *const u8;
                                unsafe { (*vb.add((voff + r) / 8) >> ((voff + r) % 8)) & 1 == 0 }
                            }
                            None => false,
                        };
                        if !is_null {
                            let cs = offs_arr[r] as usize;
                            let ce = offs_arr[r + 1] as usize;
                            write_quoted(&mut blob, &data_arr[cs..ce], sep);
                        }
                        offs.push(blob.len() as i64);
                    }
                    out.push((blob, offs));
                }
                _ => {
                    out.push((Vec::new(), vec![0; n + 1]));
                }
            }
        }
        out
    });
    let mut result: Vec<u8> = Vec::new();
    if header {
        let mut first = true;
        if index_mode == 1 {
            write_quoted(&mut result, index_name.as_bytes(), sep);
            first = false;
        }
        for name in &col_names {
            if !first {
                result.push(sep);
            }
            first = false;
            write_quoted(&mut result, name.as_bytes(), sep);
        }
        result.push(b'\n');
    }
    let mut idx_buf: Vec<u8> = Vec::new();
    for r in 0..n {
        let mut first = true;
        if index_mode == 1 {
            idx_buf.clear();
            let _ = write!(blob_sink(&mut idx_buf), "{}", r);
            result.extend_from_slice(&idx_buf);
            first = false;
        }
        for (blob, offs) in &formatted {
            if !first {
                result.push(sep);
            }
            first = false;
            result.extend_from_slice(&blob[offs[r] as usize..offs[r + 1] as usize]);
        }
        result.push(b'\n');
    }
    Ok(PyBytes::new_bound(py, &result))
}

struct BlobSink<'a>(&'a mut Vec<u8>);

impl<'a> std::io::Write for BlobSink<'a> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn blob_sink<'a>(v: &'a mut Vec<u8>) -> BlobSink<'a> {
    BlobSink(v)
}

// ---------- HDF5 fixed-format writer (PyTables-compatible subset) ----------
// Writes a minimal old-style (superblock v0, v1 object headers, symbol
// table groups) HDF5 file: root group holds one group whose datasets are
// contiguous, uncompressed PyTables ARRAY nodes mirroring the layout
// pandas' fixed-format writer produces (axis0/axis1 + per-dtype blocks).

const HDF_UNDEF: u64 = u64::MAX;

struct HdfW {
    buf: Vec<u8>,
}

impl HdfW {
    fn new() -> Self {
        HdfW { buf: Vec::new() }
    }
    fn pos(&self) -> u64 {
        self.buf.len() as u64
    }
    fn align8(&mut self) {
        while !self.buf.len().is_multiple_of(8) {
            self.buf.push(0);
        }
    }
    fn w(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn patch_u16(&mut self, off: usize, v: u16) {
        self.buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn patch_u32(&mut self, off: usize, v: u32) {
        self.buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn patch_u64(&mut self, off: usize, v: u64) {
        self.buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }
}

fn hdf_itemsize(tag: &str) -> Option<usize> {
    match tag {
        "i8" | "u8" | "bool" => Some(1),
        "i16" | "u16" => Some(2),
        "i32" | "u32" | "f32" => Some(4),
        "i64" | "u64" | "f64" => Some(8),
        "str" => None,
        _ => None,
    }
}

fn hdf_datatype(tag: &str, str_len: usize) -> Vec<u8> {
    match tag {
        "f32" => vec![
            0x11, 0x20, 0x1f, 0x00, 4, 0, 0, 0, 0, 0, 0x20, 0x00, 0x17, 0x08, 0x00, 0x17, 0x7f,
            0x00, 0, 0, 0, 0, 0, 0,
        ],
        "f64" => vec![
            0x11, 0x20, 0x3f, 0x00, 8, 0, 0, 0, 0, 0, 0x40, 0x00, 0x34, 0x0b, 0x00, 0x34, 0xff,
            0x03, 0, 0, 0, 0, 0, 0,
        ],
        "bool" => vec![
            0x14, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0x08, 0x00, 0, 0, 0, 0,
        ],
        "str" => {
            let mut b = vec![0x13, 0, 0, 0];
            b.extend_from_slice(&(str_len as u32).to_le_bytes());
            b
        }
        _ => {
            let sz = hdf_itemsize(tag).unwrap_or(8) as u32;
            let signed = tag.starts_with('i');
            let mut b = vec![0x10u8, if signed { 0x08 } else { 0x00 }, 0, 0];
            b.extend_from_slice(&sz.to_le_bytes());
            b.extend_from_slice(&0u16.to_le_bytes());
            b.extend_from_slice(&((sz * 8) as u16).to_le_bytes());
            b.extend_from_slice(&[0u8, 0, 0, 0]);
            b
        }
    }
}

fn hdf_attr(name: &str, dtype: &[u8], data: &[u8]) -> Vec<u8> {
    let mut b: Vec<u8> = Vec::new();
    b.push(1);
    b.push(0);
    b.extend_from_slice(&((name.len() + 1) as u16).to_le_bytes());
    b.extend_from_slice(&(dtype.len() as u16).to_le_bytes());
    b.extend_from_slice(&8u16.to_le_bytes());
    b.extend_from_slice(name.as_bytes());
    b.push(0);
    while !b.len().is_multiple_of(8) {
        b.push(0);
    }
    b.extend_from_slice(dtype);
    while !b.len().is_multiple_of(8) {
        b.push(0);
    }
    b.extend_from_slice(&[1u8, 0, 0, 0, 0, 0, 0, 0]);
    b.extend_from_slice(data);
    while !b.len().is_multiple_of(8) {
        b.push(0);
    }
    b
}

fn hdf_attr_str(name: &str, val: &[u8], charset: u8) -> Vec<u8> {
    let sz = if val.is_empty() {
        1usize
    } else {
        val.len()
    };
    let mut dtype = vec![0x13u8, charset, 0, 0];
    dtype.extend_from_slice(&(sz as u32).to_le_bytes());
    let data: Vec<u8> = if val.is_empty() {
        vec![0u8]
    } else {
        val.to_vec()
    };
    hdf_attr(name, &dtype, &data)
}

fn hdf_attr_i64(name: &str, v: i64) -> Vec<u8> {
    let dtype = [
        0x10u8, 0x08, 0, 0, 8, 0, 0, 0, 0, 0, 0x40, 0x00,
    ];
    hdf_attr(name, &dtype, &v.to_le_bytes())
}

fn hdf_attr_transposed() -> Vec<u8> {
    let dtype = [
        0x14u8, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0x08, 0x00,
    ];
    hdf_attr("transposed", &dtype, &[1u8])
}

fn hdf_oh(w: &mut HdfW, msgs: &[(u16, u8, Vec<u8>)]) -> (u64, Vec<usize>) {
    w.align8();
    let start = w.pos();
    let mut hdrsize: u32 = 0;
    for (_, _, body) in msgs {
        hdrsize += 8 + ((body.len() + 7) & !7) as u32;
    }
    w.u8(1);
    w.u8(0);
    w.u16(msgs.len() as u16);
    w.u32(1);
    w.u32(hdrsize);
    w.u32(0);
    let mut offs: Vec<usize> = Vec::with_capacity(msgs.len());
    for (ty, flags, body) in msgs {
        offs.push(w.buf.len() + 8);
        w.u16(*ty);
        w.u16(body.len() as u16);
        w.u8(*flags);
        w.w(&[0u8, 0, 0]);
        w.w(body);
        w.align8();
    }
    (start, offs)
}

fn hdf_heap(w: &mut HdfW, names: &[String]) -> (u64, Vec<u64>) {
    w.align8();
    let hdr = w.pos();
    let hdr_off = w.buf.len();
    w.w(b"HEAP");
    w.u8(0);
    w.w(&[0u8, 0, 0]);
    let segsize_off = w.buf.len();
    w.u64(0);
    let freehead_off = w.buf.len();
    w.u64(0);
    w.u64(hdr + 32);
    let seg_start = w.buf.len();
    w.w(&[0u8; 8]);
    let mut offs: Vec<u64> = Vec::with_capacity(names.len());
    for name in names {
        offs.push((w.buf.len() - seg_start) as u64);
        w.w(name.as_bytes());
        w.u8(0);
        while !(w.buf.len() - seg_start).is_multiple_of(8) {
            w.u8(0);
        }
    }
    let used = (w.buf.len() - seg_start) as u64;
    let seg_size = std::cmp::max(88, used + 16);
    let free_size = seg_size - used;
    w.u64(1);
    w.u64(free_size);
    while ((w.buf.len() - seg_start) as u64) < seg_size {
        w.u8(0);
    }
    w.patch_u64(segsize_off, seg_size);
    w.patch_u64(freehead_off, used);
    let _ = hdr_off;
    (hdr, offs)
}

fn hdf_links(
    w: &mut HdfW,
    names: &[String],
    cache_type: u32,
) -> (u64, u64, Vec<usize>, Vec<usize>, Vec<usize>) {
    // Heap + level-0 group B-tree + SNODs (max 8 symbols per SNOD,
    // matching superblock leaf K=4). Keys: key0 = 0, key_i = heap
    // offset of the last symbol of SNOD_{i-1}, final key = heap
    // offset of the last symbol overall.
    let (heap_addr, offs) = hdf_heap(w, names);
    let chunks: Vec<&[u64]> = offs.chunks(8).collect();
    let nch = chunks.len();
    let tree_size = 24 + (nch + 1) * 8 + nch * 8;
    w.align8();
    let tree_addr = w.pos();
    let mut snod_addrs: Vec<u64> = Vec::with_capacity(nch);
    let mut next_addr = tree_addr + tree_size as u64;
    for c in &chunks {
        snod_addrs.push(next_addr);
        next_addr += (((8 + 40 * c.len()) + 7) & !7) as u64;
    }
    w.w(b"TREE");
    w.u8(0);
    w.u8(0);
    w.u16(nch as u16);
    w.u64(HDF_UNDEF);
    w.u64(HDF_UNDEF);
    for i in 0..nch {
        let k = if i == 0 {
            0
        } else {
            let prev = chunks[i - 1];
            prev[prev.len() - 1]
        };
        w.u64(k);
        w.u64(snod_addrs[i]);
    }
    w.u64(*offs.last().unwrap_or(&0));
    let mut oh_fields: Vec<usize> = Vec::new();
    let mut scr0_fields: Vec<usize> = Vec::new();
    let mut scr1_fields: Vec<usize> = Vec::new();
    for c in &chunks {
        let (_, o, s0, s1) = hdf_snod(w, c, cache_type);
        oh_fields.extend(o);
        scr0_fields.extend(s0);
        scr1_fields.extend(s1);
    }
    (tree_addr, heap_addr, oh_fields, scr0_fields, scr1_fields)
}

fn hdf_snod(w: &mut HdfW, name_offs: &[u64], cache_type: u32) -> (u64, Vec<usize>, Vec<usize>, Vec<usize>) {
    w.align8();
    let start = w.pos();
    w.w(b"SNOD");
    w.u8(1);
    w.u8(0);
    w.u16(name_offs.len() as u16);
    let mut oh_offs: Vec<usize> = Vec::new();
    let mut scr0_offs: Vec<usize> = Vec::new();
    let mut scr1_offs: Vec<usize> = Vec::new();
    for &noff in name_offs {
        w.u64(noff);
        oh_offs.push(w.buf.len());
        w.u64(0);
        w.u32(cache_type);
        w.u32(0);
        scr0_offs.push(w.buf.len());
        w.u64(0);
        scr1_offs.push(w.buf.len());
        w.u64(0);
    }
    (start, oh_offs, scr0_offs, scr1_offs)
}

fn hdf_dataspace(dims: &[u64]) -> Vec<u8> {
    let mut b: Vec<u8> = vec![1u8, dims.len() as u8, 1, 0, 0, 0, 0, 0];
    for d in dims {
        b.extend_from_slice(&d.to_le_bytes());
    }
    for d in dims {
        b.extend_from_slice(&d.to_le_bytes());
    }
    b
}

fn index_freq_is_some<'py>(f: &Option<Bound<'py, PyBytes>>) -> bool {
    f.is_some()
}

struct HdfDs {
    name: String,
    tag: String,
    str_len: usize,
    dims: Vec<u64>,
    payload: Vec<u8>,
    is_values: bool,
    is_vlarray: bool,
}

#[pyfunction]
#[pyo3(signature = (path, group, index_tag, index_bytes, index_kind, cols, complevel, index_name=None, index_freq=None, index_class=None, cols_name=None, str_pickle=None))]
fn write_hdf5<'py>(
    _py: Python<'py>,
    path: String,
    group: String,
    index_tag: String,
    index_bytes: Bound<'py, PyBytes>,
    index_kind: String,
    cols: Vec<(String, String, Bound<'py, PyBytes>)>,
    complevel: i64,
    index_name: Option<String>,
    index_freq: Option<Bound<'py, PyBytes>>,
    index_class: Option<String>,
    cols_name: Option<String>,
    str_pickle: Option<Bound<'py, PyBytes>>,
) -> PyResult<()> {
    let bad = |m: &str| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("write_hdf5: {m}"));
    if group.is_empty() || group.contains('/') || group.contains('\0') {
        return Err(bad("bad group name"));
    }
    let idx_sz = hdf_itemsize(&index_tag).ok_or_else(|| bad("bad index tag"))?;
    if idx_sz == 0 || !matches!(index_tag.as_str(), "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64") {
        return Err(bad("bad index tag"));
    }
    let idx_data = index_bytes.as_bytes();
    if idx_data.len() % idx_sz != 0 {
        return Err(bad("index length mismatch"));
    }
    let nrows = idx_data.len() / idx_sz;
    if cols.is_empty() {
        return Err(bad("no columns"));
    }
    let str_pickle_bytes: Option<Vec<u8>> =
        str_pickle.as_ref().map(|b| b.as_bytes().to_vec());
    let mut col_data: Vec<Vec<u8>> = Vec::with_capacity(cols.len());
    for (_, tag, bytes) in &cols {
        if tag == "strvals" {
            if str_pickle_bytes.is_none() {
                return Err(bad("strvals without pickle"));
            }
            col_data.push(Vec::new());
            continue;
        }
        let sz = hdf_itemsize(tag).ok_or_else(|| bad("bad column tag"))?;
        let d = bytes.as_bytes();
        if d.len() != nrows * sz {
            return Err(bad("column length mismatch"));
        }
        col_data.push(d.to_vec());
    }
    // Blocks grouped by exact dtype tag, first-appearance order.
    let mut blocks: Vec<(String, Vec<usize>)> = Vec::new();
    for (j, (_, tag, _)) in cols.iter().enumerate() {
        match blocks.iter_mut().find(|(t, _)| t == tag) {
            Some((_, items)) => items.push(j),
            None => blocks.push((tag.clone(), vec![j])),
        }
    }
    let nblocks = blocks.len();
    let names: Vec<String> = cols.iter().map(|(n, _, _)| n.clone()).collect();
    let str_payload = |subset: &[usize], width: usize| -> Vec<u8> {
        let mut out: Vec<u8> = Vec::with_capacity(subset.len() * width);
        for &j in subset {
            let b = names[j].as_bytes();
            out.extend_from_slice(b);
            out.resize(out.len() + (width - b.len()), 0);
        }
        out
    };
    let axis0_all: Vec<usize> = (0..cols.len()).collect();
    let axis0_width = names.iter().map(|n| n.len()).max().unwrap_or(0).max(1);
    let mut datasets: Vec<HdfDs> = Vec::new();
    datasets.push(HdfDs {
        name: "axis0".to_string(),
        tag: "str".to_string(),
        str_len: axis0_width,
        dims: vec![cols.len() as u64],
        payload: str_payload(&axis0_all, axis0_width),
        is_values: false,
        is_vlarray: false,
    });
    datasets.push(HdfDs {
        name: "axis1".to_string(),
        tag: index_tag.clone(),
        str_len: 0,
        dims: vec![nrows as u64],
        payload: idx_data.to_vec(),
        is_values: false,
        is_vlarray: false,
    });
    for (bi, (tag, items)) in blocks.iter().enumerate() {
        let width = items.iter().map(|&j| names[j].len()).max().unwrap_or(0).max(1);
        let sz = hdf_itemsize(tag).unwrap_or(8);
        let mut payload: Vec<u8> = Vec::with_capacity(nrows * items.len() * sz);
        if tag == "strvals" {
            payload = str_pickle_bytes.clone().unwrap_or_default();
        } else {
            for r in 0..nrows {
                for &j in items {
                    payload.extend_from_slice(&col_data[j][r * sz..(r + 1) * sz]);
                }
            }
        }
        datasets.push(HdfDs {
            name: format!("block{bi}_items"),
            tag: "str".to_string(),
            str_len: width,
            dims: vec![items.len() as u64],
            payload: str_payload(items, width),
            is_values: false,
            is_vlarray: false,
        });
        datasets.push(HdfDs {
            name: format!("block{bi}_values"),
            tag: tag.clone(),
            str_len: 0,
            dims: vec![nrows as u64, items.len() as u64],
            payload,
            is_values: true,
            is_vlarray: tag == "strvals",
        });
    }

    let mut w = HdfW::new();
    w.buf.resize(96, 0);
    // Root group object header at 96.
    let root_msgs: Vec<(u16, u8, Vec<u8>)> = vec![
        (0x0011u16, 0u8, vec![0u8; 16]),
        (0x000cu16, 0u8, hdf_attr_str("CLASS", b"GROUP", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("TITLE", b"", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("VERSION", b"1.0", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("PYTABLES_FORMAT_VERSION", b"2.1", 0x10)),
    ];
    let (root_oh, root_msg_offs) = hdf_oh(&mut w, &root_msgs);
    let _ = root_oh;
    // Root heap + tree + snod.
    let (root_tree, root_heap, root_oh_fields, root_scr0_fields, root_scr1_fields) =
        hdf_links(&mut w, std::slice::from_ref(&group), 1);
    // The /{group} group object header.
    let mut group_msgs: Vec<(u16, u8, Vec<u8>)> = vec![
        (0x0011u16, 0u8, vec![0u8; 16]),
        (0x000cu16, 0u8, hdf_attr_str("CLASS", b"GROUP", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("TITLE", b"", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("VERSION", b"1.0", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("axis0_variety", b"regular", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("axis1_variety", b"regular", 0x10)),
    ];
    for bi in 0..nblocks {
        group_msgs.push((
            0x000cu16,
            0u8,
            hdf_attr_str(&format!("block{bi}_items_variety"), b"regular", 0x10),
        ));
    }
    group_msgs.push((0x000cu16, 0u8, hdf_attr_str("encoding", b"UTF-8", 0x10)));
    group_msgs.push((0x000cu16, 0u8, hdf_attr_str("errors", b"strict", 0x10)));
    group_msgs.push((0x000cu16, 0u8, hdf_attr_i64("nblocks", nblocks as i64)));
    group_msgs.push((0x000cu16, 0u8, hdf_attr_i64("ndim", 2)));
    group_msgs.push((0x000cu16, 0u8, hdf_attr_str("pandas_type", b"frame", 0x10)));
    group_msgs.push((0x000cu16, 0u8, hdf_attr_str("pandas_version", b"0.15.2", 0x10)));
    let (group_oh, group_msg_offs) = hdf_oh(&mut w, &group_msgs);
    // Group heap + tree + snod.
    let ds_names: Vec<String> = datasets.iter().map(|d| d.name.clone()).collect();
    let (group_tree, group_heap, ds_oh_fields, _ds_scr0, _ds_scr1) =
        hdf_links(&mut w, &ds_names, 0);
    // Dataset object headers.
    let mut layout_patch_offs: Vec<usize> = Vec::with_capacity(datasets.len());
    let mut vlarray_layout_offs: Vec<Option<usize>> = Vec::with_capacity(datasets.len());
    for (di, ds) in datasets.iter().enumerate() {
        let mut msgs: Vec<(u16, u8, Vec<u8>)> = Vec::new();
        if ds.is_vlarray {
            let mut dsp: Vec<u8> = vec![1u8, 1, 1, 0, 0, 0, 0, 0];
            dsp.extend_from_slice(&1u64.to_le_bytes());
            dsp.extend_from_slice(&u64::MAX.to_le_bytes());
            msgs.push((0x0001u16, 0u8, dsp));
            msgs.push((0x0003u16, 1u8, vec![
                0x19u8, 0, 0, 0, 16, 0, 0, 0, 0x10, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0x08, 0x00, 0,
                0, 0, 0,
            ]));
            msgs.push((0x0005u16, 1u8, vec![2u8, 3, 0, 1, 0, 0, 0, 0]));
            let mut layout_body = vec![0u8; 24];
            layout_body[0] = 3;
            layout_body[1] = 2;
            layout_body[2] = 2;
            layout_body[11..15].copy_from_slice(&65536u32.to_le_bytes());
            layout_body[15..19].copy_from_slice(&16u32.to_le_bytes());
            msgs.push((0x0008u16, 0u8, layout_body));
            msgs.push((0x000cu16, 0u8, hdf_attr_str("CLASS", b"VLARRAY", 0x10)));
            msgs.push((0x000cu16, 0u8, hdf_attr_str("VERSION", b"1.4", 0x10)));
            msgs.push((0x000cu16, 0u8, hdf_attr_str("TITLE", b"", 0x10)));
            msgs.push((0x000cu16, 0u8, hdf_attr_str("PSEUDOATOM", b"object", 0x10)));
            msgs.push((0x000cu16, 0u8, hdf_attr_transposed()));
            let (oh_addr, msg_offs) = hdf_oh(&mut w, &msgs);
            vlarray_layout_offs.push(Some(msg_offs[3] + 3));
            layout_patch_offs.push(0);
            w.patch_u64(ds_oh_fields[di], oh_addr);
            continue;
        }
        vlarray_layout_offs.push(None);
        msgs.push((0x0001u16, 0u8, hdf_dataspace(&ds.dims)));
        msgs.push((0x0003u16, 1u8, hdf_datatype(&ds.tag, ds.str_len)));
        let ds_elem: u64 = if ds.tag == "str" {
            ds.str_len as u64
        } else {
            hdf_itemsize(&ds.tag).unwrap_or(8) as u64
        };
        if complevel > 0 {
            msgs.push((0x0005u16, 1u8, vec![2u8, 3, 0, 1, 0, 0, 0, 0]));
            let mut pipe: Vec<u8> = vec![1u8, 2, 0, 0, 0, 0, 0, 0];
            let filt = |id: u16, name: &[u8], cd: u32, pipe: &mut Vec<u8>| {
                let rec_start = pipe.len();
                pipe.extend_from_slice(&id.to_le_bytes());
                pipe.extend_from_slice(&((name.len() + 1) as u16).to_le_bytes());
                pipe.extend_from_slice(&1u16.to_le_bytes());
                pipe.extend_from_slice(&1u16.to_le_bytes());
                pipe.extend_from_slice(name);
                pipe.push(0);
                pipe.extend_from_slice(&cd.to_le_bytes());
                while !(pipe.len() - rec_start).is_multiple_of(8) {
                    pipe.push(0);
                }
            };
            filt(2, b"shuffle", ds_elem as u32, &mut pipe);
            filt(1, b"deflate", complevel as u32, &mut pipe);
            msgs.push((0x000bu16, 1u8, pipe));
            let ndims = ds.dims.len();
            let mut layout_body = vec![0u8; ((11 + 4 * (ndims + 1)) + 7) & !7];
            layout_body[0] = 3;
            layout_body[1] = 2;
            layout_body[2] = (ndims + 1) as u8;
            for (di, d) in ds.dims.iter().enumerate() {
                let off = 11 + 4 * di;
                layout_body[off..off + 4].copy_from_slice(&(*d as u32).to_le_bytes());
            }
            let eoff = 11 + 4 * ndims;
            layout_body[eoff..eoff + 4].copy_from_slice(&(ds_elem as u32).to_le_bytes());
            let layout_idx = msgs.len();
            msgs.push((0x0008u16, 0u8, layout_body));
            msgs.push((0x000cu16, 0u8, hdf_attr_str("CLASS", b"ARRAY", 0x10)));
            msgs.push((0x000cu16, 0u8, hdf_attr_str("VERSION", b"2.4", 0x10)));
            msgs.push((0x000cu16, 0u8, hdf_attr_str("TITLE", b"", 0x10)));
            msgs.push((0x000cu16, 0u8, hdf_attr_str("FLAVOR", b"numpy", 0x10)));
            msgs.push((0x000cu16, 0u8, hdf_attr_transposed()));
            if !ds.is_values {
                let is_axis1 = ds.name == "axis1";
                let kind: &[u8] = if is_axis1 { index_kind.as_bytes() } else { b"string" };
                msgs.push((0x000cu16, 0u8, hdf_attr_str("kind", kind, 0x10)));
                let nm: &[u8] = if is_axis1 {
                    index_name.as_deref().map(|v| v.as_bytes()).unwrap_or(b"N.")
                } else {
                    cols_name.as_deref().map(|v| v.as_bytes()).unwrap_or(b"N.")
                };
                let nm_charset = if nm == b"N." { 0x00 } else { 0x10 };
                msgs.push((0x000cu16, 0u8, hdf_attr_str("name", nm, nm_charset)));
                if is_axis1 {
                    if let Some(ic) = &index_class {
                        msgs.push((0x000cu16, 0u8, hdf_attr_str("index_class", ic.as_bytes(), 0x10)));
                    }
                    if index_freq_is_some(&index_freq) {
                        msgs.push((0x000cu16, 0u8, hdf_attr_str("freq", index_freq.as_ref().unwrap().as_bytes(), 0x00)));
                    } else if index_class.is_some() || index_kind == "timedelta64" {
                        msgs.push((0x000cu16, 0u8, hdf_attr_str("freq", b"N.", 0x00)));
                    }
                }
            }
            let (oh_addr, msg_offs) = hdf_oh(&mut w, &msgs);
            layout_patch_offs.push(msg_offs[layout_idx] + 3);
            w.patch_u64(ds_oh_fields[di], oh_addr);
            continue;
        }
        msgs.push((0x0005u16, 1u8, vec![2u8, 2, 2, 1, 0, 0, 0, 0]));
        let mut layout_body = vec![0u8; 24];
        layout_body[0] = 3;
        layout_body[1] = 1;
        layout_body[10..18].copy_from_slice(&(ds.payload.len() as u64).to_le_bytes());
        msgs.push((0x0008u16, 0u8, layout_body));
        msgs.push((0x000cu16, 0u8, hdf_attr_str("CLASS", b"ARRAY", 0x10)));
        msgs.push((0x000cu16, 0u8, hdf_attr_str("VERSION", b"2.4", 0x10)));
        msgs.push((0x000cu16, 0u8, hdf_attr_str("TITLE", b"", 0x10)));
        msgs.push((0x000cu16, 0u8, hdf_attr_str("FLAVOR", b"numpy", 0x10)));
        msgs.push((0x000cu16, 0u8, hdf_attr_transposed()));
        if !ds.is_values {
            let is_axis1 = ds.name == "axis1";
            let kind: &[u8] = if is_axis1 {
                index_kind.as_bytes()
            } else {
                b"string"
            };
            msgs.push((0x000cu16, 0u8, hdf_attr_str("kind", kind, 0x10)));
            let nm: &[u8] = if is_axis1 {
                index_name.as_deref().map(|v| v.as_bytes()).unwrap_or(b"N.")
            } else {
                cols_name.as_deref().map(|v| v.as_bytes()).unwrap_or(b"N.")
            };
            msgs.push((0x000cu16, 0u8, hdf_attr_str("name", nm, 0x00)));
            if is_axis1 {
                if let Some(ic) = &index_class {
                    msgs.push((0x000cu16, 0u8, hdf_attr_str("index_class", ic.as_bytes(), 0x10)));
                }
                if index_freq_is_some(&index_freq) {
                    msgs.push((0x000cu16, 0u8, hdf_attr_str("freq", index_freq.as_ref().unwrap().as_bytes(), 0x00)));
                } else if index_class.is_some() || index_kind == "timedelta64" {
                    msgs.push((0x000cu16, 0u8, hdf_attr_str("freq", b"N.", 0x00)));
                }
            }
        }
        let (oh_addr, msg_offs) = hdf_oh(&mut w, &msgs);
        // Layout message is the 4th message; address field at body+2.
        layout_patch_offs.push(msg_offs[3] + 2);
        w.patch_u64(ds_oh_fields[di], oh_addr);
    }
    // Dataset payloads.
    for (di, ds) in datasets.iter().enumerate() {
        if ds.is_vlarray {
            // Type-1 B-tree (single chunk) + chunk (heap id) + GCOL.
            w.align8();
            let tree_addr = w.pos();
            let chunk_addr = tree_addr + 80;
            let gcol_addr = chunk_addr + 16;
            let plen = ds.payload.len() as u64;
            w.w(b"TREE");
            w.u8(1);
            w.u8(0);
            w.u16(1);
            w.u64(HDF_UNDEF);
            w.u64(HDF_UNDEF);
            w.u64(16);
            w.u64(0);
            w.u64(0);
            w.u64(chunk_addr);
            w.u64(0);
            w.u64(65536);
            w.u64(16);
            w.align8();
            w.u32(plen as u32);
            w.u64(gcol_addr);
            w.u32(1);
            w.w(b"GCOL");
            w.u8(1);
            w.w(&[0u8, 0, 0]);
            let collsize = (((32 + plen as usize) + 7) & !7).max(4096) as u64;
            w.u64(collsize);
            w.u64(1);
            w.u64(plen);
            w.w(&ds.payload);
            w.align8();
            let remaining = collsize - (w.pos() - gcol_addr);
            if remaining >= 16 {
                w.u64(0);
                w.u64(remaining);
            }
            while (w.pos() - gcol_addr) < collsize {
                w.u8(0);
            }
            if let Some(loff) = vlarray_layout_offs[di] {
                w.patch_u64(loff, tree_addr);
            }
            continue;
        }
        if complevel > 0 {
            let ds_elem: u64 = if ds.tag == "str" {
                ds.str_len as u64
            } else {
                hdf_itemsize(&ds.tag).unwrap_or(8) as u64
            };
            let esz = ds_elem as usize;
            let n_elem = ds.payload.len().checked_div(esz).unwrap_or(0);
            let mut shuffled = vec![0u8; ds.payload.len()];
            for i in 0..n_elem {
                for j in 0..esz {
                    shuffled[j * n_elem + i] = ds.payload[i * esz + j];
                }
            }
            let filtered = hdf_zlib_store(&shuffled);
            let ndims = ds.dims.len();
            let fields = ndims + 2;
            w.align8();
            let tree_addr = w.pos();
            let node_size = 24 + fields * 8 + 8 + fields * 8;
            let chunk_addr = tree_addr + node_size as u64 + 4096;
            w.w(b"TREE");
            w.u8(1);
            w.u8(0);
            w.u16(1);
            w.u64(HDF_UNDEF);
            w.u64(HDF_UNDEF);
            w.u64(filtered.len() as u64);
            for _ in 0..(fields - 1) {
                w.u64(0);
            }
            w.u64(chunk_addr);
            w.u64(0);
            for d in &ds.dims {
                w.u64(*d);
            }
            w.u64(ds_elem);
            w.w(&[0u8; 4096]);
            w.align8();
            debug_assert_eq!(w.pos(), chunk_addr);
            w.patch_u64(layout_patch_offs[di], tree_addr);
            w.w(&filtered);
            continue;
        }
        w.align8();
        let addr = w.pos();
        w.patch_u64(layout_patch_offs[di], addr);
        w.w(&ds.payload);
    }
    // Patches: symbol table messages and root SNOD entry.
    w.patch_u64(root_msg_offs[0], root_tree);
    w.patch_u64(root_msg_offs[0] + 8, root_heap);
    w.patch_u64(root_oh_fields[0], group_oh);
    w.patch_u64(root_scr0_fields[0], group_tree);
    w.patch_u64(root_scr1_fields[0], group_heap);
    w.patch_u64(group_msg_offs[0], group_tree);
    w.patch_u64(group_msg_offs[0] + 8, group_heap);
    // Superblock.
    let eof = w.pos();
    w.buf[0..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    w.buf[13] = 8;
    w.buf[14] = 8;
    w.patch_u16(16, 4);
    w.patch_u16(18, 16);
    w.patch_u64(32, HDF_UNDEF);
    w.patch_u64(40, eof);
    w.patch_u64(48, HDF_UNDEF);
    w.patch_u64(56, 0);
    w.patch_u64(64, 96);
    w.patch_u32(72, 1);
    w.patch_u64(80, root_tree);
    w.patch_u64(88, root_heap);
    std::fs::write(&path, &w.buf).map_err(|e| PyErr::new::<pyo3::exceptions::PyOSError, _>(format!("write_hdf5: {e}")))?;
    Ok(())
}

// ---------- HDF5 table-format writer (PyTables-compatible subset) ----------
// Chunked structured dataset (index field + per-dtype block fields)
// and protocol-0 pickle metadata attrs, mirroring what pandas'
// fixed... table-format writer produces, minus the _i_table index
// machinery (plain reads do not require it).

fn hdf_member_datatype(tag: &str, str_len: usize) -> Vec<u8> {
    match tag {
        "f32" => vec![
            0x11u8, 0x20, 0x1f, 0x00, 4, 0, 0, 0, 0, 0, 0x20, 0x00, 0x17, 0x08, 0x00, 0x17, 0x7f,
            0x00, 0, 0,
        ],
        "f64" => vec![
            0x11u8, 0x20, 0x3f, 0x00, 8, 0, 0, 0, 0, 0, 0x40, 0x00, 0x34, 0x0b, 0x00, 0x34, 0xff,
            0x03, 0, 0,
        ],
        "bool" => vec![0x10u8, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0x08, 0x00],
        "str" | "strdata" => {
            let mut b = vec![0x13u8, 0, 0, 0];
            b.extend_from_slice(&(str_len as u32).to_le_bytes());
            b
        }
        _ => {
            let sz = hdf_itemsize(tag).unwrap_or(8) as u32;
            let signed = tag.starts_with('i');
            let mut b = vec![0x10u8, if signed { 0x08 } else { 0x00 }, 0, 0];
            b.extend_from_slice(&sz.to_le_bytes());
            b.extend_from_slice(&0u16.to_le_bytes());
            b.extend_from_slice(&((sz * 8) as u16).to_le_bytes());
            b
        }
    }
}

fn hdf_array_datatype(tag: &str, str_len: usize, count: u64, base_size: u32) -> Vec<u8> {
    let mut b: Vec<u8> = vec![0x2au8, 0, 0, 0];
    b.extend_from_slice(&base_size.to_le_bytes());
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&(count as u32).to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&hdf_member_datatype(tag, str_len));
    b
}

fn hdf_zlib_store(data: &[u8]) -> Vec<u8> {
    // Valid zlib stream using stored (uncompressed) deflate blocks.
    let mut out: Vec<u8> = Vec::with_capacity(data.len() + 64);
    out.extend_from_slice(&[0x78u8, 0x01]);
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    let adler: u32 = (b << 16) | a;
    if data.is_empty() {
        out.push(1u8);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(!0u16).to_le_bytes());
    } else {
        let mut off = 0usize;
        while off < data.len() {
            let take = (data.len() - off).min(65535);
            let last = off + take == data.len();
            out.push(if last { 1u8 } else { 0u8 });
            out.extend_from_slice(&(take as u16).to_le_bytes());
            out.extend_from_slice(&(!(take as u16)).to_le_bytes());
            out.extend_from_slice(&data[off..off + take]);
            off += take;
        }
    }
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

#[pyfunction]
#[pyo3(signature = (path, group, index_tag, index_bytes, index_kind, cols, str_width, group_pickles, block_kinds, block_dtypes, complevel, index_name=None, cols_name=None))]
fn write_hdf5_table<'py>(
    _py: Python<'py>,
    path: String,
    group: String,
    index_tag: String,
    index_bytes: Bound<'py, PyBytes>,
    index_kind: String,
    cols: Vec<(String, String, Bound<'py, PyBytes>)>,
    str_width: i64,
    group_pickles: Vec<Bound<'py, PyBytes>>,
    block_kinds: Vec<Bound<'py, PyBytes>>,
    block_dtypes: Vec<String>,
    complevel: i64,
    index_name: Option<String>,
    cols_name: Option<String>,
) -> PyResult<()> {
    let bad = |m: &str| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("write_hdf5_table: {m}"));
    let _ = (&group_pickles, &block_kinds, &block_dtypes, &cols_name);
    if group.is_empty() || group.contains('/') || group.contains('\0') {
        return Err(bad("bad group name"));
    }
    if group_pickles.len() != 5 || block_kinds.len() != block_dtypes.len() {
        return Err(bad("bad pickle args"));
    }
    let idx_sz = hdf_itemsize(&index_tag).ok_or_else(|| bad("bad index tag"))?;
    let idx_data = index_bytes.as_bytes();
    if idx_data.len() % idx_sz != 0 {
        return Err(bad("index length mismatch"));
    }
    let nrows = idx_data.len() / idx_sz;
    if cols.is_empty() || nrows == 0 {
        return Err(bad("empty frame"));
    }
    let strw: usize = if str_width > 0 { str_width as usize } else { 0 };
    let mut col_data: Vec<Vec<u8>> = Vec::with_capacity(cols.len());
    for (_, tag, bytes) in &cols {
        let d = bytes.as_bytes();
        let expect = if tag == "strdata" {
            if strw == 0 {
                return Err(bad("strdata without width"));
            }
            nrows * strw
        } else {
            let sz = hdf_itemsize(tag).ok_or_else(|| bad("bad column tag"))?;
            nrows * sz
        };
        if d.len() != expect {
            return Err(bad("column length mismatch"));
        }
        col_data.push(d.to_vec());
    }
    // Blocks grouped by exact dtype tag, first-appearance order.
    let mut blocks: Vec<(String, Vec<usize>)> = Vec::new();
    for (j, (_, tag, _)) in cols.iter().enumerate() {
        match blocks.iter_mut().find(|(t, _)| t == tag) {
            Some((_, items)) => items.push(j),
            None => blocks.push((tag.clone(), vec![j])),
        }
    }
    if blocks.len() != block_kinds.len() {
        return Err(bad("block count mismatch"));
    }
    // Fields: index scalar field, then one array field per block.
    #[allow(dead_code)]
    struct Field {
        name: String,
        offset: u32,
        size: u32,
        tag: String,
        count: u64,
        is_index: bool,
    }
    let mut fields: Vec<Field> = Vec::new();
    let mut offset: u32 = 0;
    fields.push(Field {
        name: "index".to_string(),
        offset,
        size: idx_sz as u32,
        tag: index_tag.clone(),
        count: 1,
        is_index: true,
    });
    offset += idx_sz as u32;
    for (bi, (tag, items)) in blocks.iter().enumerate() {
        let item_sz = if tag == "strdata" { strw } else { hdf_itemsize(tag).ok_or_else(|| bad("bad tag"))? };
        let fsize = (items.len() * item_sz) as u32;
        fields.push(Field {
            name: format!("values_block_{bi}"),
            offset,
            size: fsize,
            tag: tag.clone(),
            count: items.len() as u64,
            is_index: false,
        });
        offset += fsize;
    }
    let rowsize = offset;
    // Compound datatype body.
    let mut compound: Vec<u8> = vec![0x26u8, (fields.len() & 0xff) as u8, ((fields.len() >> 8) & 0xff) as u8, 0];
    compound.extend_from_slice(&rowsize.to_le_bytes());
    for f in &fields {
        let member_start = compound.len();
        let nm = f.name.as_bytes();
        compound.extend_from_slice(nm);
        compound.push(0);
        while !(compound.len() - member_start).is_multiple_of(8) {
            compound.push(0);
        }
        // Name field is padded relative to the member start.
        compound.extend_from_slice(&f.offset.to_le_bytes());
        if f.is_index {
            compound.extend_from_slice(&hdf_member_datatype(&f.tag, 0));
        } else if f.tag == "strdata" {
            compound.extend_from_slice(&hdf_array_datatype("str", strw, f.count, strw as u32));
        } else {
            let base_sz = hdf_itemsize(&f.tag).unwrap_or(8) as u32;
            compound.extend_from_slice(&hdf_array_datatype(&f.tag, 0, f.count, base_sz));
        }
    }
    while !compound.len().is_multiple_of(8) {
        compound.push(0);
    }

    let mut w = HdfW::new();
    w.buf.resize(96, 0);
    let root_msgs: Vec<(u16, u8, Vec<u8>)> = vec![
        (0x0011u16, 0u8, vec![0u8; 16]),
        (0x000cu16, 0u8, hdf_attr_str("CLASS", b"GROUP", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("TITLE", b"", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("VERSION", b"1.0", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("PYTABLES_FORMAT_VERSION", b"2.1", 0x10)),
    ];
    let (_root_oh, root_msg_offs) = hdf_oh(&mut w, &root_msgs);
    let (root_tree, root_heap, root_oh_fields, root_scr0_fields, root_scr1_fields) =
        hdf_links(&mut w, std::slice::from_ref(&group), 1);
    // /{group} group header with table metadata attrs.
    let gp: Vec<&[u8]> = group_pickles.iter().map(|b| b.as_bytes()).collect();
    let group_msgs: Vec<(u16, u8, Vec<u8>)> = vec![
        (0x0011u16, 0u8, vec![0u8; 16]),
        (0x000cu16, 0u8, hdf_attr_str("CLASS", b"GROUP", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("TITLE", b"", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("VERSION", b"1.0", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("data_columns", gp[0], 0x00)),
        (0x000cu16, 0u8, hdf_attr_str("encoding", b"UTF-8", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("errors", b"strict", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("index_cols", gp[1], 0x00)),
        (0x000cu16, 0u8, hdf_attr_str("info", gp[2], 0x00)),
        (0x000cu16, 0u8, hdf_attr_i64("levels", 1)),
        (0x000cu16, 0u8, hdf_attr_str("nan_rep", b"nan", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("non_index_axes", gp[3], 0x00)),
        (0x000cu16, 0u8, hdf_attr_str("pandas_type", b"frame_table", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("pandas_version", b"0.15.2", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("table_type", b"appendable_frame", 0x10)),
        (0x000cu16, 0u8, hdf_attr_str("values_cols", gp[4], 0x00)),
    ];
    let (group_oh, group_msg_offs) = hdf_oh(&mut w, &group_msgs);
    let (group_tree, group_heap, ds_oh_fields, _s0, _s1) =
        hdf_links(&mut w, &["table".to_string()], 0);
    // Table dataset object header.
    let mut msgs: Vec<(u16, u8, Vec<u8>)> = Vec::new();
    let mut dsp: Vec<u8> = vec![1u8, 1, 1, 0, 0, 0, 0, 0];
    dsp.extend_from_slice(&(nrows as u64).to_le_bytes());
    dsp.extend_from_slice(&u64::MAX.to_le_bytes());
    msgs.push((0x0001u16, 0u8, dsp));
    msgs.push((0x0003u16, 1u8, compound));
    msgs.push((0x0005u16, 1u8, vec![2u8, 3, 0, 1, 0, 0, 0, 0]));
    if complevel > 0 {
        // Filter pipeline: shuffle (cd=element size), then deflate
        // (cd=complevel), mirroring PyTables' filter list.
        let mut pipe: Vec<u8> = vec![1u8, 2, 0, 0, 0, 0, 0, 0];
        let filt = |id: u16, name: &[u8], cd: u32, pipe: &mut Vec<u8>| {
            let rec_start = pipe.len();
            pipe.extend_from_slice(&id.to_le_bytes());
            pipe.extend_from_slice(&((name.len() + 1) as u16).to_le_bytes());
            pipe.extend_from_slice(&1u16.to_le_bytes());
            pipe.extend_from_slice(&1u16.to_le_bytes());
            pipe.extend_from_slice(name);
            pipe.push(0);
            pipe.extend_from_slice(&cd.to_le_bytes());
            while !(pipe.len() - rec_start).is_multiple_of(8) {
                pipe.push(0);
            }
        };
        filt(2, b"shuffle", rowsize, &mut pipe);
        filt(1, b"deflate", complevel as u32, &mut pipe);
        msgs.push((0x000bu16, 1u8, pipe));
    }
    let layout_idx = msgs.len();
    let mut layout_body = vec![0u8; 24];
    layout_body[0] = 3;
    layout_body[1] = 2;
    layout_body[2] = 2;
    layout_body[11..15].copy_from_slice(&(nrows as u32).to_le_bytes());
    layout_body[15..19].copy_from_slice(&rowsize.to_le_bytes());
    msgs.push((0x0008u16, 0u8, layout_body));
    msgs.push((0x000cu16, 0u8, hdf_attr_str("CLASS", b"TABLE", 0x10)));
    msgs.push((0x000cu16, 0u8, hdf_attr_str("VERSION", b"2.7", 0x10)));
    msgs.push((0x000cu16, 0u8, hdf_attr_str("TITLE", b"", 0x10)));
    for (fi, f) in fields.iter().enumerate() {
        msgs.push((0x000cu16, 0u8, hdf_attr_str(&format!("FIELD_{fi}_NAME"), f.name.as_bytes(), 0x10)));
    }
    for (fi, f) in fields.iter().enumerate() {
        let (dt_body, data): (Vec<u8>, Vec<u8>) = if f.is_index {
            (hdf_member_datatype(&f.tag, 0), vec![0u8; idx_sz])
        } else if f.tag == "strdata" {
            let mut d = vec![0x13u8, 0, 0, 0];
            d.extend_from_slice(&1u32.to_le_bytes());
            (d, vec![0u8; 1])
        } else if f.tag == "bool" {
            (hdf_member_datatype("u8", 0), vec![0u8; 1])
        } else {
            let sz = hdf_itemsize(&f.tag).unwrap_or(8);
            (hdf_member_datatype(&f.tag, 0), vec![0u8; sz])
        };
        msgs.push((0x000cu16, 0u8, hdf_attr(&format!("FIELD_{fi}_FILL"), &dt_body, &data)));
    }
    msgs.push((0x000cu16, 0u8, hdf_attr_i64("NROWS", nrows as i64)));
    msgs.push((0x000cu16, 0u8, hdf_attr_str("index_kind", index_kind.as_bytes(), 0x10)));
    for (bi, _tag) in blocks.iter().enumerate() {
        msgs.push((0x000cu16, 0u8, hdf_attr_str(&format!("values_block_{bi}_kind"), block_kinds[bi].as_bytes(), 0x00)));
        msgs.push((0x000cu16, 0u8, hdf_attr_str(&format!("values_block_{bi}_meta"), b"N.", 0x00)));
        msgs.push((0x000cu16, 0u8, hdf_attr_str(&format!("values_block_{bi}_dtype"), block_dtypes[bi].as_bytes(), 0x10)));
    }
    let _ = &index_name;
    let (ds_oh, ds_msg_offs) = hdf_oh(&mut w, &msgs);
    w.patch_u64(ds_oh_fields[0], ds_oh);
    // Row payload (then optional shuffle+deflate filtering).
    let mut payload: Vec<u8> = Vec::with_capacity(nrows * (rowsize as usize));
    for r in 0..nrows {
        payload.extend_from_slice(&idx_data[r * idx_sz..(r + 1) * idx_sz]);
        for (_tag, items) in &blocks {
            for &j in items {
                let tag = &cols[j].1;
                let sz = if tag == "strdata" { strw } else { hdf_itemsize(tag).unwrap_or(8) };
                payload.extend_from_slice(&col_data[j][r * sz..(r + 1) * sz]);
            }
        }
    }
    if complevel > 0 {
        let esz = rowsize as usize;
        let n_elem = nrows;
        let mut shuffled = vec![0u8; payload.len()];
        for i in 0..n_elem {
            for j in 0..esz {
                shuffled[j * n_elem + i] = payload[i * esz + j];
            }
        }
        payload = hdf_zlib_store(&shuffled);
    }
    // Chunk: type-1 B-tree + padding + payload.
    w.align8();
    let tree_addr = w.pos();
    let chunk_addr = tree_addr + 80 + 4096;
    let chunk_bytes = payload.len() as u64;
    w.w(b"TREE");
    w.u8(1);
    w.u8(0);
    w.u16(1);
    w.u64(HDF_UNDEF);
    w.u64(HDF_UNDEF);
    w.u64(chunk_bytes);
    w.u64(0);
    w.u64(0);
    w.u64(chunk_addr);
    w.u64(0);
    w.u64(nrows as u64);
    w.u64(rowsize as u64);
    w.w(&[0u8; 4096]);
    w.align8();
    debug_assert_eq!(w.pos(), chunk_addr);
    w.w(&payload);
    // Patches.
    w.patch_u64(ds_msg_offs[layout_idx] + 3, tree_addr);
    w.patch_u64(root_msg_offs[0], root_tree);
    w.patch_u64(root_msg_offs[0] + 8, root_heap);
    w.patch_u64(root_oh_fields[0], group_oh);
    w.patch_u64(root_scr0_fields[0], group_tree);
    w.patch_u64(root_scr1_fields[0], group_heap);
    w.patch_u64(group_msg_offs[0], group_tree);
    w.patch_u64(group_msg_offs[0] + 8, group_heap);
    let eof = w.pos();
    w.buf[0..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    w.buf[13] = 8;
    w.buf[14] = 8;
    w.patch_u16(16, 4);
    w.patch_u16(18, 16);
    w.patch_u64(32, HDF_UNDEF);
    w.patch_u64(40, eof);
    w.patch_u64(48, HDF_UNDEF);
    w.patch_u64(56, 0);
    w.patch_u64(64, 96);
    w.patch_u32(72, 1);
    w.patch_u64(80, root_tree);
    w.patch_u64(88, root_heap);
    std::fs::write(&path, &w.buf)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyOSError, _>(format!("write_hdf5_table: {e}")))?;
    Ok(())
}

/// Row dedup over typed column values (numeric/bool/i64-view
/// datetime columns passed directly; pre-factorized i64 codes for
/// object columns). Open-addressing hash over row tuples with
/// pandas dedup equality (NaN==NaN, -0.0==0.0). Returns per-row
/// first/last/count plus encounter-order firsts with counts and
/// sorted lasts.
#[pyfunction]
fn parallel_dedup<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    mode: i64,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    // modes: 0=all six arrays, 1=[firsts,counts,lasts_sorted],
    // 2=[first_of_row,last_of_row,count_of_row],
    // 3/4/5=duplicated mask i64 (keep first/last/False)
    if !(0..=5).contains(&mode) {
        return Err(PyValueError::new_err("parallel_dedup: bad mode"));
    }
    let vbufs: Vec<ColBuf> = arrays
        .iter()
        .map(column_buf)
        .collect::<PyResult<Vec<ColBuf>>>()?;
    let vcols: Vec<ColSlice<'_>> = vbufs.iter().map(col_slice).collect();
    let n: usize = if vcols.is_empty() {
        // Zero key columns: caller handles n via... length unknown;
        // treat as empty (Python gate never calls with 0 cols + n>0
        // ambiguity is resolved there by passing a dummy codes col).
        0
    } else {
        vcols[0].len()
    };
    if vcols.iter().any(|c| c.len() != n) {
        return Err(PyValueError::new_err("parallel_dedup: length mismatch"));
    }
    #[inline]
    fn hash_val(c: &ColSlice<'_>, r: usize) -> u64 {
        match c {
            ColSlice::F64(v) => {
                let x = v[r];
                if x.is_nan() {
                    0x7ff8_0000_0000_0000
                } else if x == 0.0 {
                    0
                } else {
                    x.to_bits()
                }
            }
            ColSlice::F32(v) => {
                let x = v[r];
                if x.is_nan() {
                    0x7ff8_0000_0000_0000
                } else if x == 0.0 {
                    0
                } else {
                    (x as f64).to_bits()
                }
            }
            ColSlice::I64(v) => v[r] as u64,
            ColSlice::U64(v) => v[r],
            ColSlice::I32(v) => v[r] as i64 as u64,
            ColSlice::U32(v) => v[r] as u64,
            ColSlice::I16(v) => v[r] as i64 as u64,
            ColSlice::U16(v) => v[r] as u64,
            ColSlice::I8(v) => v[r] as i64 as u64,
            ColSlice::U8(v) => v[r] as u64,
        }
    }
    #[inline]
    fn eq_val(c: &ColSlice<'_>, a: usize, b: usize) -> bool {
        match c {
            ColSlice::F64(v) => v[a] == v[b] || (v[a].is_nan() && v[b].is_nan()),
            ColSlice::F32(v) => v[a] == v[b] || (v[a].is_nan() && v[b].is_nan()),
            ColSlice::I64(v) => v[a] == v[b],
            ColSlice::U64(v) => v[a] == v[b],
            ColSlice::I32(v) => v[a] == v[b],
            ColSlice::U32(v) => v[a] == v[b],
            ColSlice::I16(v) => v[a] == v[b],
            ColSlice::U16(v) => v[a] == v[b],
            ColSlice::I8(v) => v[a] == v[b],
            ColSlice::U8(v) => v[a] == v[b],
        }
    }
    let hash_row = |r: usize| -> u64 {
        let mut h: u64 = 0x243f6a8885a308d3;
        for c in &vcols {
            h = (h.rotate_left(5) ^ hash_val(c, r)).wrapping_mul(0x517cc1b727220a95);
        }
        h
    };
    struct Entry {
        hash: u64,
        last: i64,
        count: i64,
        rep: usize,
        gid: i64,
    }
    // Hash-sharded parallel dedup: rows partitioned by hash into
    // power-of-two shards, each deduped independently (encounter
    // order within shard), then groups merged sorted by first
    // occurrence (global encounter order) with gid remapping.
    let nshards: usize = if n < 32768 { 1 } else { 8 };
    let shard_mask: u64 = nshards as u64 - 1;
    let hashes: Vec<u64> = get_pool()
        .install(|| (0..n).into_par_iter().map(hash_row).collect::<Vec<u64>>());
    // Counting partition of rows by shard (parallel counts +
    // scatter into a flat index buffer; shard slices preserve
    // original row order).
    let (flat_idx, shard_base, shard_tot) = {
        let threads = get_pool().current_num_threads().max(1);
        let nchunks = if n < 65536 { 1 } else { threads * 2 };
        let chunk_len = if n == 0 { 1 } else { n.div_ceil(nchunks) };
        let chunk_ranges: Vec<(usize, usize)> = if n == 0 {
            Vec::new()
        } else {
            (0..nchunks)
                .map(|c| (c * chunk_len, ((c + 1) * chunk_len).min(n)))
                .filter(|&(s, e)| s < e)
                .collect()
        };
        let nch = chunk_ranges.len();
        let mut ch_counts: Vec<Vec<usize>> = vec![vec![0usize; nshards]; nch];
        get_pool().install(|| {
            ch_counts
                .par_iter_mut()
                .zip(chunk_ranges.par_iter())
                .for_each(|(cnt, &(s, e))| {
                    for i in s..e {
                        cnt[(hashes[i] & shard_mask) as usize] += 1;
                    }
                });
        });
        let mut shard_tot: Vec<usize> = vec![0; nshards];
        let mut shard_base: Vec<usize> = vec![0; nshards];
        {
            let mut acc = 0usize;
            for sh in 0..nshards {
                let mut t = 0usize;
                for c in 0..nch {
                    t += ch_counts[c][sh];
                }
                shard_tot[sh] = t;
                shard_base[sh] = acc;
                acc += t;
            }
        }
        let mut offsets: Vec<Vec<usize>> = vec![vec![0usize; nshards]; nch];
        for sh in 0..nshards {
            let mut a = shard_base[sh];
            for c in 0..nch {
                offsets[c][sh] = a;
                a += ch_counts[c][sh];
            }
        }
        let mut flat_idx: Vec<u32> = vec![0; n];
        {
            let fptr = flat_idx.as_mut_ptr() as usize;
            get_pool().install(|| {
                offsets
                    .par_iter()
                    .zip(chunk_ranges.par_iter())
                    .for_each(|(offs, &(s, e))| {
                        let mut cur: Vec<usize> = offs.clone();
                        for i in s..e {
                            let sh = (hashes[i] & shard_mask) as usize;
                            unsafe { *(fptr as *mut u32).add(cur[sh]) = i as u32; }
                            cur[sh] += 1;
                        }
                    });
            });
        }
        (flat_idx, shard_base, shard_tot)
    };
    struct ShardOut {
        groups: Vec<Entry>,
        local_gid: Vec<i64>,
    }
    let shard_outs: Vec<ShardOut> = get_pool().install(|| {
        (0..nshards)
            .into_par_iter()
            .map(|shard| {
                let rows = &flat_idx[shard_base[shard]..shard_base[shard] + shard_tot[shard]];
                let m = rows.len();
                let mut cap: usize = 16;
                while cap < m.saturating_mul(2) {
                    cap <<= 1;
                }
                let mask = cap - 1;
                let mut slots: Vec<i32> = vec![-1; cap];
                let mut entries: Vec<Entry> = Vec::with_capacity(m.min(cap));
                let mut local_gid: Vec<i64> = vec![0; m];
                for (pos, &r) in rows.iter().enumerate() {
                    let h = hashes[r as usize];
                    let mut slot = (h as usize) & mask;
                    loop {
                        let ent_idx = slots[slot];
                        if ent_idx < 0 {
                            let gid = entries.len() as i64;
                            entries.push(Entry {
                                hash: h,
                                last: r as i64,
                                count: 1,
                                rep: r as usize,
                                gid,
                            });
                            slots[slot] = (entries.len() - 1) as i32;
                            local_gid[pos] = gid;
                            break;
                        }
                        let ei = ent_idx as usize;
                        if entries[ei].hash == h
                            && vcols.iter().all(|c| eq_val(c, r as usize, entries[ei].rep))
                        {
                            entries[ei].last = r as i64;
                            entries[ei].count += 1;
                            local_gid[pos] = entries[ei].gid;
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                }
                ShardOut {
                    groups: entries,
                    local_gid,
                }
            })
            .collect::<Vec<ShardOut>>()
    });
    if mode >= 3 {
        // Duplicated masks computed directly in shard tasks from
        // local group first/last/count (no gid remap needed);
        // returned as u8 bytes.
        let mut mask: Vec<u8> = vec![0u8; n];
        let mptr = mask.as_mut_ptr() as usize;
        get_pool().install(|| {
            shard_outs
                .par_iter()
                .enumerate()
                .for_each(|(si, so)| {
                    let rows = &flat_idx[shard_base[si]..shard_base[si] + shard_tot[si]];
                    for (pos, &r) in rows.iter().enumerate() {
                        let e = &so.groups[so.local_gid[pos] as usize];
                        let hit = match mode {
                            3 => e.rep != r as usize,
                            4 => e.last != r as i64,
                            _ => e.count > 1,
                        };
                        unsafe { *(mptr as *mut u8).add(r as usize) = hit as u8; }
                    }
                });
        });
        return Ok(vec![OutBuf::U8(mask).to_pybytes(py)]);
    }
    struct GRow {
        first: i64,
        last: i64,
        count: i64,
        shard: usize,
        local: i64,
    }
    let mut all_groups: Vec<GRow> = Vec::new();
    for (si, so) in shard_outs.iter().enumerate() {
        for e in &so.groups {
            all_groups.push(GRow {
                first: e.rep as i64,
                last: e.last,
                count: e.count,
                shard: si,
                local: e.gid,
            });
        }
    }
    get_pool().install(|| {
        all_groups.par_sort_unstable_by_key(|g| g.first);
    });
    let mut remaps: Vec<Vec<i64>> = shard_outs
        .iter()
        .map(|so| vec![0; so.groups.len()])
        .collect();
    let mut firsts: Vec<i64> = Vec::with_capacity(all_groups.len());
    let mut lasts: Vec<i64> = Vec::with_capacity(all_groups.len());
    let mut counts: Vec<i64> = Vec::with_capacity(all_groups.len());
    for (gid, g) in all_groups.iter().enumerate() {
        remaps[g.shard][g.local as usize] = gid as i64;
        firsts.push(g.first);
        lasts.push(g.last);
        counts.push(g.count);
    }
    let mut gid_of_row: Vec<i64> = if mode == 1 {
        Vec::new()
    } else {
        vec![0; n]
    };
    if mode != 1 {
        let gid_ptr = gid_of_row.as_mut_ptr() as usize;
        get_pool().install(|| {
            (0..nshards).into_par_iter().for_each(|si| {
                let rows = &flat_idx[shard_base[si]..shard_base[si] + shard_tot[si]];
                for (pos, &r) in rows.iter().enumerate() {
                    let g = remaps[si][shard_outs[si].local_gid[pos] as usize];
                    unsafe { *(gid_ptr as *mut i64).add(r as usize) = g; }
                }
            });
        });
    }
    let to_bytes = |v: Vec<i64>| OutBuf::I64(v).to_pybytes(py);
    match mode {
        1 => {
            let mut lasts_sorted = lasts.clone();
            lasts_sorted.sort_unstable();
            Ok(vec![
                to_bytes(firsts),
                to_bytes(counts),
                to_bytes(lasts_sorted),
            ])
        }
        3..=5 => {
            let mask: Vec<i64> = get_pool().install(|| {
                (0..n)
                    .into_par_iter()
                    .map(|i| {
                        let g = gid_of_row[i] as usize;
                        let hit = match mode {
                            3 => firsts[g] != i as i64,
                            4 => lasts[g] != i as i64,
                            _ => counts[g] > 1,
                        };
                        if hit { 1 } else { 0 }
                    })
                    .collect::<Vec<i64>>()
            });
            Ok(vec![to_bytes(mask)])
        }
        _ => {
            let first_of_row: Vec<i64> = get_pool().install(|| {
                (0..n)
                    .into_par_iter()
                    .map(|i| firsts[gid_of_row[i] as usize])
                    .collect::<Vec<i64>>()
            });
            let last_of_row: Vec<i64> = get_pool().install(|| {
                (0..n)
                    .into_par_iter()
                    .map(|i| lasts[gid_of_row[i] as usize])
                    .collect::<Vec<i64>>()
            });
            let count_of_row: Vec<i64> = get_pool().install(|| {
                (0..n)
                    .into_par_iter()
                    .map(|i| counts[gid_of_row[i] as usize])
                    .collect::<Vec<i64>>()
            });
            if mode == 2 {
                return Ok(vec![
                    to_bytes(first_of_row),
                    to_bytes(last_of_row),
                    to_bytes(count_of_row),
                ]);
            }
            let mut lasts_sorted = lasts.clone();
            lasts_sorted.sort_unstable();
            Ok(vec![
                to_bytes(first_of_row),
                to_bytes(last_of_row),
                to_bytes(count_of_row),
                to_bytes(firsts),
                to_bytes(counts),
                to_bytes(lasts_sorted),
            ])
        }
    }
}

/// Row-major gather of string columns for stack(): per-column
/// Arrow (offsets i32, data, validity bitmap + bit offset),
/// emits concatenated (offsets, data, validity bitmap) for the
/// row-major interleaving of all columns.
#[pyfunction]
fn parallel_stack_strings<'py>(
    py: Python<'py>,
    offs_list: Vec<Bound<'py, PyAny>>,
    datas_list: Vec<Bound<'py, PyAny>>,
    vals_list: Vec<Bound<'py, PyAny>>,
    has_vals: Vec<bool>,
    voffs: Vec<i64>,
    nrows: i64,
    block_major: bool,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let k = offs_list.len();
    if k == 0 || datas_list.len() != k || vals_list.len() != k || has_vals.len() != k || voffs.len() != k || nrows < 0 {
        return Err(PyValueError::new_err("parallel_stack_strings: bad args"));
    }
    let n = nrows as usize;
    let mut bufs: Vec<(PyBuffer<i32>, PyBuffer<u8>, Option<PyBuffer<u8>>)> = Vec::with_capacity(k);
    for c in 0..k {
        let off = PyBuffer::<i32>::get_bound(&offs_list[c])
            .map_err(|_| PyValueError::new_err("parallel_stack_strings: bad offsets"))?;
        let data = PyBuffer::<u8>::get_bound(&datas_list[c])
            .map_err(|_| PyValueError::new_err("parallel_stack_strings: bad data"))?;
        if off.shape().len() != 1 || off.shape()[0] != n + 1 {
            return Err(PyValueError::new_err("parallel_stack_strings: offsets length mismatch"));
        }
        let val = if has_vals[c] {
            Some(PyBuffer::<u8>::get_bound(&vals_list[c]).map_err(|_| PyValueError::new_err("parallel_stack_strings: bad validity"))?)
        } else {
            None
        };
        bufs.push((off, data, val));
    }
    let total_elems = n.checked_mul(k).ok_or_else(|| PyValueError::new_err("parallel_stack_strings: overflow"))?;
    let mut out_offsets: Vec<i32> = Vec::with_capacity(total_elems + 1);
    out_offsets.push(0);
    let mut out_data: Vec<u8> = Vec::new();
    let mut validity: Vec<u8> = vec![0u8; total_elems.div_ceil(8)];
    let mut running: i64 = 0;
    let mut e: usize = 0;
    let emit = |r: usize,
                    c: usize,
                    out_offsets: &mut Vec<i32>,
                    out_data: &mut Vec<u8>,
                    validity: &mut [u8],
                    running: &mut i64,
                    e: &mut usize|
     -> PyResult<()> {
        let (off_buf, data_buf, val_buf) = &bufs[c];
        let off_ptr = off_buf.buf_ptr() as *const i32;
        let (a, b) = unsafe { (*off_ptr.add(r), *off_ptr.add(r + 1)) };
        let (a, b) = (a.max(0) as usize, b.max(0) as usize);
        let valid = match val_buf {
            None => true,
            Some(vb) => {
                let vo = (voffs[c] as usize) + r;
                let vp = vb.buf_ptr() as *const u8;
                unsafe { (*vp.add(vo / 8) >> (vo % 8)) & 1 == 1 }
            }
        };
        if valid {
            validity[*e / 8] |= 1u8 << (*e % 8);
        }
        let dptr = data_buf.buf_ptr() as *const u8;
        if b > a {
            let seg_bytes = unsafe { std::slice::from_raw_parts(dptr.add(a), b - a) };
            out_data.extend_from_slice(seg_bytes);
            *running += (b - a) as i64;
            if *running > i32::MAX as i64 {
                return Err(PyValueError::new_err("parallel_stack_strings: output too large"));
            }
        }
        out_offsets.push(*running as i32);
        *e += 1;
        Ok(())
    };
    if block_major {
        if total_elems == 0 {
            return Ok((
                OutBuf::I32(vec![0]).to_pybytes(py),
                OutBuf::U8(Vec::new()).to_pybytes(py),
                OutBuf::U8(Vec::new()).to_pybytes(py),
            ));
        }
        // Parallel block-major gather: each source column forms a
        // contiguous output block whose byte positions come directly
        // from the source offsets (no prefix sum needed).
        let mut block_starts: Vec<i64> = Vec::with_capacity(k);
        let mut total_bytes: i64 = 0;
        for c in 0..k {
            block_starts.push(total_bytes);
            let off_ptr = bufs[c].0.buf_ptr() as *const i32;
            let first = unsafe { *off_ptr } as i64;
            let last = unsafe { *off_ptr.add(n) } as i64;
            total_bytes += (last - first).max(0);
            if total_bytes > i32::MAX as i64 {
                return Err(PyValueError::new_err("parallel_stack_strings: output too large"));
            }
        }
        let mut par_offsets: Vec<i32> = vec![0; total_elems + 1];
        let mut par_data: Vec<u8> = vec![0u8; total_bytes as usize];
        let mut valid_bytes: Vec<u8> = vec![0u8; total_elems];
        let par_data_ptr = par_data.as_mut_ptr() as usize;
        let par_offs_ptr = par_offsets.as_mut_ptr() as usize;
        let valid_ptr = valid_bytes.as_mut_ptr() as usize;
        let chunk_rows: usize = 8192;
        let mut chunks: Vec<(usize, usize, usize)> = Vec::new();
        for c in 0..k {
            let mut r0: usize = 0;
            while r0 < n {
                let r1 = (r0 + chunk_rows).min(n);
                chunks.push((c, r0, r1));
                r0 = r1;
            }
        }
        get_pool().install(|| {
            chunks.par_iter().for_each(|&(c, r0, r1)| {
                let (off_buf, data_buf, val_buf) = &bufs[c];
                let off_ptr = off_buf.buf_ptr() as *const i32;
                let data_ptr = data_buf.buf_ptr() as *const u8;
                let off0 = unsafe { *off_ptr }.max(0) as usize;
                let block_start = block_starts[c] as usize;
                for r in r0..r1 {
                    let a = unsafe { *off_ptr.add(r) }.max(0) as usize;
                    let b = unsafe { *off_ptr.add(r + 1) }.max(0) as usize;
                    let len = b.saturating_sub(a);
                    let pos = block_start + a.saturating_sub(off0);
                    let eidx = c * n + r;
                    unsafe {
                        if len > 0 {
                            std::ptr::copy_nonoverlapping(
                                data_ptr.add(a),
                                (par_data_ptr as *mut u8).add(pos),
                                len,
                            );
                        }
                        *(par_offs_ptr as *mut i32).add(eidx + 1) = (pos + len) as i32;
                    }
                    let valid = match val_buf {
                        None => true,
                        Some(vb) => {
                            let vo = (voffs[c] as usize) + r;
                            let vp = vb.buf_ptr() as *const u8;
                            unsafe { (*vp.add(vo / 8) >> (vo % 8)) & 1 == 1 }
                        }
                    };
                    if valid {
                        unsafe {
                            *(valid_ptr as *mut u8).add(eidx) = 1;
                        }
                    }
                }
            });
        });
        let mut par_validity: Vec<u8> = vec![0u8; total_elems.div_ceil(8)];
        for (eidx, &v) in valid_bytes.iter().enumerate() {
            if v != 0 {
                par_validity[eidx / 8] |= 1u8 << (eidx % 8);
            }
        }
        return Ok((
            OutBuf::I32(par_offsets).to_pybytes(py),
            OutBuf::U8(par_data).to_pybytes(py),
            OutBuf::U8(par_validity).to_pybytes(py),
        ));
    } else {
        for r in 0..n {
            for c in 0..k {
                emit(r, c, &mut out_offsets, &mut out_data, &mut validity, &mut running, &mut e)?;
            }
        }
    }
    Ok((
        OutBuf::I32(out_offsets).to_pybytes(py),
        OutBuf::U8(out_data).to_pybytes(py),
        OutBuf::U8(validity).to_pybytes(py),
    ))
}

/// Per-row quantiles over a dense f64 matrix (n x k, row-major).
/// Each row is NaN-filtered and sorted (rows are typically short);
/// index math mirrors quantile_col exactly.
#[pyfunction]
fn parallel_quantile_rows<'py>(
    py: Python<'py>,
    mat_obj: Bound<'py, PyAny>,
    qs: Vec<f64>,
    method: i64,
) -> PyResult<Bound<'py, PyBytes>> {
    if qs.is_empty() || !(0..=4).contains(&method) || qs.iter().any(|q| !(0.0..=1.0).contains(q)) {
        return Err(PyValueError::new_err("parallel_quantile_rows: bad args"));
    }
    let buf = PyBuffer::<f64>::get_bound(&mat_obj)
        .map_err(|_| PyValueError::new_err("parallel_quantile_rows: bad matrix"))?;
    if buf.shape().len() != 2 {
        return Err(PyValueError::new_err("parallel_quantile_rows: matrix must be 2-D"));
    }
    let n = buf.shape()[0];
    let k = buf.shape()[1];
    let ptr = buf.buf_ptr() as *const f64;
    let data: &[f64] = unsafe { std::slice::from_raw_parts(ptr, n * k) };
    let _keep = &buf;
    let nq = qs.len();
    let mut out: Vec<f64> = vec![0.0; n * nq];
    get_pool().install(|| {
        out.par_chunks_mut(nq.max(1)).enumerate().for_each(|(ri, ochunk)| {
            if ochunk.is_empty() {
                return;
            }
            let row = &data[ri * k..(ri + 1) * k];
            let mut vals: Vec<f64> = Vec::with_capacity(k);
            for &v in row {
                if !v.is_nan() {
                    vals.push(v);
                }
            }
            let m = vals.len();
            if m == 0 {
                for o in ochunk.iter_mut() {
                    *o = f64::NAN;
                }
                return;
            }
            vals.sort_unstable_by(|a, b| a.total_cmp(b));
            for (oi, &q) in qs.iter().enumerate() {
                let pos = q * (m - 1) as f64;
                let lo = pos.floor() as usize;
                let hi = pos.ceil() as usize;
                ochunk[oi] = match method {
                    0 => {
                        let frac = pos - lo as f64;
                        if frac == 0.0 || lo == hi {
                            vals[lo]
                        } else {
                            vals[lo] + (vals[hi] - vals[lo]) * frac
                        }
                    }
                    1 => vals[lo],
                    2 => vals[hi],
                    3 => (vals[lo] + vals[hi]) / 2.0,
                    _ => vals[(pos.round_ties_even() as usize).min(m - 1)],
                };
            }
        });
    });
    Ok(OutBuf::F64(out).to_pybytes(py))
}

/// Spearman correlation matrix: for each pair, ranks are computed
/// within the pairwise-complete subset (matching pandas'
/// nancorr_spearman), then Pearson on the ranks. Per-column argsorts
/// are precomputed once; per pair we walk them to assign subset
/// ranks (average ties) in O(n).
#[pyfunction]
fn parallel_spearman<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    min_periods: i64,
) -> PyResult<Bound<'py, PyBytes>> {
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let k = cols.len();
    if k == 0 {
        return Err(PyValueError::new_err("parallel_spearman: no columns"));
    }
    let n = cols[0].len();
    if cols.iter().any(|c| c.len() != n) {
        return Err(PyValueError::new_err("parallel_spearman: length mismatch"));
    }
    let _keep = &bufs;
    let pool = get_pool();
    // Per-column argsort (non-NaN rows, ascending by value).
    let sorted_idx: Vec<Vec<u32>> = pool.install(|| {
        cols.par_iter()
            .map(|col| {
                let mut idx: Vec<u32> = (0..n as u32)
                    .filter(|&i| !col.get_f64(i as usize).is_nan())
                    .collect();
                idx.par_sort_unstable_by(|&a, &b| {
                    let ord = col
                        .get_f64(a as usize)
                        .total_cmp(&col.get_f64(b as usize));
                    if ord == std::cmp::Ordering::Equal {
                        a.cmp(&b)
                    } else {
                        ord
                    }
                });
                idx
            })
            .collect::<Vec<Vec<u32>>>()
    });
    let pairs: Vec<(usize, usize)> = (0..k)
        .flat_map(|i| (i..k).map(move |j| (i, j)))
        .collect();
    let outs: Vec<(usize, usize, f64)> = pool.install(|| {
        pairs.par_iter().map(|&(i, j)| {
            let cx = &cols[i];
            let cy = &cols[j];
            let in_sub = |r: usize| -> bool {
                !cx.get_f64(r).is_nan() && !cy.get_f64(r).is_nan()
            };
            // Assign subset ranks for one sorted order into `ranks`.
            let mut rx: Vec<f64> = vec![f64::NAN; n];
            let mut ry: Vec<f64> = vec![f64::NAN; n];
            let m: usize;
            {
                let mut pos = 0usize;
                let sorted = &sorted_idx[i];
                let mut t = 0usize;
                while t < sorted.len() {
                    let row0 = sorted[t] as usize;
                    let v0 = cx.get_f64(row0);
                    let mut u = t + 1;
                    while u < sorted.len() && cx.get_f64(sorted[u] as usize) == v0 {
                        u += 1;
                    }
                    let g_start = pos;
                    let mut g_count = 0usize;
                    for &row in &sorted[t..u] {
                        let r = row as usize;
                        if in_sub(r) {
                            g_count += 1;
                        }
                    }
                    if g_count > 0 {
                        let avg = (2 * g_start + g_count - 1) as f64 / 2.0 + 1.0;
                        for &row in &sorted[t..u] {
                            let r = row as usize;
                            if in_sub(r) {
                                rx[r] = avg;
                            }
                        }
                        pos += g_count;
                    }
                    t = u;
                }
                m = pos;
            }
            {
                let mut pos = 0usize;
                let sorted = &sorted_idx[j];
                let mut t = 0usize;
                while t < sorted.len() {
                    let row0 = sorted[t] as usize;
                    let v0 = cy.get_f64(row0);
                    let mut u = t + 1;
                    while u < sorted.len() && cy.get_f64(sorted[u] as usize) == v0 {
                        u += 1;
                    }
                    let g_start = pos;
                    let mut g_count = 0usize;
                    for &row in &sorted[t..u] {
                        let r = row as usize;
                        if in_sub(r) {
                            g_count += 1;
                        }
                    }
                    if g_count > 0 {
                        let avg = (2 * g_start + g_count - 1) as f64 / 2.0 + 1.0;
                        for &row in &sorted[t..u] {
                            let r = row as usize;
                            if in_sub(r) {
                                ry[r] = avg;
                            }
                        }
                        pos += g_count;
                    }
                    t = u;
                }
            }
            let val = if (m as i64) < min_periods || m < 2 {
                f64::NAN
            } else {
                let mut sx = 0.0f64;
                let mut sy = 0.0f64;
                let mut sxx = 0.0f64;
                let mut syy = 0.0f64;
                let mut sxy = 0.0f64;
                for r in 0..n {
                    if in_sub(r) {
                        let x = rx[r];
                        let y = ry[r];
                        sx += x;
                        sy += y;
                        sxx += x * x;
                        syy += y * y;
                        sxy += x * y;
                    }
                }
                let mf = m as f64;
                let cov = sxy - sx * sy / mf;
                let vx = sxx - sx * sx / mf;
                let vy = syy - sy * sy / mf;
                let den = (vx * vy).sqrt();
                if den > 0.0 {
                    cov / den
                } else {
                    f64::NAN
                }
            };
            (i, j, val)
        }).collect::<Vec<(usize, usize, f64)>>()
    });
    let mut mat: Vec<f64> = vec![f64::NAN; k * k];
    for &(i, j, v) in &outs {
        mat[i * k + j] = v;
        mat[j * k + i] = v;
    }
    Ok(OutBuf::F64(mat).to_pybytes(py))
}

/// Per-row modes over a dense f64 matrix (n x k, row-major).
/// NaN entries are skipped (dropna semantics). Returns
/// (bytes, width): row-major f64 modes ascending per row,
/// NaN-padded to the max mode count across rows.
#[pyfunction]
fn parallel_mode_rows<'py>(
    py: Python<'py>,
    mat_obj: Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyBytes>, i64)> {
    let buf = PyBuffer::<f64>::get_bound(&mat_obj)
        .map_err(|_| PyValueError::new_err("parallel_mode_rows: bad matrix"))?;
    if buf.shape().len() != 2 {
        return Err(PyValueError::new_err("parallel_mode_rows: matrix must be 2-D"));
    }
    let n = buf.shape()[0];
    let k = buf.shape()[1];
    let ptr = buf.buf_ptr() as *const f64;
    let data: &[f64] = unsafe { std::slice::from_raw_parts(ptr, n * k) };
    let _keep = &buf;
    // Pass 1: per-row sorted copies + mode counts (store sorted rows
    // per chunk to avoid re-sorting in pass 2 is complex; instead
    // compute counts directly with stored sorted buffers per row in
    // pass 1 chunks is unnecessary: do single pass computing modes
    // into a Vec<Vec<f64>> when rows are short, else two-pass.
    // Here: collect per-row mode lists (parallel), then flatten.
    let row_modes: Vec<Vec<f64>> = get_pool().install(|| {
        data.par_chunks_exact(k.max(1)).map(|row| {
            let mut vals: Vec<f64> = row.iter().cloned().filter(|v| !v.is_nan()).collect();
            if vals.is_empty() {
                return Vec::new();
            }
            vals.sort_unstable_by(|a, b| a.total_cmp(b));
            let mut best: usize = 1;
            let mut run = 1usize;
            for w in vals.windows(2) {
                if w[0] == w[1] {
                    run += 1;
                    if run > best {
                        best = run;
                    }
                } else {
                    run = 1;
                }
            }
            let mut out: Vec<f64> = Vec::new();
            let mut i = 0usize;
            while i < vals.len() {
                let mut j = i + 1;
                while j < vals.len() && vals[j] == vals[i] {
                    j += 1;
                }
                if j - i == best {
                    out.push(vals[i]);
                }
                i = j;
            }
            out
        }).collect::<Vec<Vec<f64>>>()
    });
    let width = row_modes.iter().map(|v| v.len()).max().unwrap_or(0);
    let mut out: Vec<f64> = vec![f64::NAN; n * width];
    for (i, modes) in row_modes.iter().enumerate() {
        out[i * width..i * width + modes.len()].copy_from_slice(modes);
    }
    Ok((OutBuf::F64(out).to_pybytes(py), width as i64))
}

/// Kendall tau-b correlation matrix: per pair, pairwise-complete
/// subset sorted by (x, y) with tie-group-aware BIT inversion
/// counting (concordant/discordant), tau-b via tie corrections.
#[pyfunction]
fn parallel_kendall<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    min_periods: i64,
) -> PyResult<Bound<'py, PyBytes>> {
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let k = cols.len();
    if k == 0 {
        return Err(PyValueError::new_err("parallel_kendall: no columns"));
    }
    let n = cols[0].len();
    if cols.iter().any(|c| c.len() != n) {
        return Err(PyValueError::new_err("parallel_kendall: length mismatch"));
    }
    let _keep = &bufs;
    let pairs: Vec<(usize, usize)> = (0..k)
        .flat_map(|i| (i..k).map(move |j| (i, j)))
        .collect();
    let outs: Vec<(usize, usize, f64)> = get_pool().install(|| {
        pairs.par_iter().map(|&(i, j)| {
            let cx = &cols[i];
            let cy = &cols[j];
            let mut pts: Vec<(f64, f64)> = Vec::with_capacity(n);
            for r in 0..n {
                let x = cx.get_f64(r);
                let y = cy.get_f64(r);
                if !x.is_nan() && !y.is_nan() {
                    pts.push((x, y));
                }
            }
            let m = pts.len();
            if (m as i64) < min_periods || m < 2 {
                return (i, j, f64::NAN);
            }
            pts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
            // y tie groups (n2) from a sorted copy of y values.
            let mut ys_sorted: Vec<f64> = pts.iter().map(|p| p.1).collect();
            ys_sorted.sort_unstable_by(|a, b| a.total_cmp(b));
            let mut n2: i64 = 0;
            {
                let mut t = 0usize;
                while t < ys_sorted.len() {
                    let mut u = t + 1;
                    while u < ys_sorted.len() && ys_sorted[u] == ys_sorted[t] {
                        u += 1;
                    }
                    let g = (u - t) as i64;
                    n2 += g * (g - 1) / 2;
                    t = u;
                }
            }
            ys_sorted.dedup();
            let d = ys_sorted.len();
            let mut bit: Vec<i64> = vec![0; d + 2];
            let bit_sum = |bit: &[i64], mut idx: usize| -> i64 {
                let mut s: i64 = 0;
                while idx > 0 {
                    s += bit[idx];
                    idx -= idx.isolate_lowest_one();
                }
                s
            };
            let mut concordant: i64 = 0;
            let mut discordant: i64 = 0;
            let mut n1: i64 = 0;
            let mut prev_total: i64 = 0;
            let mut t = 0usize;
            while t < pts.len() {
                let mut u = t + 1;
                while u < pts.len() && pts[u].0 == pts[t].0 {
                    u += 1;
                }
                let glen = (u - t) as i64;
                n1 += glen * (glen - 1) / 2;
                for p in &pts[t..u] {
                    let r = ys_sorted.partition_point(|&v| v < p.1);
                    let less = bit_sum(&bit, r);
                    let le = bit_sum(&bit, r + 1);
                    concordant += less;
                    discordant += prev_total - le;
                }
                for p in &pts[t..u] {
                    let r = ys_sorted.partition_point(|&v| v < p.1) + 1;
                    let mut idx = r;
                    while idx < bit.len() {
                        bit[idx] += 1;
                        idx += idx.isolate_lowest_one();
                    }
                }
                prev_total += glen;
                t = u;
            }
            let mf = m as i64;
            let n0: i64 = mf * (mf - 1) / 2;
            let den = (((n0 - n1) * (n0 - n2)) as f64).sqrt();
            let val = if den > 0.0 {
                (concordant - discordant) as f64 / den
            } else {
                f64::NAN
            };
            (i, j, val)
        }).collect::<Vec<(usize, usize, f64)>>()
    });
    let mut mat: Vec<f64> = vec![f64::NAN; k * k];
    for &(i, j, v) in &outs {
        mat[i * k + j] = v;
        mat[j * k + i] = v;
    }
    Ok(OutBuf::F64(mat).to_pybytes(py))
}

/// Per-row moment reductions over a dense f64 matrix (n x k,
/// row-major): 6=std 7=var 11=skew 12=kurtosis 13=sem (ddof=1),
/// mirroring reduce_col's two-pass centered-moment formulas and
/// pandas nanops axis=1 semantics (NaN skipped per row).
#[pyfunction]
fn parallel_moments_rows<'py>(
    py: Python<'py>,
    mat_obj: Bound<'py, PyAny>,
    func: i64,
) -> PyResult<Bound<'py, PyBytes>> {
    if !matches!(func, 6 | 7 | 11 | 12 | 13) {
        return Err(PyValueError::new_err("parallel_moments_rows: bad func"));
    }
    let buf = PyBuffer::<f64>::get_bound(&mat_obj)
        .map_err(|_| PyValueError::new_err("parallel_moments_rows: bad matrix"))?;
    if buf.shape().len() != 2 {
        return Err(PyValueError::new_err("parallel_moments_rows: matrix must be 2-D"));
    }
    let n = buf.shape()[0];
    let k = buf.shape()[1];
    let ptr = buf.buf_ptr() as *const f64;
    let data: &[f64] = unsafe { std::slice::from_raw_parts(ptr, n * k) };
    let _keep = &buf;
    let out: Vec<f64> = get_pool().install(|| {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let row = &data[i * k..(i + 1) * k];
                let (mut cnt, mut sum) = (0u64, 0.0f64);
                for &v in row {
                    if !v.is_nan() {
                        cnt += 1;
                        sum += v;
                    }
                }
                if cnt == 0 {
                    return f64::NAN;
                }
                let nf = cnt as f64;
                let mean = sum / nf;
                let (mut s2, mut s3, mut s4) = (0.0f64, 0.0f64, 0.0f64);
                for &v in row {
                    if !v.is_nan() {
                        let d = v - mean;
                        let d2 = d * d;
                        s2 += d2;
                        s3 += d2 * d;
                        s4 += d2 * d2;
                    }
                }
                match func {
                    6 => {
                        if cnt >= 2 {
                            (s2 / (nf - 1.0)).sqrt()
                        } else {
                            f64::NAN
                        }
                    }
                    7 => {
                        if cnt >= 2 {
                            s2 / (nf - 1.0)
                        } else {
                            f64::NAN
                        }
                    }
                    11 => {
                        if cnt <= 2 {
                            f64::NAN
                        } else if s2 == 0.0 {
                            0.0
                        } else {
                            let m2 = s2 / nf;
                            let m3 = s3 / nf;
                            ((nf * (nf - 1.0)).sqrt() / (nf - 2.0)) * (m3 / m2.powf(1.5))
                        }
                    }
                    12 => {
                        if cnt <= 3 {
                            f64::NAN
                        } else if s2 == 0.0 {
                            0.0
                        } else {
                            let m2 = s2 / nf;
                            let m4 = s4 / nf;
                            let excess = m4 / (m2 * m2) - 3.0;
                            ((nf - 1.0) / ((nf - 2.0) * (nf - 3.0))) * ((nf + 1.0) * excess + 6.0)
                        }
                    }
                    _ => {
                        if cnt < 2 {
                            f64::NAN
                        } else {
                            (s2 / (nf * (nf - 1.0))).sqrt()
                        }
                    }
                }
            })
            .collect::<Vec<f64>>()
    });
    Ok(OutBuf::F64(out).to_pybytes(py))
}

/// Per-row reductions over typed columns (no dense-matrix copy):
/// 6=std 7=var 8=median 11=skew 12=kurtosis 13=sem (ddof=1,
/// skipna). Moment formulas mirror parallel_moments_rows /
/// reduce_col exactly.
#[pyfunction]
fn parallel_rows_reduce<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    func: i64,
) -> PyResult<Bound<'py, PyBytes>> {
    if !matches!(func, 6 | 7 | 8 | 11 | 12 | 13) {
        return Err(PyValueError::new_err("parallel_rows_reduce: bad func"));
    }
    if arrays.is_empty() {
        return Err(PyValueError::new_err("parallel_rows_reduce: no columns"));
    }
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let n = cols[0].len();
    if cols.iter().any(|c| c.len() != n) {
        return Err(PyValueError::new_err("parallel_rows_reduce: length mismatch"));
    }
    let _keep = &bufs;
    let out: Vec<f64> = get_pool().install(|| {
        (0..n)
            .into_par_iter()
            .map(|i| {
                if func == 8 {
                    let mut vals: Vec<f64> = Vec::with_capacity(cols.len());
                    for c in &cols {
                        let v = c.get_f64(i);
                        if !v.is_nan() {
                            vals.push(v);
                        }
                    }
                    if vals.is_empty() {
                        return f64::NAN;
                    }
                    vals.sort_unstable_by(|a, b| a.total_cmp(b));
                    let m = vals.len();
                    return if m % 2 == 1 {
                        vals[m / 2]
                    } else {
                        (vals[m / 2 - 1] + vals[m / 2]) / 2.0
                    };
                }
                let (mut cnt, mut sum) = (0u64, 0.0f64);
                for c in &cols {
                    let v = c.get_f64(i);
                    if !v.is_nan() {
                        cnt += 1;
                        sum += v;
                    }
                }
                if cnt == 0 {
                    return f64::NAN;
                }
                let nf = cnt as f64;
                let mean = sum / nf;
                let (mut s2, mut s3, mut s4) = (0.0f64, 0.0f64, 0.0f64);
                for c in &cols {
                    let v = c.get_f64(i);
                    if !v.is_nan() {
                        let d = v - mean;
                        let d2 = d * d;
                        s2 += d2;
                        s3 += d2 * d;
                        s4 += d2 * d2;
                    }
                }
                match func {
                    6 => {
                        if cnt >= 2 {
                            (s2 / (nf - 1.0)).sqrt()
                        } else {
                            f64::NAN
                        }
                    }
                    7 => {
                        if cnt >= 2 {
                            s2 / (nf - 1.0)
                        } else {
                            f64::NAN
                        }
                    }
                    11 => {
                        if cnt <= 2 {
                            f64::NAN
                        } else if s2 == 0.0 {
                            0.0
                        } else {
                            let m2 = s2 / nf;
                            let m3 = s3 / nf;
                            ((nf * (nf - 1.0)).sqrt() / (nf - 2.0)) * (m3 / m2.powf(1.5))
                        }
                    }
                    12 => {
                        if cnt <= 3 {
                            f64::NAN
                        } else if s2 == 0.0 {
                            0.0
                        } else {
                            let m2 = s2 / nf;
                            let m4 = s4 / nf;
                            let excess = m4 / (m2 * m2) - 3.0;
                            ((nf - 1.0) / ((nf - 2.0) * (nf - 3.0))) * ((nf + 1.0) * excess + 6.0)
                        }
                    }
                    _ => {
                        if cnt < 2 {
                            f64::NAN
                        } else {
                            (s2 / (nf * (nf - 1.0))).sqrt()
                        }
                    }
                }
            })
            .collect::<Vec<f64>>()
    });
    Ok(OutBuf::F64(out).to_pybytes(py))
}

/// Permuted gather of string columns for MI-column stack():
/// perm[rem*S+s] = source column index or -1 (missing combo).
/// Emits (offsets, data, validity) in (rem, row, s) order so each
/// result column is a contiguous segment. Parallel over
/// (rem, row-chunk) tasks using a serial prefix of byte lengths.
#[pyfunction]
fn parallel_stack_strings_perm<'py>(
    py: Python<'py>,
    offs_list: Vec<Bound<'py, PyAny>>,
    datas_list: Vec<Bound<'py, PyAny>>,
    vals_list: Vec<Bound<'py, PyAny>>,
    has_vals: Vec<bool>,
    voffs: Vec<i64>,
    nrows: i64,
    perm: Vec<i64>,
    s_count: i64,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let k = offs_list.len();
    if k == 0
        || datas_list.len() != k
        || vals_list.len() != k
        || has_vals.len() != k
        || voffs.len() != k
        || nrows < 0
        || s_count <= 0
        || perm.is_empty()
        || !perm.len().is_multiple_of(s_count as usize)
        || perm.iter().any(|&p| p < -1 || p >= k as i64)
    {
        return Err(PyValueError::new_err("parallel_stack_strings_perm: bad args"));
    }
    let n = nrows as usize;
    let s_n = s_count as usize;
    let n_rem = perm.len() / s_n;
    let mut bufs: Vec<(PyBuffer<i32>, PyBuffer<u8>, Option<PyBuffer<u8>>)> =
        Vec::with_capacity(k);
    for c in 0..k {
        let off = PyBuffer::<i32>::get_bound(&offs_list[c])
            .map_err(|_| PyValueError::new_err("parallel_stack_strings_perm: bad offsets"))?;
        let data = PyBuffer::<u8>::get_bound(&datas_list[c])
            .map_err(|_| PyValueError::new_err("parallel_stack_strings_perm: bad data"))?;
        if off.shape().len() != 1 || off.shape()[0] != n + 1 {
            return Err(PyValueError::new_err(
                "parallel_stack_strings_perm: offsets length mismatch",
            ));
        }
        let val = if has_vals[c] {
            Some(
                PyBuffer::<u8>::get_bound(&vals_list[c]).map_err(|_| {
                    PyValueError::new_err("parallel_stack_strings_perm: bad validity")
                })?,
            )
        } else {
            None
        };
        bufs.push((off, data, val));
    }
    let total_elems = n
        .checked_mul(perm.len())
        .ok_or_else(|| PyValueError::new_err("parallel_stack_strings_perm: overflow"))?;
    // Serial byte-length prefix in output order.
    let mut out_offsets: Vec<i32> = vec![0; total_elems + 1];
    let mut running: i64 = 0;
    let mut e: usize = 0;
    for rem in 0..n_rem {
        for r in 0..n {
            for s in 0..s_n {
                let src = perm[rem * s_n + s];
                if src >= 0 {
                    let off_ptr = bufs[src as usize].0.buf_ptr() as *const i32;
                    let a = unsafe { *off_ptr.add(r) } as i64;
                    let b = unsafe { *off_ptr.add(r + 1) } as i64;
                    running += (b - a).max(0);
                    if running > i32::MAX as i64 {
                        return Err(PyValueError::new_err(
                            "parallel_stack_strings_perm: output too large",
                        ));
                    }
                }
                e += 1;
                out_offsets[e] = running as i32;
            }
        }
    }
    let mut out_data: Vec<u8> = vec![0u8; running as usize];
    let mut valid_bytes: Vec<u8> = vec![0u8; total_elems];
    let out_ptr = out_data.as_mut_ptr() as usize;
    let offs_ptr = out_offsets.as_ptr() as usize;
    let valid_ptr = valid_bytes.as_mut_ptr() as usize;
    let chunk_rows: usize = 8192;
    let mut chunks: Vec<(usize, usize, usize)> = Vec::new();
    for rem in 0..n_rem {
        let mut r0: usize = 0;
        while r0 < n {
            let r1 = (r0 + chunk_rows).min(n);
            chunks.push((rem, r0, r1));
            r0 = r1;
        }
    }
    get_pool().install(|| {
        chunks.par_iter().for_each(|&(rem, r0, r1)| {
            for r in r0..r1 {
                for s in 0..s_n {
                    let src = perm[rem * s_n + s];
                    if src < 0 {
                        continue;
                    }
                    let eidx = (rem * n + r) * s_n + s;
                    let (off_buf, data_buf, val_buf) = &bufs[src as usize];
                    let off_ptr = off_buf.buf_ptr() as *const i32;
                    let a = unsafe { *off_ptr.add(r) }.max(0) as usize;
                    let b = unsafe { *off_ptr.add(r + 1) }.max(0) as usize;
                    let len = b.saturating_sub(a);
                    if len > 0 {
                        let pos = unsafe { *(offs_ptr as *const i32).add(eidx) } as usize;
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                (data_buf.buf_ptr() as *const u8).add(a),
                                (out_ptr as *mut u8).add(pos),
                                len,
                            );
                        }
                    }
                    let valid = match val_buf {
                        None => true,
                        Some(vb) => {
                            let vo = (voffs[src as usize] as usize) + r;
                            let vp = vb.buf_ptr() as *const u8;
                            unsafe { (*vp.add(vo / 8) >> (vo % 8)) & 1 == 1 }
                        }
                    };
                    if valid {
                        unsafe {
                            *(valid_ptr as *mut u8).add(eidx) = 1;
                        }
                    }
                }
            }
        });
    });
    let mut validity: Vec<u8> = vec![0u8; total_elems.div_ceil(8)];
    for (eidx, &v) in valid_bytes.iter().enumerate() {
        if v != 0 {
            validity[eidx / 8] |= 1u8 << (eidx % 8);
        }
    }
    Ok((
        OutBuf::I32(out_offsets).to_pybytes(py),
        OutBuf::U8(out_data).to_pybytes(py),
        OutBuf::U8(validity).to_pybytes(py),
    ))
}

/// Per-row quantiles over typed columns (no dense-matrix copy):
/// mirrors parallel_quantile_rows index math and method codes.
#[pyfunction]
fn parallel_rows_quantile<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    qs: Vec<f64>,
    method: i64,
) -> PyResult<Bound<'py, PyBytes>> {
    if qs.is_empty() || !(0..=4).contains(&method) || qs.iter().any(|q| !(0.0..=1.0).contains(q)) {
        return Err(PyValueError::new_err("parallel_rows_quantile: bad args"));
    }
    if arrays.is_empty() {
        return Err(PyValueError::new_err("parallel_rows_quantile: no columns"));
    }
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let n = cols[0].len();
    if cols.iter().any(|c| c.len() != n) {
        return Err(PyValueError::new_err("parallel_rows_quantile: length mismatch"));
    }
    let _keep = &bufs;
    let nq = qs.len();
    let mut out: Vec<f64> = vec![0.0; n * nq];
    get_pool().install(|| {
        out.par_chunks_mut(nq.max(1)).enumerate().for_each(|(ri, ochunk)| {
            if ochunk.is_empty() {
                return;
            }
            let mut vals: Vec<f64> = Vec::with_capacity(cols.len());
            for c in &cols {
                let v = c.get_f64(ri);
                if !v.is_nan() {
                    vals.push(v);
                }
            }
            let m = vals.len();
            if m == 0 {
                for o in ochunk.iter_mut() {
                    *o = f64::NAN;
                }
                return;
            }
            vals.sort_unstable_by(|a, b| a.total_cmp(b));
            for (oi, &q) in qs.iter().enumerate() {
                let pos = q * (m - 1) as f64;
                let lo = pos.floor() as usize;
                let hi = pos.ceil() as usize;
                ochunk[oi] = match method {
                    0 => {
                        let frac = pos - lo as f64;
                        if frac == 0.0 || lo == hi {
                            vals[lo]
                        } else {
                            vals[lo] + (vals[hi] - vals[lo]) * frac
                        }
                    }
                    1 => vals[lo],
                    2 => vals[hi],
                    3 => (vals[lo] + vals[hi]) / 2.0,
                    _ => vals[(pos.round_ties_even() as usize).min(m - 1)],
                };
            }
        });
    });
    Ok(OutBuf::F64(out).to_pybytes(py))
}

/// Per-row modes over typed columns (no dense-matrix copy):
/// mirrors parallel_mode_rows (NaN skipped, modes ascending,
/// NaN-padded to max mode count). Returns (bytes, width).
#[pyfunction]
fn parallel_mode_rows_cols<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyBytes>, i64)> {
    if arrays.is_empty() {
        return Err(PyValueError::new_err("parallel_mode_rows_cols: no columns"));
    }
    let bufs: Vec<ColBuf> = arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let cols: Vec<ColSlice<'_>> = bufs.iter().map(col_slice).collect();
    let n = cols[0].len();
    if cols.iter().any(|c| c.len() != n) {
        return Err(PyValueError::new_err("parallel_mode_rows_cols: length mismatch"));
    }
    let _keep = &bufs;
    let row_modes: Vec<Vec<f64>> = get_pool().install(|| {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let mut vals: Vec<f64> = Vec::with_capacity(cols.len());
                for c in &cols {
                    let v = c.get_f64(i);
                    if !v.is_nan() {
                        vals.push(v);
                    }
                }
                if vals.is_empty() {
                    return Vec::new();
                }
                vals.sort_unstable_by(|a, b| a.total_cmp(b));
                let mut best: usize = 1;
                let mut run = 1usize;
                for w in vals.windows(2) {
                    if w[0] == w[1] {
                        run += 1;
                        if run > best {
                            best = run;
                        }
                    } else {
                        run = 1;
                    }
                }
                let mut outv: Vec<f64> = Vec::new();
                let mut j0 = 0usize;
                while j0 < vals.len() {
                    let mut j1 = j0 + 1;
                    while j1 < vals.len() && vals[j1] == vals[j0] {
                        j1 += 1;
                    }
                    if j1 - j0 == best {
                        outv.push(vals[j0]);
                    }
                    j0 = j1;
                }
                outv
            })
            .collect::<Vec<Vec<f64>>>()
    });
    let width = row_modes.iter().map(|v| v.len()).max().unwrap_or(0);
    let mut out: Vec<f64> = vec![f64::NAN; n * width];
    for (i, modes) in row_modes.iter().enumerate() {
        out[i * width..i * width + modes.len()].copy_from_slice(modes);
    }
    Ok((OutBuf::F64(out).to_pybytes(py), width as i64))
}

/// Numeric operand resolved to a concrete source for tight loops
/// (dispatch once per node, not per element). nat = NaT sentinel
/// is i64::MIN (datetime/timedelta columns only).
#[derive(Clone, Copy)]
enum NumSrc<'a> {
    FS(&'a [f64]),
    IS(&'a [i64]),
    FSc(f64),
    ISc(i64),
}

fn row_ranges(n: usize) -> Vec<(usize, usize)> {
    if n < 16384 {
        return vec![(0, n)];
    }
    let mut v = Vec::new();
    let mut s = 0usize;
    while s < n {
        let e = (s + 16384).min(n);
        v.push((s, e));
        s = e;
    }
    v
}

fn cmp_ord(op: i64, ord: std::cmp::Ordering) -> u8 {
    use std::cmp::Ordering::*;
    let r = match op {
        0 => ord == Equal,
        1 => ord != Equal,
        2 => ord == Less,
        3 => ord != Greater,
        4 => ord == Greater,
        _ => ord != Less,
    };
    r as u8
}

/// Run f over row ranges: serially when a single range (avoids
/// rayon launch overhead per node at small n), else in parallel.
fn run_ranges<F: Fn(usize, usize) + Sync>(ranges: &[(usize, usize)], n: usize, f: F) {
    if ranges.len() <= 1 {
        f(0, n);
    } else {
        get_pool().install(|| {
            ranges.par_iter().for_each(|&(s, e)| f(s, e));
        });
    }
}

/// Rust evaluator for the restricted SQL-filter AST (see Python
/// _FilterParser): node kinds 0=and 1=or 2=not 3=isnull(neg in b)
/// 4=cmp(op in a) 5=in_f64 6=in_i64 7=in_str 8=like 9=col(a=df idx,
/// b=sub idx) 10=lit_f64 11=lit_i64 12=lit_str 13=lit_bool(a=0/1)
/// 14=lit_null 15=arith(op in a: 0+ 1- 2*) 16=neg 17=lit_dt(i64 lits).
/// Nodes are post-order (children before parents); in-nodes pack
/// count in low 32 bits of c and has_null above bit 32.
/// SQL three-valued logic mirrors the Python evaluator exactly.
/// Returns (result_mask u8, unknown_mask u8) for the root node.
#[pyfunction]
fn eval_sql_filter<'py>(
    py: Python<'py>,
    nodes: Vec<(i64, i64, i64, i64)>,
    col_class: Vec<i64>,
    num_arrays: Vec<Bound<'py, PyAny>>,
    str_specs: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>, bool, i64)>,
    f64_lits: Vec<f64>,
    i64_lits: Vec<i64>,
    str_lit_offs: Bound<'py, PyAny>,
    str_lit_data: Bound<'py, PyAny>,
    nrows: i64,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    if nrows < 0 || nodes.is_empty() {
        return Err(PyValueError::new_err("eval_sql_filter: bad args"));
    }
    let n = nrows as usize;
    let bad = |m: &str| PyValueError::new_err(format!("eval_sql_filter: {m}"));
    let num_bufs: Vec<ColBuf> = num_arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let num_cols: Vec<ColSlice<'_>> = num_bufs.iter().map(col_slice).collect();
    if num_cols.iter().any(|c| c.len() != n) {
        return Err(bad("numeric column length mismatch"));
    }
    let str_bufs = parse_key_bufs(&str_specs)?;
    let str_cols: Vec<Vec<KeyInfo>> = str_bufs
        .iter()
        .map(|b| arrow_infos(&b.off, &b.data, b.val.as_ref(), b.voff))
        .collect();
    if str_cols.iter().any(|c| c.len() != n) {
        return Err(bad("string column length mismatch"));
    }
    let _keep = (&num_bufs, &str_bufs);
    let _pool = get_pool();
    let slo_buf = PyBuffer::<i32>::get_bound(&str_lit_offs).map_err(|_| bad("bad str lit offsets"))?;
    let sld_buf = PyBuffer::<u8>::get_bound(&str_lit_data).map_err(|_| bad("bad str lit data"))?;
    let _keep2 = (&slo_buf, &sld_buf);
    let slo_addr = slo_buf.buf_ptr() as usize;
    let sld_addr = sld_buf.buf_ptr() as usize;
    let str_lit = |idx: i64| -> &[u8] {
        let i = idx as usize;
        let a = unsafe { *((slo_addr as *const i32).add(i)) } as usize;
        let b = unsafe { *((slo_addr as *const i32).add(i + 1)) } as usize;
        unsafe { std::slice::from_raw_parts((sld_addr as *const u8).add(a), b - a) }
    };

    #[derive(Clone, Copy)]
    enum NumOp<'a> {
        Col(&'a ColSlice<'a>, bool),
        OwnedF(&'a [f64]),
        OwnedI(&'a [i64]),
        ScalarF(f64),
        ScalarI(i64),
    }
    impl<'a> NumOp<'a> {
        fn is_int(&self) -> bool {
            matches!(self, NumOp::OwnedI(_) | NumOp::ScalarI(_))
                || matches!(self, NumOp::Col(c, _) if matches!(c, ColSlice::I64(_) | ColSlice::I32(_) | ColSlice::U64(_) | ColSlice::U32(_) | ColSlice::I16(_) | ColSlice::U16(_) | ColSlice::I8(_) | ColSlice::U8(_)))
        }
        fn resolve(&self) -> Result<(NumSrc<'a>, bool), PyErr> {
            match self {
                NumOp::Col(c, nat) => match c {
                    ColSlice::F64(s) => Ok((NumSrc::FS(s), false)),
                    ColSlice::I64(s) => Ok((NumSrc::IS(s), *nat)),
                    ColSlice::U64(s) => {
                        let sl: &[i64] = unsafe {
                            std::slice::from_raw_parts(s.as_ptr() as *const i64, s.len())
                        };
                        Ok((NumSrc::IS(sl), false))
                    }
                    _ => Err(PyValueError::new_err(
                        "eval_sql_filter: unsupported numeric column type",
                    )),
                },
                NumOp::OwnedF(v) => Ok((NumSrc::FS(v), false)),
                NumOp::OwnedI(v) => Ok((NumSrc::IS(v), false)),
                NumOp::ScalarF(v) => Ok((NumSrc::FSc(*v), false)),
                NumOp::ScalarI(v) => Ok((NumSrc::ISc(*v), false)),
            }
        }
    }
    enum StrOp<'a> {
        Col(&'a [KeyInfo]),
        Lit(&'a [u8]),
    }
    impl<'a> StrOp<'a> {
        fn is_null(&self, i: usize) -> bool {
            match self {
                StrOp::Col(c) => c[i].null,
                StrOp::Lit(_) => false,
            }
        }
        fn bytes(&self, i: usize) -> &[u8] {
            match self {
                StrOp::Col(c) => c[i].bytes(),
                StrOp::Lit(b) => b,
            }
        }
    }
    enum Op<'a> {
        Num(NumOp<'a>),
        Str(StrOp<'a>),
        Mask(Vec<u8>, Vec<u8>),
        NullLit,
        OwnedF(Vec<f64>),
        OwnedI(Vec<i64>),
    }
    fn num_view<'a>(op: &'a Op<'a>) -> Result<NumOp<'a>, PyErr> {
        match op {
            Op::Num(n) => Ok(*n),
            Op::OwnedF(v) => Ok(NumOp::OwnedF(v.as_slice())),
            Op::OwnedI(v) => Ok(NumOp::OwnedI(v.as_slice())),
            _ => Err(PyValueError::new_err("eval_sql_filter: operand not numeric")),
        }
    }
    fn take_op<'a>(vals: &mut Vec<Option<Op<'a>>>, idx: i64) -> Result<Op<'a>, PyErr> {
        match vals.get_mut(idx as usize) {
            Some(slot) => slot
                .take()
                .ok_or_else(|| PyValueError::new_err("eval_sql_filter: missing operand")),
            None => Err(PyValueError::new_err("eval_sql_filter: bad node index")),
        }
    }
    // Parallel chunked writer helper: runs f(start,end) over row
    // ranges in the pool. f writes disjoint ranges via raw ptrs.
    let ranges = row_ranges(n);
    let mut vals: Vec<Option<Op>> = Vec::with_capacity(nodes.len());
    for &(kind, a, b, c) in &nodes {
        let out: Op = match kind {
            0 | 1 => {
                let ro = take_op(&mut vals, c)?;
                let lo = take_op(&mut vals, b)?;
                let (ra, ua) = match lo { Op::Mask(r, u) => (r, u), _ => return Err(bad("and/or operand not boolean")) };
                let (rb, ub) = match ro { Op::Mask(r, u) => (r, u), _ => return Err(bad("and/or operand not boolean")) };
                let mut res = vec![0u8; n];
                let mut unk = vec![0u8; n];
                let rp = res.as_mut_ptr() as usize;
                let up = unk.as_mut_ptr() as usize;
                run_ranges(&ranges, n, |s, e| {
                        for i in s..e {
                            let (x, y, ux, uy) = (ra[i], rb[i], ua[i], ub[i]);
                            unsafe {
                                if kind == 0 {
                                    *(rp as *mut u8).add(i) = x & y;
                                    *(up as *mut u8).add(i) = (ux & uy) | (ux & (1 - uy) & y) | (uy & (1 - ux) & x);
                                } else {
                                    *(rp as *mut u8).add(i) = x | y;
                                    *(up as *mut u8).add(i) = (ux & uy) | (ux & (1 - uy) & (1 - y)) | (uy & (1 - ux) & (1 - x));
                                }
                            }
                        }
                    });
                Op::Mask(res, unk)
            }
            2 => match take_op(&mut vals, a)? {
                Op::Mask(r, u) => {
                    let res: Vec<u8> = r.iter().zip(u.iter()).map(|(&x, &w)| (1 - x) & (1 - w)).collect();
                    Op::Mask(res, u)
                }
                _ => return Err(bad("not operand not boolean")),
            },
            3 => {
                let neg = b != 0;
                let oo = take_op(&mut vals, a)?;
                match &oo {
                    Op::Num(_) | Op::OwnedF(_) | Op::OwnedI(_) => {
                        let no = num_view(&oo)?;
                        let (src, nat) = no.resolve()?;
                        let mut res = vec![0u8; n];
                        let rp = res.as_mut_ptr() as usize;
                        run_ranges(&ranges, n, |s, e| {
                                for i in s..e {
                                    let isn = match &src {
                                        NumSrc::FS(v) => v[i].is_nan(),
                                        NumSrc::IS(v) => nat && v[i] == i64::MIN,
                                        NumSrc::FSc(v) => v.is_nan(),
                                        NumSrc::ISc(_) => false,
                                    };
                                    unsafe { *(rp as *mut u8).add(i) = (isn ^ neg) as u8; }
                                }
                            });
                        Op::Mask(res, vec![0u8; n])
                    }
                    Op::Str(so) => {
                        let r: Vec<u8> = (0..n).map(|i| (so.is_null(i) ^ neg) as u8).collect();
                        Op::Mask(r, vec![0u8; n])
                    }
                    Op::NullLit => Op::Mask(vec![if neg { 0u8 } else { 1u8 }; n], vec![0u8; n]),
                    _ => return Err(bad("isnull operand unsupported")),
                }
            }
            4 => {
                let ro = take_op(&mut vals, c)?;
                let lo = take_op(&mut vals, b)?;
                if matches!(lo, Op::NullLit) || matches!(ro, Op::NullLit) {
                    Op::Mask(vec![0u8; n], vec![1u8; n])
                } else {
                    match (&lo, &ro) {
                        (Op::Str(l), Op::Str(r)) => {
                            let mut res = vec![0u8; n];
                            let mut unk = vec![0u8; n];
                            let rp = res.as_mut_ptr() as usize;
                            let up = unk.as_mut_ptr() as usize;
                            run_ranges(&ranges, n, |s, e| {
                                    for i in s..e {
                                        unsafe {
                                            if l.is_null(i) || r.is_null(i) {
                                                *(up as *mut u8).add(i) = 1;
                                            } else {
                                                *(rp as *mut u8).add(i) = cmp_ord(a, l.bytes(i).cmp(r.bytes(i)));
                                            }
                                        }
                                    }
                                });
                            Op::Mask(res, unk)
                        }
                        _ => {
                            let lno = num_view(&lo)?;
                            let rno = num_view(&ro)?;
                            let (ls, lnat) = lno.resolve()?;
                            let (rs, rnat) = rno.resolve()?;
                            let both_int = lno.is_int() && rno.is_int();
                            let mut res = vec![0u8; n];
                            let mut unk = vec![0u8; n];
                            if both_int {
                                match (ls, rs) {
                                    (NumSrc::IS(l), NumSrc::IS(r)) => {
                                        let rp = res.as_mut_ptr() as usize;
                                        let up = unk.as_mut_ptr() as usize;
                                        run_ranges(&ranges, n, |s, e| {
                                                for i in s..e {
                                                    unsafe {
                                                        if (lnat && l[i] == i64::MIN) || (rnat && r[i] == i64::MIN) {
                                                            *(up as *mut u8).add(i) = 1;
                                                        } else {
                                                            *(rp as *mut u8).add(i) = cmp_ord(a, l[i].cmp(&r[i]));
                                                        }
                                                    }
                                                }
                                            });
                                    }
                                    (NumSrc::IS(l), NumSrc::ISc(sv)) => {
                                        let rp = res.as_mut_ptr() as usize;
                                        let up = unk.as_mut_ptr() as usize;
                                        run_ranges(&ranges, n, |st, e| {
                                                for i in st..e {
                                                    unsafe {
                                                        if lnat && l[i] == i64::MIN {
                                                            *(up as *mut u8).add(i) = 1;
                                                        } else {
                                                            *(rp as *mut u8).add(i) = cmp_ord(a, l[i].cmp(&sv));
                                                        }
                                                    }
                                                }
                                            });
                                    }
                                    (NumSrc::ISc(sv), NumSrc::IS(r)) => {
                                        let rp = res.as_mut_ptr() as usize;
                                        let up = unk.as_mut_ptr() as usize;
                                        run_ranges(&ranges, n, |st, e| {
                                                for i in st..e {
                                                    unsafe {
                                                        if rnat && r[i] == i64::MIN {
                                                            *(up as *mut u8).add(i) = 1;
                                                        } else {
                                                            *(rp as *mut u8).add(i) = cmp_ord(a, sv.cmp(&r[i]));
                                                        }
                                                    }
                                                }
                                            });
                                    }
                                    (NumSrc::ISc(x), NumSrc::ISc(y)) => {
                                        let v = cmp_ord(a, x.cmp(&y));
                                        for i in 0..n { res[i] = v; }
                                    }
                                    _ => return Err(bad("int cmp source mismatch")),
                                }
                            } else {
                                // Float path: source values as f64.
                                fn fv<'x>(src: &NumSrc<'x>, i: usize) -> f64 {
                                    match src {
                                        NumSrc::FS(v) => v[i],
                                        NumSrc::IS(v) => v[i] as f64,
                                        NumSrc::FSc(v) => *v,
                                        NumSrc::ISc(v) => *v as f64,
                                    }
                                }
                                match (ls, rs) {
                                    (NumSrc::FS(l), NumSrc::FS(r)) => {
                                        let rp = res.as_mut_ptr() as usize;
                                        let up = unk.as_mut_ptr() as usize;
                                        run_ranges(&ranges, n, |s, e| {
                                                for i in s..e {
                                                    unsafe {
                                                        if l[i].is_nan() || r[i].is_nan() {
                                                            *(up as *mut u8).add(i) = 1;
                                                        } else {
                                                            *(rp as *mut u8).add(i) = cmp_ord(a, l[i].partial_cmp(&r[i]).unwrap_or(std::cmp::Ordering::Equal));
                                                        }
                                                    }
                                                }
                                            });
                                    }
                                    (NumSrc::FS(l), NumSrc::FSc(sv)) => {
                                        let rp = res.as_mut_ptr() as usize;
                                        let up = unk.as_mut_ptr() as usize;
                                        run_ranges(&ranges, n, |s, e| {
                                                for i in s..e {
                                                    unsafe {
                                                        if l[i].is_nan() || sv.is_nan() {
                                                            *(up as *mut u8).add(i) = 1;
                                                        } else {
                                                            *(rp as *mut u8).add(i) = cmp_ord(a, l[i].partial_cmp(&sv).unwrap_or(std::cmp::Ordering::Equal));
                                                        }
                                                    }
                                                }
                                            });
                                    }
                                    (NumSrc::FSc(sv), NumSrc::FS(r)) => {
                                        let rp = res.as_mut_ptr() as usize;
                                        let up = unk.as_mut_ptr() as usize;
                                        run_ranges(&ranges, n, |s, e| {
                                                for i in s..e {
                                                    unsafe {
                                                        if sv.is_nan() || r[i].is_nan() {
                                                            *(up as *mut u8).add(i) = 1;
                                                        } else {
                                                            *(rp as *mut u8).add(i) = cmp_ord(a, sv.partial_cmp(&r[i]).unwrap_or(std::cmp::Ordering::Equal));
                                                        }
                                                    }
                                                }
                                            });
                                    }
                                    _ => {
                                        let rp = res.as_mut_ptr() as usize;
                                        let up = unk.as_mut_ptr() as usize;
                                        run_ranges(&ranges, n, |s, e| {
                                                for i in s..e {
                                                    let lv = fv(&ls, i);
                                                    let rv = fv(&rs, i);
                                                    let ln = match &ls { NumSrc::IS(_) => lnat && ls_is_min(&ls, i), _ => lv.is_nan() };
                                                    let rn = match &rs { NumSrc::IS(_) => rnat && ls_is_min(&rs, i), _ => rv.is_nan() };
                                                    unsafe {
                                                        if ln || rn {
                                                            *(up as *mut u8).add(i) = 1;
                                                        } else {
                                                            *(rp as *mut u8).add(i) = cmp_ord(a, lv.partial_cmp(&rv).unwrap_or(std::cmp::Ordering::Equal));
                                                        }
                                                    }
                                                }
                                            });
                                    }
                                }
                            }
                            Op::Mask(res, unk)
                        }
                    }
                }
            }
            5..=7 => {
                let count = (c & 0xffff_ffff) as usize;
                let has_null = c >= 0x1_0000_0000;
                let oo = take_op(&mut vals, a)?;
                let mut res = vec![0u8; n];
                let mut unk = vec![0u8; n];
                let rp = res.as_mut_ptr() as usize;
                let up = unk.as_mut_ptr() as usize;
                match kind {
                    5 => {
                        let no = num_view(&oo)?;
                        let (src, _nat) = no.resolve()?;
                        let set: std::collections::HashSet<u64> = (0..count)
                            .map(|j| { let v = f64_lits[b as usize + j]; (if v == 0.0 { 0.0 } else { v }).to_bits() })
                            .collect();
                        run_ranges(&ranges, n, |s, e| {
                                for i in s..e {
                                    let (isn, v) = match &src {
                                        NumSrc::FS(vv) => (vv[i].is_nan(), vv[i]),
                                        NumSrc::IS(vv) => (false, vv[i] as f64),
                                        NumSrc::FSc(vv) => (vv.is_nan(), *vv),
                                        NumSrc::ISc(vv) => (false, *vv as f64),
                                    };
                                    let key = (if v == 0.0 { 0.0 } else { v }).to_bits();
                                    let matched = !isn && set.contains(&key);
                                    unsafe {
                                        *(rp as *mut u8).add(i) = matched as u8;
                                        *(up as *mut u8).add(i) = (isn || (has_null && !matched)) as u8;
                                    }
                                }
                            });
                    }
                    6 => {
                        let no = num_view(&oo)?;
                        let (src, nat) = no.resolve()?;
                        let set: std::collections::HashSet<i64> = (0..count).map(|j| i64_lits[b as usize + j]).collect();
                        run_ranges(&ranges, n, |s, e| {
                                for i in s..e {
                                    let (isn, v) = match &src {
                                        NumSrc::IS(vv) => (nat && vv[i] == i64::MIN, vv[i]),
                                        NumSrc::ISc(vv) => (false, *vv),
                                        NumSrc::FS(vv) => (vv[i].is_nan(), vv[i] as i64),
                                        NumSrc::FSc(vv) => (vv.is_nan(), *vv as i64),
                                    };
                                    let matched = !isn && set.contains(&v);
                                    unsafe {
                                        *(rp as *mut u8).add(i) = matched as u8;
                                        *(up as *mut u8).add(i) = (isn || (has_null && !matched)) as u8;
                                    }
                                }
                            });
                    }
                    _ => match &oo {
                        Op::Str(so) => {
                            let set: std::collections::HashSet<&[u8]> = (0..count).map(|j| str_lit(b + j as i64)).collect();
                            run_ranges(&ranges, n, |s, e| {
                                    for i in s..e {
                                        let isn = so.is_null(i);
                                        let matched = !isn && set.contains(so.bytes(i));
                                        unsafe {
                                            *(rp as *mut u8).add(i) = matched as u8;
                                            *(up as *mut u8).add(i) = (isn || (has_null && !matched)) as u8;
                                        }
                                    }
                                });
                        }
                        _ => return Err(bad("in operand type mismatch")),
                    },
                }
                Op::Mask(res, unk)
            }
            8 => {
                let oo = take_op(&mut vals, a)?;
                match &oo {
                    Op::Str(so) => {
                        if let StrOp::Lit(_) = so {
                            return Err(bad("like operand is literal"));
                        }
                        let pat = str_lit(b);
                        let mut res = vec![0u8; n];
                        let mut unk = vec![0u8; n];
                        let rp = res.as_mut_ptr() as usize;
                        let up = unk.as_mut_ptr() as usize;
                        run_ranges(&ranges, n, |s, e| {
                                for i in s..e {
                                    unsafe {
                                        if so.is_null(i) {
                                            *(up as *mut u8).add(i) = 1;
                                        } else {
                                            *(rp as *mut u8).add(i) = like_match(so.bytes(i), pat) as u8;
                                        }
                                    }
                                }
                            });
                        Op::Mask(res, unk)
                    }
                    _ => return Err(bad("like operand not string")),
                }
            }
            9 => {
                let cls = col_class[a as usize];
                match cls {
                    0 => Op::Num(NumOp::Col(&num_cols[b as usize], false)),
                    2 => Op::Num(NumOp::Col(&num_cols[b as usize], true)),
                    1 => Op::Str(StrOp::Col(&str_cols[b as usize])),
                    _ => return Err(bad("bad col class")),
                }
            }
            10 => Op::Num(NumOp::ScalarF(f64_lits[a as usize])),
            11 => Op::Num(NumOp::ScalarI(i64_lits[a as usize])),
            17 => Op::Num(NumOp::ScalarI(i64_lits[a as usize])),
            12 => Op::Str(StrOp::Lit(str_lit(a))),
            13 => Op::Num(NumOp::ScalarI(a)),
            14 => Op::NullLit,
            15 => {
                let ro = take_op(&mut vals, c)?;
                let lo = take_op(&mut vals, b)?;
                let lno = num_view(&lo)?;
                let rno = num_view(&ro)?;
                let (ls, _ln) = lno.resolve()?;
                let (rs, _rn) = rno.resolve()?;
                if lno.is_int() && rno.is_int() {
                    let mut v = vec![0i64; n];
                    let vp = v.as_mut_ptr() as usize;
                    run_ranges(&ranges, n, |s, e| {
                            for i in s..e {
                                let x = match &ls { NumSrc::IS(vv) => vv[i], NumSrc::ISc(vv) => *vv, _ => unreachable!() };
                                let y = match &rs { NumSrc::IS(vv) => vv[i], NumSrc::ISc(vv) => *vv, _ => unreachable!() };
                                let z = match a { 0 => x.wrapping_add(y), 1 => x.wrapping_sub(y), _ => x.wrapping_mul(y) };
                                unsafe { *(vp as *mut i64).add(i) = z; }
                            }
                        });
                    Op::OwnedI(v)
                } else {
                    let mut v = vec![0f64; n];
                    let vp = v.as_mut_ptr() as usize;
                    run_ranges(&ranges, n, |s, e| {
                            for i in s..e {
                                let get = |src: &NumSrc, i: usize| match src {
                                    NumSrc::FS(vv) => vv[i],
                                    NumSrc::IS(vv) => vv[i] as f64,
                                    NumSrc::FSc(vv) => *vv,
                                    NumSrc::ISc(vv) => *vv as f64,
                                };
                                let x = get(&ls, i);
                                let y = get(&rs, i);
                                let z = match a { 0 => x + y, 1 => x - y, _ => x * y };
                                unsafe { *(vp as *mut f64).add(i) = z; }
                            }
                        });
                    Op::OwnedF(v)
                }
            }
            16 => {
                let oo = take_op(&mut vals, a)?;
                match &oo {
                    Op::Num(NumOp::ScalarI(v)) => Op::Num(NumOp::ScalarI(v.wrapping_neg())),
                    Op::Num(NumOp::ScalarF(v)) => Op::Num(NumOp::ScalarF(-v)),
                    Op::Num(_) | Op::OwnedF(_) | Op::OwnedI(_) => {
                        let no = num_view(&oo)?;
                        let (src, _nat) = no.resolve()?;
                        if no.is_int() {
                            let mut v = vec![0i64; n];
                            let vp = v.as_mut_ptr() as usize;
                            run_ranges(&ranges, n, |s, e| {
                                    for i in s..e {
                                        let x = match &src { NumSrc::IS(vv) => vv[i], NumSrc::ISc(vv) => *vv, _ => unreachable!() };
                                        unsafe { *(vp as *mut i64).add(i) = x.wrapping_neg(); }
                                    }
                                });
                            Op::OwnedI(v)
                        } else {
                            let mut v = vec![0f64; n];
                            let vp = v.as_mut_ptr() as usize;
                            run_ranges(&ranges, n, |s, e| {
                                    for i in s..e {
                                        let x = match &src { NumSrc::FS(vv) => vv[i], NumSrc::IS(vv) => vv[i] as f64, NumSrc::FSc(vv) => *vv, NumSrc::ISc(vv) => *vv as f64 };
                                        unsafe { *(vp as *mut f64).add(i) = -x; }
                                    }
                                });
                            Op::OwnedF(v)
                        }
                    }
                    _ => return Err(bad("neg operand not numeric")),
                }
            }
            _ => return Err(bad("unknown node kind")),
        };
        vals.push(Some(out));
    }
    let root_idx = nodes.len() - 1;
    match vals[root_idx].take() {
        Some(Op::Mask(res, unk)) => Ok((OutBuf::U8(res).to_pybytes(py), OutBuf::U8(unk).to_pybytes(py))),
        _ => Err(bad("root node is not boolean")),
    }
}

fn ls_is_min(src: &NumSrc, i: usize) -> bool {
    match src {
        NumSrc::IS(v) => v[i] == i64::MIN,
        _ => false,
    }
}

/// Rust replacement for the Python _ensure_engine decorator:
/// method dispatch calls _select_target_engine (one FFI decide
/// inside), transitions only when the engine actually changes,
/// then invokes the wrapped method. Semantics mirror the Python
/// wrapper in hybrid_frame/_selector.py exactly.
#[pyclass(module = "hybrid_frame._core", name = "EnsureEngine")]
struct EnsureEngine {
    prefer: Py<PyAny>,
    op: i64,
}

#[pymethods]
impl EnsureEngine {
    #[new]
    #[pyo3(signature = (prefer, op))]
    fn new(prefer: Bound<'_, PyAny>, op: i64) -> PyResult<Self> {
        Ok(Self {
            prefer: prefer.unbind(),
            op,
        })
    }

    fn __call__<'py>(
        &self,
        py: Python<'py>,
        method: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let wrapped = Bound::new(
            py,
            WrappedMethod {
                method: method.clone().unbind(),
                prefer: self.prefer.clone_ref(py),
                op: self.op,
            },
        )?.into_any();
        wrapped.setattr("__name__", method.getattr("__name__")?)?;
        wrapped.setattr("__wrapped__", method.clone())?;
        if let Ok(doc) = method.getattr("__doc__") {
            wrapped.setattr("__doc__", doc)?;
        }
        Ok(wrapped)
    }
}

#[pyclass(module = "hybrid_frame._core", name = "WrappedMethod")]
struct WrappedMethod {
    method: Py<PyAny>,
    prefer: Py<PyAny>,
    op: i64,
}

#[pymethods]
impl WrappedMethod {
    #[pyo3(signature = (*args, **kwargs))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, pyo3::types::PyTuple>,
        kwargs: Option<&Bound<'py, pyo3::types::PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let self_obj = args
            .get_item(0)
            .map_err(|_| pyo3::exceptions::PyTypeError::new_err("wrapped method called without self"))?;
        // A deferred pending plan owns execution; do not convert the
        // engine out from under it.
        if let Ok(_pending) = self_obj.getattr("_pending_ops") {
            if _pending.is_truthy()? {
                return self.method.bind(py).call(args, kwargs);
            }
        }
        let desired = self_obj.call_method1("_select_target_engine", (self.op, self.prefer.bind(py)))?;
        let current = self_obj.getattr("_engine")?;
        if !current.eq(desired.clone())? {
            let dv: String = desired.getattr("value")?.extract()?;
            if dv == "DUCKDB_RELATION" {
                self_obj.call_method0("_to_duckdb")?;
            } else {
                self_obj.call_method0("_to_pandas")?;
            }
        }
        self.method.bind(py).call(args, kwargs)
    }
}


/// Full _select_target_engine gather+decide in Rust: reads the
/// frame's engine, resident dataframe shape, class thresholds and
/// explicit flag via Python attributes, computes nbytes only when
/// thr_bytes>0 and rows are below the largest bypass threshold
/// (mirroring the Python gather exactly), then applies threshold
/// adjustment + decide(). Returns the engine code (0/1).
#[pyfunction]
fn select_target_for_frame<'py>(
    py: Python<'py>,
    obj: Bound<'py, PyAny>,
    op: i64,
    prefer: Bound<'py, PyAny>,
) -> PyResult<i64> {
    let typ = obj.get_type();
    let get_i64 = |name: &str| -> PyResult<i64> {
        typ.getattr(name)?.extract::<i64>()
    };
    let thr_rows_base = get_i64("_PANDAS_THRESHOLD_ROWS")?;
    let thr_bytes = get_i64("_PANDAS_THRESHOLD_BYTES")?;
    let filter_bypass_max = get_i64("_FILTER_BYPASS_MAX_ROWS")?;
    let groupby_thr = get_i64("_GROUPBY_THRESHOLD_ROWS")?;
    let sort_thr = get_i64("_SORT_THRESHOLD_ROWS")?;
    let explicit = typ.getattr("_THRESHOLD_EXPLICIT")?.extract::<bool>()?;
    let prefer_val: String = prefer.getattr("value")?.extract()?;
    let prefer_code = if prefer_val == "PANDAS_DATAFRAME" { 0 } else { 1 };
    let engine_val: String = obj.getattr("_engine")?.getattr("value")?.extract()?;
    let (current, rows, nbytes) = if engine_val == "PANDAS_DATAFRAME" {
        let df = obj.getattr("_df")?;
        if df.is_none() {
            (2i64, -1i64, -1i64)
        } else {
            let shape = df.getattr("shape")?;
            let rows: i64 = shape.get_item(0)?.extract()?;
            let mut nbytes: i64 = -1;
            let bound = thr_rows_base
                .max(filter_bypass_max)
                .max(groupby_thr)
                .max(sort_thr);
            if thr_bytes > 0 && rows < bound {
                let kw = pyo3::types::PyDict::new_bound(py);
                kw.set_item("deep", false)?;
                if let Ok(usage) = df.call_method("memory_usage", (), Some(&kw)) {
                    if let Ok(total) = usage.call_method0("sum") {
                        if let Ok(v) = total.extract::<i64>() {
                            nbytes = v;
                        }
                    }
                }
            }
            (0, rows, nbytes)
        }
    } else if engine_val == "DUCKDB_RELATION" {
        let rel = obj.getattr("_relation")?;
        if rel.is_none() {
            (2, -1, -1)
        } else {
            (1, -1, -1)
        }
    } else {
        (2, -1, -1)
    };
    let mut thr = thr_rows_base;
    if thr > 0 && !explicit {
        if op == OP_FILTER_SIMPLE {
            thr = thr.max(filter_bypass_max);
        } else if op == OP_GROUPBY {
            thr = thr.max(groupby_thr);
        } else if op == OP_SORT {
            thr = thr.max(sort_thr);
        }
    }
    Ok(decide(current, op, rows, nbytes, thr, thr_bytes, prefer_code))
}



// ---------- SQL filter tokenizer/parser (Rust mirror) ----------
// Mirrors the Python _tokenize_filter/_FilterParser grammar exactly
// and builds identical AST tuples. Any failure returns Err and the
// Python caller falls back to the Python parser, so divergence can
// only occur on inputs the Rust parser accepts — covered by the
// parity corpus in tests.

#[derive(Clone)]
enum TokVal {
    Int(i64),
    Float(f64),
    Str(String),
}

#[derive(Clone)]
enum Tok {
    Lit(TokVal),
    Col(String),
    Ident(String),
    Op(String),
    Lp,
    Rp,
    Comma,
    Minus,
    Plus,
    Star,
    Slash,
    Eof,
}

struct ParseFail;

type PRes<T> = Result<T, ParseFail>;

fn tokenize_filter(cond: &str) -> PRes<Vec<Tok>> {
    let b = cond.as_bytes();
    let n = b.len();
    let mut pos = 0usize;
    let mut toks: Vec<Tok> = Vec::new();
    while pos < n {
        // Python str.isspace skip (Unicode whitespace approximated
        // by char::is_whitespace on the char at pos).
        let ch = cond[pos..].chars().next().ok_or(ParseFail)?;
        if ch.is_whitespace() {
            pos += ch.len_utf8();
            continue;
        }
        let c = b[pos] as char;
        if c == '\'' {
            // string literal: '([^']|'')*'
            let mut i = pos + 1;
            let mut out = String::new();
            loop {
                if i >= n {
                    return Err(ParseFail);
                }
                if b[i] == b'\'' {
                    if i + 1 < n && b[i + 1] == b'\'' {
                        out.push('\'');
                        i += 2;
                    } else {
                        i += 1;
                        break;
                    }
                } else {
                    // copy one UTF-8 char
                    let ch2 = cond[i..].chars().next().ok_or(ParseFail)?;
                    out.push(ch2);
                    i += ch2.len_utf8();
                }
            }
            toks.push(Tok::Lit(TokVal::Str(out)));
            pos = i;
            continue;
        }
        if c == '"' || c == '`' {
            let qc = b[pos];
            let mut i = pos + 1;
            let mut out = String::new();
            loop {
                if i >= n {
                    return Err(ParseFail);
                }
                if b[i] == qc {
                    if i + 1 < n && b[i + 1] == qc {
                        out.push(qc as char);
                        i += 2;
                    } else {
                        i += 1;
                        break;
                    }
                } else {
                    let ch2 = cond[i..].chars().next().ok_or(ParseFail)?;
                    out.push(ch2);
                    i += ch2.len_utf8();
                }
            }
            toks.push(Tok::Col(out));
            pos = i;
            continue;
        }
        if c.is_ascii_digit() || c == '.' {
            // number: \d+(\.\d*)?([eE][+-]?\d+)? | \.\d+([eE][+-]?\d+)?
            let start = pos;
            let mut i = pos;
            let mut has_dot_or_exp = false;
            if c == '.' {
                has_dot_or_exp = true;
                i += 1;
                let dstart = i;
                while i < n && (b[i] as char).is_ascii_digit() {
                    i += 1;
                }
                if i == dstart {
                    return Err(ParseFail);
                }
            } else {
                while i < n && (b[i] as char).is_ascii_digit() {
                    i += 1;
                }
                if i < n && b[i] == b'.' {
                    has_dot_or_exp = true;
                    i += 1;
                    while i < n && (b[i] as char).is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            if i < n && (b[i] == b'e' || b[i] == b'E') {
                let mut j = i + 1;
                if j < n && (b[j] == b'+' || b[j] == b'-') {
                    j += 1;
                }
                let estart = j;
                while j < n && (b[j] as char).is_ascii_digit() {
                    j += 1;
                }
                if j > estart {
                    has_dot_or_exp = true;
                    i = j;
                }
            }
            if i == start {
                return Err(ParseFail);
            }
            let text = &cond[start..i];
            if has_dot_or_exp {
                let v: f64 = text.parse().map_err(|_| ParseFail)?;
                toks.push(Tok::Lit(TokVal::Float(v)));
            } else {
                let v: i64 = text.parse().map_err(|_| ParseFail)?;
                toks.push(Tok::Lit(TokVal::Int(v)));
            }
            pos = i;
            continue;
        }
        // operators (two-char first)
        if pos + 1 < n {
            let two = &cond[pos..pos + 2];
            if matches!(two, "<=" | ">=" | "<>" | "!=") {
                toks.push(Tok::Op(two.to_string()));
                pos += 2;
                continue;
            }
        }
        match c {
            '=' | '<' | '>' => {
                toks.push(Tok::Op(c.to_string()));
                pos += 1;
            }
            '(' => {
                toks.push(Tok::Lp);
                pos += 1;
            }
            ')' => {
                toks.push(Tok::Rp);
                pos += 1;
            }
            ',' => {
                toks.push(Tok::Comma);
                pos += 1;
            }
            '-' => {
                toks.push(Tok::Minus);
                pos += 1;
            }
            '+' => {
                toks.push(Tok::Plus);
                pos += 1;
            }
            '*' => {
                toks.push(Tok::Star);
                pos += 1;
            }
            '/' => {
                toks.push(Tok::Slash);
                pos += 1;
            }
            _ if c.is_ascii_alphabetic() || c == '_' => {
                let start = pos;
                let mut i = pos + 1;
                while i < n {
                    let cc = b[i] as char;
                    if cc.is_ascii_alphanumeric() || cc == '_' {
                        i += 1;
                    } else {
                        break;
                    }
                }
                toks.push(Tok::Ident(cond[start..i].to_string()));
                pos = i;
            }
            _ => return Err(ParseFail),
        }
    }
    toks.push(Tok::Eof);
    Ok(toks)
}

struct FilterParser<'py> {
    toks: Vec<Tok>,
    i: usize,
    py: Python<'py>,
    depth: usize,
}

/// Hard cap on recursive-descent nesting (parens / NOT / unary minus /
/// CASE / calls). Beyond this the parse fails instead of overflowing
/// the stack (a deep expression previously segfaulted the process).
const MAX_FILTER_DEPTH: usize = 256;

type Node<'py> = Bound<'py, PyAny>;

fn tup2<'py>(py: Python<'py>, a: &str, b: Node<'py>) -> Node<'py> {
    pyo3::types::PyTuple::new_bound(py, [pyo3::types::PyString::new_bound(py, a).into_any(), b]).into_any()
}
fn tup3<'py>(py: Python<'py>, a: &str, b: Node<'py>, c: Node<'py>) -> Node<'py> {
    pyo3::types::PyTuple::new_bound(py, [pyo3::types::PyString::new_bound(py, a).into_any(), b, c]).into_any()
}
fn tup4<'py>(py: Python<'py>, a: &str, b: Node<'py>, c: Node<'py>, d: Node<'py>) -> Node<'py> {
    pyo3::types::PyTuple::new_bound(py, [pyo3::types::PyString::new_bound(py, a).into_any(), b, c, d]).into_any()
}
fn s_obj<'py>(py: Python<'py>, s: &str) -> Node<'py> {
    pyo3::types::PyString::new_bound(py, s).into_any()
}
fn lit_obj<'py>(py: Python<'py>, v: &TokVal) -> Node<'py> {
    match v {
        TokVal::Int(x) => (*x).into_py(py).bind(py).clone().into_any(),
        TokVal::Float(x) => (*x).into_py(py).bind(py).clone().into_any(),
        TokVal::Str(s) => pyo3::types::PyString::new_bound(py, s).into_any(),
    }
}

impl<'py> FilterParser<'py> {
    fn peek(&self) -> &Tok {
        &self.toks[self.i.min(self.toks.len() - 1)]
    }
    fn peek_at(&self, idx: usize) -> &Tok {
        if idx < self.toks.len() {
            &self.toks[idx]
        } else {
            &self.toks[self.toks.len() - 1]
        }
    }
    fn next_tok(&mut self) -> Tok {
        let t = self.toks[self.i.min(self.toks.len() - 1)].clone();
        if self.i < self.toks.len() - 1 {
            self.i += 1;
        } else {
            self.i = self.toks.len() - 1;
        }
        t
    }
    fn peek_kw(&self, kw: &str) -> bool {
        matches!(self.peek(), Tok::Ident(t) if t.to_uppercase() == kw)
    }
    fn accept_kw(&mut self, kw: &str) -> bool {
        if self.peek_kw(kw) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn expect_kw(&mut self, kw: &str) -> PRes<()> {
        if self.accept_kw(kw) {
            Ok(())
        } else {
            Err(ParseFail)
        }
    }
    fn expect_lp(&mut self) -> PRes<()> {
        match self.next_tok() {
            Tok::Lp => Ok(()),
            _ => Err(ParseFail),
        }
    }
    fn expect_rp(&mut self) -> PRes<()> {
        match self.next_tok() {
            Tok::Rp => Ok(()),
            _ => Err(ParseFail),
        }
    }
    fn parse(&mut self) -> PRes<Node<'py>> {
        let node = self.parse_or()?;
        if !matches!(self.peek(), Tok::Eof) {
            return Err(ParseFail);
        }
        Ok(node)
    }
    fn parse_value(&mut self) -> PRes<Node<'py>> {
        let node = self.parse_add()?;
        if !matches!(self.peek(), Tok::Eof) {
            return Err(ParseFail);
        }
        Ok(node)
    }
    fn parse_or(&mut self) -> PRes<Node<'py>> {
        let mut node = self.parse_and()?;
        while self.accept_kw("OR") {
            let rhs = self.parse_and()?;
            node = tup3(self.py, "or", node, rhs);
        }
        Ok(node)
    }
    fn parse_and(&mut self) -> PRes<Node<'py>> {
        let mut node = self.parse_not()?;
        while self.accept_kw("AND") {
            let rhs = self.parse_not()?;
            node = tup3(self.py, "and", node, rhs);
        }
        Ok(node)
    }
    fn parse_not(&mut self) -> PRes<Node<'py>> {
        if self.depth >= MAX_FILTER_DEPTH {
            return Err(ParseFail);
        }
        self.depth += 1;
        let r = self.parse_not_inner();
        self.depth -= 1;
        r
    }
    fn parse_not_inner(&mut self) -> PRes<Node<'py>> {
        if self.accept_kw("NOT") {
            let inner = self.parse_not()?;
            return Ok(tup2(self.py, "not", inner));
        }
        self.parse_atom()
    }
    fn parse_add(&mut self) -> PRes<Node<'py>> {
        let mut node = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => "+",
                Tok::Minus => "-",
                _ => break,
            };
            self.i += 1;
            let rhs = self.parse_mul()?;
            node = tup4(self.py, "arith", s_obj(self.py, op), node, rhs);
        }
        Ok(node)
    }
    fn parse_mul(&mut self) -> PRes<Node<'py>> {
        let mut node = self.parse_factor()?;
        loop {
            let op = match self.peek() {
                Tok::Star => "*",
                Tok::Slash => "/",
                _ => break,
            };
            self.i += 1;
            let rhs = self.parse_factor()?;
            node = tup4(self.py, "arith", s_obj(self.py, op), node, rhs);
        }
        Ok(node)
    }
    fn parse_factor(&mut self) -> PRes<Node<'py>> {
        if self.depth >= MAX_FILTER_DEPTH {
            return Err(ParseFail);
        }
        self.depth += 1;
        let r = self.parse_factor_inner();
        self.depth -= 1;
        r
    }
    fn parse_factor_inner(&mut self) -> PRes<Node<'py>> {
        if matches!(self.peek(), Tok::Minus) {
            self.i += 1;
            let inner = self.parse_factor()?;
            return Ok(tup2(self.py, "neg", inner));
        }
        self.parse_primary()
    }
    fn parse_primary(&mut self) -> PRes<Node<'py>> {
        if self.depth >= MAX_FILTER_DEPTH {
            return Err(ParseFail);
        }
        self.depth += 1;
        let r = self.parse_primary_inner();
        self.depth -= 1;
        r
    }
    fn parse_primary_inner(&mut self) -> PRes<Node<'py>> {
        if matches!(self.peek(), Tok::Lp) {
            self.i += 1;
            let node = self.parse_add()?;
            self.expect_rp()?;
            return Ok(node);
        }
        match self.peek().clone() {
            Tok::Col(name) => {
                self.i += 1;
                Ok(tup2(self.py, "col", s_obj(self.py, &name)))
            }
            Tok::Ident(t) => {
                let u = t.to_uppercase();
                if u == "CASE" {
                    self.i += 1;
                    self.expect_kw("WHEN")?;
                    let cond = self.parse_or()?;
                    self.expect_kw("THEN")?;
                    let then_n = self.parse_add()?;
                    self.expect_kw("ELSE")?;
                    let else_n = self.parse_add()?;
                    self.expect_kw("END")?;
                    return Ok(pyo3::types::PyTuple::new_bound(
                        self.py,
                        [
                            s_obj(self.py, "case"),
                            cond,
                            then_n,
                            else_n,
                        ],
                    ).into_any());
                }
                if matches!(u.as_str(), "ABS" | "LENGTH" | "LEN" | "UPPER" | "LOWER") {
                    self.i += 1;
                    self.expect_lp()?;
                    let arg = self.parse_add()?;
                    self.expect_rp()?;
                    return Ok(tup3(self.py, "func", s_obj(self.py, &u), arg));
                }
                if u == "DATE" || u == "TIMESTAMP" {
                    let nxt = self.peek_at(self.i + 1).clone();
                    if let Tok::Lit(TokVal::Str(txt)) = &nxt {
                        self.i += 2;
                        let pd = pyo3::types::PyModule::import_bound(self.py, "pandas")
                            .map_err(|_| ParseFail)?;
                        let ts_obj = pd
                            .getattr("Timestamp")
                            .map_err(|_| ParseFail)?
                            .call1((txt.as_str(),))
                            .map_err(|_| ParseFail)?;
                        return Ok(tup2(self.py, "lit", ts_obj));
                    }
                }
                if u == "TRUE" || u == "FALSE" || u == "NULL" {
                    let v = self.parse_literal()?;
                    return Ok(tup2(self.py, "lit", v));
                }
                if matches!(u.as_str(), "AND" | "OR" | "NOT" | "IN" | "IS" | "BETWEEN") {
                    return Err(ParseFail);
                }
                self.i += 1;
                Ok(tup2(self.py, "col", s_obj(self.py, &t)))
            }
            Tok::Lit(v) => {
                self.i += 1;
                Ok(tup2(self.py, "lit", lit_obj(self.py, &v)))
            }
            _ => Err(ParseFail),
        }
    }
    fn parse_atom(&mut self) -> PRes<Node<'py>> {
        if self.depth >= MAX_FILTER_DEPTH {
            return Err(ParseFail);
        }
        self.depth += 1;
        let r = self.parse_atom_inner();
        self.depth -= 1;
        r
    }
    fn parse_atom_inner(&mut self) -> PRes<Node<'py>> {
        if matches!(self.peek(), Tok::Lp) {
            let save = self.i;
            let attempt: Result<Node<'py>, ParseFail> = (|| {
                self.i += 1;
                let node = self.parse_or()?;
                self.expect_rp()?;
                Ok(node)
            })();
            match attempt {
                Ok(node) => return Ok(node),
                Err(_) => {
                    self.i = save;
                }
            }
        }
        let left = self.parse_add()?;
        if self.accept_kw("IS") {
            let neg = self.accept_kw("NOT");
            self.expect_kw("NULL")?;
            return Ok(tup3(
                self.py,
                "isnull",
                left,
                neg.into_py(self.py).bind(self.py).clone().into_any(),
            ));
        }
        let mut neg = false;
        if self.peek_kw("NOT") {
            let nxt = self.peek_at(self.i + 1).clone();
            if let Tok::Ident(t2) = &nxt {
                let u2 = t2.to_uppercase();
                if u2 == "IN" || u2 == "BETWEEN" || u2 == "LIKE" {
                    self.i += 1;
                    neg = true;
                }
            }
        }
        if self.peek_kw("IN") {
            self.i += 1;
            self.expect_lp()?;
            let mut lits: Vec<Node<'py>> = Vec::new();
            lits.push(self.parse_literal()?);
            while matches!(self.peek(), Tok::Comma) {
                self.i += 1;
                lits.push(self.parse_literal()?);
            }
            self.expect_rp()?;
            let lst = pyo3::types::PyList::new_bound(self.py, lits).into_any();
            let node = tup3(self.py, "in", left, lst);
            return Ok(if neg { tup2(self.py, "not", node) } else { node });
        }
        if self.peek_kw("BETWEEN") {
            self.i += 1;
            let lo = self.parse_add()?;
            self.expect_kw("AND")?;
            let hi = self.parse_add()?;
            let left2 = left.clone();
            let c1 = tup4(self.py, "cmp", left, s_obj(self.py, ">="), lo);
            let c2 = tup4(self.py, "cmp", left2, s_obj(self.py, "<="), hi);
            let node = tup3(self.py, "and", c1, c2);
            return Ok(if neg { tup2(self.py, "not", node) } else { node });
        }
        if self.peek_kw("LIKE") {
            self.i += 1;
            let pat = self.parse_operand()?;
            // pat must be ("lit", str)
            let is_str_lit = {
                let tup = pat.downcast::<pyo3::types::PyTuple>().map_err(|_| ParseFail)?;
                tup.len() == 2
                    && tup.get_item(0).map_err(|_| ParseFail)?.extract::<String>().map(|s| s == "lit").unwrap_or(false)
                    && tup.get_item(1).map_err(|_| ParseFail)?.downcast::<pyo3::types::PyString>().is_ok()
            };
            if !is_str_lit {
                return Err(ParseFail);
            }
            let pat_str: String = {
                let tup = pat.downcast::<pyo3::types::PyTuple>().map_err(|_| ParseFail)?;
                tup.get_item(1).map_err(|_| ParseFail)?.extract::<String>().map_err(|_| ParseFail)?
            };
            let node = tup3(self.py, "like", left, s_obj(self.py, &pat_str));
            return Ok(if neg { tup2(self.py, "not", node) } else { node });
        }
        if neg {
            return Err(ParseFail);
        }
        let op = match self.next_tok() {
            Tok::Op(o) => o,
            _ => return Err(ParseFail),
        };
        let right = self.parse_add()?;
        Ok(tup4(self.py, "cmp", left, s_obj(self.py, &op), right))
    }
    fn parse_literal(&mut self) -> PRes<Node<'py>> {
        let mut neg = false;
        if matches!(self.peek(), Tok::Minus) {
            self.i += 1;
            neg = true;
        }
        match self.peek().clone() {
            Tok::Lit(v) => {
                self.i += 1;
                if neg {
                    match &v {
                        TokVal::Int(x) => Ok(x.wrapping_neg().into_py(self.py).bind(self.py).clone().into_any()),
                        TokVal::Float(x) => Ok((-x).into_py(self.py).bind(self.py).clone().into_any()),
                        _ => Err(ParseFail),
                    }
                } else {
                    Ok(lit_obj(self.py, &v))
                }
            }
            Tok::Ident(t) if !neg => {
                let u = t.to_uppercase();
                match u.as_str() {
                    "TRUE" => {
                        self.i += 1;
                        Ok(true.into_py(self.py).bind(self.py).clone().into_any())
                    }
                    "FALSE" => {
                        self.i += 1;
                        Ok(false.into_py(self.py).bind(self.py).clone().into_any())
                    }
                    "NULL" => {
                        self.i += 1;
                        Ok(self.py.None().bind(self.py).clone().into_any())
                    }
                    _ => Err(ParseFail),
                }
            }
            _ => Err(ParseFail),
        }
    }
    fn parse_operand(&mut self) -> PRes<Node<'py>> {
        if matches!(self.peek(), Tok::Minus) {
            let v = self.parse_literal()?;
            return Ok(tup2(self.py, "lit", v));
        }
        match self.peek().clone() {
            Tok::Col(name) => {
                self.i += 1;
                Ok(tup2(self.py, "col", s_obj(self.py, &name)))
            }
            Tok::Ident(t) => {
                let u = t.to_uppercase();
                if u == "TRUE" || u == "FALSE" || u == "NULL" {
                    let v = self.parse_literal()?;
                    return Ok(tup2(self.py, "lit", v));
                }
                if matches!(u.as_str(), "AND" | "OR" | "NOT" | "IN" | "IS" | "BETWEEN") {
                    return Err(ParseFail);
                }
                self.i += 1;
                Ok(tup2(self.py, "col", s_obj(self.py, &t)))
            }
            Tok::Lit(v) => {
                self.i += 1;
                Ok(tup2(self.py, "lit", lit_obj(self.py, &v)))
            }
            _ => Err(ParseFail),
        }
    }
}

/// Parse a restricted SQL filter condition (or a standalone value
/// expression when value_only) into the same AST tuples as the
/// Python _FilterParser. Err on anything outside the grammar.
#[pyfunction]
fn parse_sql_filter<'py>(
    py: Python<'py>,
    cond: String,
    value_only: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let toks = tokenize_filter(&cond).map_err(|_| PyValueError::new_err("parse fail"))?;
    let mut parser = FilterParser { toks, i: 0, py, depth: 0 };
    let res = if value_only {
        parser.parse_value()
    } else {
        parser.parse()
    };
    res.map_err(|_| PyValueError::new_err("parse fail"))
}


/// Direct int-key groupby: hash-sharded accumulation over raw
/// int64 keys (no factorize pass), sorted unique keys out.
/// Returns (keys i64 bytes, per-column stat bytes in the same
/// layout as parallel_groupby: [count,sum,min,max,sumsq] per col).
/// Dense-key fast path when (max-min+1)*ncols is small: direct
/// Acc arrays indexed by key offset, no hash maps.
#[pyfunction]
fn groupby_int_keys<'py>(
    py: Python<'py>,
    keys_obj: Bound<'py, PyAny>,
    values: Vec<Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyBytes>, Vec<Bound<'py, PyBytes>>)> {
    let key_buf = column_buf(&keys_obj)?;
    let owned_keys: Vec<i64>;
    let keys: &[i64] = match &key_buf {
        ColBuf::I64(b) => unsafe {
            std::slice::from_raw_parts(b.buf_ptr() as *const i64, b.shape()[0])
        },
        ColBuf::I32(_) | ColBuf::U32(_) | ColBuf::I16(_) | ColBuf::U16(_) | ColBuf::I8(_)
        | ColBuf::U8(_) => {
            owned_keys = col_to_i64s(&col_slice(&key_buf));
            &owned_keys
        }
        _ => {
            return Err(PyValueError::new_err(
                "groupby_int_keys: keys must be integer",
            ))
        }
    };
    let n = keys.len();
    let val_bufs: Vec<ColBuf> = values
        .iter()
        .map(column_buf)
        .collect::<PyResult<Vec<ColBuf>>>()?;
    if val_bufs.iter().any(|b| b.len() != n) {
        return Err(PyValueError::new_err("groupby_int_keys: column length mismatch"));
    }
    let val_slices = float_val_slices(&val_bufs)?;
    let ncols = val_slices.len();
    let pool = get_pool();
    let threads = pool.current_num_threads().max(1);
    let nshards = threads.min(64);
    // Dense-range detection for the direct-array path.
    let (min_k, direct_ok, range_sz) = if n == 0 {
        (0i64, false, 0usize)
    } else {
        let (mn, mx) = pool.install(|| {
            let mn = keys.par_iter().min().copied().unwrap_or(0);
            let mx = keys.par_iter().max().copied().unwrap_or(0);
            (mn, mx)
        });
        let range = (mx as i128 - mn as i128 + 1).max(0) as usize;
        let ok = (range as u64) * (ncols as u64) <= 65_536;
        (mn, ok, range)
    };
    let shard_of = |k: i64| -> usize {
        if direct_ok {
            ((k - min_k) % nshards as i64) as usize
        } else {
            (splitmix64(k as u64) % nshards as u64) as usize
        }
    };
    // Parallel counting partition into shard row slices.
    let nchunks = if n < 65536 { 1 } else { threads * 2 };
    let chunk_len = if n == 0 { 1 } else { n.div_ceil(nchunks) };
    let chunk_ranges: Vec<(usize, usize)> = if n == 0 {
        Vec::new()
    } else {
        (0..nchunks)
            .map(|c| (c * chunk_len, ((c + 1) * chunk_len).min(n)))
            .filter(|&(s, e)| s < e)
            .collect()
    };
    let nch = chunk_ranges.len();
    let mut ch_counts: Vec<Vec<usize>> = vec![vec![0usize; nshards]; nch];
    pool.install(|| {
        ch_counts
            .par_iter_mut()
            .zip(chunk_ranges.par_iter())
            .for_each(|(cnt, &(s, e))| {
                for i in s..e {
                    cnt[shard_of(keys[i])] += 1;
                }
            });
    });
    let mut shard_tot: Vec<usize> = vec![0; nshards];
    let mut shard_base: Vec<usize> = vec![0; nshards];
    {
        let mut acc = 0usize;
        for s in 0..nshards {
            let mut t = 0usize;
            for c in 0..nch {
                t += ch_counts[c][s];
            }
            shard_tot[s] = t;
            shard_base[s] = acc;
            acc += t;
        }
    }
    let mut offsets: Vec<Vec<usize>> = vec![vec![0usize; nshards]; nch];
    for s in 0..nshards {
        let mut a = shard_base[s];
        for c in 0..nch {
            offsets[c][s] = a;
            a += ch_counts[c][s];
        }
    }
    let mut flat_idx: Vec<u32> = vec![0; n];
    {
        let fptr = flat_idx.as_mut_ptr() as usize;
        pool.install(|| {
            offsets
                .par_iter()
                .zip(chunk_ranges.par_iter())
                .for_each(|(offs, &(s, e))| {
                    let mut cur: Vec<usize> = offs.clone();
                    for i in s..e {
                        let sh = shard_of(keys[i]);
                        unsafe { *(fptr as *mut u32).add(cur[sh]) = i as u32; }
                        cur[sh] += 1;
                    }
                });
        });
    }
    let init_acc = Acc {
        count: 0,
        sum: 0.0,
        sumsq: 0.0,
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
        first: None,
        last: None,
    };
    if direct_ok {
        // Per-shard direct Acc arrays indexed by (key-min); merge
        // serially over the key range in ascending order.
        let shard_accs: Vec<(Vec<Acc>, Vec<u8>)> = pool.install(|| {
            (0..nshards)
                .into_par_iter()
                .map(|shard| {
                    let rows = &flat_idx[shard_base[shard]..shard_base[shard] + shard_tot[shard]];
                    let mut accs: Vec<Acc> = vec![init_acc; range_sz * ncols];
                    let mut present: Vec<u8> = vec![0u8; range_sz];
                    for &ri in rows {
                        let off = (keys[ri as usize] - min_k) as usize;
                        present[off] = 1;
                        for ci in 0..ncols {
                            let v = val_slices[ci].get_f64(ri as usize);
                            if v.is_nan() {
                                continue;
                            }
                            let a = &mut accs[off * ncols + ci];
                            a.count += 1;
                            a.sum += v;
                            a.sumsq += v * v;
                            if v < a.min {
                                a.min = v;
                            }
                            if v > a.max {
                                a.max = v;
                            }
                        }
                    }
                    (accs, present)
                })
                .collect::<Vec<_>>()
        });
        let mut merged: Vec<(i64, Vec<Acc>)> = Vec::new();
        for off in 0..range_sz {
            let shard = off % nshards;
            if shard_accs[shard].1[off] == 0 {
                continue;
            }
            let accs: Vec<Acc> = (0..ncols)
                .map(|ci| shard_accs[shard].0[off * ncols + ci])
                .collect();
            merged.push((min_k + off as i64, accs));
        }
        let g = merged.len();
        let mut counts = vec![vec![0i64; g]; ncols];
        let mut sums = vec![vec![0f64; g]; ncols];
        let mut mins = vec![vec![f64::INFINITY; g]; ncols];
        let mut maxs = vec![vec![f64::NEG_INFINITY; g]; ncols];
        let mut sumsqs = vec![vec![0f64; g]; ncols];
        let mut uniq_keys: Vec<i64> = Vec::with_capacity(g);
        for (gi, (k, accs)) in merged.iter().enumerate() {
            uniq_keys.push(*k);
            for ci in 0..ncols {
                let a = accs[ci];
                counts[ci][gi] = a.count as i64;
                sums[ci][gi] = a.sum;
                mins[ci][gi] = a.min;
                maxs[ci][gi] = a.max;
                sumsqs[ci][gi] = a.sumsq;
            }
        }
        return Ok((
            OutBuf::I64(uniq_keys).to_pybytes(py),
            stats_to_pybytes(py, (counts, sums, mins, maxs, sumsqs)),
        ));
    }
    // General path: per-shard hash maps, assign-merge by sorted key.
    let shard_results: Vec<std::collections::HashMap<i64, Vec<Acc>>> = pool.install(|| {
        (0..nshards)
            .into_par_iter()
            .map(|shard| {
                let rows = &flat_idx[shard_base[shard]..shard_base[shard] + shard_tot[shard]];
                let mut map: std::collections::HashMap<i64, Vec<Acc>> =
                    std::collections::HashMap::new();
                for &ri in rows {
                    let code = keys[ri as usize];
                    let accs = map.entry(code).or_insert_with(|| {
                        vec![
                            Acc {
                                count: 0,
                                sum: 0.0,
                                sumsq: 0.0,
                                min: f64::INFINITY,
                                max: f64::NEG_INFINITY,
                                first: None,
                                last: None,
                            };
                            ncols
                        ]
                    });
                    for (ci, vs) in val_slices.iter().enumerate() {
                        let v = vs.get_f64(ri as usize);
                        if v.is_nan() {
                            continue;
                        }
                        let a = &mut accs[ci];
                        a.count += 1;
                        a.sum += v;
                        a.sumsq += v * v;
                        if v < a.min {
                            a.min = v;
                        }
                        if v > a.max {
                            a.max = v;
                        }
                    }
                }
                map
            })
            .collect::<Vec<_>>()
    });
    let mut merged: Vec<(i64, Vec<Acc>)> = Vec::new();
    for shard in &shard_results {
        for (k, accs) in shard {
            merged.push((*k, accs.clone()));
        }
    }
    pool.install(|| {
        merged.par_sort_unstable_by_key(|(k, _)| *k);
    });
    let g = merged.len();
    let mut counts = vec![vec![0i64; g]; ncols];
    let mut sums = vec![vec![0f64; g]; ncols];
    let mut mins = vec![vec![f64::INFINITY; g]; ncols];
    let mut maxs = vec![vec![f64::NEG_INFINITY; g]; ncols];
    let mut sumsqs = vec![vec![0f64; g]; ncols];
    let mut uniq_keys: Vec<i64> = Vec::with_capacity(g);
    for (gi, (k, accs)) in merged.iter().enumerate() {
        uniq_keys.push(*k);
        for ci in 0..ncols {
            let a = accs[ci];
            counts[ci][gi] = a.count as i64;
            sums[ci][gi] = a.sum;
            mins[ci][gi] = a.min;
            maxs[ci][gi] = a.max;
            sumsqs[ci][gi] = a.sumsq;
        }
    }
    Ok((
        OutBuf::I64(uniq_keys).to_pybytes(py),
        stats_to_pybytes(py, (counts, sums, mins, maxs, sumsqs)),
    ))
}


// ---------- JSON writer (pandas to_json-compatible subset) ----------

fn write_json_string(out: &mut Vec<u8>, bytes: &[u8], force_ascii: bool) -> Result<(), String> {
    let s = std::str::from_utf8(bytes).map_err(|_| "invalid utf8".to_string())?;
    out.push(b'"');
    for ch in s.chars() {
        match ch {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '/' => out.extend_from_slice(b"\\/"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            '\u{08}' => out.extend_from_slice(b"\\b"),
            '\u{0c}' => out.extend_from_slice(b"\\f"),
            c if (c as u32) < 0x20 => {
                out.extend_from_slice(format!("\\u{:04x}", c as u32).as_bytes());
            }
            c if force_ascii && (c as u32) > 0x7f => {
                let u = c as u32;
                if u > 0xFFFF {
                    let v = u - 0x10000;
                    let hi = 0xD800 + (v >> 10);
                    let lo = 0xDC00 + (v & 0x3FF);
                    out.extend_from_slice(format!("\\u{:04x}\\u{:04x}", hi, lo).as_bytes());
                } else {
                    out.extend_from_slice(format!("\\u{:04x}", u).as_bytes());
                }
            }
            c => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out.push(b'"');
    Ok(())
}

/// C printf "%.*g" — scientific form with prec significant digits,
/// trailing zeros trimmed, exponent signed and >= 2 digits.
fn write_g_format(out: &mut Vec<u8>, v: f64, prec: usize) {
    let p = if prec == 0 { 1 } else { prec };
    let s = format!("{:.*e}", p - 1, v);
    // s like "-1.234567890e16" or "1.000000000e20" (non-finite has no 'e')
    let Some((mant, exp_s)) = s.split_once('e') else {
        out.extend_from_slice(s.as_bytes());
        return;
    };
    let exp: i32 = exp_s.parse().unwrap_or(0);
    let mant_trim = mant.trim_end_matches('0').trim_end_matches('.');
    out.extend_from_slice(mant_trim.as_bytes());
    out.push(b'e');
    if exp >= 0 {
        out.push(b'+');
        if exp < 10 {
            out.push(b'0');
        }
        out.extend_from_slice(exp.to_string().as_bytes());
    } else {
        out.push(b'-');
        let ae = -exp;
        if ae < 10 {
            out.push(b'0');
        }
        out.extend_from_slice(ae.to_string().as_bytes());
    }
}

/// Mirror of ujson Buffer_AppendDoubleUnchecked (vendored in
/// pandas): exponential %.prec g outside [1e-15, 1e16-1], else
/// fixed-point with the same rounding/tie rules. Caller handles
/// NaN/Inf (null) before calling.
fn push_u64_dec(out: &mut Vec<u8>, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut i = 20usize;
    if n == 0 {
        out.push(b'0');
        return;
    }
    while n > 0 {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    out.extend_from_slice(&buf[i..]);
}

fn push_i64_dec(out: &mut Vec<u8>, v: i64) {
    if v < 0 {
        out.push(b'-');
        push_u64_dec(out, v.unsigned_abs());
    } else {
        push_u64_dec(out, v as u64);
    }
}

/// Mirror of ujson Buffer_AppendDoubleUnchecked (vendored in
/// pandas): exponential %.prec g outside [1e-15, 1e16-1], else
/// fixed-point with the same rounding/tie rules. Caller handles
/// NaN/Inf (null) before calling. Allocation-free.
fn write_json_float(out: &mut Vec<u8>, v: f64, prec: usize) {
    if v == 0.0 {
        out.extend_from_slice(if prec == 0 { b"0" } else { b"0.0" });
        return;
    }
    let neg = v < 0.0;
    let a = if neg { -v } else { v };
    const THRES_MAX: f64 = 1e16 - 1.0;
    const THRES_MIN: f64 = 1e-15;
    if a > THRES_MAX || a < THRES_MIN {
        write_g_format(out, v, prec);
        return;
    }
    let pow10 = 10f64.powi(prec as i32);
    let mut whole = a.trunc() as u64;
    let tmp = (a - whole as f64) * pow10;
    let mut frac = tmp.trunc() as u64;
    let diff = tmp - frac as f64;
    if diff > 0.5 || (diff == 0.5 && (frac == 0 || (frac & 1) == 1)) {
        frac += 1;
    }
    if (frac as f64) >= pow10 {
        frac = 0;
        whole += 1;
    }
    if prec == 0 {
        let d2 = a - whole as f64;
        if d2 > 0.5 || (d2 == 0.5 && (whole & 1) == 1) {
            whole += 1;
        }
        if neg {
            out.push(b'-');
        }
        push_u64_dec(out, whole);
        return;
    }
    if neg {
        out.push(b'-');
    }
    push_u64_dec(out, whole);
    if frac == 0 {
        out.extend_from_slice(b".0");
        return;
    }
    out.push(b'.');
    // Fractional digits zero-padded to prec, trailing zeros trimmed.
    let mut digits = [b'0'; 16];
    let mut f = frac;
    for i in (0..prec).rev() {
        digits[i] = b'0' + (f % 10) as u8;
        f /= 10;
    }
    let mut end = prec;
    while end > 0 && digits[end - 1] == b'0' {
        end -= 1;
    }
    out.extend_from_slice(&digits[..end]);
}

fn write_iso_datetime(out: &mut Vec<u8>, v: i64, frac: usize) {
    let days = v.div_euclid(NS_PER_DAY);
    let rem = v.rem_euclid(NS_PER_DAY);
    write_date_days(out, days, false);
    out.push(b'T');
    push_u64_padded(out, (rem / 3_600_000_000_000) as u64, 2);
    out.push(b':');
    push_u64_padded(out, ((rem / 60_000_000_000) % 60) as u64, 2);
    out.push(b':');
    push_u64_padded(out, ((rem / 1_000_000_000) % 60) as u64, 2);
    if frac > 0 {
        out.push(b'.');
        let sub = rem % 1_000_000_000;
        let scaled = sub / 10_i64.pow((9 - frac) as u32);
        push_u64_padded(out, scaled as u64, frac);
    }
}

fn write_iso_timedelta(out: &mut Vec<u8>, v: i64, trim_all: bool) {
    let days = v.div_euclid(NS_PER_DAY);
    let mut rem = v.rem_euclid(NS_PER_DAY);
    let h = rem / 3_600_000_000_000;
    rem -= h * 3_600_000_000_000;
    let mi = rem / 60_000_000_000;
    rem -= mi * 60_000_000_000;
    let sec = rem / 1_000_000_000;
    let sub = rem % 1_000_000_000;
    out.extend_from_slice(b"P");
    push_i64_dec(out, days);
    out.extend_from_slice(b"DT");
    push_u64_dec(out, h as u64);
    out.push(b'H');
    push_u64_dec(out, mi as u64);
    out.push(b'M');
    push_u64_dec(out, sec as u64);
    if sub != 0 {
        out.push(b'.');
        if trim_all {
            let mut digits = [b'0'; 9];
            let mut x = sub;
            for i in (0..9).rev() {
                digits[i] = b'0' + (x % 10) as u8;
                x /= 10;
            }
            let mut end = 9;
            while end > 0 && digits[end - 1] == b'0' {
                end -= 1;
            }
            out.extend_from_slice(&digits[..end]);
        } else if sub % 1000 != 0 {
            push_u64_padded(out, sub as u64, 9);
        } else if sub % 1_000_000 != 0 {
            push_u64_padded(out, (sub / 1000) as u64, 6);
        } else {
            push_u64_padded(out, (sub / 1_000_000) as u64, 3);
        }
    }
    out.push(b'S');
}
fn json_col_blob(
    kind: i64,
    num: Option<&ColSlice<'_>>,
    num2: Option<&ColSlice<'_>>,
    infos: Option<&[KeyInfo]>,
    n: usize,
    prec: usize,
    force_ascii: bool,
    date_mode: i64,
    frac_digits: usize,
    epoch_div: i64,
    td_trim: bool,
) -> Result<(Vec<u8>, Vec<i32>), String> {
    let mut blob: Vec<u8> = Vec::new();
    let mut offs: Vec<i32> = Vec::with_capacity(n + 1);
    offs.push(0);
    match kind {
        3 => {
            let infos = infos.ok_or("missing string buffers")?;
            for info in infos.iter().take(n) {
                if info.null {
                    blob.extend_from_slice(b"null");
                } else {
                    write_json_string(&mut blob, info.bytes(), force_ascii)?;
                }
                offs.push(blob.len() as i32);
            }
        }
        0 => {
            let col = num.ok_or("missing numeric buffers")?;
            for i in 0..n {
                let v = col.get_f64(i);
                if v.is_nan() || v.is_infinite() {
                    blob.extend_from_slice(b"null");
                } else {
                    write_json_float(&mut blob, v, prec);
                }
                offs.push(blob.len() as i32);
            }
        }
        1 => {
            let col = num.ok_or("missing numeric buffers")?;
            for i in 0..n {
                match col {
                    ColSlice::U64(v) => push_u64_dec(&mut blob, v[i]),
                    ColSlice::I64(v) => push_i64_dec(&mut blob, v[i]),
                    ColSlice::U32(v) => push_u64_dec(&mut blob, v[i] as u64),
                    ColSlice::I32(v) => push_i64_dec(&mut blob, v[i] as i64),
                    ColSlice::U16(v) => push_u64_dec(&mut blob, v[i] as u64),
                    ColSlice::I16(v) => push_i64_dec(&mut blob, v[i] as i64),
                    ColSlice::U8(v) => push_u64_dec(&mut blob, v[i] as u64),
                    ColSlice::I8(v) => push_i64_dec(&mut blob, v[i] as i64),
                    ColSlice::F32(v) => push_i64_dec(&mut blob, v[i] as i64),
                    ColSlice::F64(v) => push_i64_dec(&mut blob, v[i] as i64),
                }
                offs.push(blob.len() as i32);
            }
        }
        2 => {
            let col = num.ok_or("missing numeric buffers")?;
            for i in 0..n {
                if col.get_f64(i) != 0.0 {
                    blob.extend_from_slice(b"true");
                } else {
                    blob.extend_from_slice(b"false");
                }
                offs.push(blob.len() as i32);
            }
        }
        7 => {
            // Float index labels: Python repr formatting (as used
            // for object keys), not prec-rounded JSON numbers.
            let col = num.ok_or("missing numeric buffers")?;
            for i in 0..n {
                let v = col.get_f64(i);
                if v.is_nan() {
                    blob.extend_from_slice(b"nan");
                } else if v.is_infinite() {
                    blob.extend_from_slice(if v > 0.0 { b"inf" } else { b"-inf" });
                } else {
                    write_py_float(&mut blob, v);
                }
                offs.push(blob.len() as i32);
            }
        }
        4 | 5 | 11 => {
            let col = num.ok_or("missing numeric buffers")?;
            for i in 0..n {
                let v = match col {
                    ColSlice::I64(v) => v[i],
                    _ => col.get_f64(i) as i64,
                };
                if v == i64::MIN {
                    blob.extend_from_slice(b"null");
                } else if date_mode == 1 {
                    let mut tmp: Vec<u8> = Vec::new();
                    if kind == 4 || kind == 11 {
                        let vv = if kind == 11 {
                            v - v.rem_euclid(1000)
                        } else {
                            v
                        };
                        write_iso_datetime(&mut tmp, vv, frac_digits);
                        if kind == 11 {
                            tmp.push(b'Z');
                        }
                    } else {
                        write_iso_timedelta(&mut tmp, v, td_trim);
                    }
                    write_json_string(&mut blob, &tmp, force_ascii)?;
                } else {
                    let vv = if kind == 11 { v - v.rem_euclid(1000) } else { v };
                    push_i64_dec(&mut blob, vv / epoch_div);
                }
                offs.push(blob.len() as i32);
            }
        }
        9 => {
            let col = num.ok_or("missing complex buffers")?;
            let col2 = num2.ok_or("missing complex buffers")?;
            for i in 0..n {
                let re = col.get_f64(i);
                let im = col2.get_f64(i);
                blob.extend_from_slice(b"{\"imag\":");
                if im.is_nan() || im.is_infinite() {
                    blob.extend_from_slice(b"null,\"real\":null}");
                } else {
                    write_json_float(&mut blob, im, prec);
                    blob.extend_from_slice(b",\"real\":");
                    if re.is_nan() || re.is_infinite() {
                        blob.extend_from_slice(b"null");
                    } else {
                        write_json_float(&mut blob, re, prec);
                    }
                    blob.push(b'}');
                }
                offs.push(blob.len() as i32);
            }
        }
        13 => {
            let col = num.ok_or("missing bool buffers")?;
            for i in 0..n {
                if col.get_f64(i) != 0.0 {
                    blob.extend_from_slice(b"True");
                } else {
                    blob.extend_from_slice(b"False");
                }
                offs.push(blob.len() as i32);
            }
        }
        10 => {
            let col = num.ok_or("missing bool buffers")?;
            let col2 = num2.ok_or("missing bool validity")?;
            for i in 0..n {
                if col2.get_f64(i) == 0.0 {
                    blob.extend_from_slice(b"null");
                } else if col.get_f64(i) != 0.0 {
                    blob.extend_from_slice(b"true");
                } else {
                    blob.extend_from_slice(b"false");
                }
                offs.push(blob.len() as i32);
            }
        }
        _ => return Err("bad column kind".to_string()),
    }
    Ok((blob, offs))
}

/// Format a JSON document (pandas to_json subset): orients
/// 0=columns 1=records 2=index 3=values 4=split. Column kinds:
/// 0=float(prec) 1=int 2=bool 3=string 4=datetime_ns 5=timedelta_ns.
/// Optional index spec (has_index) formatted as an extra column
/// whose tokens serve as object keys (0/2) or array values (4).
#[pyfunction]
fn format_json<'py>(
    py: Python<'py>,
    orient: i64,
    prec: i64,
    force_ascii: bool,
    col_names: Vec<String>,
    col_kinds: Vec<i64>,
    num_arrays: Vec<Bound<'py, PyAny>>,
    num_kinds: Vec<i64>,
    str_offs: Vec<Bound<'py, PyAny>>,
    str_datas: Vec<Bound<'py, PyAny>>,
    str_vals: Vec<Bound<'py, PyAny>>,
    str_has: Vec<bool>,
    str_voffs: Vec<i64>,
    has_index: bool,
    index_kind: i64,
    index_num: Bound<'py, PyAny>,
    index_str_off: Bound<'py, PyAny>,
    index_str_data: Bound<'py, PyAny>,
    index_str_val: Bound<'py, PyAny>,
    index_str_has: bool,
    index_str_voff: i64,
    nrows: i64,
    date_mode: i64,
    frac_digits: i64,
    epoch_div: i64,
    td_trim: bool,
    field_name_tokens: Vec<String>,
    field_keys: Vec<String>,
    field_types: Vec<String>,
    field_exts: Vec<String>,
    primary_key_tokens: Vec<String>,
    field_enums: Vec<String>,
    field_ordered: Vec<bool>,
    field_tz_tokens: Vec<String>,
    field_enum_floats: Vec<Vec<f64>>,
    field_has_float_enum: Vec<bool>,
    index_num2: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let bad = |m: &str| PyValueError::new_err(format!("format_json: {m}"));
    if !(0..=5).contains(&orient) || !(0..=15).contains(&prec) || nrows < 0 || !(0..=9).contains(&frac_digits) || epoch_div <= 0 || !(0..=1).contains(&date_mode) {
        return Err(bad("bad args"));
    }
    let prec = prec as usize;
    let n = nrows as usize;
    let ncols = col_names.len();
    if col_kinds.len() != ncols {
        return Err(bad("bad col_kinds"));
    }
    let nbufs: Vec<ColBuf> = num_arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let ncols_slices: Vec<ColSlice<'_>> = nbufs.iter().map(col_slice).collect();
    if ncols_slices.iter().any(|c| c.len() != n) {
        return Err(bad("numeric length mismatch"));
    }
    let mut sbufs: Vec<(PyBuffer<i32>, PyBuffer<u8>, Option<PyBuffer<u8>>)> = Vec::new();
    for i in 0..str_offs.len() {
        let off = PyBuffer::<i32>::get_bound(&str_offs[i]).map_err(|_| bad("bad string offsets"))?;
        let data = PyBuffer::<u8>::get_bound(&str_datas[i]).map_err(|_| bad("bad string data"))?;
        let val = if str_has[i] {
            Some(PyBuffer::<u8>::get_bound(&str_vals[i]).map_err(|_| bad("bad string validity"))?)
        } else {
            None
        };
        sbufs.push((off, data, val));
    }
    let str_infos: Vec<Vec<KeyInfo>> = sbufs
        .iter()
        .zip(str_voffs.iter())
        .map(|((o, d, v), &vo)| arrow_infos(o, d, v.as_ref(), vo.max(0) as usize))
        .collect();
    if str_infos.iter().any(|c| c.len() != n) {
        return Err(bad("string length mismatch"));
    }
    let _keep = (&nbufs, &sbufs);
    // Index column (optional) as its own buffers.
    let idx_num_buf: Option<ColBuf> = if index_kind == 6 || index_kind == 3 {
        None
    } else {
        Some(column_buf(&index_num)?)
    };
    if let Some(b) = &idx_num_buf {
        let sl = col_slice(b);
        if sl.len() != n {
            return Err(bad("index length mismatch"));
        }
    }
    let idx_num2_buf: Option<ColBuf> = if index_kind == 9 || index_kind == 10 {
        Some(column_buf(&index_num2)?)
    } else {
        None
    };
    if let Some(b) = &idx_num2_buf {
        let sl = col_slice(b);
        if sl.len() != n {
            return Err(bad("index length mismatch"));
        }
    }
    let idx_str_buf: Option<(PyBuffer<i32>, PyBuffer<u8>, Option<PyBuffer<u8>>)> =
        if index_kind == 3 {
            let off = PyBuffer::<i32>::get_bound(&index_str_off).map_err(|_| bad("bad index offsets"))?;
            let data = PyBuffer::<u8>::get_bound(&index_str_data).map_err(|_| bad("bad index data"))?;
            let val = if index_str_has {
                Some(PyBuffer::<u8>::get_bound(&index_str_val).map_err(|_| bad("bad index validity"))?)
            } else {
                None
            };
            Some((off, data, val))
        } else {
            None
        };
    let _keep_idx = (&idx_num_buf, &idx_num2_buf, &idx_str_buf);
    // Format each data column into tokens (parallel over columns).
    let formatted: Vec<(Vec<u8>, Vec<i32>)> = get_pool().install(|| {
        let mut num_i = 0usize;
        let mut str_i = 0usize;
        let mut out: Vec<(Vec<u8>, Vec<i32>)> = Vec::with_capacity(ncols);
        for &kind in &col_kinds {
            let r = if kind == 3 {
                let infos = &str_infos[str_i];
                str_i += 1;
                json_col_blob(kind, None, None, Some(infos), n, prec, force_ascii, date_mode, frac_digits as usize, epoch_div, td_trim)
            } else {
                let nk = num_kinds[num_i];
                let sl = &ncols_slices[num_i];
                num_i += 1;
                let sl2 = if nk == 9 || nk == 10 {
                    let s2 = ncols_slices[num_i].clone();
                    num_i += 1;
                    Some(s2)
                } else {
                    None
                };
                json_col_blob(nk, Some(sl), sl2.as_ref(), None, n, prec, force_ascii, date_mode, frac_digits as usize, epoch_div, td_trim)
            };
            out.push(r.unwrap_or_else(|_| (Vec::new(), vec![0; n + 1])));
        }
        out
    });
    // Index tokens.
    let idx_blob: (Vec<u8>, Vec<i32>) = if !has_index {
        (Vec::new(), vec![0; n + 1])
    } else if index_kind == 6 {
        // RangeIndex 0..n-1 as int tokens.
        let mut blob: Vec<u8> = Vec::new();
        let mut offs: Vec<i32> = Vec::with_capacity(n + 1);
        offs.push(0);
        for i in 0..n {
            blob.extend_from_slice(i.to_string().as_bytes());
            offs.push(blob.len() as i32);
        }
        (blob, offs)
    } else if index_kind == 3 {
        let (o, d, v) = idx_str_buf.as_ref().unwrap();
        let infos = arrow_infos(o, d, v.as_ref(), index_str_voff.max(0) as usize);
        json_col_blob(3, None, None, Some(&infos), n, prec, force_ascii, date_mode, frac_digits as usize, epoch_div, td_trim).map_err(|e| bad(&e))?
    } else if index_kind == 9 || index_kind == 10 {
        let b = idx_num_buf.as_ref().unwrap();
        let sl = col_slice(b);
        let b2 = idx_num2_buf
            .as_ref()
            .ok_or_else(|| bad("missing index buffer 2"))?;
        let sl2 = col_slice(b2);
        json_col_blob(index_kind, Some(&sl), Some(&sl2), None, n, prec, force_ascii, date_mode, frac_digits as usize, epoch_div, td_trim).map_err(|e| bad(&e))?
    } else {
        let b = idx_num_buf.as_ref().unwrap();
        let sl = col_slice(b);
        json_col_blob(index_kind, Some(&sl), None, None, n, prec, force_ascii, date_mode, frac_digits as usize, epoch_div, td_trim).map_err(|e| bad(&e))?
    };
    fn slice_tok(formatted: &[(Vec<u8>, Vec<i32>)], col: usize, r: usize) -> &[u8] {
        let (blob, offs) = &formatted[col];
        &blob[offs[r] as usize..offs[r + 1] as usize]
    }
    fn idx_slice(blob: &(Vec<u8>, Vec<i32>), r: usize) -> &[u8] {
        &blob.0[blob.1[r] as usize..blob.1[r + 1] as usize]
    }
    let mut out: Vec<u8> = Vec::new();
    let mut write_name = |out: &mut Vec<u8>, name: &str| {
        let _ = write_json_string(out, name.as_bytes(), force_ascii);
    };
    match orient {
        1 => {
            // records
            out.push(b'[');
            for r in 0..n {
                if r > 0 {
                    out.push(b',');
                }
                out.push(b'{');
                for c in 0..ncols {
                    if c > 0 {
                        out.push(b',');
                    }
                    let _ = write_json_string(&mut out, col_names[c].as_bytes(), force_ascii);
                    out.push(b':');
                    out.extend_from_slice(slice_tok(&formatted, c, r));
                }
                out.push(b'}');
            }
            out.push(b']');
        }
        3 => {
            // values
            out.push(b'[');
            for r in 0..n {
                if r > 0 {
                    out.push(b',');
                }
                out.push(b'[');
                for c in 0..ncols {
                    if c > 0 {
                        out.push(b',');
                    }
                    out.extend_from_slice(slice_tok(&formatted, c, r));
                }
                out.push(b']');
            }
            out.push(b']');
        }
        2 => {
            // index orient
            out.push(b'{');
            for r in 0..n {
                if r > 0 {
                    out.push(b',');
                }
                if index_kind == 3 || (date_mode == 1 && (index_kind == 4 || index_kind == 5 || index_kind == 11) && !idx_slice(&idx_blob, r).starts_with(b"null")) {
                    out.extend_from_slice(idx_slice(&idx_blob, r));
                } else {
                    out.push(b'"');
                    out.extend_from_slice(idx_slice(&idx_blob, r));
                    out.push(b'"');
                }
                out.push(b':');
                out.push(b'{');
                for c in 0..ncols {
                    if c > 0 {
                        out.push(b',');
                    }
                    let _ = write_json_string(&mut out, col_names[c].as_bytes(), force_ascii);
                    out.push(b':');
                    out.extend_from_slice(slice_tok(&formatted, c, r));
                }
                out.push(b'}');
            }
            out.push(b'}');
        }
        0 => {
            // columns orient
            out.push(b'{');
            for c in 0..ncols {
                if c > 0 {
                    out.push(b',');
                }
                let _ = write_json_string(&mut out, col_names[c].as_bytes(), force_ascii);
                out.push(b':');
                out.push(b'{');
                for r in 0..n {
                    if r > 0 {
                        out.push(b',');
                    }
                    if index_kind == 3 || (date_mode == 1 && (index_kind == 4 || index_kind == 5 || index_kind == 11) && !idx_slice(&idx_blob, r).starts_with(b"null")) {
                        out.extend_from_slice(idx_slice(&idx_blob, r));
                    } else {
                        out.push(b'"');
                        out.extend_from_slice(idx_slice(&idx_blob, r));
                        out.push(b'"');
                    }
                    out.push(b':');
                    out.extend_from_slice(slice_tok(&formatted, c, r));
                }
                out.push(b'}');
            }
            out.push(b'}');
        }
        4 => {
            // split orient
            out.extend_from_slice(b"{\"columns\":[");
            for c in 0..ncols {
                if c > 0 {
                    out.push(b',');
                }
                let _ = write_json_string(&mut out, col_names[c].as_bytes(), force_ascii);
            }
            out.extend_from_slice(b"],\"index\":[");
            for r in 0..n {
                if r > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(idx_slice(&idx_blob, r));
            }
            out.extend_from_slice(b"],\"data\":[");
            for r in 0..n {
                if r > 0 {
                    out.push(b',');
                }
                out.push(b'[');
                for c in 0..ncols {
                    if c > 0 {
                        out.push(b',');
                    }
                    out.extend_from_slice(slice_tok(&formatted, c, r));
                }
                out.push(b']');
            }
            out.extend_from_slice(b"]}");
        }
        _ => {
            // table orient (Table Schema): field_names/types/exts are
            // aligned [index?, data...]; name/primary-key tokens are
            // prebuilt JSON fragments from Python.
            let expect_fields = ncols + if has_index { 1 } else { 0 };
            if field_keys.len() != expect_fields
                || field_name_tokens.len() != expect_fields
                || field_types.len() != expect_fields
                || field_exts.len() != expect_fields
                || field_enums.len() != expect_fields
                || field_ordered.len() != expect_fields
                || field_tz_tokens.len() != expect_fields
                || field_enum_floats.len() != expect_fields
                || field_has_float_enum.len() != expect_fields
            {
                return Err(bad("table field mismatch"));
            }
            out.extend_from_slice(b"{\"schema\":{\"fields\":[");
            for i in 0..expect_fields {
                if i > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(b"{\"name\":");
                out.extend_from_slice(field_name_tokens[i].as_bytes());
                out.extend_from_slice(b",\"type\":");
                let _ = write_json_string(&mut out, field_types[i].as_bytes(), force_ascii);
                if !field_exts[i].is_empty() {
                    out.extend_from_slice(b",\"extDtype\":");
                    let _ = write_json_string(&mut out, field_exts[i].as_bytes(), force_ascii);
                }
                if !field_tz_tokens[i].is_empty() {
                    out.extend_from_slice(b",\"tz\":");
                    out.extend_from_slice(field_tz_tokens[i].as_bytes());
                }
                if field_has_float_enum[i] {
                    out.extend_from_slice(b",\"constraints\":{\"enum\":[");
                    for (j, v) in field_enum_floats[i].iter().enumerate() {
                        if j > 0 {
                            out.push(b',');
                        }
                        if v.is_nan() || v.is_infinite() {
                            out.extend_from_slice(b"null");
                        } else {
                            write_json_float(&mut out, *v, prec);
                        }
                    }
                    out.extend_from_slice(b"]},\"ordered\":");
                    out.extend_from_slice(if field_ordered[i] { b"true" } else { b"false" });
                } else if !field_enums[i].is_empty() {
                    out.extend_from_slice(b",\"constraints\":{\"enum\":");
                    out.extend_from_slice(field_enums[i].as_bytes());
                    out.extend_from_slice(b"},\"ordered\":");
                    out.extend_from_slice(if field_ordered[i] { b"true" } else { b"false" });
                }
                out.push(b'}');
            }
            out.push(b']');
            if !primary_key_tokens.is_empty() {
                out.extend_from_slice(b",\"primaryKey\":[");
                for (i, tok) in primary_key_tokens.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    out.extend_from_slice(tok.as_bytes());
                }
                out.push(b']');
            }
            out.extend_from_slice(b",\"pandas_version\":\"1.4.0\"},\"data\":[");
            for r in 0..n {
                if r > 0 {
                    out.push(b',');
                }
                out.push(b'{');
                let mut fi = 0usize;
                if has_index {
                    let _ =
                        write_json_string(&mut out, field_keys[0].as_bytes(), force_ascii);
                    out.push(b':');
                    out.extend_from_slice(idx_slice(&idx_blob, r));
                    fi = 1;
                }
                for c in 0..ncols {
                    if fi + c > 0 {
                        out.push(b',');
                    }
                    let _ = write_json_string(
                        &mut out,
                        field_keys[fi + c].as_bytes(),
                        force_ascii,
                    );
                    out.push(b':');
                    out.extend_from_slice(slice_tok(&formatted, c, r));
                }
                out.push(b'}');
            }
            out.extend_from_slice(b"]}");
        }
    }
    let _ = &mut write_name;
    Ok(PyBytes::new_bound(py, &out))
}


// ---------- HTML writer (pandas to_html subset) ----------
//
// Byte-parity target: pandas DataFrame.to_html / HTMLFormatter with the
// default (fixed-width) float formatter or a single %-format
// `float_format`, single-level columns/index, no formatters/notebook/
// render_links. Column kinds: 0=float64/32 np, 1=float (Arrow,
// per-value), 2=int np, 3=int (Arrow), 4=bool np, 5=bool (Arrow),
// 6=string (Arrow buffers), 7=boxed tokens (codes + preformatted
// strings), 8=datetime64[ns] np, 9=timedelta64[ns] np,
// 10=timestamp (Arrow, per-value), 11=duration (Arrow, per-value),
// 12=date32 (Arrow, days), 13=RangeIndex (start/step aux).

fn push_u64_padded(out: &mut Vec<u8>, n: u64, width: usize) {
    let mut buf = [0u8; 20];
    let mut i = 20usize;
    let mut x = n;
    if x == 0 {
        buf[19] = b'0';
        i = 19;
    }
    while x > 0 {
        i -= 1;
        buf[i] = b'0' + (x % 10) as u8;
        x /= 10;
    }
    let digits = 20 - i;
    for _ in digits..width {
        out.push(b'0');
    }
    out.extend_from_slice(&buf[i..]);
}

fn civil_from_days(z_in: i64) -> (i64, u32, u32) {
    let z = z_in + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (y + if m <= 2 { 1 } else { 0 }, m, d)
}

const NS_PER_DAY: i64 = 86_400_000_000_000;

fn write_date_days(out: &mut Vec<u8>, days: i64, pad_year: bool) {
    let (y, m, d) = civil_from_days(days);
    if pad_year && (0..10000).contains(&y) {
        push_u64_padded(out, y as u64, 4);
    } else {
        push_i64_dec(out, y);
    }
    out.push(b'-');
    push_u64_padded(out, m as u64, 2);
    out.push(b'-');
    push_u64_padded(out, d as u64, 2);
}

fn dt_frac_digits(ns: i64) -> usize {
    let sub = ns.rem_euclid(1_000_000_000);
    if sub == 0 {
        0
    } else if sub % 1000 != 0 {
        9
    } else if (sub / 1000) % 1000 != 0 {
        6
    } else {
        3
    }
}

fn write_datetime_ns(out: &mut Vec<u8>, v: i64, frac: usize) {
    let days = v.div_euclid(NS_PER_DAY);
    let rem = v.rem_euclid(NS_PER_DAY);
    write_date_days(out, days, false);
    out.push(b' ');
    push_u64_padded(out, (rem / 3_600_000_000_000) as u64, 2);
    out.push(b':');
    push_u64_padded(out, ((rem / 60_000_000_000) % 60) as u64, 2);
    out.push(b':');
    push_u64_padded(out, ((rem / 1_000_000_000) % 60) as u64, 2);
    if frac > 0 {
        out.push(b'.');
        let sub = rem % 1_000_000_000;
        let scaled = sub / 10_i64.pow((9 - frac) as u32);
        push_u64_padded(out, scaled as u64, frac);
    }
}

fn write_timedelta_long(out: &mut Vec<u8>, v: i64) {
    let days = v.div_euclid(NS_PER_DAY);
    let mut rem = v.rem_euclid(NS_PER_DAY);
    push_i64_dec(out, days);
    out.extend_from_slice(b" days");
    out.extend_from_slice(if days < 0 { b" +" } else { b" " });
    let h = rem / 3_600_000_000_000;
    rem -= h * 3_600_000_000_000;
    let mi = rem / 60_000_000_000;
    rem -= mi * 60_000_000_000;
    let sec = rem / 1_000_000_000;
    let sub = rem % 1_000_000_000;
    push_u64_padded(out, h as u64, 2);
    out.push(b':');
    push_u64_padded(out, mi as u64, 2);
    out.push(b':');
    push_u64_padded(out, sec as u64, 2);
    let ms = sub / 1_000_000;
    let us = (sub % 1_000_000) / 1_000;
    let nss = sub % 1_000;
    if ms != 0 || us != 0 || nss != 0 {
        out.push(b'.');
        push_u64_padded(out, ms as u64, 3);
        push_u64_padded(out, us as u64, 3);
        if nss != 0 {
            push_u64_padded(out, nss as u64, 3);
        }
    }
}

fn fix_exp_notation(s: &str) -> Vec<u8> {
    if let Some(pos) = s.find('e') {
        let (m, e) = s.split_at(pos);
        let exp: i32 = e[1..].parse().unwrap_or(0);
        let mut o = m.as_bytes().to_vec();
        o.push(b'e');
        o.push(if exp >= 0 { b'+' } else { b'-' });
        let ae = exp.unsigned_abs();
        if ae < 10 {
            o.push(b'0');
        }
        o.extend_from_slice(ae.to_string().as_bytes());
        o
    } else {
        s.as_bytes().to_vec()
    }
}

fn fmt_fixed(v: f64, digits: usize, leading_space: bool, eng: bool) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(digits + 24);
    if leading_space && !v.is_sign_negative() {
        out.push(b' ');
    }
    if eng {
        out.extend_from_slice(&fix_exp_notation(&format!("{:.*e}", digits, v)));
    } else {
        out.extend_from_slice(format!("{:.*}", digits, v).as_bytes());
    }
    out
}

fn html_is_number_with_decimal(s: &[u8], dec: &[u8]) -> bool {
    let mut i = 0usize;
    while i < s.len() && matches!(s[i], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
        i += 1;
    }
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        i += 1;
    }
    let dstart = i;
    while i < s.len() && s[i].is_ascii_digit() {
        i += 1;
    }
    if i == dstart || i + dec.len() > s.len() || &s[i..i + dec.len()] != dec {
        return false;
    }
    i += dec.len();
    while i < s.len() && s[i].is_ascii_digit() {
        i += 1;
    }
    i == s.len()
}

fn html_trim_zeros(strings: &mut [Vec<u8>], dec: &[u8]) {
    loop {
        let mut any = false;
        let mut all_zero = true;
        for s in strings.iter() {
            if html_is_number_with_decimal(s, dec) {
                any = true;
                if s.last() != Some(&b'0') {
                    all_zero = false;
                    break;
                }
            }
        }
        if !(any && all_zero) {
            break;
        }
        for s in strings.iter_mut() {
            if html_is_number_with_decimal(s, dec) {
                s.pop();
            }
        }
    }
    for s in strings.iter_mut() {
        if html_is_number_with_decimal(s, dec) && s.ends_with(dec) {
            s.push(b'0');
        }
    }
}

#[derive(Clone, Default)]
struct PctSpec {
    pre: Vec<u8>,
    post: Vec<u8>,
    minus: bool,
    plus: bool,
    space: bool,
    zero: bool,
    alt: bool,
    width: Option<usize>,
    prec: Option<usize>,
    conv: u8,
}

fn parse_pct_format(pat: &str) -> Result<PctSpec, String> {
    let b = pat.as_bytes();
    let mut spec = PctSpec::default();
    let mut i = 0usize;
    let mut seen = false;
    while i < b.len() {
        if b[i] != b'%' {
            if seen {
                spec.post.push(b[i]);
            } else {
                spec.pre.push(b[i]);
            }
            i += 1;
            continue;
        }
        if i + 1 >= b.len() {
            return Err("incomplete % format".to_string());
        }
        if b[i + 1] == b'%' {
            if seen {
                spec.post.push(b'%');
            } else {
                spec.pre.push(b'%');
            }
            i += 2;
            continue;
        }
        if seen {
            return Err("multiple conversions".to_string());
        }
        seen = true;
        i += 1;
        while i < b.len() && matches!(b[i], b'-' | b'+' | b' ' | b'0' | b'#') {
            match b[i] {
                b'-' => spec.minus = true,
                b'+' => spec.plus = true,
                b' ' => spec.space = true,
                b'0' => spec.zero = true,
                _ => spec.alt = true,
            }
            i += 1;
        }
        let mut width: Option<usize> = None;
        while i < b.len() && b[i].is_ascii_digit() {
            width = Some(width.unwrap_or(0) * 10 + (b[i] - b'0') as usize);
            i += 1;
        }
        spec.width = width;
        if i < b.len() && b[i] == b'.' {
            i += 1;
            let mut prec = 0usize;
            while i < b.len() && b[i].is_ascii_digit() {
                prec = prec * 10 + (b[i] - b'0') as usize;
                i += 1;
            }
            spec.prec = Some(prec);
        }
        while i < b.len() && matches!(b[i], b'h' | b'l' | b'L') {
            i += 1;
        }
        if i >= b.len() {
            return Err("incomplete % format".to_string());
        }
        spec.conv = b[i];
        if !matches!(spec.conv, b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'd' | b'i' | b'u' | b's') {
            return Err("unsupported conversion".to_string());
        }
        i += 1;
    }
    if !seen {
        return Err("no conversion".to_string());
    }
    Ok(spec)
}

fn format_g_magnitude(abs: f64, prec_sig: usize, alt: bool) -> Vec<u8> {
    let s = format!("{:.*e}", prec_sig - 1, abs);
    let Some((mant, exp_part)) = s.split_once('e') else {
        return s.into_bytes();
    };
    let exp: i32 = exp_part.parse().unwrap_or(0);
    let digits: Vec<u8> = mant.bytes().filter(|c| *c != b'.').collect();
    let mut out: Vec<u8> = Vec::new();
    if (-4..prec_sig as i32).contains(&exp) {
        let (int_part, mut frac_part): (Vec<u8>, Vec<u8>) = if exp < 0 {
            let mut frac = vec![b'0'; (-exp - 1) as usize];
            frac.extend_from_slice(&digits);
            (vec![b'0'], frac)
        } else if (exp + 1) as usize >= digits.len() {
            let point = (exp + 1) as usize;
            let mut v = digits.clone();
            v.resize(point, b'0');
            (v, Vec::new())
        } else {
            let point = (exp + 1) as usize;
            (digits[..point].to_vec(), digits[point..].to_vec())
        };
        if !alt {
            while frac_part.last() == Some(&b'0') {
                frac_part.pop();
            }
        }
        out.extend_from_slice(&int_part);
        if !frac_part.is_empty() || alt {
            out.push(b'.');
            out.extend_from_slice(&frac_part);
        }
    } else {
        out.push(digits[0]);
        let mut rest: Vec<u8> = digits[1..].to_vec();
        if !alt {
            while rest.last() == Some(&b'0') {
                rest.pop();
            }
        }
        if !rest.is_empty() || alt {
            out.push(b'.');
            out.extend_from_slice(&rest);
        }
        out.push(b'e');
        out.push(if exp >= 0 { b'+' } else { b'-' });
        let ae = exp.unsigned_abs();
        if ae < 10 {
            out.push(b'0');
        }
        out.extend_from_slice(ae.to_string().as_bytes());
    }
    out
}

fn pct_core(spec: &PctSpec, v: f64) -> Result<(Option<u8>, Vec<u8>, bool), String> {
    // Returns (sign byte, magnitude, is_finite).
    let upper = matches!(spec.conv, b'F' | b'E' | b'G');
    let neg = v.is_sign_negative();
    let sign = if neg {
        Some(b'-')
    } else if spec.plus {
        Some(b'+')
    } else if spec.space {
        Some(b' ')
    } else {
        None
    };
    match spec.conv {
        b'f' | b'F' | b'e' | b'E' | b'g' | b'G' => {
            let abs = v.abs();
            if abs.is_nan() {
                return Ok((None, if upper { b"NAN".to_vec() } else { b"nan".to_vec() }, false));
            }
            if abs.is_infinite() {
                let mag = if upper { b"INF".to_vec() } else { b"inf".to_vec() };
                return Ok((neg.then_some(b'-').or(if spec.plus { Some(b'+') } else if spec.space { Some(b' ') } else { None }), mag, false));
            }
            let prec = spec.prec.unwrap_or(6);
            let mut mag: Vec<u8> = match spec.conv {
                b'f' | b'F' => format!("{:.*}", prec, abs).into_bytes(),
                b'e' | b'E' => fix_exp_notation(&format!("{:.*e}", prec, abs)),
                _ => {
                    let ps = if prec == 0 { 1 } else { prec };
                    format_g_magnitude(abs, ps, spec.alt)
                }
            };
            if upper {
                for c in mag.iter_mut() {
                    c.make_ascii_uppercase();
                }
            }
            if spec.alt && !matches!(spec.conv, b'g' | b'G') {
                // %#f / %#e keep a decimal point even at precision 0.
                if let Some(epos) = mag.iter().position(|&c| c == b'e' || c == b'E') {
                    if !mag[..epos].contains(&b'.') {
                        mag.insert(epos, b'.');
                    }
                } else if prec == 0 && !mag.contains(&b'.') {
                    mag.push(b'.');
                }
            }
            Ok((sign, mag, true))
        }
        b'd' | b'i' | b'u' => {
            if !v.is_finite() || v.abs() >= 1e38 {
                return Err("int conversion out of range".to_string());
            }
            let iv = v.trunc() as i128;
            let mut mag = iv.unsigned_abs().to_string().into_bytes();
            if let Some(p) = spec.prec {
                if iv == 0 && p == 0 {
                    mag = Vec::new();
                } else if mag.len() < p {
                    let mut padded = vec![b'0'; p - mag.len()];
                    padded.extend_from_slice(&mag);
                    mag = padded;
                }
            }
            Ok((sign, mag, true))
        }
        _ => {
            // %s: Python str(float) shortest repr.
            let mut body: Vec<u8> = Vec::new();
            if v.is_nan() {
                body.extend_from_slice(b"nan");
            } else {
                write_py_float(&mut body, v);
            }
            if let Some(p) = spec.prec {
                body.truncate(p);
            }
            Ok((None, body, v.is_finite()))
        }
    }
}

fn apply_pct_format(spec: &PctSpec, v: f64, dec: &[u8]) -> Result<Vec<u8>, String> {
    let (sign, mag, finite) = pct_core(spec, v)?;
    let mut core: Vec<u8> = Vec::with_capacity(mag.len() + 24);
    if let Some(sg) = sign {
        core.push(sg);
    }
    core.extend_from_slice(&mag);
    if let Some(w) = spec.width {
        if core.len() < w {
            let pad = w - core.len();
            if spec.minus {
                core.resize(w, b' ');
            } else if spec.zero && finite && !matches!(spec.conv, b's') && !(matches!(spec.conv, b'd' | b'i' | b'u') && spec.prec.is_some()) {
                let at = if core.first().map(|c| matches!(c, b'-' | b'+' | b' ')).unwrap_or(false) { 1 } else { 0 };
                let zeros = vec![b'0'; pad];
                core.splice(at..at, zeros);
            } else {
                let spaces = vec![b' '; pad];
                core.splice(0..0, spaces);
            }
        }
    }
    let mut out: Vec<u8> = Vec::with_capacity(spec.pre.len() + core.len() + spec.post.len());
    out.extend_from_slice(&spec.pre);
    out.extend_from_slice(&core);
    out.extend_from_slice(&spec.post);
    if dec != b"." {
        if let Some(pos) = out.iter().position(|&c| c == b'.') {
            let tail: Vec<u8> = out[pos + 1..].to_vec();
            out.truncate(pos);
            out.extend_from_slice(dec);
            out.extend_from_slice(&tail);
        }
    }
    Ok(out)
}

fn html_trim_py_ws(s: &[u8]) -> &[u8] {
    if let Ok(text) = std::str::from_utf8(s) {
        let trimmed = text.trim_matches(|c: char| {
            c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
        });
        return trimmed.as_bytes();
    }
    let mut a = 0usize;
    let mut b = s.len();
    while a < b && matches!(s[a], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
        a += 1;
    }
    while b > a && matches!(s[b - 1], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
        b -= 1;
    }
    &s[a..b]
}

fn html_escape_tabs(out: &mut Vec<u8>, cell: &[u8]) {
    for &c in cell {
        match c {
            b'\t' => out.extend_from_slice(b"\\t"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\n' => out.extend_from_slice(b"\\n"),
            _ => out.push(c),
        }
    }
}

enum HtmlCol<'a> {
    Float(ColSlice<'a>),
    ArrowFloat(ColSlice<'a>, Option<&'a [u8]>, usize),
    Int(ColSlice<'a>),
    ArrowInt(ColSlice<'a>, Option<&'a [u8]>, usize),
    Bool(ColSlice<'a>, Option<&'a [u8]>, usize),
    Str(&'a [KeyInfo]),
    Boxed(ColSlice<'a>),
    DateTime(ColSlice<'a>),
    Timedelta(ColSlice<'a>),
    ArrowTs(ColSlice<'a>, Option<&'a [u8]>, usize),
    ArrowTd(ColSlice<'a>, Option<&'a [u8]>, usize),
    ArrowDate(ColSlice<'a>, Option<&'a [u8]>, usize),
    Range(i64, i64),
    LevelCodes(ColSlice<'a>, usize, usize),
    TzDateTime(ColSlice<'a>, ColSlice<'a>, Option<&'a [u8]>, usize),
}

fn html_is_null(val: Option<&[u8]>, voff: usize, i: usize) -> bool {
    match val {
        Some(v) => (v[(voff + i) / 8] >> ((voff + i) % 8)) & 1 == 0,
        None => false,
    }
}

fn html_col_i64(col: &ColSlice<'_>, i: usize) -> i64 {
    match col {
        ColSlice::I64(v) => v[i],
        _ => col.get_f64(i) as i64,
    }
}

fn html_write_int(out: &mut Vec<u8>, col: &ColSlice<'_>, i: usize) {
    match col {
        ColSlice::U64(v) => push_u64_dec(out, v[i]),
        ColSlice::I64(v) => push_i64_dec(out, v[i]),
        ColSlice::U32(v) => push_u64_dec(out, v[i] as u64),
        ColSlice::I32(v) => push_i64_dec(out, v[i] as i64),
        ColSlice::U16(v) => push_u64_dec(out, v[i] as u64),
        ColSlice::I16(v) => push_i64_dec(out, v[i] as i64),
        ColSlice::U8(v) => push_u64_dec(out, v[i] as u64),
        ColSlice::I8(v) => push_i64_dec(out, v[i] as i64),
        ColSlice::F32(v) => push_i64_dec(out, v[i] as i64),
        ColSlice::F64(v) => push_i64_dec(out, v[i] as i64),
    }
}

struct HtmlFloatParams<'a> {
    digits: usize,
    leading_space: bool,
    dec: &'a str,
    pct: Option<&'a PctSpec>,
    chop_on: bool,
    chop: f64,
}

fn html_float_columns(
    col: &ColSlice<'_>,
    row_sel: &[i64],
    na_rep: &[u8],
    params: &HtmlFloatParams<'_>,
) -> Result<(Vec<u8>, Vec<i64>), String> {
    let chop_wrap = |v: f64, eng: bool, out: &mut Vec<u8>| {
        let vv = if params.chop_on && (v.abs() <= params.chop || v.is_nan()) { 0.0 } else { v };
        out.extend_from_slice(&fmt_fixed(vv, params.digits, params.leading_space, eng));
    };
    if let Some(spec) = params.pct {
        let mut blob: Vec<u8> = Vec::new();
        let mut offs: Vec<i64> = Vec::with_capacity(row_sel.len() + 1);
        offs.push(0);
        for &r in row_sel {
            let v = col.get_f64(r as usize);
            if v.is_nan() {
                blob.extend_from_slice(na_rep);
            } else {
                blob.extend_from_slice(&apply_pct_format(spec, v, params.dec.as_bytes())?);
            }
            offs.push(blob.len() as i64);
        }
        return Ok((blob, offs));
    }
    let dec_replace = |s: &mut Vec<u8>| {
        if params.dec != "." {
            if let Some(pos) = s.iter().position(|&c| c == b'.') {
                let tail: Vec<u8> = s[pos + 1..].to_vec();
                s.truncate(pos);
                s.extend_from_slice(params.dec.as_bytes());
                s.extend_from_slice(&tail);
            }
        }
    };
    let mut strs: Vec<Vec<u8>> = Vec::with_capacity(row_sel.len());
    for &r in row_sel {
        let v = col.get_f64(r as usize);
        if v.is_nan() {
            strs.push(na_rep.to_vec());
        } else {
            let mut s: Vec<u8> = Vec::new();
            chop_wrap(v, false, &mut s);
            dec_replace(&mut s);
            strs.push(s);
        }
    }
    let dec_b = params.dec.as_bytes();
    html_trim_zeros(&mut strs, dec_b);
    let too_long = strs.iter().map(|s| s.len()).max().map(|m| m > params.digits + 6).unwrap_or(false);
    let mut has_large = false;
    let mut has_small = false;
    let small_thr = 10f64.powi(-(params.digits as i32));
    for &r in row_sel {
        let a = col.get_f64(r as usize).abs();
        if a > 1e6 {
            has_large = true;
        }
        if a > 0.0 && a < small_thr {
            has_small = true;
        }
    }
    if has_small || (too_long && has_large) {
        for (idx, &r) in row_sel.iter().enumerate() {
            let v = col.get_f64(r as usize);
            if v.is_nan() {
                strs[idx] = na_rep.to_vec();
            } else {
                let mut s: Vec<u8> = Vec::new();
                chop_wrap(v, true, &mut s);
                dec_replace(&mut s);
                strs[idx] = s;
            }
        }
        html_trim_zeros(&mut strs, dec_b);
    }
    let mut blob: Vec<u8> = Vec::new();
    let mut offs: Vec<i64> = Vec::with_capacity(row_sel.len() + 1);
    offs.push(0);
    for s in &strs {
        blob.extend_from_slice(s);
        offs.push(blob.len() as i64);
    }
    Ok((blob, offs))
}

fn html_format_one(
    col: &HtmlCol<'_>,
    row_sel: &[i64],
    na_rep: &[u8],
    fp: &HtmlFloatParams<'_>,
    box_tokens: &[String],
) -> Result<(Vec<u8>, Vec<i64>), String> {
    let mut blob: Vec<u8> = Vec::new();
    let mut offs: Vec<i64> = Vec::with_capacity(row_sel.len() + 1);
    offs.push(0);
    match col {
        HtmlCol::Float(c) => return html_float_columns(c, row_sel, na_rep, fp),
        HtmlCol::ArrowFloat(c, val, voff) => {
            for &r in row_sel {
                let i = r as usize;
                let v = c.get_f64(i);
                if html_is_null(*val, *voff, i) || v.is_nan() {
                    blob.extend_from_slice(b"<NA>");
                } else {
                    let s = fmt_fixed(v, fp.digits, false, false);
                    let mut end = s.len();
                    while end > 0 && s[end - 1] == b'0' {
                        end -= 1;
                    }
                    blob.extend_from_slice(&s[..end]);
                    if s[..end].ends_with(b".") {
                        blob.push(b'0');
                    }
                }
                offs.push(blob.len() as i64);
            }
        }
        HtmlCol::Int(c) => {
            for &r in row_sel {
                html_write_int(&mut blob, c, r as usize);
                offs.push(blob.len() as i64);
            }
        }
        HtmlCol::ArrowInt(c, val, voff) => {
            for &r in row_sel {
                let i = r as usize;
                if html_is_null(*val, *voff, i) {
                    blob.extend_from_slice(b"<NA>");
                } else {
                    html_write_int(&mut blob, c, i);
                }
                offs.push(blob.len() as i64);
            }
        }
        HtmlCol::Bool(c, val, voff) => {
            for &r in row_sel {
                let i = r as usize;
                if html_is_null(*val, *voff, i) {
                    blob.extend_from_slice(b"<NA>");
                } else {
                    blob.extend_from_slice(if c.get_f64(i) != 0.0 { b"True" } else { b"False" });
                }
                offs.push(blob.len() as i64);
            }
        }
        HtmlCol::Str(infos) => {
            for &r in row_sel {
                let info = &infos[r as usize];
                if info.null {
                    blob.extend_from_slice(b"<NA>");
                } else {
                    html_escape_tabs(&mut blob, info.bytes());
                }
                offs.push(blob.len() as i64);
            }
        }
        HtmlCol::Boxed(c) => {
            for &r in row_sel {
                let code = html_col_i64(c, r as usize);
                if code < 0 || code as usize >= box_tokens.len() {
                    return Err("boxed code out of range".to_string());
                }
                blob.extend_from_slice(box_tokens[code as usize].as_bytes());
                offs.push(blob.len() as i64);
            }
        }
        HtmlCol::DateTime(c) => {
            let mut dates_only = true;
            let mut frac = 0usize;
            for &r in row_sel {
                let v = html_col_i64(c, r as usize);
                if v != i64::MIN {
                    if v.rem_euclid(NS_PER_DAY) != 0 {
                        dates_only = false;
                    }
                    frac = frac.max(dt_frac_digits(v));
                }
            }
            for &r in row_sel {
                let v = html_col_i64(c, r as usize);
                if v == i64::MIN {
                    blob.extend_from_slice(b"NaT");
                } else if dates_only {
                    write_date_days(&mut blob, v.div_euclid(NS_PER_DAY), false);
                } else {
                    write_datetime_ns(&mut blob, v, frac);
                }
                offs.push(blob.len() as i64);
            }
        }
        HtmlCol::Timedelta(c) => {
            let mut even_days = true;
            for &r in row_sel {
                let v = html_col_i64(c, r as usize);
                if v != i64::MIN && v.rem_euclid(NS_PER_DAY) != 0 {
                    even_days = false;
                    break;
                }
            }
            for &r in row_sel {
                let v = html_col_i64(c, r as usize);
                if v == i64::MIN {
                    blob.extend_from_slice(b"NaT");
                } else if even_days {
                    push_i64_dec(&mut blob, v.div_euclid(NS_PER_DAY));
                    blob.extend_from_slice(b" days");
                } else {
                    write_timedelta_long(&mut blob, v);
                }
                offs.push(blob.len() as i64);
            }
        }
        HtmlCol::ArrowTs(c, val, voff) => {
            for &r in row_sel {
                let i = r as usize;
                if html_is_null(*val, *voff, i) {
                    blob.extend_from_slice(b"<NA>");
                } else {
                    let v = html_col_i64(c, i);
                    write_datetime_ns(&mut blob, v, dt_frac_digits(v));
                }
                offs.push(blob.len() as i64);
            }
        }
        HtmlCol::ArrowTd(c, val, voff) => {
            for &r in row_sel {
                let i = r as usize;
                if html_is_null(*val, *voff, i) {
                    blob.extend_from_slice(b"<NA>");
                } else {
                    write_timedelta_long(&mut blob, html_col_i64(c, i));
                }
                offs.push(blob.len() as i64);
            }
        }
        HtmlCol::ArrowDate(c, val, voff) => {
            for &r in row_sel {
                let i = r as usize;
                if html_is_null(*val, *voff, i) {
                    blob.extend_from_slice(b"<NA>");
                } else {
                    write_date_days(&mut blob, html_col_i64(c, i), true);
                }
                offs.push(blob.len() as i64);
            }
        }
        HtmlCol::LevelCodes(_, _, _) => {
            return Err("level codes resolved separately".to_string())
        }
        HtmlCol::TzDateTime(wall, offs_col, val, voff) => {
            for &r in row_sel {
                let i = r as usize;
                if html_is_null(*val, *voff, i) {
                    blob.extend_from_slice(b"<NA>");
                } else {
                    let v = html_col_i64(wall, i);
                    if v == i64::MIN {
                        blob.extend_from_slice(b"NaT");
                    } else {
                        write_datetime_ns(&mut blob, v, dt_frac_digits(v));
                        let off = html_col_i64(offs_col, i);
                        blob.push(if off < 0 { b'-' } else { b'+' });
                        let mins = off.unsigned_abs() / 60;
                        push_u64_padded(&mut blob, mins / 60, 2);
                        blob.push(b':');
                        push_u64_padded(&mut blob, mins % 60, 2);
                    }
                }
                offs.push(blob.len() as i64);
            }
        }
        HtmlCol::Range(start, step) => {
            for &r in row_sel {
                let v = *start as i128 + *step as i128 * r as i128;
                blob.extend_from_slice(v.to_string().as_bytes());
                offs.push(blob.len() as i64);
            }
        }
    }
    Ok((blob, offs))
}

fn html_val_slice<'x>(
    val_bufs: &'x [Option<PyBuffer<u8>>],
    num_i: usize,
    voffs: &[i64],
) -> (Option<&'x [u8]>, usize) {
    match &val_bufs[num_i] {
        Some(b) => {
            let s: &'x [u8] =
                unsafe { std::slice::from_raw_parts(b.buf_ptr() as *const u8, b.shape()[0]) };
            (Some(s), voffs[num_i].max(0) as usize)
        }
        None => (None, 0),
    }
}

fn html_is_url(cell: &[u8]) -> bool {
    const VALID: &[&str] = &[
        "file", "ftp", "git", "git+ssh", "gopher", "hdl", "http", "https", "imap",
        "mms", "nfs", "nntp", "prospero", "rsync", "rtsp", "rtspu", "sftp", "shttp",
        "sip", "sips", "snews", "svn", "svn+ssh", "tel", "telnet", "wais", "ws",
        "wss",
    ];
    if cell.is_empty() || !cell[0].is_ascii_alphabetic() {
        return false;
    }
    let mut scheme: Vec<u8> = Vec::new();
    for &c in cell {
        match c {
            b'\t' | b'\r' | b'\n' => continue,
            b':' => {
                let s = std::str::from_utf8(&scheme).unwrap_or("");
                let lower = s.to_ascii_lowercase();
                return VALID.contains(&lower.as_str());
            }
            b'/' | b'?' | b'#' => return false,
            c if c.is_ascii_alphanumeric() || c == b'+' || c == b'-' || c == b'.' => {
                scheme.push(c)
            }
            _ => return false,
        }
    }
    false
}
fn html_write_cell_body(out: &mut Vec<u8>, content: &[u8], escape: bool, render_links: bool) {
    let cell = html_trim_py_ws(content);
    let is_link = render_links && html_is_url(cell);
    if is_link {
        out.extend_from_slice(b"<a href=\"");
        out.extend_from_slice(cell);
        out.extend_from_slice(b"\" target=\"_blank\">");
    }
    if escape {
        for &c in cell {
            match c {
                b'&' => out.extend_from_slice(b"&amp;"),
                b'<' => out.extend_from_slice(b"&lt;"),
                b'>' => out.extend_from_slice(b"&gt;"),
                _ => out.push(c),
            }
        }
    } else {
        out.extend_from_slice(cell);
    }
    if is_link {
        out.extend_from_slice(b"</a>");
    }
}
fn html_write_cell(
    out: &mut Vec<u8>,
    content: &[u8],
    th: bool,
    style: Option<&str>,
    header: bool,
    escape: bool,
    render_links: bool,
) {
    out.extend_from_slice(b"      ");
    if th && header {
        if let Some(st) = style {
            out.extend_from_slice(b"<th style=\"min-width: ");
            out.extend_from_slice(st.as_bytes());
            out.extend_from_slice(b";\">");
        } else {
            out.extend_from_slice(b"<th>");
        }
    } else if th {
        out.extend_from_slice(b"<th>");
    } else {
        out.extend_from_slice(b"<td>");
    }
    html_write_cell_body(out, content, escape, render_links);
    out.extend_from_slice(if th { b"</th>\n" } else { b"</td>\n" });
}

/// Format a pandas-style HTML table (see module comment above).
/// Column kinds: 0=float np, 1=float Arrow, 2=int np, 3=int Arrow,
/// 4=bool np, 5=bool Arrow, 6=string Arrow, 7=boxed codes,
/// 8=datetime np ns, 9=timedelta np ns, 10=timestamp Arrow,
/// 11=duration Arrow, 12=date Arrow days, 13=range.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn format_html<'py>(
    py: Python<'py>,
    has_border: bool,
    border_text: String,
    classes: String,
    has_table_id: bool,
    table_id: String,
    has_justify: bool,
    justify: String,
    header: bool,
    show_row_names: bool,
    show_col_names: bool,
    has_index: bool,
    bold_rows: bool,
    escape: bool,
    show_dims: bool,
    dims_rows: i64,
    dims_cols: i64,
    col_labels: Vec<String>,
    col_styles: Vec<Option<String>>,
    first_hdr_text: String,
    has_first_style: bool,
    first_style: String,
    has_ellipsis_style: bool,
    ellipsis_style: String,
    names_row: Vec<String>,
    has_names_first_style: bool,
    names_first_style: String,
    has_names_rest_style: bool,
    names_rest_style: String,
    row_sel: Vec<i64>,
    sep_pos: i64,
    col_sel: Vec<i64>,
    digits: i64,
    decimal: String,
    has_float_fmt: bool,
    float_fmt: String,
    idx_decimal: String,
    has_idx_float_fmt: bool,
    idx_float_fmt: String,
    chop_on: bool,
    chop: f64,
    leading_space: bool,
    col_kinds: Vec<i64>,
    col_na_reps: Vec<String>,
    num_arrays: Vec<Bound<'py, PyAny>>,
    num_validity: Vec<Bound<'py, PyAny>>,
    num_has_val: Vec<bool>,
    num_voffs: Vec<i64>,
    str_offs: Vec<Bound<'py, PyAny>>,
    str_datas: Vec<Bound<'py, PyAny>>,
    str_vals: Vec<Bound<'py, PyAny>>,
    str_has: Vec<bool>,
    str_voffs: Vec<i64>,
    box_tokens: Vec<String>,
    col_aux_a: Vec<i64>,
    col_aux_b: Vec<i64>,
    idx_spec_pos: i64,
    nrows_total: i64,
    index_levels: i64,
    idx_sparsify: bool,
    idx_spec_positions: Vec<i64>,
    num_lens: Vec<i64>,
    str_lens: Vec<i64>,
    target_lens: Vec<i64>,
    hdr_prefix_blanks: i64,
    has_prefix_style: bool,
    prefix_style: String,
    mi_col_rows: Vec<Vec<(String, i64, String)>>,
    mi_ins_row: i64,
    names_styles: Vec<String>,
    names_styles_has: Vec<bool>,
    notebook: bool,
    render_links: bool,
    nb_mi_cols: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let bad = |m: &str| PyValueError::new_err(format!("format_html: {m}"));
    if !(0..=15).contains(&digits) || nrows_total < 0 {
        return Err(bad("bad args"));
    }
    let nspec = col_kinds.len();
    if col_na_reps.len() != nspec || col_aux_a.len() != nspec || col_aux_b.len() != nspec || target_lens.len() != nspec || num_lens.len() != num_arrays.len() || str_lens.len() != str_offs.len() {
        return Err(bad("bad spec lengths"));
    }
    if col_labels.is_empty() && nspec == 0 {
        // zero-column frames still carry an index spec; labels may be empty.
    }
    let pct: Option<PctSpec> = if has_float_fmt {
        Some(parse_pct_format(&float_fmt).map_err(|e| bad(&e))?)
    } else {
        None
    };
    let idx_pct: Option<PctSpec> = if has_idx_float_fmt {
        Some(parse_pct_format(&idx_float_fmt).map_err(|e| bad(&e))?)
    } else {
        None
    };
    let fp = HtmlFloatParams {
        digits: digits as usize,
        leading_space,
        dec: &decimal,
        pct: pct.as_ref(),
        chop_on,
        chop,
    };
    let fp_idx = HtmlFloatParams {
        digits: digits as usize,
        leading_space: false,
        dec: &idx_decimal,
        pct: idx_pct.as_ref(),
        chop_on,
        chop,
    };
    let nbufs: Vec<ColBuf> = num_arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let ncols_slices: Vec<ColSlice<'_>> = nbufs.iter().map(col_slice).collect();
    if ncols_slices.iter().enumerate().any(|(i, c)| c.len() != num_lens[i].max(0) as usize) {
        return Err(bad("numeric length mismatch"));
    }
    let mut val_bufs: Vec<Option<PyBuffer<u8>>> = Vec::with_capacity(num_validity.len());
    for i in 0..num_validity.len() {
        if num_has_val.get(i).copied().unwrap_or(false) {
            let b = PyBuffer::<u8>::get_bound(&num_validity[i]).map_err(|_| bad("bad validity"))?;
            val_bufs.push(Some(b));
        } else {
            val_bufs.push(None);
        }
    }
    let mut sbufs: Vec<(PyBuffer<i32>, PyBuffer<u8>, Option<PyBuffer<u8>>)> = Vec::new();
    for i in 0..str_offs.len() {
        let off = PyBuffer::<i32>::get_bound(&str_offs[i]).map_err(|_| bad("bad string offsets"))?;
        let data = PyBuffer::<u8>::get_bound(&str_datas[i]).map_err(|_| bad("bad string data"))?;
        let val = if str_has[i] {
            Some(PyBuffer::<u8>::get_bound(&str_vals[i]).map_err(|_| bad("bad string validity"))?)
        } else {
            None
        };
        sbufs.push((off, data, val));
    }
    let str_infos: Vec<Vec<KeyInfo>> = sbufs
        .iter()
        .zip(str_voffs.iter())
        .map(|((o, d, v), &vo)| arrow_infos(o, d, v.as_ref(), vo.max(0) as usize))
        .collect();
    if str_infos.iter().enumerate().any(|(i, c)| c.len() != str_lens[i].max(0) as usize) {
        return Err(bad("string length mismatch"));
    }
    let _keep = (&nbufs, &val_bufs, &sbufs);
    // Build per-column specs in parallel-format order.
    let mut specs: Vec<HtmlCol<'_>> = Vec::with_capacity(nspec);
    {
        let mut num_i = 0usize;
        let mut str_i = 0usize;
        for (ci, &kind) in col_kinds.iter().enumerate() {
            match kind {
                0 => {
                    specs.push(HtmlCol::Float(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                1 => {
                    let (v, vo) = html_val_slice(&val_bufs, num_i, &num_voffs);
                    specs.push(HtmlCol::ArrowFloat(ncols_slices[num_i].clone(), v, vo));
                    num_i += 1;
                }
                2 => {
                    specs.push(HtmlCol::Int(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                3 => {
                    let (v, vo) = html_val_slice(&val_bufs, num_i, &num_voffs);
                    specs.push(HtmlCol::ArrowInt(ncols_slices[num_i].clone(), v, vo));
                    num_i += 1;
                }
                4 => {
                    specs.push(HtmlCol::Bool(ncols_slices[num_i].clone(), None, 0));
                    num_i += 1;
                }
                5 => {
                    let (v, vo) = html_val_slice(&val_bufs, num_i, &num_voffs);
                    specs.push(HtmlCol::Bool(ncols_slices[num_i].clone(), v, vo));
                    num_i += 1;
                }
                6 => {
                    specs.push(HtmlCol::Str(&str_infos[str_i]));
                    str_i += 1;
                }
                7 => {
                    specs.push(HtmlCol::Boxed(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                8 => {
                    specs.push(HtmlCol::DateTime(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                9 => {
                    specs.push(HtmlCol::Timedelta(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                10 => {
                    let (v, vo) = html_val_slice(&val_bufs, num_i, &num_voffs);
                    specs.push(HtmlCol::ArrowTs(ncols_slices[num_i].clone(), v, vo));
                    num_i += 1;
                }
                11 => {
                    let (v, vo) = html_val_slice(&val_bufs, num_i, &num_voffs);
                    specs.push(HtmlCol::ArrowTd(ncols_slices[num_i].clone(), v, vo));
                    num_i += 1;
                }
                12 => {
                    let (v, vo) = html_val_slice(&val_bufs, num_i, &num_voffs);
                    specs.push(HtmlCol::ArrowDate(ncols_slices[num_i].clone(), v, vo));
                    num_i += 1;
                }
                13 => {
                    specs.push(HtmlCol::Range(col_aux_a[ci], col_aux_b[ci]));
                }
                14 => {
                    specs.push(HtmlCol::LevelCodes(
                        ncols_slices[num_i].clone(),
                        col_aux_a[ci].max(0) as usize,
                        col_aux_b[ci].max(0) as usize,
                    ));
                    num_i += 1;
                }
                15 => {
                    let (v, vo) = html_val_slice(&val_bufs, num_i, &num_voffs);
                    specs.push(HtmlCol::TzDateTime(
                        ncols_slices[num_i].clone(),
                        ncols_slices[num_i + 1].clone(),
                        v,
                        vo,
                    ));
                    num_i += 2;
                }
                _ => return Err(bad("bad column kind")),
            }
        }
        if num_i != ncols_slices.len() || str_i != str_infos.len() {
            return Err(bad("buffer count mismatch"));
        }
    }
    let row_sel_ref: &[i64] = &row_sel;
    let mut formatted: Vec<(Vec<u8>, Vec<i64>)> = get_pool().install(|| {
        specs
            .par_iter()
            .enumerate()
            .map(|(ci, spec)| {
                let fp_use = if has_index && idx_spec_pos >= 0 && ci as i64 >= idx_spec_pos {
                    &fp_idx
                } else {
                    &fp
                };
                if matches!(spec, HtmlCol::LevelCodes(_, _, _)) {
                    return Ok((Vec::new(), vec![0; row_sel_ref.len() + 1]));
                }
                if target_lens[ci] > 0 {
                    let full: Vec<i64> = (0..target_lens[ci]).collect();
                    html_format_one(spec, &full, col_na_reps[ci].as_bytes(), fp_use, &box_tokens)
                } else {
                    html_format_one(spec, row_sel_ref, col_na_reps[ci].as_bytes(), fp_use, &box_tokens)
                }
            })
            .collect::<Result<Vec<_>, String>>()
    })
    .map_err(|e| bad(&e))?;
    // Resolve MultiIndex level-code specs from their target blobs.
    for ci in 0..specs.len() {
        if let HtmlCol::LevelCodes(codes, target, na_tok) = &specs[ci] {
            let built: (Vec<u8>, Vec<i64>) = {
                let (tblob, toffs) = &formatted[*target];
                let mut blob: Vec<u8> = Vec::new();
                let mut offs: Vec<i64> = Vec::with_capacity(row_sel.len() + 1);
                offs.push(0);
                for &r in row_sel_ref {
                    let code = html_col_i64(codes, r as usize);
                    if code < 0 {
                        if *na_tok >= box_tokens.len() {
                            return Err(bad("level na token out of range"));
                        }
                        blob.extend_from_slice(box_tokens[*na_tok].as_bytes());
                    } else {
                        let c = code as usize;
                        if c + 1 >= toffs.len() {
                            return Err(bad("level code out of range"));
                        }
                        blob.extend_from_slice(&tblob[toffs[c] as usize..toffs[c + 1] as usize]);
                    }
                    offs.push(blob.len() as i64);
                }
                (blob, offs)
            };
            formatted[ci] = built;
        }
    }
    let row_levels: usize = if has_index {
        index_levels.max(0) as usize
    } else if show_col_names {
        1
    } else {
        0
    };
    let normal_len = row_levels + col_sel.len();
    let mut out: Vec<u8> = Vec::new();
    if notebook {
        out.extend_from_slice(b"<div>\n<style scoped>\n");
        let mut rules: Vec<(&str, &str, &str)> = vec![
            ("tbody tr th:only-of-type", "vertical-align", "middle"),
            ("tbody tr th", "vertical-align", "top"),
        ];
        if nb_mi_cols {
            rules.push(("thead tr th", "text-align", "left"));
            if show_row_names {
                rules.push(("thead tr:last-of-type th", "text-align", "right"));
            }
        } else {
            rules.push(("thead th", "text-align", "right"));
        }
        for (ri, (sel, prop, val)) in rules.iter().enumerate() {
            if ri > 0 {
                out.extend_from_slice(b"\n\n");
            }
            out.extend_from_slice(
                format!("    .dataframe {} {{\n        {}: {};\n    }}", sel, prop, val)
                    .as_bytes(),
            );
        }
        out.extend_from_slice(b"\n</style>\n");
    }    out.extend_from_slice(b"<table");
    if has_border {
        let bt = &border_text;
        out.extend_from_slice(b" border=\"");
        out.extend_from_slice(bt.as_bytes());
        out.push(b'"');
    }
    out.extend_from_slice(b" class=\"");
    out.extend_from_slice(classes.as_bytes());
    out.push(b'"');
    if has_table_id {
        let tid = &table_id;
        out.extend_from_slice(b" id=\"");
        out.extend_from_slice(tid.as_bytes());
        out.push(b'"');
    }
    out.extend_from_slice(b">\n");
    if header || show_row_names {
        out.extend_from_slice(b"  <thead>\n");
        if header && !mi_col_rows.is_empty() {
            for row in &mi_col_rows {
                out.extend_from_slice(b"    <tr>\n");
                for (text, colspan, style) in row {
                    let mut tags = String::new();
                    if *colspan > 1 {
                        tags.push_str(&format!("colspan=\"{}\" halign=\"left\"", colspan));
                    }
                    if !style.is_empty() {
                        tags.push_str(&format!("style=\"min-width: {};\"", style));
                    }
                    out.extend_from_slice(b"      <th");
                    if !tags.is_empty() {
                        out.push(b' ');
                        out.extend_from_slice(tags.as_bytes());
                    }
                    out.push(b'>');
                    html_write_cell_body(&mut out, text.as_bytes(), escape, render_links);
                    out.extend_from_slice(b"</th>\n");
                }
                out.extend_from_slice(b"    </tr>\n");
            }
        } else if header {
            out.extend_from_slice(b"    <tr");
            if has_justify {
                let j = &justify;
                out.extend_from_slice(b" style=\"text-align: ");
                out.extend_from_slice(j.as_bytes());
                out.extend_from_slice(b";\">");
            } else {
                out.push(b'>');
            }
            out.push(b'\n');
            for _ in 0..hdr_prefix_blanks.max(0) {
                html_write_cell(&mut out, b"", true, if has_prefix_style { Some(prefix_style.as_str()) } else { None }, true, escape, render_links);
            }
            if has_index || show_col_names {
                html_write_cell(&mut out, first_hdr_text.as_bytes(), true, if has_first_style { Some(first_style.as_str()) } else { None }, true, escape, render_links);
            }
            for &cs in &col_sel {
                if cs < 0 {
                    html_write_cell(&mut out, b"...", true, if has_ellipsis_style { Some(ellipsis_style.as_str()) } else { None }, true, escape, render_links);
                } else {
                    let c = cs as usize;
                    if c >= col_labels.len() {
                        return Err(bad("label index out of range"));
                    }
                    html_write_cell(&mut out, col_labels[c].as_bytes(), true, match col_styles.get(c) { Some(Some(s)) => Some(s.as_str()), _ => None }, true, escape, render_links);
                }
            }
            out.extend_from_slice(b"    </tr>\n");
        }
        if show_row_names {
            out.extend_from_slice(b"    <tr>\n");
            for (i, nm) in names_row.iter().enumerate() {
                let st = if i < names_styles.len()
                    && names_styles_has.get(i).copied().unwrap_or(false)
                {
                    Some(names_styles[i].as_str())
                } else if i == 0 {
                    if has_names_first_style { Some(names_first_style.as_str()) } else { None }
                } else {
                    None
                };
                html_write_cell(&mut out, nm.as_bytes(), true, st, true, escape, render_links);
            }
            for _ in 0..col_sel.len() {
                html_write_cell(&mut out, b"", true, if has_names_rest_style { Some(names_rest_style.as_str()) } else { None }, true, escape, render_links);
            }
            out.extend_from_slice(b"    </tr>\n");
        }
        out.extend_from_slice(b"  </thead>\n");
    }
    // MultiIndex sparsify records per level: (written, span) per
    // rendered row, replicating sparsify_labels + get_level_lengths
    // over formatted token bytes.
    let mi_sparse: Vec<(Vec<bool>, Vec<i64>)> =
        if has_index && idx_sparsify && idx_spec_positions.len() > 1 && !row_sel.is_empty() {
            let n_r = row_sel.len();
            let nl = idx_spec_positions.len();
            let ntoks: Vec<Vec<&[u8]>> = idx_spec_positions
                .iter()
                .map(|&cp| {
                    let (blob, offs) = &formatted[cp as usize];
                    (0..n_r)
                        .map(|pos| &blob[offs[pos] as usize..offs[pos + 1] as usize])
                        .collect()
                })
                .collect();
            let mut blank: Vec<Vec<bool>> = vec![vec![false; n_r]; nl];
            for pos in 1..n_r {
                let mut first_diff: Option<usize> = None;
                for l in 0..nl {
                    if ntoks[l][pos] != ntoks[l][pos - 1] {
                        first_diff = Some(l);
                        break;
                    }
                }
                let keep_from = first_diff.unwrap_or(nl - 1);
                for l in 0..keep_from {
                    blank[l][pos] = true;
                }
            }
            let mut control = vec![true; n_r];
            let mut recs: Vec<(Vec<bool>, Vec<i64>)> = Vec::with_capacity(nl);
            for l in 0..nl {
                let mut written = vec![false; n_r];
                let mut span = vec![0i64; n_r];
                let mut last = 0usize;
                for i in 0..n_r {
                    if control[i] && blank[l][i] {
                        // sentinel cell: no record at i
                    } else {
                        control[i] = false;
                        written[last] = true;
                        span[last] = (i - last) as i64;
                        last = i;
                    }
                }
                written[last] = true;
                span[last] = (n_r - last) as i64;
                recs.push((written, span));
            }
            recs
        } else {
            Vec::new()
        };    struct MiExt {
        records: Vec<std::collections::BTreeMap<usize, usize>>,
        values: Vec<Vec<Vec<u8>>>,
    }
    let mi_ext: Option<MiExt> = if mi_ins_row >= 0
        && has_index
        && idx_sparsify
        && idx_spec_positions.len() > 1
    {
        let n_r = row_sel.len();
        let nl = idx_spec_positions.len();
        let ntoks: Vec<Vec<&[u8]>> = idx_spec_positions
            .iter()
            .map(|&cp| {
                let (blob, offs) = &formatted[cp as usize];
                (0..n_r)
                    .map(|pos| &blob[offs[pos] as usize..offs[pos + 1] as usize])
                    .collect()
            })
            .collect();
        let mut blank: Vec<Vec<bool>> = vec![vec![false; n_r]; nl];
        for pos in 1..n_r {
            let mut first_diff: Option<usize> = None;
            for l in 0..nl {
                if ntoks[l][pos] != ntoks[l][pos - 1] {
                    first_diff = Some(l);
                    break;
                }
            }
            let keep_from = first_diff.unwrap_or(nl - 1);
            for l in 0..keep_from {
                blank[l][pos] = true;
            }
        }
        let mut control = vec![true; n_r];
        let mut records: Vec<std::collections::BTreeMap<usize, usize>> =
            Vec::with_capacity(nl);
        for l in 0..nl {
            let mut rec: std::collections::BTreeMap<usize, usize> =
                std::collections::BTreeMap::new();
            let mut last = 0usize;
            for i in 0..n_r {
                if control[i] && blank[l][i] {
                    // sentinel: no record here
                } else {
                    control[i] = false;
                    rec.insert(last, i - last);
                    last = i;
                }
            }
            rec.insert(last, n_r - last);
            records.push(rec);
        }
        let mut values: Vec<Vec<Vec<u8>>> = (0..n_r)
            .map(|pos| (0..nl).map(|l| ntoks[l][pos].to_vec()).collect())
            .collect();
        let ins = mi_ins_row as usize;
        let inner = nl - 1;
        let mut inserted = false;
        for lnum in 0..nl {
            let recs: Vec<(usize, usize)> =
                records[lnum].iter().map(|(&k, &v)| (k, v)).collect();
            let mut rec_new: std::collections::BTreeMap<usize, usize> =
                std::collections::BTreeMap::new();
            for (tag, span) in recs {
                if tag >= ins {
                    rec_new.insert(tag + 1, span);
                } else if tag + span > ins {
                    rec_new.insert(tag, span + 1);
                    if !inserted {
                        let mut dot_row = values[ins - 1].clone();
                        let last_lvl = nl - 1;
                        dot_row[last_lvl] = b"...".to_vec();
                        values.insert(ins, dot_row);
                        inserted = true;
                    } else {
                        let li = inner - lnum;
                        values[ins][li] = b"...".to_vec();
                    }
                } else {
                    rec_new.insert(tag, span);
                }
                if tag + span == ins {
                    rec_new.insert(ins, 1);
                    if lnum == 0 {
                        values.insert(ins, vec![b"...".to_vec(); nl]);
                    } else if inserted {
                        let li = inner - lnum;
                        values[ins][li] = b"...".to_vec();
                    }
                }
            }
            records[lnum] = rec_new;
        }
        records[inner].insert(ins, 1);
        Some(MiExt { records, values })
    } else {
        None
    };    out.extend_from_slice(b"  <tbody>\n");
    let total_rows = row_sel.len() + if mi_ins_row >= 0 { 1 } else { 0 };
    for ext_pos in 0..total_rows {
        let is_dot = mi_ins_row >= 0 && ext_pos as i64 == mi_ins_row;
        let pos = if is_dot {
            usize::MAX
        } else if mi_ins_row >= 0 && (ext_pos as i64) > mi_ins_row {
            ext_pos - 1
        } else {
            ext_pos
        };
        if mi_ins_row < 0 && sep_pos >= 0 && pos as i64 == sep_pos {
            out.extend_from_slice(b"    <tr>\n");
            for ci in 0..normal_len {
                let th = bold_rows && ci < row_levels;
                html_write_cell(&mut out, b"...", th, None, false, escape, render_links);
            }
            out.extend_from_slice(b"    </tr>\n");
        }
        out.extend_from_slice(b"    <tr>\n");
        let ix_threshold = if let Some(ext) = &mi_ext {
            ext.records
                .iter()
                .filter(|m| m.contains_key(&ext_pos))
                .count()
        } else if has_index && !mi_sparse.is_empty() {
            mi_sparse.iter().filter(|(w, _)| w[pos]).count()
        } else {
            row_levels
        };
        let mut cell_ix = 0usize;
        if has_index {
            if let Some(ext) = &mi_ext {
                for li in 0..idx_spec_positions.len() {
                    if let Some(&span) = ext.records[li].get(&ext_pos) {
                        let tok: &[u8] = ext
                            .values
                            .get(ext_pos)
                            .and_then(|row| row.get(li))
                            .map(|v| v.as_slice())
                            .unwrap_or(b"...");
                        let th = bold_rows && cell_ix < ix_threshold;
                        if span > 1 {
                            out.extend_from_slice(b"      ");
                            out.extend_from_slice(if th { b"<th" } else { b"<td" });
                            out.extend_from_slice(
                                format!(" rowspan=\"{}\" valign=\"top\">", span).as_bytes(),
                            );
                            html_write_cell_body(&mut out, tok, escape, render_links);
                            out.extend_from_slice(if th { b"</th>\n" } else { b"</td>\n" });
                        } else {
                            html_write_cell(&mut out, tok, th, None, false, escape, render_links);
                        }
                        cell_ix += 1;
                    }
                }
            } else if !mi_sparse.is_empty() {
                for (li, &cp) in idx_spec_positions.iter().enumerate() {
                    let (written, span) = &mi_sparse[li];
                    if written[pos] {
                        let (blob, offs) = &formatted[cp as usize];
                        let tok = &blob[offs[pos] as usize..offs[pos + 1] as usize];
                        let th = bold_rows && cell_ix < ix_threshold;
                        if span[pos] > 1 {
                            out.extend_from_slice(b"      ");
                            out.extend_from_slice(if th { b"<th" } else { b"<td" });
                            out.extend_from_slice(
                                format!(" rowspan=\"{}\" valign=\"top\">", span[pos]).as_bytes(),
                            );
                            html_write_cell_body(&mut out, tok, escape, render_links);
                            out.extend_from_slice(if th { b"</th>\n" } else { b"</td>\n" });
                        } else {
                            html_write_cell(&mut out, tok, th, None, false, escape, render_links);
                        }
                        cell_ix += 1;
                    }
                }
            } else {
                for &cp in &idx_spec_positions {
                    let (blob, offs) = &formatted[cp as usize];
                    let tok = &blob[offs[pos] as usize..offs[pos + 1] as usize];
                    html_write_cell(&mut out, tok, bold_rows && cell_ix < ix_threshold, None, false, escape, render_links);
                    cell_ix += 1;
                }
            }
        } else if show_col_names {
            html_write_cell(&mut out, b"", bold_rows && cell_ix < ix_threshold, None, false, escape, render_links);
            cell_ix += 1;
        }
        if is_dot {
            for &_cs in &col_sel {
                html_write_cell(&mut out, b"...", bold_rows && cell_ix < ix_threshold, None, false, escape, render_links);
                cell_ix += 1;
            }
        } else {
            for &cs in &col_sel {
                if cs < 0 {
                    html_write_cell(&mut out, b"...", bold_rows && cell_ix < ix_threshold, None, false, escape, render_links);
                } else {
                    let (blob, offs) = &formatted[cs as usize];
                    let tok = &blob[offs[pos] as usize..offs[pos + 1] as usize];
                    html_write_cell(&mut out, tok, bold_rows && cell_ix < ix_threshold, None, false, escape, render_links);
                }
                cell_ix += 1;
            }
        }
        out.extend_from_slice(b"    </tr>\n");
    }
    out.extend_from_slice(b"  </tbody>\n</table>");
    if show_dims {
        out.extend_from_slice(b"\n<p>");
        out.extend_from_slice(dims_rows.to_string().as_bytes());
        out.extend_from_slice(b" rows \xc3\x97 ");
        out.extend_from_slice(dims_cols.to_string().as_bytes());
        out.extend_from_slice(b" columns</p>");
    }
    if notebook {
        out.extend_from_slice(b"\n</div>");
    }
    Ok(PyBytes::new_bound(py, &out))
}

// ---------- Markdown writer (tabulate pipe/github subset) ----------
//
// Byte-parity target: pandas DataFrame.to_markdown (tabulate with
// tablefmt pipe/github, headers keys/list/None, default numalign
// decimal / stralign left, default missingval ""). Column kinds:
// 0=float (floatfmt spec), 1=int, 2=bool, 3=string (Arrow buffers),
// 4=datetime per-value str, 5=timedelta long str, 6=tz-aware
// (wall ns + offset sec buffers), 7=boxed tokens (codes), 8=date32
// days (+ validity). Aligns: 0=left, 1=right, 2=decimal.

#[derive(Clone, Default)]
struct MdFloatSpec {
    sign: u8,
    alt: bool,
    zero: bool,
    width: usize,
    group: u8,
    prec: Option<usize>,
    ty: u8,
}

fn parse_md_float_spec(s: &str) -> Result<MdFloatSpec, String> {
    let b = s.as_bytes();
    let mut i = 0usize;
    let mut spec = MdFloatSpec::default();
    if i < b.len() && matches!(b[i], b'+' | b'-' | b' ') {
        spec.sign = b[i];
        i += 1;
    }
    if i < b.len() && b[i] == b'#' {
        spec.alt = true;
        i += 1;
    }
    if i < b.len() && b[i] == b'0' {
        spec.zero = true;
        i += 1;
    }
    while i < b.len() && b[i].is_ascii_digit() {
        spec.width = spec.width * 10 + (b[i] - b'0') as usize;
        i += 1;
    }
    if i < b.len() && matches!(b[i], b',' | b'_') {
        spec.group = b[i];
        i += 1;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        let mut p = 0usize;
        while i < b.len() && b[i].is_ascii_digit() {
            p = p * 10 + (b[i] - b'0') as usize;
            i += 1;
        }
        spec.prec = Some(p);
    }
    if i < b.len() {
        spec.ty = b[i];
        i += 1;
    }
    if i != b.len() || !matches!(spec.ty, 0 | b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'%') {
        return Err("bad floatfmt".to_string());
    }
    Ok(spec)
}

fn md_group_digits(out: &mut Vec<u8>, digits: &[u8], group: u8) {
    if group == 0 || digits.len() <= 3 {
        out.extend_from_slice(digits);
        return;
    }
    let first = digits.len() % 3;
    let mut idx = 0usize;
    if first > 0 {
        out.extend_from_slice(&digits[..first]);
        idx = first;
    }
    while idx < digits.len() {
        if idx > 0 {
            out.push(group);
        }
        out.extend_from_slice(&digits[idx..idx + 3]);
        idx += 3;
    }
}

fn md_apply_grouping(body: &[u8], group: u8) -> Vec<u8> {
    if group == 0 {
        return body.to_vec();
    }
    let end = body
        .iter()
        .position(|&c| c == b'.' || c == b'e' || c == b'E' || c == b'%')
        .unwrap_or(body.len());
    let intpart = &body[..end];
    if intpart.is_empty() || !intpart.iter().all(|c| c.is_ascii_digit()) {
        return body.to_vec();
    }
    let mut out: Vec<u8> = Vec::new();
    md_group_digits(&mut out, intpart, group);
    out.extend_from_slice(&body[end..]);
    out
}

fn fmt_md_float(out: &mut Vec<u8>, v: f64, spec: &MdFloatSpec) {
    let upper = matches!(spec.ty, b'F' | b'E' | b'G');
    if spec.ty == 0 {
        if v.is_nan() {
            out.extend_from_slice(b"nan");
            return;
        }
        if v.is_infinite() {
            if v < 0.0 {
                out.push(b'-');
            } else if spec.sign == b'+' {
                out.push(b'+');
            } else if spec.sign == b' ' {
                out.push(b' ');
            }
            out.extend_from_slice(b"inf");
            return;
        }
        write_py_float(out, v);
        return;
    }
    let neg = v.is_sign_negative();
    let sign: Option<u8> = if neg {
        Some(b'-')
    } else if spec.sign == b'+' {
        Some(b'+')
    } else if spec.sign == b' ' {
        Some(b' ')
    } else {
        None
    };
    let abs = v.abs();
    let mut body: Vec<u8> = Vec::new();
    let finite = abs.is_finite();
    if abs.is_nan() {
        body.extend_from_slice(if upper { b"NAN" } else { b"nan" });
    } else if abs.is_infinite() {
        body.extend_from_slice(if upper { b"INF" } else { b"inf" });
    } else {
        match spec.ty {
            b'f' | b'F' => {
                let p = spec.prec.unwrap_or(6);
                body.extend_from_slice(format!("{:.*}", p, abs).as_bytes());
                if spec.alt && p == 0 && !body.contains(&b'.') {
                    body.push(b'.');
                }
            }
            b'%' => {
                let p = spec.prec.unwrap_or(6);
                body.extend_from_slice(format!("{:.*}", p, abs * 100.0).as_bytes());
                if spec.alt && p == 0 && !body.contains(&b'.') {
                    body.push(b'.');
                }
                body.push(b'%');
            }
            b'e' | b'E' => {
                let p = spec.prec.unwrap_or(6);
                let mut m = fix_exp_notation(&format!("{:.*e}", p, abs));
                if spec.alt && p == 0 {
                    if let Some(ep) = m.iter().position(|&c| c == b'e') {
                        if !m[..ep].contains(&b'.') {
                            m.insert(ep, b'.');
                        }
                    }
                }
                body.extend_from_slice(&m);
            }
            _ => {
                let ps = match spec.prec {
                    Some(0) | None => {
                        if spec.prec == Some(0) {
                            1
                        } else {
                            6
                        }
                    }
                    Some(p) => p,
                };
                body.extend_from_slice(&format_g_magnitude(abs, ps, spec.alt));
            }
        }
        if upper && spec.ty != b'%' {
            for c in body.iter_mut() {
                c.make_ascii_uppercase();
            }
        }
        body = md_apply_grouping(&body, spec.group);
    }
    let total = body.len() + if sign.is_some() { 1 } else { 0 };
    if spec.width > total {
        let pad = spec.width - total;
        if spec.zero && finite {
            if let Some(sg) = sign {
                out.push(sg);
            }
            for _ in 0..pad {
                out.push(b'0');
            }
            out.extend_from_slice(&body);
            return;
        }
        for _ in 0..pad {
            out.push(b' ');
        }
    }
    if let Some(sg) = sign {
        out.push(sg);
    }
    out.extend_from_slice(&body);
}

enum MdCol<'a> {
    Float(ColSlice<'a>),
    Int(ColSlice<'a>),
    Bool(ColSlice<'a>),
    Str(&'a [KeyInfo]),
    DateTime(ColSlice<'a>),
    Timedelta(ColSlice<'a>),
    Tz(ColSlice<'a>, ColSlice<'a>),
    Boxed(ColSlice<'a>),
    Date(ColSlice<'a>, Option<&'a [u8]>, usize),
}

fn md_write_int(out: &mut Vec<u8>, col: &ColSlice<'_>, i: usize) {
    match col {
        ColSlice::U64(v) => push_u64_dec(out, v[i]),
        ColSlice::I64(v) => push_i64_dec(out, v[i]),
        ColSlice::U32(v) => push_u64_dec(out, v[i] as u64),
        ColSlice::I32(v) => push_i64_dec(out, v[i] as i64),
        ColSlice::U16(v) => push_u64_dec(out, v[i] as u64),
        ColSlice::I16(v) => push_i64_dec(out, v[i] as i64),
        ColSlice::U8(v) => push_u64_dec(out, v[i] as u64),
        ColSlice::I8(v) => push_i64_dec(out, v[i] as i64),
        ColSlice::F32(v) => push_i64_dec(out, v[i] as i64),
        ColSlice::F64(v) => push_i64_dec(out, v[i] as i64),
    }
}

fn md_col_i64(col: &ColSlice<'_>, i: usize) -> i64 {
    match col {
        ColSlice::I64(v) => v[i],
        _ => col.get_f64(i) as i64,
    }
}

fn md_format_one(
    col: &MdCol<'_>,
    n: usize,
    spec: &MdFloatSpec,
    box_tokens: &[String],
) -> Result<(Vec<u8>, Vec<i64>), String> {
    let mut blob: Vec<u8> = Vec::new();
    let mut offs: Vec<i64> = Vec::with_capacity(n + 1);
    offs.push(0);
    match col {
        MdCol::Float(c) => {
            for i in 0..n {
                fmt_md_float(&mut blob, c.get_f64(i), spec);
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Int(c) => {
            for i in 0..n {
                md_write_int(&mut blob, c, i);
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Bool(c) => {
            for i in 0..n {
                blob.extend_from_slice(if c.get_f64(i) != 0.0 { b"True" } else { b"False" });
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Str(infos) => {
            for info in infos.iter().take(n) {
                if !info.null {
                    blob.extend_from_slice(info.bytes());
                }
                offs.push(blob.len() as i64);
            }
        }
        MdCol::DateTime(c) => {
            for i in 0..n {
                let v = md_col_i64(c, i);
                if v == i64::MIN {
                    blob.extend_from_slice(b"NaT");
                } else {
                    write_datetime_ns(&mut blob, v, dt_frac_digits(v));
                }
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Timedelta(c) => {
            for i in 0..n {
                let v = md_col_i64(c, i);
                if v == i64::MIN {
                    blob.extend_from_slice(b"NaT");
                } else {
                    write_timedelta_long(&mut blob, v);
                }
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Tz(wall, offs_col) => {
            for i in 0..n {
                let v = md_col_i64(wall, i);
                if v == i64::MIN {
                    blob.extend_from_slice(b"NaT");
                } else {
                    write_datetime_ns(&mut blob, v, dt_frac_digits(v));
                    let off = md_col_i64(offs_col, i);
                    blob.push(if off < 0 { b'-' } else { b'+' });
                    let mins = off.unsigned_abs() / 60;
                    push_u64_padded(&mut blob, mins / 60, 2);
                    blob.push(b':');
                    push_u64_padded(&mut blob, mins % 60, 2);
                }
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Boxed(c) => {
            for i in 0..n {
                let code = md_col_i64(c, i);
                if code < 0 || code as usize >= box_tokens.len() {
                    blob.extend_from_slice(b"");
                } else {
                    blob.extend_from_slice(box_tokens[code as usize].as_bytes());
                }
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Date(c, val, voff) => {
            for i in 0..n {
                if html_is_null(*val, *voff, i) {
                    blob.extend_from_slice(b"NaT");
                } else {
                    write_date_days(&mut blob, md_col_i64(c, i), true);
                }
                offs.push(blob.len() as i64);
            }
        }
    }
    Ok((blob, offs))
}

fn md_wcwidth_char(c: char) -> i64 {
    let u = c as u32;
    if u < 0x20 || (0x7f..0xa0).contains(&u) {
        return -1;
    }
    const ZERO: &[(u32, u32)] = &[
        (0x0300, 0x036F),
        (0x0483, 0x0489),
        (0x0591, 0x05BD),
        (0x05BF, 0x05BF),
        (0x05C1, 0x05C2),
        (0x05C4, 0x05C7),
        (0x0610, 0x061A),
        (0x064B, 0x065F),
        (0x0670, 0x0670),
        (0x06D6, 0x06ED),
        (0x0711, 0x0711),
        (0x0730, 0x074A),
        (0x07A6, 0x07B0),
        (0x07EB, 0x07F3),
        (0x0816, 0x082D),
        (0x0859, 0x085B),
        (0x08D3, 0x0902),
        (0x093A, 0x093C),
        (0x0941, 0x0948),
        (0x094D, 0x094D),
        (0x0951, 0x0957),
        (0x0962, 0x0963),
        (0x0981, 0x0981),
        (0x09BC, 0x09BC),
        (0x09C1, 0x09C4),
        (0x09CD, 0x09CD),
        (0x09E2, 0x09E3),
        (0x0A01, 0x0A02),
        (0x0A3C, 0x0A3C),
        (0x0A41, 0x0A42),
        (0x0A47, 0x0A48),
        (0x0A4B, 0x0A4D),
        (0x0A51, 0x0A51),
        (0x0A70, 0x0A71),
        (0x0A75, 0x0A75),
        (0x0A81, 0x0A82),
        (0x0ABC, 0x0ABC),
        (0x0AC1, 0x0AC5),
        (0x0AC7, 0x0AC8),
        (0x0ACD, 0x0ACD),
        (0x0AE2, 0x0AE3),
        (0x0B01, 0x0B01),
        (0x0B3C, 0x0B3C),
        (0x0B3F, 0x0B3F),
        (0x0B41, 0x0B44),
        (0x0B4D, 0x0B4D),
        (0x0B56, 0x0B56),
        (0x0B62, 0x0B63),
        (0x0B82, 0x0B82),
        (0x0BC0, 0x0BC0),
        (0x0BCD, 0x0BCD),
        (0x0C3E, 0x0C40),
        (0x0C46, 0x0C48),
        (0x0C4A, 0x0C4D),
        (0x0C55, 0x0C56),
        (0x0C62, 0x0C63),
        (0x0C81, 0x0C81),
        (0x0CBC, 0x0CBC),
        (0x0CBF, 0x0CBF),
        (0x0CC6, 0x0CC6),
        (0x0CCC, 0x0CCD),
        (0x0CE2, 0x0CE3),
        (0x0D41, 0x0D44),
        (0x0D4D, 0x0D4D),
        (0x0D62, 0x0D63),
        (0x0E31, 0x0E31),
        (0x0E34, 0x0E3A),
        (0x0E47, 0x0E4E),
        (0x0EB1, 0x0EB1),
        (0x0EB4, 0x0EB9),
        (0x0EBB, 0x0EBC),
        (0x0EC8, 0x0ECD),
        (0x16AF, 0x16ED),
        (0x1712, 0x1714),
        (0x1732, 0x1734),
        (0x1752, 0x1753),
        (0x1772, 0x1773),
        (0x17B4, 0x17B5),
        (0x17B7, 0x17BD),
        (0x17C6, 0x17C6),
        (0x17C9, 0x17D3),
        (0x17DD, 0x17DD),
        (0x180B, 0x180E),
        (0x18A9, 0x18A9),
        (0x1920, 0x1922),
        (0x1927, 0x1928),
        (0x1932, 0x1932),
        (0x1939, 0x193B),
        (0x1A17, 0x1A18),
        (0x1A1B, 0x1A1B),
        (0x1A56, 0x1A56),
        (0x1A58, 0x1A5E),
        (0x1A60, 0x1A60),
        (0x1A62, 0x1A65),
        (0x1A6B, 0x1A72),
        (0x1A80, 0x1A82),
        (0x1BA2, 0x1BA5),
        (0x1BA8, 0x1BA9),
        (0x1BAB, 0x1BAD),
        (0x1BE6, 0x1BE6),
        (0x1BE8, 0x1BE9),
        (0x1BED, 0x1BED),
        (0x1BEF, 0x1BF1),
        (0x1C2C, 0x1C33),
        (0x1C36, 0x1C37),
        (0x1CD0, 0x1CD2),
        (0x1CD4, 0x1CE0),
        (0x1CE2, 0x1CE8),
        (0x1CED, 0x1CED),
        (0x1CF4, 0x1CF4),
        (0x1CF8, 0x1CF9),
        (0x1DC0, 0x1DF5),
        (0x1DFC, 0x1DFF),
        (0x200B, 0x200F),
        (0x202A, 0x202E),
        (0x2060, 0x2064),
        (0x206A, 0x206F),
        (0x20D0, 0x20F0),
        (0x2CEF, 0x2CF1),
        (0x2D7F, 0x2D7F),
        (0x2DE0, 0x2DFF),
        (0x302A, 0x302D),
        (0x3099, 0x309A),
        (0xA66F, 0xA672),
        (0xA674, 0xA67D),
        (0xA69E, 0xA69F),
        (0xA6F0, 0xA6F1),
        (0xA802, 0xA802),
        (0xA806, 0xA806),
        (0xA80B, 0xA80B),
        (0xA825, 0xA826),
        (0xA8C4, 0xA8C4),
        (0xA8E0, 0xA8F1),
        (0xA926, 0xA92D),
        (0xA947, 0xA951),
        (0xA980, 0xA982),
        (0xA9B3, 0xA9B3),
        (0xA9B6, 0xA9B9),
        (0xA9BC, 0xA9BC),
        (0xA9E5, 0xA9E5),
        (0xAA29, 0xAA2E),
        (0xAA31, 0xAA32),
        (0xAA35, 0xAA36),
        (0xAA43, 0xAA43),
        (0xAA4C, 0xAA4C),
        (0xAA7C, 0xAA7C),
        (0xAAB0, 0xAAB0),
        (0xAAB2, 0xAAB4),
        (0xAAB7, 0xAAB8),
        (0xAABE, 0xAABF),
        (0xAAC1, 0xAAC1),
        (0xAAEC, 0xAAED),
        (0xAAF6, 0xAAF6),
        (0xABE5, 0xABE5),
        (0xABE8, 0xABE8),
        (0xABED, 0xABED),
        (0xFB1E, 0xFB1E),
        (0xFE00, 0xFE0F),
        (0xFE20, 0xFE2F),
        (0xFEFF, 0xFEFF),
        (0xFFF9, 0xFFFB),
        (0x101FD, 0x101FD),
        (0x102E0, 0x102E0),
        (0x10376, 0x1037A),
        (0x10A01, 0x10A03),
        (0x10A05, 0x10A06),
        (0x10A0C, 0x10A0F),
        (0x10A38, 0x10A3A),
        (0x10A3F, 0x10A3F),
        (0x10AE5, 0x10AE6),
        (0x11001, 0x11001),
        (0x11038, 0x11046),
        (0x1107F, 0x11081),
        (0x110B3, 0x110B6),
        (0x110B9, 0x110BA),
        (0x11100, 0x11102),
        (0x11127, 0x1112B),
        (0x1112D, 0x11134),
        (0x11173, 0x11173),
        (0x11180, 0x11181),
        (0x111B6, 0x111BE),
        (0x111C2, 0x111C5),
        (0x1122F, 0x11231),
        (0x11234, 0x11234),
        (0x11235, 0x11235),
        (0x112DF, 0x112DF),
        (0x112E3, 0x112EA),
        (0x11300, 0x11301),
        (0x1133C, 0x1133C),
        (0x11340, 0x11340),
        (0x11366, 0x1136C),
        (0x11370, 0x11374),
        (0x11438, 0x1143F),
        (0x11442, 0x11444),
        (0x11446, 0x11446),
        (0x1145E, 0x1145E),
        (0x114B3, 0x114B8),
        (0x114B8, 0x114B8),
        (0x11633, 0x1163A),
        (0x1163D, 0x1163D),
        (0x1163F, 0x11640),
        (0x116AB, 0x116AB),
        (0x116AD, 0x116AD),
        (0x116B0, 0x116B5),
        (0x116B7, 0x116B7),
        (0x1171D, 0x1171F),
        (0x11722, 0x11725),
        (0x11727, 0x1172B),
        (0x11A01, 0x11A0A),
        (0x11A33, 0x11A38),
        (0x11A3B, 0x11A3E),
        (0x11A47, 0x11A47),
        (0x11A8A, 0x11A96),
        (0x11A98, 0x11A99),
        (0x11C30, 0x11C36),
        (0x11C38, 0x11C3D),
        (0x11C3F, 0x11C3F),
        (0x11C92, 0x11CA7),
        (0x11CA9, 0x11CB2),
        (0x11CB0, 0x11CB2),
        (0x11CD0, 0x11CD2),
        (0x11CD5, 0x11CD5),
        (0x11D31, 0x11D36),
        (0x11D3A, 0x11D3D),
        (0x11D3F, 0x11D57),
        (0x11D5A, 0x11D5A),
        (0x11D61, 0x11D61),
        (0x11D7A, 0x11D7A),
        (0x11D93, 0x11D96),
        (0x11D97, 0x11D97),
        (0x11D9A, 0x11D9A),
        (0x11DC0, 0x11DC6),
        (0x11DCF, 0x11DD0),
        (0x11DD3, 0x11DD5),
        (0x11DD7, 0x11DD7),
        (0x11DF3, 0x11D97),
        (0x11D9A, 0x11D9A),
        (0x11EF3, 0x11EF4),
        (0x16AF0, 0x16AF4),
        (0x16B30, 0x16B36),
        (0x16F8F, 0x16F92),
        (0x1BC9D, 0x1BC9E),
        (0x1D165, 0x1D169),
        (0x1D16D, 0x1D172),
        (0x1D17B, 0x1D181),
        (0x1D185, 0x1D18B),
        (0x1D1AA, 0x1D1AD),
        (0x1D242, 0x1D244),
        (0x1DA00, 0x1DA36),
        (0x1DA3B, 0x1DA6C),
        (0x1DA75, 0x1DA75),
        (0x1DA84, 0x1DA84),
        (0x1DA9B, 0x1DA9F),
        (0xE0100, 0xE01EF),
    ];
    if ZERO.iter().any(|&(a, b)| u >= a && u <= b) {
        return 0;
    }
    const WIDE: &[(u32, u32)] = &[
        (0x1100, 0x115F),
        (0x2329, 0x232A),
        (0x2E80, 0x303E),
        (0x3040, 0xA4CF),
        (0xAC00, 0xD7A3),
        (0xF900, 0xFAFF),
        (0xFE10, 0xFE19),
        (0xFE30, 0xFE6F),
        (0xFF00, 0xFF60),
        (0xFFE0, 0xFFE6),
        (0x16FE0, 0x16FE4),
        (0x17000, 0x187F7),
        (0x18800, 0x18CD5),
        (0x18D00, 0x18D08),
        (0x1AFF0, 0x1AFF3),
        (0x1AFF5, 0x1AFFB),
        (0x1AFFD, 0x1AFFE),
        (0x1B000, 0x1B122),
        (0x1B150, 0x1B152),
        (0x1B164, 0x1B167),
        (0x1B170, 0x1B2FB),
        (0x1F004, 0x1F004),
        (0x1F0CF, 0x1F0CF),
        (0x1F18E, 0x1F18E),
        (0x1F191, 0x1F19A),
        (0x1F201, 0x1F202),
        (0x1F21A, 0x1F21A),
        (0x1F22F, 0x1F22F),
        (0x1F232, 0x1F23A),
        (0x1F250, 0x1F251),
        (0x1F300, 0x1F64F),
        (0x1F900, 0x1F9FF),
        (0x1FA70, 0x1FA74),
        (0x1FA90, 0x1FAAC),
        (0x20000, 0x2FFFD),
        (0x30000, 0x3FFFD),
    ];
    if WIDE.iter().any(|&(a, b)| u >= a && u <= b) {
        return 2;
    }
    1
}

fn md_visible_width(s: &str, wide: bool) -> i64 {
    if !wide {
        return s.chars().count() as i64;
    }
    let mut w: i64 = 0;
    for c in s.chars() {
        let cw = md_wcwidth_char(c);
        if cw < 0 {
            return -1;
        }
        w += cw;
    }
    w
}
fn md_afterpoint(s: &[u8]) -> i64 {
    let text = match std::str::from_utf8(s) {
        Ok(t) => t,
        Err(_) => return -1,
    };
    let t = text.trim();
    // _isint: optional sign + digits only
    let is_int = {
        let b = t.as_bytes();
        let start = if !b.is_empty() && (b[0] == b'+' || b[0] == b'-') { 1 } else { 0 };
        start < b.len() && b[start..].iter().all(|c| c.is_ascii_digit())
    };
    if is_int {
        return -1;
    }
    // _isnumber check (float parse, inf/nan spellings limited)
    let low = t.to_ascii_lowercase();
    let is_num = if low == "inf" || low == "-inf" || low == "nan" {
        true
    } else if t.parse::<f64>().is_ok() {
        let v: f64 = t.parse().unwrap_or(0.0);
        v.is_finite()
    } else {
        false
    };
    if !is_num {
        return -1;
    }
    if let Some(pos) = t.rfind('.') {
        (t.len() - pos - 1) as i64
    } else if let Some(pos) = low.rfind('e') {
        (t.len() - pos - 1) as i64
    } else {
        -1
    }
}

fn md_split_lines(s: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0usize;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\n' => {
                lines.push(&s[start..i]);
                i += 1;
                start = i;
            }
            b'\r' => {
                lines.push(&s[start..i]);
                i += 1;
                if i < bytes.len() && bytes[i] == b'\n' {
                    i += 1;
                }
                start = i;
            }
            _ => i += 1,
        }
    }
    if start < s.len() {
        lines.push(&s[start..]);
    } else if s.is_empty() {
        // "".splitlines() == []
    }
    lines
}

/// Format a tabulate pipe/github markdown table (pandas to_markdown
/// subset; see module comment above).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn format_markdown<'py>(
    py: Python<'py>,
    github: bool,
    has_headers: bool,
    float_spec: String,
    numalign_decimal: bool,
    headers: Vec<String>,
    idx_header: String,
    has_index: bool,
    idx_spec_pos: i64,
    col_kinds: Vec<i64>,
    col_aligns: Vec<i64>,
    num_arrays: Vec<Bound<'py, PyAny>>,
    num_validity: Vec<Bound<'py, PyAny>>,
    num_has_val: Vec<bool>,
    num_voffs: Vec<i64>,
    str_offs: Vec<Bound<'py, PyAny>>,
    str_datas: Vec<Bound<'py, PyAny>>,
    str_vals: Vec<Bound<'py, PyAny>>,
    str_has: Vec<bool>,
    str_voffs: Vec<i64>,
    box_tokens: Vec<String>,
    nrows: i64,
    wide_mode: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let bad = |m: &str| PyValueError::new_err(format!("format_markdown: {m}"));
    if nrows < 0 {
        return Err(bad("bad args"));
    }
    let n = nrows as usize;
    let nspec = col_kinds.len();
    let ncols = if has_index { nspec - 1 } else { nspec };
    if col_aligns.len() != nspec || headers.len() != ncols {
        return Err(bad("bad spec lengths"));
    }
    if has_index && (idx_spec_pos < 0 || idx_spec_pos as usize >= nspec) {
        return Err(bad("bad index spec"));
    }
    let fspec = parse_md_float_spec(&float_spec).map_err(|_| bad("bad floatfmt"))?;
    let nbufs: Vec<ColBuf> =
        num_arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let ncols_slices: Vec<ColSlice<'_>> = nbufs.iter().map(col_slice).collect();
    if ncols_slices.iter().any(|c| c.len() != n) {
        return Err(bad("numeric length mismatch"));
    }
    let mut val_bufs: Vec<Option<PyBuffer<u8>>> = Vec::with_capacity(num_validity.len());
    for i in 0..num_validity.len() {
        if num_has_val.get(i).copied().unwrap_or(false) {
            val_bufs.push(Some(
                PyBuffer::<u8>::get_bound(&num_validity[i]).map_err(|_| bad("bad validity"))?,
            ));
        } else {
            val_bufs.push(None);
        }
    }
    let mut sbufs: Vec<(PyBuffer<i32>, PyBuffer<u8>, Option<PyBuffer<u8>>)> = Vec::new();
    for i in 0..str_offs.len() {
        let off =
            PyBuffer::<i32>::get_bound(&str_offs[i]).map_err(|_| bad("bad string offsets"))?;
        let data =
            PyBuffer::<u8>::get_bound(&str_datas[i]).map_err(|_| bad("bad string data"))?;
        let val = if str_has[i] {
            Some(PyBuffer::<u8>::get_bound(&str_vals[i]).map_err(|_| bad("bad string validity"))?)
        } else {
            None
        };
        sbufs.push((off, data, val));
    }
    let str_infos: Vec<Vec<KeyInfo>> = sbufs
        .iter()
        .zip(str_voffs.iter())
        .map(|((o, d, v), &vo)| arrow_infos(o, d, v.as_ref(), vo.max(0) as usize))
        .collect();
    if str_infos.iter().any(|c| c.len() != n) {
        return Err(bad("string length mismatch"));
    }
    let _keep = (&nbufs, &val_bufs, &sbufs);
    let mut specs: Vec<MdCol<'_>> = Vec::with_capacity(nspec);
    {
        let mut num_i = 0usize;
        let mut str_i = 0usize;
        for &kind in &col_kinds {
            match kind {
                0 => {
                    specs.push(MdCol::Float(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                1 => {
                    specs.push(MdCol::Int(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                2 => {
                    specs.push(MdCol::Bool(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                3 => {
                    specs.push(MdCol::Str(&str_infos[str_i]));
                    str_i += 1;
                }
                4 => {
                    specs.push(MdCol::DateTime(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                5 => {
                    specs.push(MdCol::Timedelta(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                6 => {
                    specs.push(MdCol::Tz(
                        ncols_slices[num_i].clone(),
                        ncols_slices[num_i + 1].clone(),
                    ));
                    num_i += 2;
                }
                7 => {
                    specs.push(MdCol::Boxed(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                8 => {
                    let (v, vo) = html_val_slice(&val_bufs, num_i, &num_voffs);
                    specs.push(MdCol::Date(ncols_slices[num_i].clone(), v, vo));
                    num_i += 1;
                }
                _ => return Err(bad("bad column kind")),
            }
        }
        if num_i != ncols_slices.len() || str_i != str_infos.len() {
            return Err(bad("buffer count mismatch"));
        }
    }
    if box_tokens.iter().any(|t| t.contains('\u{1b}')) {
        return Err(bad("ansi content delegates"));
    }
    let formatted_res = get_pool().install(|| {
        specs
            .par_iter()
            .map(|spec| md_format_one(spec, n, &fspec, &box_tokens))
            .collect::<Result<Vec<_>, String>>()
    });
    let formatted: Vec<(Vec<u8>, Vec<i64>)> = match formatted_res {
        Ok(f) => f,
        Err(e) => return Err(bad(&e)),
    };
    // Output column order: index spec first when present.
    let mut out_specs: Vec<usize> = Vec::with_capacity(if has_index { ncols + 1 } else { ncols });
    if has_index {
        out_specs.push(idx_spec_pos as usize);
    }
    for i in 0..ncols {
        out_specs.push(i);
    }
    let out_headers: Vec<&str> = if has_index {
        let mut v: Vec<&str> = vec![idx_header.as_str()];
        v.extend(headers.iter().map(|s| s.as_str()));
        v
    } else {
        headers.iter().map(|s| s.as_str()).collect()
    };
    let out_aligns: Vec<i64> = out_specs.iter().map(|&si| col_aligns[si]).collect();
    // Trimmed tokens + widths per output column.
    let mut col_widths: Vec<i64> = vec![0; out_specs.len()];
    let mut col_maxdec: Vec<i64> = vec![0; out_specs.len()];
    let mut multiline = false;
    // First pass: max decimals for decimal-aligned columns.
    let trimmed_cols: Vec<Vec<&[u8]>> = out_specs
        .iter()
        
        .map(|&si| {
            let (blob, offs) = &formatted[si];
            (0..n)
                .map(|r| html_trim_py_ws(&blob[offs[r] as usize..offs[r + 1] as usize]))
                .collect::<Vec<&[u8]>>()
        })
        .collect();
    for (oi, col) in trimmed_cols.iter().enumerate() {
        if out_aligns[oi] == 2 {
            let mut mx = i64::MIN;
            for t in col {
                let d = md_afterpoint(t);
                if d > mx {
                    mx = d;
                }
            }
            col_maxdec[oi] = if mx == i64::MIN { -1 } else { mx };
        }
    }
    for (oi, col) in trimmed_cols.iter().enumerate() {
        let mut w: i64 = if has_headers {
            md_visible_width(out_headers[oi], wide_mode) + 2
        } else {
            0
        };
        if !github && (out_headers[oi].contains('\n') || out_headers[oi].contains('\r')) {
            multiline = true;
        }
        for t in col {
            let s = match std::str::from_utf8(t) {
                Ok(s) => s,
                Err(_) => return Err(bad("invalid utf8 token")),
            };
            if s.contains('\u{1b}') {
                return Err(bad("ansi content delegates"));
            }
            if !github && (s.contains('\n') || s.contains('\r')) {
                multiline = true;
            }
            let adj: i64 = if out_aligns[oi] == 2 {
                md_visible_width(s, wide_mode)
                    + (col_maxdec[oi] - md_afterpoint(t))
            } else if !github && (s.contains('\n') || s.contains('\r')) {
                md_split_lines(s)
                    .iter()
                    .map(|l| md_visible_width(l, wide_mode))
                    .max()
                    .unwrap_or(0)
            } else {
                md_visible_width(s, wide_mode)
            };
            if adj > w {
                w = adj;
            }
        }
        col_widths[oi] = w;
    }
    let _ = numalign_decimal;
    let mut lines: Vec<Vec<u8>> = Vec::new();
    let pad_cell = |line: &mut Vec<u8>, content: &[u8], width: usize, align: i64| {
        let clen = std::str::from_utf8(content)
            .map(|s| s.chars().count())
            .unwrap_or(content.len());
        if align == 0 {
            line.extend_from_slice(content);
            for _ in clen..width {
                line.push(b' ');
            }
        } else {
            for _ in clen..width {
                line.push(b' ');
            }
            line.extend_from_slice(content);
        }
    };
    let mut sep_line: Vec<u8> = Vec::new();
    sep_line.push(b'|');
    for (oi, &w) in col_widths.iter().enumerate() {
        let padded = (w.max(0) as usize) + 2;
        if github {
            sep_line.extend(std::iter::repeat_n(b'-', padded));
        } else {
            match out_aligns[oi] {
                1 | 2 => {
                    sep_line.extend(std::iter::repeat_n(b'-', padded.saturating_sub(1)));
                    sep_line.push(b':');
                }
                0 => {
                    sep_line.push(b':');
                    sep_line.extend(std::iter::repeat_n(b'-', padded.saturating_sub(1)));
                }
                _ => {
                    sep_line.extend(std::iter::repeat_n(b'-', padded));
                }
            }
        }
        sep_line.push(b'|');
    }
    if has_headers {
        let mut line: Vec<u8> = Vec::new();
        line.push(b'|');
        for (oi, h) in out_headers.iter().enumerate() {
            line.push(b' ');
            let hs: Vec<&str> = md_split_lines(h).to_vec();
            // headers never multiline here (gated in Python); single line use
            let _ = hs;
            let htarget = (col_widths[oi]
                - (md_visible_width(h, wide_mode) - h.chars().count() as i64))
                .max(0) as usize;
            pad_cell(&mut line, h.as_bytes(), htarget, out_aligns[oi]);
            line.extend_from_slice(b" |");
        }
        lines.push(line);
    }
    if has_headers || n > 0 {
        lines.push(sep_line);
    }
    for r in 0..n {
        // adjusted tokens for this row
        let mut row_cells: Vec<Vec<u8>> = Vec::with_capacity(out_specs.len());
        for (oi, col) in trimmed_cols.iter().enumerate() {
            let t = col[r];
            if out_aligns[oi] == 2 {
                let dec = md_afterpoint(t);
                let mut adj = t.to_vec();
                adj.extend(std::iter::repeat_n(b' ', (col_maxdec[oi] - dec) as usize));
                row_cells.push(adj);
            } else {
                row_cells.push(t.to_vec());
            }
        }
        if multiline {
            let split_cells: Vec<Vec<&str>> = row_cells
                .iter()
                .map(|c| md_split_lines(std::str::from_utf8(c).unwrap_or("")).to_vec())
                .collect();
            let nlines = split_cells.iter().map(|c| c.len()).max().unwrap_or(0);
            for li in 0..nlines {
                let mut line: Vec<u8> = Vec::new();
                line.push(b'|');
                for (oi, cell_lines) in split_cells.iter().enumerate() {
                    line.push(b' ');
                    let content: &[u8] = if li < cell_lines.len() {
                        cell_lines[li].as_bytes()
                    } else {
                        b""
                    };
                    let ctarget = (col_widths[oi]
                        - (md_visible_width(
                            std::str::from_utf8(content).unwrap_or(""),
                            wide_mode,
                        ) - std::str::from_utf8(content)
                            .map(|s| s.chars().count() as i64)
                            .unwrap_or(content.len() as i64)))
                        .max(0) as usize;
                    pad_cell(&mut line, content, ctarget, out_aligns[oi]);
                    line.extend_from_slice(b" |");
                }
                lines.push(line);
            }
            if nlines == 0 {
                let mut line: Vec<u8> = Vec::new();
                line.push(b'|');
                for (oi, _) in out_specs.iter().enumerate() {
                    line.push(b' ');
                    pad_cell(
                        &mut line,
                        b"",
                        col_widths[oi].max(0) as usize,
                        out_aligns[oi],
                    );
                    line.extend_from_slice(b" |");
                }
                lines.push(line);
            }
        } else {
            let mut line: Vec<u8> = Vec::new();
            line.push(b'|');
            for (oi, cell) in row_cells.iter().enumerate() {
                line.push(b' ');
                let ctarget = (col_widths[oi]
                    - (md_visible_width(
                        std::str::from_utf8(cell).unwrap_or(""),
                        wide_mode,
                    ) - std::str::from_utf8(cell)
                        .map(|s| s.chars().count() as i64)
                        .unwrap_or(cell.len() as i64)))
                    .max(0) as usize;
                pad_cell(&mut line, cell, ctarget, out_aligns[oi]);
                line.extend_from_slice(b" |");
            }
            lines.push(line);
        }
    }
    let mut out: Vec<u8> = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        if i > 0 {
            out.push(b'\n');
        }
        out.extend_from_slice(l);
    }
    Ok(PyBytes::new_bound(py, &out))
}

// ---------- LaTeX writer (pandas to_latex via Styler subset) ----------
//
// Byte-parity target: pandas DataFrame.to_latex tabular/longtable
// templates with default Styler formatting (precision option),
// optional caption/label/position, generated or custom column
// format, MI multicolumn/multirow sparsification and clines.
// Cell kinds mirror format_markdown plus: float kind0 is the
// Styler default ".<prec>f" (NaN -> na_rep), string kind3 is
// latex-escaped when requested, datetime/timedelta/tz NaT ->
// na_rep. Head/body structure comes from Python cell plans:
// (kind, spec_idx, colspan, rowspan, literal, bold) with kind
// 0=spec cell at current body row, 1=literal cell.

fn escape_latex_str(s: &str) -> String {
    s.replace('\\', "ab2\u{a7}=\u{a7}8yz")
        .replace("ab2\u{a7}=\u{a7}8yz ", "ab2\u{a7}=\u{a7}8yz\\space ")
        .replace('&', "\\&")
        .replace('%', "\\%")
        .replace('$', "\\$")
        .replace('#', "\\#")
        .replace('_', "\\_")
        .replace('{', "\\{")
        .replace('}', "\\}")
        .replace("~ ", "~\\space ")
        .replace('~', "\\textasciitilde ")
        .replace("^ ", "^\\space ")
        .replace('^', "\\textasciicircum ")
        .replace("ab2\u{a7}=\u{a7}8yz", "\\textbackslash ")
}

fn latex_format_one(
    col: &MdCol<'_>,
    n: usize,
    fspec: &MdFloatSpec,
    na_rep: &str,
    decimal: &str,
    escape: bool,
    box_tokens: &[String],
) -> Result<(Vec<u8>, Vec<i64>), String> {
    let mut blob: Vec<u8> = Vec::new();
    let mut offs: Vec<i64> = Vec::with_capacity(n + 1);
    offs.push(0);
    match col {
        MdCol::Float(c) => {
            for i in 0..n {
                let v = c.get_f64(i);
                if v.is_nan() {
                    blob.extend_from_slice(na_rep.as_bytes());
                } else {
                    fmt_md_float(&mut blob, v, fspec);
                }
                offs.push(blob.len() as i64);
            }
            if decimal != "." {
                let dec = decimal.as_bytes();
                let mut nb: Vec<u8> = Vec::with_capacity(blob.len());
                for &b in &blob {
                    if b == b'.' {
                        nb.extend_from_slice(dec);
                    } else {
                        nb.push(b);
                    }
                }
                blob = nb;
                if dec.len() != 1 {
                    return Err("multi-byte decimal delegates".to_string());
                }
            }
        }
        MdCol::Int(c) => {
            for i in 0..n {
                md_write_int(&mut blob, c, i);
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Bool(c) => {
            for i in 0..n {
                blob.extend_from_slice(if c.get_f64(i) != 0.0 { b"True" } else { b"False" });
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Str(infos) => {
            for info in infos.iter().take(n) {
                if info.null {
                    blob.extend_from_slice(na_rep.as_bytes());
                } else if escape {
                    let s = std::str::from_utf8(info.bytes())
                        .map_err(|_| "invalid utf8".to_string())?;
                    blob.extend_from_slice(escape_latex_str(s).as_bytes());
                } else {
                    blob.extend_from_slice(info.bytes());
                }
                offs.push(blob.len() as i64);
            }
        }
        MdCol::DateTime(c) => {
            for i in 0..n {
                let v = md_col_i64(c, i);
                if v == i64::MIN {
                    blob.extend_from_slice(na_rep.as_bytes());
                } else {
                    write_datetime_ns(&mut blob, v, dt_frac_digits(v));
                }
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Timedelta(c) => {
            for i in 0..n {
                let v = md_col_i64(c, i);
                if v == i64::MIN {
                    blob.extend_from_slice(na_rep.as_bytes());
                } else {
                    write_timedelta_long(&mut blob, v);
                }
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Tz(wall, offs_col) => {
            for i in 0..n {
                let v = md_col_i64(wall, i);
                if v == i64::MIN {
                    blob.extend_from_slice(na_rep.as_bytes());
                } else {
                    write_datetime_ns(&mut blob, v, dt_frac_digits(v));
                    let off = md_col_i64(offs_col, i);
                    blob.push(if off < 0 { b'-' } else { b'+' });
                    let mins = off.unsigned_abs() / 60;
                    push_u64_padded(&mut blob, mins / 60, 2);
                    blob.push(b':');
                    push_u64_padded(&mut blob, mins % 60, 2);
                }
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Boxed(c) => {
            for i in 0..n {
                let code = md_col_i64(c, i);
                if code >= 0 && (code as usize) < box_tokens.len() {
                    blob.extend_from_slice(box_tokens[code as usize].as_bytes());
                }
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Date(c, val, voff) => {
            for i in 0..n {
                if html_is_null(*val, *voff, i) {
                    blob.extend_from_slice(na_rep.as_bytes());
                } else {
                    write_date_days(&mut blob, md_col_i64(c, i), true);
                }
                offs.push(blob.len() as i64);
            }
        }
    }
    Ok((blob, offs))
}

/// Format a pandas-style LaTeX table (see module comment above).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn format_latex<'py>(
    py: Python<'py>,
    longtable: bool,
    caption_kind: i64,
    caption: String,
    caption_short: String,
    has_label: bool,
    label: String,
    has_position: bool,
    position: String,
    column_format: String,
    escape: bool,
    na_rep: String,
    decimal: String,
    bold_rows: bool,
    multirow: bool,
    multicol_naive: bool,
    naive_left: bool,
    multicol_align: String,
    head_rows: Vec<Vec<(i64, i64, i64, i64, String, bool)>>,
    body_rows: Vec<Vec<(i64, i64, i64, i64, String, bool)>>,
    clines: Vec<(i64, Vec<String>)>,
    col_kinds: Vec<i64>,
    num_arrays: Vec<Bound<'py, PyAny>>,
    num_validity: Vec<Bound<'py, PyAny>>,
    num_has_val: Vec<bool>,
    num_voffs: Vec<i64>,
    str_offs: Vec<Bound<'py, PyAny>>,
    str_datas: Vec<Bound<'py, PyAny>>,
    str_vals: Vec<Bound<'py, PyAny>>,
    str_has: Vec<bool>,
    str_voffs: Vec<i64>,
    box_tokens: Vec<String>,
    nrows: i64,
    prec: i64,
) -> PyResult<Bound<'py, PyBytes>> {
    let bad = |m: &str| PyValueError::new_err(format!("format_latex: {m}"));
    if nrows < 0 {
        return Err(bad("bad args"));
    }
    let n = nrows as usize;
    let nspec = col_kinds.len();
    let fspec = MdFloatSpec {
        sign: 0,
        alt: false,
        zero: false,
        width: 0,
        group: 0,
        prec: Some(prec.max(0) as usize),
        ty: b'f',
    };
    let nbufs: Vec<ColBuf> =
        num_arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let ncols_slices: Vec<ColSlice<'_>> = nbufs.iter().map(col_slice).collect();
    if ncols_slices.iter().any(|c| c.len() != n) {
        return Err(bad("numeric length mismatch"));
    }
    let mut val_bufs: Vec<Option<PyBuffer<u8>>> = Vec::with_capacity(num_validity.len());
    for i in 0..num_validity.len() {
        if num_has_val.get(i).copied().unwrap_or(false) {
            val_bufs.push(Some(
                PyBuffer::<u8>::get_bound(&num_validity[i]).map_err(|_| bad("bad validity"))?,
            ));
        } else {
            val_bufs.push(None);
        }
    }
    let mut sbufs: Vec<(PyBuffer<i32>, PyBuffer<u8>, Option<PyBuffer<u8>>)> = Vec::new();
    for i in 0..str_offs.len() {
        let off =
            PyBuffer::<i32>::get_bound(&str_offs[i]).map_err(|_| bad("bad string offsets"))?;
        let data =
            PyBuffer::<u8>::get_bound(&str_datas[i]).map_err(|_| bad("bad string data"))?;
        let val = if str_has[i] {
            Some(PyBuffer::<u8>::get_bound(&str_vals[i]).map_err(|_| bad("bad string validity"))?)
        } else {
            None
        };
        sbufs.push((off, data, val));
    }
    let str_infos: Vec<Vec<KeyInfo>> = sbufs
        .iter()
        .zip(str_voffs.iter())
        .map(|((o, d, v), &vo)| arrow_infos(o, d, v.as_ref(), vo.max(0) as usize))
        .collect();
    if str_infos.iter().any(|c| c.len() != n) {
        return Err(bad("string length mismatch"));
    }
    let _keep = (&nbufs, &val_bufs, &sbufs);
    let mut specs: Vec<MdCol<'_>> = Vec::with_capacity(nspec);
    {
        let mut num_i = 0usize;
        let mut str_i = 0usize;
        for &kind in &col_kinds {
            match kind {
                0 => {
                    specs.push(MdCol::Float(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                1 => {
                    specs.push(MdCol::Int(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                2 => {
                    specs.push(MdCol::Bool(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                3 => {
                    specs.push(MdCol::Str(&str_infos[str_i]));
                    str_i += 1;
                }
                4 => {
                    specs.push(MdCol::DateTime(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                5 => {
                    specs.push(MdCol::Timedelta(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                6 => {
                    specs.push(MdCol::Tz(
                        ncols_slices[num_i].clone(),
                        ncols_slices[num_i + 1].clone(),
                    ));
                    num_i += 2;
                }
                7 => {
                    specs.push(MdCol::Boxed(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                8 => {
                    let (v, vo) = html_val_slice(&val_bufs, num_i, &num_voffs);
                    specs.push(MdCol::Date(ncols_slices[num_i].clone(), v, vo));
                    num_i += 1;
                }
                _ => return Err(bad("bad column kind")),
            }
        }
        if num_i != ncols_slices.len() || str_i != str_infos.len() {
            return Err(bad("buffer count mismatch"));
        }
    }
    let formatted: Vec<(Vec<u8>, Vec<i64>)> = get_pool().install(|| {
        specs
            .par_iter()
            .map(|spec| {
                latex_format_one(spec, n, &fspec, &na_rep, &decimal, escape, &box_tokens)
            })
            .collect::<Result<Vec<_>, String>>()
    })
    .map_err(|e| bad(&e))?;
    let tok = |spec_idx: i64, row: usize| -> &[u8] {
        let si = spec_idx as usize;
        if si >= formatted.len() {
            return b"";
        }
        let (blob, offs) = &formatted[si];
        if row >= offs.len().saturating_sub(1) {
            return b"";
        }
        &blob[offs[row] as usize..offs[row + 1] as usize]
    };
    let render_cell = |out: &mut Vec<u8>, kind: i64, spec_idx: i64, colspan: i64, rowspan: i64, literal: &str, bold: bool, row: usize, is_head: bool| {
        let text_bytes: Vec<u8> = if kind == 0 {
            tok(spec_idx, row).to_vec()
        } else {
            literal.as_bytes().to_vec()
        };
        let mut text: Vec<u8> = text_bytes;
        if bold && bold_rows {
            let mut nb: Vec<u8> = Vec::with_capacity(text.len() + 16);
            nb.extend_from_slice(b"\\textbf{");
            nb.extend_from_slice(&text);
            nb.push(b'}');
            text = nb;
        }
        if is_head && colspan > 1 {
            if multicol_naive {
                if naive_left {
                    out.extend_from_slice(&text);
                    for _ in 1..colspan {
                        out.extend_from_slice(b" &");
                    }
                } else {
                    for _ in 1..colspan {
                        out.extend_from_slice(b"& ");
                    }
                    out.extend_from_slice(&text);
                }
                return;
            }
            out.extend_from_slice(
                format!("\\multicolumn{{{}}}{{{}}}{{", colspan, multicol_align).as_bytes(),
            );
            out.extend_from_slice(&text);
            out.push(b'}');
            return;
        }
        if !is_head && rowspan > 1 && multirow {
            out.extend_from_slice(
                format!("\\multirow[t]{{{}}}{{*}}{{", rowspan).as_bytes(),
            );
            out.extend_from_slice(&text);
            out.push(b'}');
            return;
        }
        out.extend_from_slice(&text);
    };
    let mut lines: Vec<Vec<u8>> = Vec::new();
    let wrap = caption_kind > 0 || has_label || has_position;
    if !longtable && wrap {
        let mut l: Vec<u8> = Vec::new();
        l.extend_from_slice(b"\\begin{table}");
        if has_position {
            l.push(b'[');
            l.extend_from_slice(position.as_bytes());
            l.push(b']');
        }
        lines.push(l);
        if caption_kind == 1 {
            let mut l: Vec<u8> = Vec::new();
            l.extend_from_slice(b"\\caption{");
            l.extend_from_slice(caption.as_bytes());
            l.extend_from_slice(b"}");
            lines.push(l);
        } else if caption_kind == 2 {
            let mut l: Vec<u8> = Vec::new();
            l.extend_from_slice(b"\\caption[");
            l.extend_from_slice(caption_short.as_bytes());
            l.extend_from_slice(b"]{");
            l.extend_from_slice(caption.as_bytes());
            l.extend_from_slice(b"}");
            lines.push(l);
        }
        if has_label {
            let mut l: Vec<u8> = Vec::new();
            l.extend_from_slice(b"\\label{");
            l.extend_from_slice(label.as_bytes());
            l.extend_from_slice(b"}");
            lines.push(l);
        }
    }
    let head_lines = |lines: &mut Vec<Vec<u8>>| {
        for row in &head_rows {
            let mut l: Vec<u8> = Vec::new();
            for (ci, (kind, spec_idx, colspan, rowspan, literal, bold)) in
                row.iter().enumerate()
            {
                if ci > 0 {
                    l.extend_from_slice(b" & ");
                }
                render_cell(&mut l, *kind, *spec_idx, *colspan, *rowspan, literal, *bold, 0, true);
            }
            l.extend_from_slice(b" \\\\");
            lines.push(l);
        }
    };
    if longtable {
        let mut l: Vec<u8> = Vec::new();
        l.extend_from_slice(b"\\begin{longtable}");
        if has_position {
            l.push(b'[');
            l.extend_from_slice(position.as_bytes());
            l.push(b']');
        }
        l.push(b'{');
        l.extend_from_slice(column_format.as_bytes());
        l.push(b'}');
        lines.push(l);
        if caption_kind > 0 {
            let mut l: Vec<u8> = Vec::new();
            if caption_kind == 2 {
                l.extend_from_slice(b"\\caption[");
                l.extend_from_slice(caption_short.as_bytes());
                l.extend_from_slice(b"]{");
            } else {
                l.extend_from_slice(b"\\caption{");
            }
            l.extend_from_slice(caption.as_bytes());
            l.push(b'}');
            if has_label {
                l.extend_from_slice(b" \\label{");
                l.extend_from_slice(label.as_bytes());
                l.push(b'}');
            }
            l.extend_from_slice(b" \\\\");
            lines.push(l);
        } else if has_label {
            let mut l: Vec<u8> = Vec::new();
            l.extend_from_slice(b"\\label{");
            l.extend_from_slice(label.as_bytes());
            l.extend_from_slice(b"} \\\\");
            lines.push(l);
        }
        lines.push(b"\\toprule".to_vec());
        head_lines(&mut lines);
        lines.push(b"\\midrule".to_vec());
        lines.push(b"\\endfirsthead".to_vec());
        if caption_kind > 0 {
            let mut l: Vec<u8> = Vec::new();
            l.extend_from_slice(b"\\caption[]{");
            l.extend_from_slice(caption.as_bytes());
            l.extend_from_slice(b"} \\\\");
            lines.push(l);
        }
        lines.push(b"\\toprule".to_vec());
        head_lines(&mut lines);
        lines.push(b"\\midrule".to_vec());
        lines.push(b"\\endhead".to_vec());
        lines.push(b"\\midrule".to_vec());
        let total_cols = {
            let mut tc: Vec<u8> = Vec::new();
            tc.extend_from_slice(b"\\multicolumn{");
            let ntot = body_rows.first().map(|r| r.len()).unwrap_or(0);
            tc.extend_from_slice(ntot.to_string().as_bytes());
            tc.extend_from_slice(b"}{r}{Continued on next page} \\\\");
            tc
        };
        lines.push(total_cols);
        lines.push(b"\\midrule".to_vec());
        lines.push(b"\\endfoot".to_vec());
        lines.push(b"\\bottomrule".to_vec());
        lines.push(b"\\endlastfoot".to_vec());
    } else {
        let mut l: Vec<u8> = Vec::new();
        l.extend_from_slice(b"\\begin{tabular}{");
        l.extend_from_slice(column_format.as_bytes());
        l.push(b'}');
        lines.push(l);
        lines.push(b"\\toprule".to_vec());
        head_lines(&mut lines);
        lines.push(b"\\midrule".to_vec());
    }
    for (ri, row) in body_rows.iter().enumerate() {
        let mut l: Vec<u8> = Vec::new();
        for (ci, (kind, spec_idx, colspan, rowspan, literal, bold)) in row.iter().enumerate() {
            if ci > 0 {
                l.extend_from_slice(b" & ");
            }
            render_cell(&mut l, *kind, *spec_idx, *colspan, *rowspan, literal, *bold, ri, false);
        }
        l.extend_from_slice(b" \\\\");
        lines.push(l);
        let key = (ri as i64) + 1;
        for (ck, cvals) in &clines {
            if *ck == key {
                let mut cl: Vec<u8> = Vec::new();
                for (i, cv) in cvals.iter().enumerate() {
                    if i > 0 {
                        cl.push(b' ');
                    }
                    cl.extend_from_slice(cv.as_bytes());
                }
                lines.push(cl);
            }
        }
    }
    if longtable {
        lines.push(b"\\end{longtable}".to_vec());
    } else {
        lines.push(b"\\bottomrule".to_vec());
        lines.push(b"\\end{tabular}".to_vec());
        if wrap {
            lines.push(b"\\end{table}".to_vec());
        }
    }
    let mut out: Vec<u8> = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        if i > 0 {
            out.push(b'\n');
        }
        out.extend_from_slice(l);
    }
    out.push(b'\n');
    Ok(PyBytes::new_bound(py, &out))
}

// ---------- XML writer (pandas to_xml lxml subset) ----------
//
// Byte-parity target: lxml tostring output of pandas'
// LxmlXMLFormatter (pretty/compact, namespaces via nsmap,
// attr/elem columns, na_rep fillna semantics). Cell kinds mirror
// format_latex via latex_format_one with an empty float spec
// (Python str(float) repr); missing values arrive as the
// "\x00NA" marker token (or na_rep when set) and render as
// empty elements / omitted attributes.

fn xml_escape_text(out: &mut Vec<u8>, s: &[u8]) {
    for &b in s {
        match b {
            b'&' => out.extend_from_slice(b"&amp;"),
            b'<' => out.extend_from_slice(b"&lt;"),
            b'>' => out.extend_from_slice(b"&gt;"),
            b'\r' => out.extend_from_slice(b"&#13;"),
            _ => out.push(b),
        }
    }
}

fn xml_escape_attr(out: &mut Vec<u8>, s: &[u8]) {
    for &b in s {
        match b {
            b'&' => out.extend_from_slice(b"&amp;"),
            b'<' => out.extend_from_slice(b"&lt;"),
            b'>' => out.extend_from_slice(b"&gt;"),
            b'"' => out.extend_from_slice(b"&quot;"),
            b'\t' => out.extend_from_slice(b"&#9;"),
            b'\n' => out.extend_from_slice(b"&#10;"),
            b'\r' => out.extend_from_slice(b"&#13;"),
            _ => out.push(b),
        }
    }
}

const XML_NA_MARKER: &[u8] = b"\x00NA";

/// Format a pandas-style XML document (lxml subset above).
/// cells_plan entries: (spec_idx, flat_name, is_attr).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn format_xml<'py>(
    py: Python<'py>,
    decl: bool,
    pretty: bool,
    root_tag: String,
    row_tag: String,
    root_attrs: Vec<(String, String)>,
    col_qprefix: String,
    cells_plan: Vec<(i64, String, bool)>,
    col_kinds: Vec<i64>,
    num_arrays: Vec<Bound<'py, PyAny>>,
    num_validity: Vec<Bound<'py, PyAny>>,
    num_has_val: Vec<bool>,
    num_voffs: Vec<i64>,
    str_offs: Vec<Bound<'py, PyAny>>,
    str_datas: Vec<Bound<'py, PyAny>>,
    str_vals: Vec<Bound<'py, PyAny>>,
    str_has: Vec<bool>,
    str_voffs: Vec<i64>,
    box_tokens: Vec<String>,
    na_rep: String,
    use_marker: bool,
    nrows: i64,
) -> PyResult<Bound<'py, PyBytes>> {
    let bad = |m: &str| PyValueError::new_err(format!("format_xml: {m}"));
    if nrows < 0 {
        return Err(bad("bad args"));
    }
    let n = nrows as usize;
    let fspec = MdFloatSpec::default();
    let na_tok: &str = if use_marker { "\u{0}NA" } else { &na_rep };
    let nbufs: Vec<ColBuf> =
        num_arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let ncols_slices: Vec<ColSlice<'_>> = nbufs.iter().map(col_slice).collect();
    if ncols_slices.iter().any(|c| c.len() != n) {
        return Err(bad("numeric length mismatch"));
    }
    let mut val_bufs: Vec<Option<PyBuffer<u8>>> = Vec::with_capacity(num_validity.len());
    for i in 0..num_validity.len() {
        if num_has_val.get(i).copied().unwrap_or(false) {
            val_bufs.push(Some(
                PyBuffer::<u8>::get_bound(&num_validity[i]).map_err(|_| bad("bad validity"))?,
            ));
        } else {
            val_bufs.push(None);
        }
    }
    let mut sbufs: Vec<(PyBuffer<i32>, PyBuffer<u8>, Option<PyBuffer<u8>>)> = Vec::new();
    for i in 0..str_offs.len() {
        let off =
            PyBuffer::<i32>::get_bound(&str_offs[i]).map_err(|_| bad("bad string offsets"))?;
        let data =
            PyBuffer::<u8>::get_bound(&str_datas[i]).map_err(|_| bad("bad string data"))?;
        let val = if str_has[i] {
            Some(PyBuffer::<u8>::get_bound(&str_vals[i]).map_err(|_| bad("bad string validity"))?)
        } else {
            None
        };
        sbufs.push((off, data, val));
    }
    let str_infos: Vec<Vec<KeyInfo>> = sbufs
        .iter()
        .zip(str_voffs.iter())
        .map(|((o, d, v), &vo)| arrow_infos(o, d, v.as_ref(), vo.max(0) as usize))
        .collect();
    if str_infos.iter().any(|c| c.len() != n) {
        return Err(bad("string length mismatch"));
    }
    let _keep = (&nbufs, &val_bufs, &sbufs);
    let mut specs: Vec<MdCol<'_>> = Vec::new();
    {
        let mut num_i = 0usize;
        let mut str_i = 0usize;
        for &kind in &col_kinds {
            match kind {
                0 => {
                    specs.push(MdCol::Float(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                1 => {
                    specs.push(MdCol::Int(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                2 => {
                    specs.push(MdCol::Bool(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                3 => {
                    specs.push(MdCol::Str(&str_infos[str_i]));
                    str_i += 1;
                }
                4 => {
                    specs.push(MdCol::DateTime(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                5 => {
                    specs.push(MdCol::Timedelta(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                6 => {
                    specs.push(MdCol::Tz(
                        ncols_slices[num_i].clone(),
                        ncols_slices[num_i + 1].clone(),
                    ));
                    num_i += 2;
                }
                7 => {
                    specs.push(MdCol::Boxed(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                8 => {
                    let (v, vo) = html_val_slice(&val_bufs, num_i, &num_voffs);
                    specs.push(MdCol::Date(ncols_slices[num_i].clone(), v, vo));
                    num_i += 1;
                }
                _ => return Err(bad("bad column kind")),
            }
        }
        if num_i != ncols_slices.len() || str_i != str_infos.len() {
            return Err(bad("buffer count mismatch"));
        }
    }
    let formatted: Vec<(Vec<u8>, Vec<i64>)> = get_pool().install(|| {
        specs
            .par_iter()
            .map(|spec| {
                latex_format_one(spec, n, &fspec, na_tok, ".", false, &box_tokens)
            })
            .collect::<Result<Vec<_>, String>>()
    })
    .map_err(|e| bad(&e))?;
    // control-char scan (lxml rejects invalid XML chars)
    for (blob, _) in &formatted {
        for &b in blob {
            if b < 0x20 && b != b'\t' && b != b'\n' && b != b'\r' && b != 0 {
                return Err(bad("control char delegates"));
            }
        }
    }
    let tok = |spec_idx: i64, row: usize| -> &[u8] {
        let si = spec_idx as usize;
        if si >= formatted.len() {
            return b"";
        }
        let (blob, offs) = &formatted[si];
        if row >= offs.len().saturating_sub(1) {
            return b"";
        }
        &blob[offs[row] as usize..offs[row + 1] as usize]
    };
    let mut out: Vec<u8> = Vec::new();
    if decl {
        out.extend_from_slice(b"<?xml version='1.0' encoding='utf-8'?>\n");
    }
    let root_open = {
        let mut s: Vec<u8> = Vec::new();
        s.push(b'<');
        s.extend_from_slice(root_tag.as_bytes());
        for (k, v) in &root_attrs {
            s.push(b' ');
            s.extend_from_slice(k.as_bytes());
            s.extend_from_slice(b"=\"");
            xml_escape_attr(&mut s, v.as_bytes());
            s.push(b'"');
        }
        s
    };
    let has_elems = cells_plan.iter().any(|c| !c.2);
    if n == 0 {
        // unreachable via Python gate (pandas errors), defensive
        out.extend_from_slice(&root_open);
        out.extend_from_slice(b"/>");
        return Ok(PyBytes::new_bound(py, &out));
    }
    if pretty {
        out.extend_from_slice(&root_open);
        out.extend_from_slice(b">\n");
        for r in 0..n {
            out.extend_from_slice(b"  <");
            out.extend_from_slice(row_tag.as_bytes());
            for (spec_idx, flat, is_attr) in &cells_plan {
                if *is_attr {
                    let t = tok(*spec_idx, r);
                    if t != XML_NA_MARKER {
                        out.push(b' ');
                        out.extend_from_slice(col_qprefix.as_bytes());
                        out.extend_from_slice(flat.as_bytes());
                        out.extend_from_slice(b"=\"");
                        xml_escape_attr(&mut out, t);
                        out.push(b'"');
                    }
                }
            }
            if !has_elems {
                out.extend_from_slice(b"/>\n");
                continue;
            }
            out.extend_from_slice(b">\n");
            for (spec_idx, flat, is_attr) in &cells_plan {
                if *is_attr {
                    continue;
                }
                let t = tok(*spec_idx, r);
                out.extend_from_slice(b"    <");
                out.extend_from_slice(col_qprefix.as_bytes());
                out.extend_from_slice(flat.as_bytes());
                if t.is_empty() || t == XML_NA_MARKER {
                    out.extend_from_slice(b"/>\n");
                } else {
                    out.push(b'>');
                    xml_escape_text(&mut out, t);
                    out.extend_from_slice(b"</");
                    out.extend_from_slice(col_qprefix.as_bytes());
                    out.extend_from_slice(flat.as_bytes());
                    out.extend_from_slice(b">\n");
                }
            }
            out.extend_from_slice(b"  </");
            out.extend_from_slice(row_tag.as_bytes());
            out.extend_from_slice(b">\n");
        }
        out.extend_from_slice(b"</");
        out.extend_from_slice(root_tag.as_bytes());
        out.push(b'>');
    } else {
        out.extend_from_slice(&root_open);
        out.push(b'>');
        for r in 0..n {
            out.push(b'<');
            out.extend_from_slice(row_tag.as_bytes());
            for (spec_idx, flat, is_attr) in &cells_plan {
                if *is_attr {
                    let t = tok(*spec_idx, r);
                    if t != XML_NA_MARKER {
                        out.push(b' ');
                        out.extend_from_slice(col_qprefix.as_bytes());
                        out.extend_from_slice(flat.as_bytes());
                        out.extend_from_slice(b"=\"");
                        xml_escape_attr(&mut out, t);
                        out.push(b'"');
                    }
                }
            }
            if !has_elems {
                out.extend_from_slice(b"/>");
                continue;
            }
            out.push(b'>');
            for (spec_idx, flat, is_attr) in &cells_plan {
                if *is_attr {
                    continue;
                }
                let t = tok(*spec_idx, r);
                out.push(b'<');
                out.extend_from_slice(col_qprefix.as_bytes());
                out.extend_from_slice(flat.as_bytes());
                if t.is_empty() || t == XML_NA_MARKER {
                    out.extend_from_slice(b"/>");
                } else {
                    out.push(b'>');
                    xml_escape_text(&mut out, t);
                    out.extend_from_slice(b"</");
                    out.extend_from_slice(col_qprefix.as_bytes());
                    out.extend_from_slice(flat.as_bytes());
                    out.push(b'>');
                }
            }
            out.extend_from_slice(b"</");
            out.extend_from_slice(row_tag.as_bytes());
            out.push(b'>');
        }
        out.extend_from_slice(b"</");
        out.extend_from_slice(root_tag.as_bytes());
        out.push(b'>');
    }
    Ok(PyBytes::new_bound(py, &out))
}

// ---------- Excel writer (pandas to_excel openpyxl subset) ----------
//
// Byte-parity target is cell-level read-back parity via openpyxl
// (xlsx containers carry timestamps, so raw bytes differ run to
// run). Writes a minimal stored-entry zip with fixed DOS dates:
// [Content_Types].xml, rels, workbook, worksheet (inlineStr),
// styles (header bold/bordered, datetime/timedelta/date
// number formats). Cell kinds mirror format_latex; tokens carry
// a 1-byte type prefix: n numeric, s string, b bool, d datetime
// serial, t timedelta serial, a date serial, e empty.

fn excel_serial_from_ns(v: i64) -> String {
    // openpyxl to_excel: days since 1899-12-30 (with the
    // 1900 leap-bug adjustment) + time_to_days(dt).
    let total_us = v.div_euclid(1_000);
    let mut days = total_us.div_euclid(86_400_000_000u128 as i64) + 25_569;
    if days > 0 && days <= 60 {
        days -= 1;
    }
    let tod_us = total_us.rem_euclid(86_400_000_000u128 as i64);
    let secs = (tod_us / 1_000_000) as f64 + (tod_us % 1_000_000) as f64 / 1_000_000.0;
    let serial = days as f64 + secs / 86_400.0;
    let mut out: Vec<u8> = Vec::new();
    write_py_float(&mut out, serial);
    String::from_utf8(out).unwrap_or_default()
}

fn excel_serial_timedelta_us(total_us: i128) -> String {
    let days = total_us.div_euclid(86_400_000_000u128 as i128);
    let rem = total_us.rem_euclid(86_400_000_000u128 as i128);
    let secs = (rem / 1_000_000) as f64 + (rem % 1_000_000) as f64 / 1_000_000.0;
    let total = days as f64 * 86_400.0 + secs;
    let serial = total / 86_400.0;
    let mut out: Vec<u8> = Vec::new();
    write_py_float(&mut out, serial);
    String::from_utf8(out).unwrap_or_default()
}

fn excel_format_one(
    col: &MdCol<'_>,
    n: usize,
    na_rep: &str,
    use_marker: bool,
    box_tokens: &[String],
) -> Result<(Vec<u8>, Vec<i64>), String> {
    let na_tok: &str = if use_marker { "\u{0}NA" } else { na_rep };
    let mut blob: Vec<u8> = Vec::new();
    let mut offs: Vec<i64> = Vec::with_capacity(n + 1);
    offs.push(0);
    let push_tok = |blob: &mut Vec<u8>, ty: u8, text: &[u8]| {
        blob.push(ty);
        blob.extend_from_slice(text);
    };
    match col {
        MdCol::Float(c) => {
            for i in 0..n {
                let v = c.get_f64(i);
                if v.is_nan() {
                    if use_marker {
                        push_tok(&mut blob, b'e', b"");
                    } else {
                        push_tok(&mut blob, b's', na_rep.as_bytes());
                    }
                } else if v.is_infinite() {
                    push_tok(&mut blob, b's', if v > 0.0 { b"inf" } else { b"-inf" });
                } else {
                    blob.push(b'n');
                    write_py_float(&mut blob, v);
                }
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Int(c) => {
            for i in 0..n {
                blob.push(b'n');
                md_write_int(&mut blob, c, i);
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Bool(c) => {
            for i in 0..n {
                blob.push(b'b');
                blob.extend_from_slice(if c.get_f64(i) != 0.0 { b"1" } else { b"0" });
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Str(infos) => {
            for info in infos.iter().take(n) {
                if info.null {
                    if use_marker {
                        push_tok(&mut blob, b'e', b"");
                    } else {
                        push_tok(&mut blob, b's', na_rep.as_bytes());
                    }
                } else {
                    push_tok(&mut blob, b's', info.bytes());
                }
                offs.push(blob.len() as i64);
            }
        }
        MdCol::DateTime(c) => {
            for i in 0..n {
                let v = md_col_i64(c, i);
                if v == i64::MIN {
                    if use_marker {
                        push_tok(&mut blob, b'e', b"");
                    } else {
                        push_tok(&mut blob, b's', na_rep.as_bytes());
                    }
                } else {
                    push_tok(&mut blob, b'd', excel_serial_from_ns(v).as_bytes());
                }
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Timedelta(c) => {
            for i in 0..n {
                let v = md_col_i64(c, i);
                if v == i64::MIN {
                    if use_marker {
                        push_tok(&mut blob, b'e', b"");
                    } else {
                        push_tok(&mut blob, b's', na_rep.as_bytes());
                    }
                } else {
                    push_tok(&mut blob, b't', excel_serial_timedelta_us(v as i128).as_bytes());
                }
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Tz(_, _) => {
            return Err("tz delegates".to_string());
        }
        MdCol::Boxed(c) => {
            for i in 0..n {
                let code = md_col_i64(c, i);
                if code >= 0 && (code as usize) < box_tokens.len() {
                    blob.extend_from_slice(box_tokens[code as usize].as_bytes());
                }
                offs.push(blob.len() as i64);
            }
        }
        MdCol::Date(c, val, voff) => {
            for i in 0..n {
                if html_is_null(*val, *voff, i) {
                    if use_marker {
                        push_tok(&mut blob, b'e', b"");
                    } else {
                        push_tok(&mut blob, b's', na_rep.as_bytes());
                    }
                } else {
                    let days = md_col_i64(c, i) + 25_569;
                    let mut s: Vec<u8> = Vec::new();
                    write_py_float(&mut s, days as f64);
                    push_tok(&mut blob, b'a', &s);
                }
                offs.push(blob.len() as i64);
            }
        }
    }
    let _ = na_tok;
    Ok((blob, offs))
}

fn xl_col_letter(mut col: i64) -> String {
    let mut s: Vec<u8> = Vec::new();
    while col > 0 {
        let rem = ((col - 1) % 26) as u8;
        s.push(b'A' + rem);
        col = (col - 1) / 26;
    }
    s.reverse();
    String::from_utf8(s).unwrap_or_default()
}

fn xl_crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (0u32.wrapping_sub(crc & 1)));
        }
    }
    crc ^ 0xFFFF_FFFF
}

fn xl_escape_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(c),
        }
    }
    out
}

fn xl_escape_text(out: &mut Vec<u8>, s: &[u8]) {
    for &b in s {
        match b {
            b'&' => out.extend_from_slice(b"&amp;"),
            b'<' => out.extend_from_slice(b"&lt;"),
            b'>' => out.extend_from_slice(b"&gt;"),
            _ => out.push(b),
        }
    }
}

const XL_STYLES: &str = concat!(
    r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>"#,
    r#"<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">"#,
    r#"<numFmts count="2"><numFmt numFmtId="164" formatCode="YYYY-MM-DD HH:MM:SS"/><numFmt numFmtId="165" formatCode="YYYY-MM-DD"/></numFmts>"#,
    r#"<fonts count="2"><font><name val="Calibri"/><family val="2"/><color theme="1"/><sz val="11"/><scheme val="minor"/></font><font><b val="1"/></font></fonts>"#,
    r#"<fills count="2"><fill><patternFill/></fill><fill><patternFill patternType="gray125"/></fill></fills>"#,
    r#"<borders count="2"><border><left/><right/><top/><bottom/><diagonal/></border><border><left style="thin"/><right style="thin"/><bottom style="thin"/><diagonal/></border></borders>"#,
    r#"<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>"#,
    r#"<cellXfs count="5">"#,
    r#"<xf numFmtId="0" fontId="0" fillId="0" borderId="0" pivotButton="0" quotePrefix="0" xfId="0"/>"#,
    r#"<xf numFmtId="0" fontId="1" fillId="0" borderId="1" applyAlignment="1" pivotButton="0" quotePrefix="0" xfId="0"><alignment horizontal="center" vertical="top"/></xf>"#,
    r#"<xf numFmtId="164" fontId="0" fillId="0" borderId="0" pivotButton="0" quotePrefix="0" xfId="0"/>"#,
    r#"<xf numFmtId="1" fontId="0" fillId="0" borderId="0" pivotButton="0" quotePrefix="0" xfId="0"/>"#,
    r#"<xf numFmtId="165" fontId="0" fillId="0" borderId="0" pivotButton="0" quotePrefix="0" xfId="0"/>"#,
    r#"</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0" hidden="0"/></cellStyles></styleSheet>"#
);

fn xl_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    let mut central: Vec<u8> = Vec::new();
    for (name, data) in entries {
        let crc = xl_crc32(data);
        let size = data.len() as u32;
        let offset = out.len() as u32;
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0x21u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);
        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0x21u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&(name.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name.as_bytes());
    }
    let cd_offset = out.len() as u32;
    out.extend_from_slice(&central);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(central.len() as u32).to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

/// Format a pandas-style xlsx workbook (openpyxl subset above).
/// cells entries: (row1based, col1based, spec_idx, literal, style,
/// merge_end_row, merge_end_col); spec_idx -1 = literal cell whose
/// text starts with the type char (n/s/b/d/t/a/e).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn format_excel<'py>(
    py: Python<'py>,
    sheet_name: String,
    freeze_row: i64,
    freeze_col: i64,
    cells: Vec<(i64, i64, i64, i64, String, i64, i64, i64)>,
    col_kinds: Vec<i64>,
    num_arrays: Vec<Bound<'py, PyAny>>,
    num_validity: Vec<Bound<'py, PyAny>>,
    num_has_val: Vec<bool>,
    num_voffs: Vec<i64>,
    str_offs: Vec<Bound<'py, PyAny>>,
    str_datas: Vec<Bound<'py, PyAny>>,
    str_vals: Vec<Bound<'py, PyAny>>,
    str_has: Vec<bool>,
    str_voffs: Vec<i64>,
    box_tokens: Vec<String>,
    na_rep: String,
    nrows: i64,
) -> PyResult<Bound<'py, PyBytes>> {
    let bad = |m: &str| PyValueError::new_err(format!("format_excel: {m}"));
    if nrows < 0 {
        return Err(bad("bad args"));
    }
    let n = nrows as usize;
    let use_marker = na_rep.is_empty();
    let nbufs: Vec<ColBuf> =
        num_arrays.iter().map(column_buf).collect::<PyResult<Vec<ColBuf>>>()?;
    let ncols_slices: Vec<ColSlice<'_>> = nbufs.iter().map(col_slice).collect();
    if ncols_slices.iter().any(|c| c.len() != n) {
        return Err(bad("numeric length mismatch"));
    }
    let mut val_bufs: Vec<Option<PyBuffer<u8>>> = Vec::with_capacity(num_validity.len());
    for i in 0..num_validity.len() {
        if num_has_val.get(i).copied().unwrap_or(false) {
            val_bufs.push(Some(
                PyBuffer::<u8>::get_bound(&num_validity[i]).map_err(|_| bad("bad validity"))?,
            ));
        } else {
            val_bufs.push(None);
        }
    }
    let mut sbufs: Vec<(PyBuffer<i32>, PyBuffer<u8>, Option<PyBuffer<u8>>)> = Vec::new();
    for i in 0..str_offs.len() {
        let off =
            PyBuffer::<i32>::get_bound(&str_offs[i]).map_err(|_| bad("bad string offsets"))?;
        let data =
            PyBuffer::<u8>::get_bound(&str_datas[i]).map_err(|_| bad("bad string data"))?;
        let val = if str_has[i] {
            Some(PyBuffer::<u8>::get_bound(&str_vals[i]).map_err(|_| bad("bad string validity"))?)
        } else {
            None
        };
        sbufs.push((off, data, val));
    }
    let str_infos: Vec<Vec<KeyInfo>> = sbufs
        .iter()
        .zip(str_voffs.iter())
        .map(|((o, d, v), &vo)| arrow_infos(o, d, v.as_ref(), vo.max(0) as usize))
        .collect();
    if str_infos.iter().any(|c| c.len() != n) {
        return Err(bad("string length mismatch"));
    }
    let _keep = (&nbufs, &val_bufs, &sbufs);
    let mut specs: Vec<MdCol<'_>> = Vec::new();
    {
        let mut num_i = 0usize;
        let mut str_i = 0usize;
        for &kind in &col_kinds {
            match kind {
                0 => {
                    specs.push(MdCol::Float(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                1 => {
                    specs.push(MdCol::Int(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                2 => {
                    specs.push(MdCol::Bool(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                3 => {
                    specs.push(MdCol::Str(&str_infos[str_i]));
                    str_i += 1;
                }
                4 => {
                    specs.push(MdCol::DateTime(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                5 => {
                    specs.push(MdCol::Timedelta(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                6 => {
                    specs.push(MdCol::Tz(
                        ncols_slices[num_i].clone(),
                        ncols_slices[num_i + 1].clone(),
                    ));
                    num_i += 2;
                }
                7 => {
                    specs.push(MdCol::Boxed(ncols_slices[num_i].clone()));
                    num_i += 1;
                }
                8 => {
                    let (v, vo) = html_val_slice(&val_bufs, num_i, &num_voffs);
                    specs.push(MdCol::Date(ncols_slices[num_i].clone(), v, vo));
                    num_i += 1;
                }
                _ => return Err(bad("bad column kind")),
            }
        }
        if num_i != ncols_slices.len() || str_i != str_infos.len() {
            return Err(bad("buffer count mismatch"));
        }
    }
    let formatted: Vec<(Vec<u8>, Vec<i64>)> = get_pool().install(|| {
        specs
            .par_iter()
            .map(|spec| excel_format_one(spec, n, &na_rep, use_marker, &box_tokens))
            .collect::<Result<Vec<_>, String>>()
    })
    .map_err(|e| bad(&e))?;
    // control-char scan over string-ish tokens (type s/a/d/t/n/b text)
    for (blob, offs) in &formatted {
        for w in offs.windows(2) {
            let tok = &blob[w[0] as usize..w[1] as usize];
            if tok.is_empty() {
                continue;
            }
            let ty = tok[0];
            if ty == b's' || ty == b'n' {
                for &b in &tok[1..] {
                    if b < 0x20 && b != b'\t' && b != b'\n' && b != b'\r' {
                        return Err(bad("control char delegates"));
                    }
                }
            }
        }
    }
    let tok = |spec_idx: i64, row: usize| -> &[u8] {
        let si = spec_idx as usize;
        if si >= formatted.len() || row >= n {
            return b"e";
        }
        let (blob, offs) = &formatted[si];
        if row >= offs.len().saturating_sub(1) {
            return b"e";
        }
        &blob[offs[row] as usize..offs[row + 1] as usize]
    };
    let mut sheet: Vec<u8> = Vec::new();
    sheet.extend_from_slice(b"<worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">");
    // dimension (computed from cells + merges)
    let (mut dmin_r, mut dmin_c, mut dmax_r, mut dmax_c) = (i64::MAX, i64::MAX, 0i64, 0i64);
    for (r, c, _, _, _, _, mer, mec) in &cells {
        dmin_r = dmin_r.min(*r);
        dmin_c = dmin_c.min(*c);
        dmax_r = dmax_r.max(*r).max(if *mer >= 0 { *mer } else { *r });
        dmax_c = dmax_c.max(*c).max(if *mec >= 0 { *mec } else { *c });
    }
    if freeze_row > 0 || freeze_col > 0 {
        let tl = format!(
            "{}{}",
            xl_col_letter(freeze_col + 1),
            freeze_row + 1
        );
        sheet.extend_from_slice(b"<sheetViews><sheetView workbookViewId=\"0\">");
        sheet.extend_from_slice(b"<pane");
        if freeze_col > 0 {
            sheet.extend_from_slice(format!(" xSplit=\"{}\"", freeze_col).as_bytes());
        }
        if freeze_row > 0 {
            sheet.extend_from_slice(format!(" ySplit=\"{}\"", freeze_row).as_bytes());
        }
        sheet.extend_from_slice(b" topLeftCell=\"");
        sheet.extend_from_slice(tl.as_bytes());
        sheet.extend_from_slice(b"\" activePane=\"");
        let (pane_name, sels): (&str, Vec<&str>) = if freeze_col > 0 && freeze_row > 0 {
            ("bottomRight", vec!["topRight", "bottomLeft", "bottomRight"])
        } else if freeze_col > 0 {
            ("topRight", vec!["topRight"])
        } else {
            ("bottomLeft", vec!["bottomLeft"])
        };
        sheet.extend_from_slice(pane_name.as_bytes());
        sheet.extend_from_slice(b"\" state=\"frozen\"/>");
        for (si, sn) in sels.iter().enumerate() {
            sheet.extend_from_slice(b"<selection pane=\"");
            sheet.extend_from_slice(sn.as_bytes());
            if si == sels.len() - 1 {
                sheet.extend_from_slice(b"\" activeCell=\"A1\" sqref=\"A1\"/>");
            } else {
                sheet.extend_from_slice(b"\"/>");
            }
        }
        sheet.extend_from_slice(b"</sheetView></sheetViews>");
    }
    if dmax_r > 0 {
        sheet.extend_from_slice(b"<dimension ref=\"");
        sheet.extend_from_slice(
            format!(
                "{}{}:{}{}",
                xl_col_letter(dmin_c),
                dmin_r,
                xl_col_letter(dmax_c),
                dmax_r
            )
            .as_bytes(),
        );
        sheet.extend_from_slice(b"\"/>");
    }
    sheet.extend_from_slice(b"<sheetData>");
    let mut cur_row: i64 = -1;
    for (r, c, spec_idx, data_row, literal, style, _mer, _mec) in &cells {
        if *r != cur_row {
            if cur_row >= 0 {
                sheet.extend_from_slice(b"</row>");
            }
            sheet.extend_from_slice(format!("<row r=\"{}\">", r).as_bytes());
            cur_row = *r;
        }
        let token: &[u8] = if *spec_idx >= 0 {
            tok(*spec_idx, (*data_row).max(0) as usize)
        } else {
            literal.as_bytes()
        };
        let (ty, text): (u8, &[u8]) = if token.is_empty() {
            (b'e', b"")
        } else {
            (token[0], &token[1..])
        };
        sheet.extend_from_slice(b"<c r=\"");
        sheet.extend_from_slice(format!("{}{}", xl_col_letter(*c), r).as_bytes());
        sheet.extend_from_slice(b"\"");
        if *style > 0 {
            sheet.extend_from_slice(format!(" s=\"{}\"", style).as_bytes());
        }
        match ty {
            b'n' | b'b' | b'd' | b't' | b'a' => {
                if ty == b'b' {
                    sheet.extend_from_slice(b" t=\"b\"");
                } else {
                    sheet.extend_from_slice(b" t=\"n\"");
                }
                sheet.extend_from_slice(b"><v>");
                sheet.extend_from_slice(text);
                sheet.extend_from_slice(b"</v></c>");
            }
            b's' => {
                if text.is_empty() {
                    sheet.extend_from_slice(b" t=\"inlineStr\"></c>");
                } else {
                    sheet.extend_from_slice(b" t=\"inlineStr\"><is><t>");
                    xl_escape_text(&mut sheet, text);
                    sheet.extend_from_slice(b"</t></is></c>");
                }
            }
            _ => {
                sheet.extend_from_slice(b" t=\"inlineStr\"></c>");
            }
        }
    }
    if cur_row >= 0 {
        sheet.extend_from_slice(b"</row>");
    }
    sheet.extend_from_slice(b"</sheetData>");
    let merges: Vec<&(i64, i64, i64, i64, String, i64, i64, i64)> = cells
        .iter()
        .filter(|c| c.6 >= 0)
        .collect();
    if !merges.is_empty() {
        sheet.extend_from_slice(format!("<mergeCells count=\"{}\">", merges.len()).as_bytes());
        for (r, c, _, _, _, _, mer, mec) in &merges {
            sheet.extend_from_slice(b"<mergeCell ref=\"");
            sheet.extend_from_slice(
                format!("{}{}:{}{}", xl_col_letter(*c), r, xl_col_letter(*mec), mer)
                    .as_bytes(),
            );
            sheet.extend_from_slice(b"\"/>");
        }
        sheet.extend_from_slice(b"</mergeCells>");
    }
    sheet.extend_from_slice(b"</worksheet>");
    let content_types = concat!(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>"#,
        r#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">"#,
        r#"<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>"#,
        r#"<Default Extension="xml" ContentType="application/xml"/>"#,
        r#"<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>"#,
        r#"<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>"#,
        r#"<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>"#,
        r#"</Types>"#
    );
    let rels = concat!(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>"#,
        r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">"#,
        r#"<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>"#,
        r#"</Relationships>"#
    );
    let workbook = format!(
        concat!(
            r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>"#,
            r#"<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">"#,
            r#"<sheets><sheet name="{}" sheetId="1" r:id="rId1"/></sheets></workbook>"#
        ),
        xl_escape_attr(&sheet_name)
    );
    let wb_rels = concat!(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>"#,
        r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">"#,
        r#"<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>"#,
        r#"<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>"#,
        r#"</Relationships>"#
    );
    let zip = xl_zip(&[
        ("[Content_Types].xml", content_types.as_bytes()),
        ("_rels/.rels", rels.as_bytes()),
        ("xl/workbook.xml", workbook.as_bytes()),
        ("xl/_rels/workbook.xml.rels", wb_rels.as_bytes()),
        ("xl/worksheets/sheet1.xml", &sheet),
        ("xl/styles.xml", XL_STYLES.as_bytes()),
    ]);
    Ok(PyBytes::new_bound(py, &zip))
}


fn i64_buf(obj: &Bound<'_, PyAny>) -> PyResult<PyBuffer<i64>> {
    let buf = PyBuffer::<i64>::get_bound(obj).map_err(|_| {
        PyValueError::new_err("expected a 1-D int64 array")
    })?;
    if !check_buf(&buf) {
        return Err(PyValueError::new_err("expected a contiguous 1-D int64 array"));
    }
    Ok(buf)
}

fn i64_slice(buf: &PyBuffer<i64>) -> &[i64] {
    // SAFETY: shape/contiguity/item_size validated by check_buf above;
    // the PyBuffer stays alive in the caller for the whole call.
    unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const i64, buf.shape()[0]) }
}

fn positions_bytes<'py>(py: Python<'py>, v: &[i64]) -> Bound<'py, PyBytes> {
    let mut bytes = Vec::with_capacity(v.len() * 8);
    for x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    PyBytes::new_bound(py, &bytes)
}

/// First/last row index with any valid (non-NA) cell. `validity` holds one
/// u8 array per column (1 = valid); `has[i]` false means column i is
/// entirely valid (no array read). Returns (-1, -1) when no row qualifies.
#[pyfunction]
fn valid_row_range(
    validity: Vec<Bound<'_, PyAny>>,
    has: Vec<bool>,
    nrows: usize,
) -> PyResult<(i64, i64)> {
    if nrows == 0 || validity.is_empty() {
        return Ok((-1, -1));
    }
    if has.iter().any(|&h| !h) {
        return Ok((0, nrows as i64 - 1));
    }
    let mut bufs: Vec<PyBuffer<u8>> = Vec::with_capacity(validity.len());
    for obj in &validity {
        let buf = PyBuffer::<u8>::get_bound(obj)
            .map_err(|_| PyValueError::new_err("valid_row_range: expected u8 arrays"))?;
        if !check_buf(&buf) || buf.shape()[0] != nrows {
            return Err(PyValueError::new_err("valid_row_range: bad validity array"));
        }
        bufs.push(buf);
    }
    // SAFETY: validated above; bufs live until the pool work completes.
    let cols: Vec<&[u8]> = unsafe {
        bufs.iter()
            .map(|b| std::slice::from_raw_parts(b.buf_ptr() as *const u8, b.shape()[0]))
            .collect()
    };
    let chunk = 65536usize;
    let parts: Vec<(i64, i64)> = get_pool().install(|| {
        (0..nrows)
            .collect::<Vec<usize>>()
            .par_chunks(chunk)
            .map(|rows| {
                let (mut first, mut last): (i64, i64) = (-1, -1);
                for &r in rows {
                    let mut any = false;
                    for c in &cols {
                        if c[r] != 0 {
                            any = true;
                            break;
                        }
                    }
                    if any {
                        if first < 0 {
                            first = r as i64;
                        }
                        last = r as i64;
                    }
                }
                (first, last)
            })
            .collect()
    });
    let mut first: i64 = -1;
    let mut last: i64 = -1;
    for (f, l) in parts {
        if f >= 0 && first < 0 {
            first = f;
        }
        if l > last {
            last = l;
        }
    }
    Ok((first, last))
}

/// Map target label codes to source positions: out[k] = position in src of
/// code tgt[k], or -1. Both sides are codes into a shared union labelling,
/// so equality is exact (NaN labels share one union code).
#[pyfunction]
fn codes_reindex_positions<'py>(
    py: Python<'py>,
    src: Bound<'py, PyAny>,
    tgt: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let sbuf = i64_buf(&src)?;
    let tbuf = i64_buf(&tgt)?;
    let s = i64_slice(&sbuf);
    let t = i64_slice(&tbuf);
    let mut map: std::collections::HashMap<i64, i64, std::hash::BuildHasherDefault<FxHasher>> =
        std::collections::HashMap::default();
    map.reserve(s.len());
    for (i, &code) in s.iter().enumerate() {
        map.entry(code).or_insert(i as i64);
    }
    let chunk = 65536usize;
    let t_ref: &[i64] = t;
    let parts: Vec<Vec<i64>> = get_pool().install(|| {
        t_ref
            .par_chunks(chunk)
            .map(|part| {
                part.iter()
                    .map(|c| map.get(c).copied().unwrap_or(-1))
                    .collect::<Vec<i64>>()
            })
            .collect()
    });
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out: Vec<i64> = Vec::with_capacity(total);
    for p in &parts {
        out.extend_from_slice(p);
    }
    Ok(positions_bytes(py, &out))
}

/// Positions in an int64-nanosecond time index whose time-of-day matches.
/// mode_at: equality with `start`. Otherwise inclusive range (bits:
/// 1 = include start, 2 = include end) with midnight wrap when
/// start > end. NaT (i64::MIN) rows never match.
#[pyfunction]
fn tod_positions<'py>(
    py: Python<'py>,
    vals: Bound<'py, PyAny>,
    start: i64,
    end: i64,
    inclusive: i64,
    mode_at: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let buf = i64_buf(&vals)?;
    let v = i64_slice(&buf);
    const DAY: i64 = 86_400_000_000_000;
    let inc_lo = inclusive & 1 != 0;
    let inc_hi = inclusive & 2 != 0;
    let chunk = 65536usize;
    let v_ref: &[i64] = v;
    let parts: Vec<Vec<i64>> = get_pool().install(|| {
        v_ref
            .par_chunks(chunk)
            .enumerate()
            .map(|(ci, part)| {
                let base = (ci * chunk) as i64;
                let mut out: Vec<i64> = Vec::new();
                for (i, &x) in part.iter().enumerate() {
                    if x == i64::MIN {
                        continue;
                    }
                    let tod = x.rem_euclid(DAY);
                    let m = if mode_at {
                        tod == start
                    } else if start <= end {
                        (tod > start || (inc_lo && tod == start))
                            && (tod < end || (inc_hi && tod == end))
                    } else {
                        (tod > start || (inc_lo && tod == start))
                            || (tod < end || (inc_hi && tod == end))
                    };
                    if m {
                        out.push(base + i as i64);
                    }
                }
                out
            })
            .collect()
    });
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out: Vec<i64> = Vec::with_capacity(total);
    for p in &parts {
        out.extend_from_slice(p);
    }
    Ok(positions_bytes(py, &out))
}

/// Positions whose level codes all equal `targets` (one code per level
/// array, in order). Preserves row order.
#[pyfunction]
fn codes_match_positions<'py>(
    py: Python<'py>,
    level_codes: Vec<Bound<'py, PyAny>>,
    targets: Vec<i64>,
    nrows: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    if level_codes.len() != targets.len() || level_codes.is_empty() {
        return Err(PyValueError::new_err("codes_match_positions: arity"));
    }
    let mut bufs: Vec<PyBuffer<i64>> = Vec::with_capacity(level_codes.len());
    for obj in &level_codes {
        let b = i64_buf(obj)?;
        if b.shape()[0] != nrows {
            return Err(PyValueError::new_err("codes_match_positions: length"));
        }
        bufs.push(b);
    }
    // SAFETY: validated above; bufs outlive the pool work.
    let cols: Vec<&[u8]> = Vec::new();
    let _ = cols;
    let cols64: Vec<&[i64]> = unsafe {
        bufs.iter()
            .map(|b| std::slice::from_raw_parts(b.buf_ptr() as *const i64, b.shape()[0]))
            .collect()
    };
    let chunk = 65536usize;
    let parts: Vec<Vec<i64>> = get_pool().install(|| {
        (0..nrows)
            .collect::<Vec<usize>>()
            .par_chunks(chunk)
            .map(|rows| {
                let mut out: Vec<i64> = Vec::new();
                for &r in rows {
                    let mut m = true;
                    for (ci, c) in cols64.iter().enumerate() {
                        if c[r] != targets[ci] {
                            m = false;
                            break;
                        }
                    }
                    if m {
                        out.push(r as i64);
                    }
                }
                out
            })
            .collect()
    });
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out: Vec<i64> = Vec::with_capacity(total);
    for p in &parts {
        out.extend_from_slice(p);
    }
    Ok(positions_bytes(py, &out))
}

/// Column type-id selection for select_dtypes: keep column k when
/// (!has_inc || inc[type_ids[k]]) && !(has_exc && exc[type_ids[k]]).
#[pyfunction]
fn select_positions_by_flags<'py>(
    py: Python<'py>,
    type_ids: Bound<'py, PyAny>,
    inc: Bound<'py, PyAny>,
    exc: Bound<'py, PyAny>,
    has_inc: bool,
    has_exc: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let tbuf = i64_buf(&type_ids)?;
    let ibuf = PyBuffer::<u8>::get_bound(&inc)
        .map_err(|_| PyValueError::new_err("select: inc flags must be u8"))?;
    let ebuf = PyBuffer::<u8>::get_bound(&exc)
        .map_err(|_| PyValueError::new_err("select: exc flags must be u8"))?;
    if !check_buf(&ibuf) || !check_buf(&ebuf) {
        return Err(PyValueError::new_err("select: flag arrays must be 1-D u8"));
    }
    let ids = i64_slice(&tbuf);
    // SAFETY: validated above.
    let (inc_v, exc_v): (&[u8], &[u8]) = unsafe {
        (
            std::slice::from_raw_parts(ibuf.buf_ptr() as *const u8, ibuf.shape()[0]),
            std::slice::from_raw_parts(ebuf.buf_ptr() as *const u8, ebuf.shape()[0]),
        )
    };
    let mut out: Vec<i64> = Vec::new();
    for (k, &tid) in ids.iter().enumerate() {
        let t = tid as usize;
        if has_inc && (t >= inc_v.len() || inc_v[t] == 0) {
            continue;
        }
        if has_exc && t < exc_v.len() && exc_v[t] != 0 {
            continue;
        }
        out.push(k as i64);
    }
    Ok(positions_bytes(py, &out))
}


/// Positions of each target value in a sorted (ascending, unique) int64
/// source array, via parallel binary search; -1 when absent.
#[pyfunction]
fn sorted_lookup_positions<'py>(
    py: Python<'py>,
    src: Bound<'py, PyAny>,
    tgt: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let sbuf = i64_buf(&src)?;
    let tbuf = i64_buf(&tgt)?;
    let s = i64_slice(&sbuf);
    let t = i64_slice(&tbuf);
    let chunk = 65536usize;
    let (s_ref, t_ref): (&[i64], &[i64]) = (s, t);
    let parts: Vec<Vec<i64>> = get_pool().install(|| {
        t_ref
            .par_chunks(chunk)
            .map(|part| {
                part.iter()
                    .map(|v| match s_ref.binary_search(v) {
                        Ok(i) => i as i64,
                        Err(_) => -1,
                    })
                    .collect::<Vec<i64>>()
            })
            .collect()
    });
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out: Vec<i64> = Vec::with_capacity(total);
    for p in &parts {
        out.extend_from_slice(p);
    }
    Ok(positions_bytes(py, &out))
}

/// valid_row_range over typed columns: kind 0 = u8 validity (1 valid),
/// 1 = f64 (valid iff not NaN), 2 = i64 (valid iff != i64::MIN),
/// 3 = f32 (valid iff not NaN). `has[i]` false = entirely valid column.
#[pyfunction]
fn valid_row_range_typed(
    arrays: Vec<Bound<'_, PyAny>>,
    kinds: Vec<i64>,
    has: Vec<bool>,
    nrows: usize,
) -> PyResult<(i64, i64)> {
    if nrows == 0 || arrays.is_empty() {
        return Ok((-1, -1));
    }
    if has.iter().any(|&h| !h) {
        return Ok((0, nrows as i64 - 1));
    }
    enum TC<'a> {
        U8(&'a [u8]),
        F64(&'a [f64]),
        F32(&'a [f32]),
        I64(&'a [i64]),
    }
    let mut keep: Vec<PyBuffer<u8>> = Vec::new();
    let mut keep64: Vec<PyBuffer<f64>> = Vec::new();
    let mut keep32: Vec<PyBuffer<f32>> = Vec::new();
    let mut keepi: Vec<PyBuffer<i64>> = Vec::new();
    let mut cols: Vec<TC<'_>> = Vec::with_capacity(arrays.len());
    for (obj, k) in arrays.iter().zip(kinds.iter()) {
        match *k {
            1 => {
                let b = PyBuffer::<f64>::get_bound(obj)
                    .map_err(|_| PyValueError::new_err("typed valid: f64 expected"))?;
                if !check_buf(&b) || b.shape()[0] != nrows {
                    return Err(PyValueError::new_err("typed valid: bad f64"));
                }
                // SAFETY: validated; keep64 owns the buffer below.
                let sl = unsafe {
                    std::slice::from_raw_parts(b.buf_ptr() as *const f64, b.shape()[0])
                };
                keep64.push(b);
                cols.push(TC::F64(sl));
            }
            3 => {
                let b = PyBuffer::<f32>::get_bound(obj)
                    .map_err(|_| PyValueError::new_err("typed valid: f32 expected"))?;
                if !check_buf(&b) || b.shape()[0] != nrows {
                    return Err(PyValueError::new_err("typed valid: bad f32"));
                }
                let sl = unsafe {
                    std::slice::from_raw_parts(b.buf_ptr() as *const f32, b.shape()[0])
                };
                keep32.push(b);
                cols.push(TC::F32(sl));
            }
            2 => {
                let b = i64_buf(obj)?;
                if b.shape()[0] != nrows {
                    return Err(PyValueError::new_err("typed valid: bad i64"));
                }
                // SAFETY: validated; keepi owns the buffer below.
                let sl = unsafe {
                    std::slice::from_raw_parts(b.buf_ptr() as *const i64, b.shape()[0])
                };
                keepi.push(b);
                cols.push(TC::I64(sl));
            }
            _ => {
                let b = PyBuffer::<u8>::get_bound(obj)
                    .map_err(|_| PyValueError::new_err("typed valid: u8 expected"))?;
                if !check_buf(&b) || b.shape()[0] != nrows {
                    return Err(PyValueError::new_err("typed valid: bad u8"));
                }
                let sl = unsafe {
                    std::slice::from_raw_parts(b.buf_ptr() as *const u8, b.shape()[0])
                };
                keep.push(b);
                cols.push(TC::U8(sl));
            }
        }
    }
    let _ = (&keep, &keep64, &keep32, &keepi);
    let chunk = 65536usize;
    let parts: Vec<(i64, i64)> = get_pool().install(|| {
        (0..nrows)
            .collect::<Vec<usize>>()
            .par_chunks(chunk)
            .map(|rows| {
                let (mut first, mut last): (i64, i64) = (-1, -1);
                for &r in rows {
                    let mut any = false;
                    for c in &cols {
                        let v = match c {
                            TC::U8(a) => a[r] != 0,
                            TC::F64(a) => !a[r].is_nan(),
                            TC::F32(a) => !a[r].is_nan(),
                            TC::I64(a) => a[r] != i64::MIN,
                        };
                        if v {
                            any = true;
                            break;
                        }
                    }
                    if any {
                        if first < 0 {
                            first = r as i64;
                        }
                        last = r as i64;
                    }
                }
                (first, last)
            })
            .collect()
    });
    let mut first: i64 = -1;
    let mut last: i64 = -1;
    for (f, l) in parts {
        if f >= 0 && first < 0 {
            first = f;
        }
        if l > last {
            last = l;
        }
    }
    Ok((first, last))
}


fn buf2d<T: pyo3::buffer::Element>(
    obj: &Bound<'_, PyAny>,
) -> PyResult<(PyBuffer<T>, usize, usize)> {
    let buf = PyBuffer::<T>::get_bound(obj)
        .map_err(|_| PyValueError::new_err("matmul: expected a 2-D numeric array"))?;
    let shape: Vec<usize> = buf.shape().to_vec();
    if shape.len() != 2 || !buf.is_c_contiguous() || buf.item_size() != std::mem::size_of::<T>() {
        return Err(PyValueError::new_err("matmul: expected contiguous 2-D array"));
    }
    Ok((buf, shape[0], shape[1]))
}

/// Exact wrapping i64 matmul (mod 2^64), ikj order, parallel over rows.
#[pyfunction]
fn matmul_i64<'py>(
    py: Python<'py>,
    a: Bound<'py, PyAny>,
    b: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let (abuf, n, k) = buf2d::<i64>(&a)?;
    let (bbuf, k2, m) = buf2d::<i64>(&b)?;
    if k != k2 {
        return Err(PyValueError::new_err("matmul_i64: inner dims differ"));
    }
    // SAFETY: validated above; buffers outlive the pool work.
    let (av, bv): (&[i64], &[i64]) = unsafe {
        (
            std::slice::from_raw_parts(abuf.buf_ptr() as *const i64, n * k),
            std::slice::from_raw_parts(bbuf.buf_ptr() as *const i64, k * m),
        )
    };
    let mut out = vec![0i64; n * m];
    get_pool().install(|| {
        out.par_chunks_mut(m.max(1)).enumerate().for_each(|(i, row)| {
            if i >= n || m == 0 {
                return;
            }
            for kk in 0..k {
                let aik = av[i * k + kk];
                if aik != 0 {
                    let brow = &bv[kk * m..(kk + 1) * m];
                    for (j, o) in row.iter_mut().enumerate() {
                        *o = o.wrapping_add(aik.wrapping_mul(brow[j]));
                    }
                }
            }
        });
    });
    let mut bytes = Vec::with_capacity(out.len() * 8);
    for v in &out {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(PyBytes::new_bound(py, &bytes))
}

/// f64 matmul, ikj order (sequential k accumulation), parallel over rows.
#[pyfunction]
fn matmul_f64<'py>(
    py: Python<'py>,
    a: Bound<'py, PyAny>,
    b: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let (abuf, n, k) = buf2d::<f64>(&a)?;
    let (bbuf, k2, m) = buf2d::<f64>(&b)?;
    if k != k2 {
        return Err(PyValueError::new_err("matmul_f64: inner dims differ"));
    }
    // SAFETY: validated above; buffers outlive the pool work.
    let (av, bv): (&[f64], &[f64]) = unsafe {
        (
            std::slice::from_raw_parts(abuf.buf_ptr() as *const f64, n * k),
            std::slice::from_raw_parts(bbuf.buf_ptr() as *const f64, k * m),
        )
    };
    let mut out = vec![0f64; n * m];
    get_pool().install(|| {
        out.par_chunks_mut(m.max(1)).enumerate().for_each(|(i, row)| {
            if i >= n || m == 0 {
                return;
            }
            for kk in 0..k {
                let aik = av[i * k + kk];
                let brow = &bv[kk * m..(kk + 1) * m];
                for (j, o) in row.iter_mut().enumerate() {
                    *o += aik * brow[j];
                }
            }
        });
    });
    let mut bytes = Vec::with_capacity(out.len() * 8);
    for v in &out {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(PyBytes::new_bound(py, &bytes))
}

/// NaN-aware typed array equality over flattened (a, b) column pairs.
/// kinds: 0 f64, 1 i64 bits, 2 f32, 3 u8, 4 f64 component pairs (complex).
#[pyfunction]
fn arrays_equal_typed(
    pairs_a: Vec<Bound<'_, PyAny>>,
    pairs_b: Vec<Bound<'_, PyAny>>,
    kinds: Vec<i64>,
) -> PyResult<bool> {
    if pairs_a.len() != pairs_b.len() || pairs_a.len() != kinds.len() {
        return Err(PyValueError::new_err("arrays_equal_typed: arity"));
    }
    let mut keep64: Vec<PyBuffer<f64>> = Vec::new();
    let mut keepi: Vec<PyBuffer<i64>> = Vec::new();
    let mut keep32: Vec<PyBuffer<f32>> = Vec::new();
    let mut keep8: Vec<PyBuffer<u8>> = Vec::new();
    enum TC<'a> {
        F64(&'a [f64]),
        F32(&'a [f32]),
        I64(&'a [i64]),
        U8(&'a [u8]),
    }
    let mut cols_a: Vec<TC<'_>> = Vec::with_capacity(pairs_a.len());
    let mut cols_b: Vec<TC<'_>> = Vec::with_capacity(pairs_b.len());
    macro_rules! push_pair {
        ($t:ty, $keep:ident, $var_a:expr, $var_b:expr) => {{
            let ba = PyBuffer::<$t>::get_bound($var_a)
                .map_err(|_| PyValueError::new_err("arrays_equal_typed: buffer"))?;
            let bb = PyBuffer::<$t>::get_bound($var_b)
                .map_err(|_| PyValueError::new_err("arrays_equal_typed: buffer"))?;
            if !check_buf(&ba) || !check_buf(&bb) || ba.shape()[0] != bb.shape()[0] {
                return Err(PyValueError::new_err("arrays_equal_typed: bad shapes"));
            }
            // SAFETY: validated; keep-vecs own the buffers.
            let (sa, sb): (&[$t], &[$t]) = unsafe {
                (
                    std::slice::from_raw_parts(ba.buf_ptr() as *const $t, ba.shape()[0]),
                    std::slice::from_raw_parts(bb.buf_ptr() as *const $t, bb.shape()[0]),
                )
            };
            $keep.push(ba);
            $keep.push(bb);
            (sa, sb)
        }};
    }
    for ((oa, ob), kd) in pairs_a.iter().zip(pairs_b.iter()).zip(kinds.iter()) {
        match *kd {
            0 | 4 => {
                let (sa, sb) = push_pair!(f64, keep64, oa, ob);
                cols_a.push(TC::F64(sa));
                cols_b.push(TC::F64(sb));
            }
            1 => {
                let (sa, sb) = push_pair!(i64, keepi, oa, ob);
                cols_a.push(TC::I64(sa));
                cols_b.push(TC::I64(sb));
            }
            2 => {
                let (sa, sb) = push_pair!(f32, keep32, oa, ob);
                cols_a.push(TC::F32(sa));
                cols_b.push(TC::F32(sb));
            }
            _ => {
                let (sa, sb) = push_pair!(u8, keep8, oa, ob);
                cols_a.push(TC::U8(sa));
                cols_b.push(TC::U8(sb));
            }
        }
    }
    let _ = (&keep64, &keepi, &keep32, &keep8);
    fn eq_f64(x: f64, y: f64) -> bool {
        x == y || (x.is_nan() && y.is_nan())
    }
    let mismatches: Vec<bool> = get_pool().install(|| {
        cols_a
            .iter()
            .zip(cols_b.iter())
            .map(|(a, b)| {
                let chunk = 65536usize;
                match (a, b) {
                    (TC::F64(av), TC::F64(bv)) => av
                        .par_chunks(chunk)
                        .zip(bv.par_chunks(chunk))
                        .any(|(x, y)| x.iter().zip(y.iter()).any(|(&p, &q)| !eq_f64(p, q))),
                    (TC::F32(av), TC::F32(bv)) => av
                        .par_chunks(chunk)
                        .zip(bv.par_chunks(chunk))
                        .any(|(x, y)| {
                            x.iter()
                                .zip(y.iter())
                                .any(|(&p, &q)| !(p == q || (p.is_nan() && q.is_nan())))
                        }),
                    (TC::I64(av), TC::I64(bv)) => av
                        .par_chunks(chunk)
                        .zip(bv.par_chunks(chunk))
                        .any(|(x, y)| x.iter().zip(y.iter()).any(|(&p, &q)| p != q)),
                    (TC::U8(av), TC::U8(bv)) => av
                        .par_chunks(chunk)
                        .zip(bv.par_chunks(chunk))
                        .any(|(x, y)| x.iter().zip(y.iter()).any(|(&p, &q)| p != q)),
                    _ => true,
                }
            })
            .collect()
    });
    Ok(!mismatches.iter().any(|&b| b))
}


/// Per-pair elementwise diff masks (1 = different) for typed pairs.
/// kinds: 0 f64 NaN-aware, 1 i64 bits, 2 f32 NaN-aware, 3 u8.
#[pyfunction]
fn arrays_diff_mask_typed<'py>(
    py: Python<'py>,
    pairs_a: Vec<Bound<'py, PyAny>>,
    pairs_b: Vec<Bound<'py, PyAny>>,
    kinds: Vec<i64>,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    if pairs_a.len() != pairs_b.len() || pairs_a.len() != kinds.len() {
        return Err(PyValueError::new_err("arrays_diff_mask_typed: arity"));
    }
    let mut keep64: Vec<PyBuffer<f64>> = Vec::new();
    let mut keepi: Vec<PyBuffer<i64>> = Vec::new();
    let mut keep32: Vec<PyBuffer<f32>> = Vec::new();
    let mut keep8: Vec<PyBuffer<u8>> = Vec::new();
    enum TC<'a> {
        F64(&'a [f64]),
        F32(&'a [f32]),
        I64(&'a [i64]),
        U8(&'a [u8]),
    }
    let mut cols_a: Vec<TC<'_>> = Vec::with_capacity(pairs_a.len());
    let mut cols_b: Vec<TC<'_>> = Vec::with_capacity(pairs_b.len());
    macro_rules! push_pair {
        ($t:ty, $keep:ident, $var_a:expr, $var_b:expr) => {{
            let ba = PyBuffer::<$t>::get_bound($var_a)
                .map_err(|_| PyValueError::new_err("diff_mask: buffer"))?;
            let bb = PyBuffer::<$t>::get_bound($var_b)
                .map_err(|_| PyValueError::new_err("diff_mask: buffer"))?;
            if !check_buf(&ba) || !check_buf(&bb) || ba.shape()[0] != bb.shape()[0] {
                return Err(PyValueError::new_err("diff_mask: bad shapes"));
            }
            // SAFETY: validated; keep-vecs own the buffers.
            let (sa, sb): (&[$t], &[$t]) = unsafe {
                (
                    std::slice::from_raw_parts(ba.buf_ptr() as *const $t, ba.shape()[0]),
                    std::slice::from_raw_parts(bb.buf_ptr() as *const $t, bb.shape()[0]),
                )
            };
            $keep.push(ba);
            $keep.push(bb);
            (sa, sb)
        }};
    }
    for ((oa, ob), kd) in pairs_a.iter().zip(pairs_b.iter()).zip(kinds.iter()) {
        match *kd {
            0 => {
                let (sa, sb) = push_pair!(f64, keep64, oa, ob);
                cols_a.push(TC::F64(sa));
                cols_b.push(TC::F64(sb));
            }
            1 => {
                let (sa, sb) = push_pair!(i64, keepi, oa, ob);
                cols_a.push(TC::I64(sa));
                cols_b.push(TC::I64(sb));
            }
            2 => {
                let (sa, sb) = push_pair!(f32, keep32, oa, ob);
                cols_a.push(TC::F32(sa));
                cols_b.push(TC::F32(sb));
            }
            _ => {
                let (sa, sb) = push_pair!(u8, keep8, oa, ob);
                cols_a.push(TC::U8(sa));
                cols_b.push(TC::U8(sb));
            }
        }
    }
    let _ = (&keep64, &keepi, &keep32, &keep8);
    fn eq_f64(x: f64, y: f64) -> bool {
        x == y || (x.is_nan() && y.is_nan())
    }
    let outs: Vec<Vec<u8>> = get_pool().install(|| {
        cols_a
            .iter()
            .zip(cols_b.iter())
            .map(|(a, b)| {
                let n = match a {
                    TC::F64(v) => v.len(),
                    TC::F32(v) => v.len(),
                    TC::I64(v) => v.len(),
                    TC::U8(v) => v.len(),
                };
                let mut out = vec![0u8; n];
                let chunk = 65536usize;
                match (a, b) {
                    (TC::F64(av), TC::F64(bv)) => {
                        out.par_chunks_mut(chunk).enumerate().for_each(|(ci, oc)| {
                            let base = ci * chunk;
                            for (i, o) in oc.iter_mut().enumerate() {
                                *o = (!eq_f64(av[base + i], bv[base + i])) as u8;
                            }
                        });
                    }
                    (TC::F32(av), TC::F32(bv)) => {
                        out.par_chunks_mut(chunk).enumerate().for_each(|(ci, oc)| {
                            let base = ci * chunk;
                            for (i, o) in oc.iter_mut().enumerate() {
                                let (p, q) = (av[base + i], bv[base + i]);
                                *o = (!(p == q || (p.is_nan() && q.is_nan()))) as u8;
                            }
                        });
                    }
                    (TC::I64(av), TC::I64(bv)) => {
                        out.par_chunks_mut(chunk).enumerate().for_each(|(ci, oc)| {
                            let base = ci * chunk;
                            for (i, o) in oc.iter_mut().enumerate() {
                                *o = (av[base + i] != bv[base + i]) as u8;
                            }
                        });
                    }
                    (TC::U8(av), TC::U8(bv)) => {
                        out.par_chunks_mut(chunk).enumerate().for_each(|(ci, oc)| {
                            let base = ci * chunk;
                            for (i, o) in oc.iter_mut().enumerate() {
                                *o = (av[base + i] != bv[base + i]) as u8;
                            }
                        });
                    }
                    _ => {}
                }
                out
            })
            .collect()
    });
    Ok(outs
        .iter()
        .map(|v| PyBytes::new_bound(py, v))
        .collect())
}


/// Histogram counts over [edges[i], edges[i+1]) bins (last bin closed),
/// ignoring NaN and out-of-range values. Parallel chunked counting.
#[pyfunction]
fn histogram_counts<'py>(
    py: Python<'py>,
    vals: Bound<'py, PyAny>,
    edges: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let vbuf = PyBuffer::<f64>::get_bound(&vals)
        .map_err(|_| PyValueError::new_err("histogram_counts: f64 expected"))?;
    let ebuf = PyBuffer::<f64>::get_bound(&edges)
        .map_err(|_| PyValueError::new_err("histogram_counts: edges f64 expected"))?;
    if !check_buf(&vbuf) || !check_buf(&ebuf) || ebuf.shape()[0] < 2 {
        return Err(PyValueError::new_err("histogram_counts: bad shapes"));
    }
    // SAFETY: validated above; buffers outlive the pool work.
    let (v, e): (&[f64], &[f64]) = unsafe {
        (
            std::slice::from_raw_parts(vbuf.buf_ptr() as *const f64, vbuf.shape()[0]),
            std::slice::from_raw_parts(ebuf.buf_ptr() as *const f64, ebuf.shape()[0]),
        )
    };
    let nb = e.len() - 1;
    let lo = e[0];
    let hi = e[nb];
    let chunk = 65536usize;
    let parts: Vec<Vec<i64>> = get_pool().install(|| {
        v.par_chunks(chunk)
            .map(|part| {
                let mut counts = vec![0i64; nb];
                for &x in part {
                    if x.is_nan() || x < lo || x > hi {
                        continue;
                    }
                    let idx = if x >= hi {
                        nb - 1
                    } else {
                        e.partition_point(|&edge| edge <= x) - 1
                    };
                    if idx < nb {
                        counts[idx] += 1;
                    }
                }
                counts
            })
            .collect()
    });
    let mut out = vec![0i64; nb];
    for p in &parts {
        for (i, c) in p.iter().enumerate() {
            out[i] += *c;
        }
    }
    let mut bytes = Vec::with_capacity(out.len() * 8);
    for v in &out {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(PyBytes::new_bound(py, &bytes))
}

fn percentile_linear(sorted_sel: &mut [f64], pct: f64) -> f64 {
    let n = sorted_sel.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted_sel[0];
    }
    let rank = pct / 100.0 * (n - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let get = |arr: &mut [f64], idx: usize| -> f64 {
        let idx = idx.min(arr.len() - 1);
        arr.select_nth_unstable_by(idx, |a, b| {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        });
        arr[idx]
    };
    if lo == hi {
        return get(sorted_sel, lo);
    }
    let vlo = get(sorted_sel, lo);
    let vhi = get(sorted_sel, hi);
    vlo + (vhi - vlo) * (rank - lo as f64)
}

/// Boxplot stats for one NaN-free f64 column (matplotlib boxplot_stats
/// semantics). mode 0: (a, b) are IQR multipliers; mode 1: (a, b) are
/// percentiles; mode 2: multipliers with autorange (iqr==0 -> 0/100
/// percentiles). Returns (q1, med, q3, whislo, whishi, fliers_bytes)
/// with fliers in original order (low outliers then high outliers).
#[pyfunction]
fn boxplot_stats<'py>(
    py: Python<'py>,
    vals: Bound<'py, PyAny>,
    mode: i64,
    a: f64,
    b: f64,
) -> PyResult<(f64, f64, f64, f64, f64, Bound<'py, PyBytes>)> {
    let buf = PyBuffer::<f64>::get_bound(&vals)
        .map_err(|_| PyValueError::new_err("boxplot_stats: f64 expected"))?;
    if !check_buf(&buf) {
        return Err(PyValueError::new_err("boxplot_stats: bad array"));
    }
    // SAFETY: validated above; buf outlives this call.
    let v: &[f64] =
        unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const f64, buf.shape()[0]) };
    if v.is_empty() {
        return Err(PyValueError::new_err("boxplot_stats: empty"));
    }
    let mut work: Vec<f64> = v.to_vec();
    let q1 = percentile_linear(&mut work, 25.0);
    let med = percentile_linear(&mut work, 50.0);
    let q3 = percentile_linear(&mut work, 75.0);
    let iqr = q3 - q1;
    let (loval, hival) = match mode {
        1 => (
            percentile_linear(&mut work, a),
            percentile_linear(&mut work, b),
        ),
        2 if iqr == 0.0 => (
            percentile_linear(&mut work, 0.0),
            percentile_linear(&mut work, 100.0),
        ),
        _ => (q1 - a * iqr, q3 + b * iqr),
    };
    let mut wiskhi_max: Option<f64> = None;
    let mut wisklo_min: Option<f64> = None;
    for &x in v {
        if x <= hival {
            wiskhi_max = Some(wiskhi_max.map_or(x, |m: f64| m.max(x)));
        }
        if x >= loval {
            wisklo_min = Some(wisklo_min.map_or(x, |m: f64| m.min(x)));
        }
    }
    let whishi = match wiskhi_max {
        None => q3,
        Some(m) if m < q3 => q3,
        Some(m) => m,
    };
    let whislo = match wisklo_min {
        None => q1,
        Some(m) if m > q1 => q1,
        Some(m) => m,
    };
    let mut fliers: Vec<f64> = Vec::new();
    for &x in v {
        if x < whislo {
            fliers.push(x);
        }
    }
    for &x in v {
        if x > whishi {
            fliers.push(x);
        }
    }
    let mut bytes = Vec::with_capacity(fliers.len() * 8);
    for x in &fliers {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    Ok((q1, med, q3, whislo, whishi, PyBytes::new_bound(py, &bytes)))
}


fn ts_char_len(s: &[u8]) -> usize {
    match std::str::from_utf8(s) {
        Ok(t) => t.chars().count(),
        Err(_) => s.len(),
    }
}

fn ts_truncate_chars(s: &[u8], max_chars: usize) -> Vec<u8> {
    match std::str::from_utf8(s) {
        Ok(t) => t.chars().take(max_chars).collect::<String>().into_bytes(),
        Err(_) => s.iter().take(max_chars).copied().collect(),
    }
}

fn ts_justify(s: &[u8], width: usize, mode: i64) -> Vec<u8> {
    let len = ts_char_len(s);
    if len >= width {
        return s.to_vec();
    }
    let pad = width - len;
    let mut out: Vec<u8> = Vec::with_capacity(s.len() + pad);
    match mode {
        1 => {
            out.extend_from_slice(s);
            out.extend(std::iter::repeat_n(b' ', pad));
        }
        2 => {
            // Python str.center: left = marg/2 + (marg & width & 1)
            let left = pad / 2 + (pad & width & 1);
            out.extend(std::iter::repeat_n(b' ', left));
            out.extend_from_slice(s);
            out.extend(std::iter::repeat_n(b' ', pad - left));
        }
        _ => {
            out.extend(std::iter::repeat_n(b' ', pad));
            out.extend_from_slice(s);
        }
    }
    out
}

fn ts_make_fixed_width(
    strings: &[Vec<u8>],
    justify: i64,
    minimum: i64,
    conf_max: i64,
) -> Vec<Vec<u8>> {
    if strings.is_empty() || justify == 3 {
        return strings.to_vec();
    }
    let mut width = strings.iter().map(|s| ts_char_len(s)).max().unwrap_or(0) as i64;
    if minimum > width {
        width = minimum;
    }
    if conf_max > 0 && width > conf_max {
        width = conf_max;
    }
    let w = width.max(0) as usize;
    strings
        .iter()
        .map(|s| {
            let mut x = s.clone();
            if conf_max > 3 && ts_char_len(s) > w && w >= 3 {
                x = ts_truncate_chars(s, w - 3);
                x.extend_from_slice(b"...");
            }
            ts_justify(&x, w, justify)
        })
        .collect()
}

fn ts_decimal_replace(s: &mut Vec<u8>, dec: &[u8]) {
    if dec == b"." {
        return;
    }
    if let Some(pos) = s.iter().position(|&b| b == b'.') {
        let tail: Vec<u8> = s[pos + 1..].to_vec();
        s.truncate(pos);
        s.extend_from_slice(dec);
        s.extend_from_slice(&tail);
    }
}

fn ts_trim_single(s: &mut Vec<u8>) {
    while s.last() == Some(&b'0') {
        s.pop();
    }
    if s.last() == Some(&b'.') {
        s.push(b'0');
    }
}

fn ts_format_float_col(
    vals: &[(f64, bool)],
    fmode: i64,
    pct: Option<&PctSpec>,
    digits: usize,
    leading_space: bool,
    dec: &[u8],
    na_rep: &[u8],
    na_token: &[u8],
    justify_left: bool,
) -> Vec<Vec<u8>> {
    let _ = justify_left;
    let na_variant: Vec<u8> = na_rep.to_vec();
    match fmode {
        1 => {
            let spec = pct.expect("pct spec");
            vals.iter()
                .map(|(v, valid)| {
                    if !valid {
                        return na_variant.clone();
                    }
                    apply_pct_format(spec, *v, dec).unwrap_or_else(|_| Vec::new())
                })
                .collect()
        }
        3 => vals
            .iter()
            .map(|(v, valid)| {
                if !valid {
                    return na_token.to_vec();
                }
                let mut s = fmt_fixed(*v, digits, true, false);
                ts_trim_single(&mut s);
                s
            })
            .collect(),
        _ => {
            let render = |v: f64, eng: bool| -> Vec<u8> {
                let mut s = fmt_fixed(v, digits, leading_space, eng);
                ts_decimal_replace(&mut s, dec);
                s
            };
            let mut strings: Vec<Vec<u8>> = vals
                .iter()
                .map(|(v, valid)| {
                    if !valid {
                        na_variant.clone()
                    } else {
                        render(*v, false)
                    }
                })
                .collect();
            html_trim_zeros(&mut strings, dec);
            let maxlen = strings.iter().map(|s| ts_char_len(s)).max().unwrap_or(0);
            let has_large = vals.iter().any(|(v, valid)| *valid && v.abs() > 1e6);
            let small_thresh = 10f64.powi(-(digits as i32));
            let has_small = vals
                .iter()
                .any(|(v, valid)| *valid && v.abs() < small_thresh && v.abs() > 0.0);
            if has_small || (maxlen > digits + 6 && has_large) {
                strings = vals
                    .iter()
                    .map(|(v, valid)| {
                        if !valid {
                            na_variant.clone()
                        } else {
                            render(*v, true)
                        }
                    })
                    .collect();
                html_trim_zeros(&mut strings, dec);
            }
            strings
        }
    }
}

/// pandas DataFrame.to_string kernel: typed cell specs + header/index
/// label strings -> console text (fixed-width columns, dot separators).
#[pyfunction]
fn format_string<'py>(
    py: Python<'py>,
    headers: Vec<Vec<String>>,
    idx_levels: Vec<Vec<String>>,
    idx_col_header: Vec<String>,
    header_on: bool,
    show_index: bool,
    justify_mode: i64,
    col_mins: Vec<i64>,
    idx_min: i64,
    conf_max: i64,
    decimal: String,
    na_rep: String,
    float_fmt: String,
    digits: i64,
    leading_space: bool,
    col_kinds: Vec<i64>,
    col_fmodes: Vec<i64>,
    col_dt_params: Vec<i64>,
    num_arrays: Vec<Bound<'py, PyAny>>,
    num_validity: Vec<Bound<'py, PyAny>>,
    num_has_val: Vec<bool>,
    str_datas: Vec<Bound<'py, PyAny>>,
    box_tokens: Vec<String>,
    has_dot_row: bool,
    dot_row_idx: i64,
    has_dot_col: bool,
    dot_col_idx: i64,
    line_width: i64,
    terminal_width: i64,
) -> PyResult<Bound<'py, PyBytes>> {
    let ncols = col_kinds.len();
    if headers.len() != ncols || col_fmodes.len() != ncols || col_dt_params.len() != ncols {
        return Err(PyValueError::new_err("format_string: arity"));
    }
    let dec = decimal.as_bytes();
    let na_rep_b = na_rep.as_bytes();
    let digits_u = digits.max(0) as usize;
    let pct: Option<PctSpec> = if float_fmt.is_empty() {
        None
    } else {
        Some(parse_pct_format(&float_fmt).map_err(PyValueError::new_err)?)
    };
    // Resolve numeric buffers per column (one num_array per column).
    let mut keep_i64: Vec<PyBuffer<i64>> = Vec::new();
    let mut keep_f64: Vec<PyBuffer<f64>> = Vec::new();
    let mut keep_f32: Vec<PyBuffer<f32>> = Vec::new();
    let mut keep_u8: Vec<PyBuffer<u8>> = Vec::new();
    let mut keep_val: Vec<PyBuffer<u8>> = Vec::new();
    enum NumCol<'a> {
        F64(&'a [f64]),
        F32(&'a [f32]),
        I64(&'a [i64]),
        U8(&'a [u8]),
    }
    let mut cols: Vec<NumCol<'_>> = Vec::with_capacity(ncols);
    let mut vals: Vec<Option<Vec<u8>>> = Vec::with_capacity(ncols);
    for (ci, obj) in num_arrays.iter().enumerate() {
        let kind = col_kinds[ci];
        let valid: Option<Vec<u8>> = if num_has_val[ci] {
            let vb = PyBuffer::<u8>::get_bound(&num_validity[ci])
                .map_err(|_| PyValueError::new_err("format_string: validity"))?;
            if !check_buf(&vb) {
                return Err(PyValueError::new_err("format_string: validity shape"));
            }
            // SAFETY: validated; keep_val owns it below.
            let sl = unsafe {
                std::slice::from_raw_parts(vb.buf_ptr() as *const u8, vb.shape()[0])
            };
            let owned = sl.to_vec();
            keep_val.push(vb);
            let _ = &keep_val;
            Some(owned)
        } else {
            None
        };
        vals.push(valid);
        match kind {
            0 | 10 | 12 => {
                let b = PyBuffer::<f64>::get_bound(obj)
                    .map_err(|_| PyValueError::new_err("format_string: f64 expected"))?;
                if !check_buf(&b) {
                    return Err(PyValueError::new_err("format_string: f64 shape"));
                }
                // SAFETY: validated; keep_f64 owns it.
                let sl = unsafe {
                    std::slice::from_raw_parts(b.buf_ptr() as *const f64, b.shape()[0])
                };
                keep_f64.push(b);
                cols.push(NumCol::F64(sl));
            }
            7 => {
                let b = PyBuffer::<f32>::get_bound(obj)
                    .map_err(|_| PyValueError::new_err("format_string: f32 expected"))?;
                if !check_buf(&b) {
                    return Err(PyValueError::new_err("format_string: f32 shape"));
                }
                let sl = unsafe {
                    std::slice::from_raw_parts(b.buf_ptr() as *const f32, b.shape()[0])
                };
                keep_f32.push(b);
                cols.push(NumCol::F32(sl));
            }
            2 => {
                let b = PyBuffer::<u8>::get_bound(obj)
                    .map_err(|_| PyValueError::new_err("format_string: u8 expected"))?;
                if !check_buf(&b) {
                    return Err(PyValueError::new_err("format_string: u8 shape"));
                }
                let sl = unsafe {
                    std::slice::from_raw_parts(b.buf_ptr() as *const u8, b.shape()[0])
                };
                keep_u8.push(b);
                cols.push(NumCol::U8(sl));
            }
            _ => {
                let b = PyBuffer::<i64>::get_bound(obj)
                    .map_err(|_| PyValueError::new_err("format_string: i64 expected"))?;
                if !check_buf(&b) {
                    return Err(PyValueError::new_err("format_string: i64 shape"));
                }
                let sl = unsafe {
                    std::slice::from_raw_parts(b.buf_ptr() as *const i64, b.shape()[0])
                };
                keep_i64.push(b);
                cols.push(NumCol::I64(sl));
            }
        }
    }
    let _ = (&keep_i64, &keep_f64, &keep_f32, &keep_u8, &keep_val);
    let col_len = |ci: usize| -> usize {
        match &cols[ci] {
            NumCol::F64(v) => v.len(),
            NumCol::F32(v) => v.len(),
            NumCol::I64(v) => v.len(),
            NumCol::U8(v) => v.len(),
        }
    };
    let nrows = if ncols == 0 {
        0
    } else {
        match (0..ncols).find(|&ci| col_kinds[ci] != 12) {
            Some(ci) => col_len(ci),
            None => col_len(0) / 2,
        }
    };
    let is_valid = |ci: usize, i: usize| -> bool {
        match &vals[ci] {
            None => true,
            Some(v) => v.get(i).copied().unwrap_or(0) != 0,
        }
    };
    // String datas buffers (one per string column, in column order).
    let mut keep_str: Vec<PyBuffer<u8>> = Vec::new();
    let mut str_cols: Vec<&[u8]> = Vec::new();
    for obj in &str_datas {
        let b = PyBuffer::<u8>::get_bound(obj)
            .map_err(|_| PyValueError::new_err("format_string: str data"))?;
        if !check_buf(&b) {
            return Err(PyValueError::new_err("format_string: str data shape"));
        }
        // SAFETY: validated; keep_str owns it.
        let sl = unsafe {
            std::slice::from_raw_parts(b.buf_ptr() as *const u8, b.shape()[0])
        };
        keep_str.push(b);
        str_cols.push(sl);
    }
    let _ = &keep_str;
    let box_bytes: Vec<&[u8]> = box_tokens.iter().map(|t| t.as_bytes()).collect();
    // Format each data column to strings.
    let mut data_cols: Vec<Vec<Vec<u8>>> = Vec::with_capacity(ncols);
    let mut str_idx = 0usize;
    for ci in 0..ncols {
        let kind = col_kinds[ci];
        let fmode = col_fmodes[ci];
        let mut cells: Vec<Vec<u8>> = Vec::with_capacity(nrows);
        match kind {
            0 | 7 | 10 => {
                let pairs: Vec<(f64, bool)> = (0..nrows)
                    .map(|i| {
                        let v = match &cols[ci] {
                            NumCol::F64(a) => a[i],
                            NumCol::F32(a) => a[i] as f64,
                            _ => 0.0,
                        };
                        let valid = is_valid(ci, i) && !v.is_nan();
                        (v, valid)
                    })
                    .collect();
                let na_token_owned: Vec<u8> = if kind == 10 {
                    if leading_space { b" <NA>".to_vec() } else { b"<NA>".to_vec() }
                } else {
                    na_rep_b.to_vec()
                };
                let na_token: &[u8] = &na_token_owned;
                cells = ts_format_float_col(
                    &pairs,
                    fmode,
                    pct.as_ref(),
                    digits_u,
                    leading_space,
                    dec,
                    na_rep_b,
                    na_token,
                    justify_mode == 1,
                );
            }
            1 => {
                for i in 0..nrows {
                    if !is_valid(ci, i) {
                        cells.push(
                            if leading_space { b" <NA>".to_vec() } else { b"<NA>".to_vec() },
                        );
                        continue;
                    }
                    let v = match &cols[ci] {
                        NumCol::I64(a) => a[i],
                        _ => 0,
                    };
                    let mut s: Vec<u8> = Vec::new();
                    if leading_space && v >= 0 {
                        s.push(b' ');
                    }
                    s.extend_from_slice(v.to_string().as_bytes());
                    cells.push(s);
                }
            }
            2 => {
                for i in 0..nrows {
                    let mut s: Vec<u8> = Vec::new();
                    if leading_space {
                        s.push(b' ');
                    }
                    if !is_valid(ci, i) {
                        s.extend_from_slice(b"<NA>");
                    } else {
                        let v = match &cols[ci] {
                            NumCol::U8(a) => a[i] != 0,
                            _ => false,
                        };
                        s.extend_from_slice(if v { b"True" } else { b"False" });
                    }
                    cells.push(s);
                }
            }
            3 => {
                let data = str_cols[str_idx];
                str_idx += 1;
                let offs: &[i64] = match &cols[ci] {
                    NumCol::I64(a) => a,
                    _ => &[],
                };
                for i in 0..nrows {
                    if !is_valid(ci, i) {
                        cells.push(
                            if leading_space { b" <NA>".to_vec() } else { b"<NA>".to_vec() },
                        );
                        continue;
                    }
                    let start = offs[i] as usize;
                    let end = offs[i + 1] as usize;
                    cells.push(data[start..end].to_vec());
                }
            }
            4 => {
                let param = col_dt_params[ci];
                let dates_only = param >= 100;
                let frac = (param % 100) as usize;
                for i in 0..nrows {
                    let v = match &cols[ci] {
                        NumCol::I64(a) => a[i],
                        _ => 0,
                    };
                    if v == i64::MIN {
                        cells.push(b"NaT".to_vec());
                        continue;
                    }
                    let mut s: Vec<u8> = Vec::new();
                    if dates_only {
                        let days = v.div_euclid(NS_PER_DAY);
                        write_date_days(&mut s, days, false);
                    } else {
                        write_datetime_ns(&mut s, v, frac);
                    }
                    cells.push(s);
                }
            }
            5 => {
                let dates_only = col_dt_params[ci] >= 100;
                for i in 0..nrows {
                    let v = match &cols[ci] {
                        NumCol::I64(a) => a[i],
                        _ => 0,
                    };
                    if v == i64::MIN {
                        cells.push(b"NaT".to_vec());
                        continue;
                    }
                    let mut s: Vec<u8> = Vec::new();
                    if dates_only {
                        let days = v.div_euclid(NS_PER_DAY);
                        s.extend_from_slice(days.to_string().as_bytes());
                        s.extend_from_slice(b" days");
                    } else {
                        write_timedelta_long(&mut s, v);
                    }
                    cells.push(s);
                }
            }
            6 => {
                for i in 0..nrows {
                    let code = match &cols[ci] {
                        NumCol::I64(a) => a[i],
                        _ => -1,
                    };
                    if code < 0 || code as usize >= box_bytes.len() {
                        cells.push(na_rep_b.to_vec());
                    } else {
                        cells.push(box_bytes[code as usize].to_vec());
                    }
                }
            }
            8 => {
                for i in 0..nrows {
                    if !is_valid(ci, i) {
                        cells.push(
                            if leading_space { b" <NA>".to_vec() } else { b"<NA>".to_vec() },
                        );
                        continue;
                    }
                    let v = match &cols[ci] {
                        NumCol::I64(a) => a[i],
                        _ => 0,
                    };
                    let mut s: Vec<u8> = Vec::new();
                    if leading_space {
                        s.push(b' ');
                    }
                    write_date_days(&mut s, v, true);
                    cells.push(s);
                }
            }
            12 => {
                let pairs: Vec<(f64, f64)> = match &cols[ci] {
                    NumCol::F64(a) => a
                        .as_chunks::<2>().0.iter()
                        .map(|p| (p[0], p[1]))
                        .collect(),
                    _ => Vec::new(),
                };
                cells = ts_format_complex_col(
                    &pairs, digits_u, leading_space, dec, na_rep_b,
                );
            }
            _ => return Err(PyValueError::new_err("format_string: bad kind")),
        }
        data_cols.push(cells);
    }
    // Index column block (level strings adjoined, left-justified).
    let idx_level_rows = idx_levels.first().map(|l| l.len()).unwrap_or(0);
    let mut index_col: Vec<Vec<u8>> = Vec::new();
    if show_index {
        let mut level_blocks: Vec<Vec<Vec<u8>>> = Vec::new();
        for lvl in &idx_levels {
            let strs: Vec<Vec<u8>> = lvl.iter().map(|s| s.as_bytes().to_vec()).collect();
            level_blocks.push(ts_make_fixed_width(&strs, 1, idx_min, conf_max));
        }
        let header_part: Vec<Vec<u8>> = idx_col_header
            .iter()
            .map(|s| s.as_bytes().to_vec())
            .collect();
        index_col.extend(header_part);
        for r in 0..idx_level_rows {
            let mut row: Vec<u8> = Vec::new();
            for (li, block) in level_blocks.iter().enumerate() {
                if li > 0 {
                    row.push(b' ');
                }
                if r < block.len() {
                    row.extend_from_slice(&block[r]);
                }
            }
            index_col.push(row);
        }
    }
    let index_length = (if header_on { idx_col_header.len() } else { 0 }) + idx_level_rows;
    // Data strcols with headers.
    let mut strcols: Vec<Vec<Vec<u8>>> = Vec::new();
    if show_index {
        strcols.push(index_col);
    }
    for ci in 0..ncols {
        let cells = &data_cols[ci];
        let min_i = col_mins.get(ci).copied().unwrap_or(0);
        if header_on {
            let cheader_raw: Vec<Vec<u8>> = headers[ci]
                .iter()
                .map(|s| s.as_bytes().to_vec())
                .collect();
            let header_colwidth = cheader_raw
                .iter()
                .map(|s| ts_char_len(s))
                .max()
                .unwrap_or(0)
                .max(min_i.max(0) as usize);
            let stage1 = ts_make_fixed_width(cells, 0, 0, conf_max);
            let fmt_values =
                ts_make_fixed_width(&stage1, justify_mode, header_colwidth as i64, conf_max);
            let max_len = fmt_values
                .iter()
                .map(|s| ts_char_len(s))
                .max()
                .unwrap_or(0)
                .max(header_colwidth);
            let cheader: Vec<Vec<u8>> = cheader_raw
                .iter()
                .map(|s| ts_justify(s, max_len, justify_mode))
                .collect();
            let mut col = cheader;
            col.extend(fmt_values);
            strcols.push(col);
        } else {
            let stage1 = ts_make_fixed_width(cells, 0, 0, conf_max);
            let fmt_values = ts_make_fixed_width(&stage1, justify_mode, min_i, conf_max);
            strcols.push(fmt_values);
        }
    }
    // Dot column (horizontal), then dot row (vertical).
    if has_dot_col {
        let pos = (dot_col_idx as usize) + if show_index { 1 } else { 0 };
        let dot_col: Vec<Vec<u8>> = (0..index_length).map(|_| b" ...".to_vec()).collect();
        if pos <= strcols.len() {
            strcols.insert(pos, dot_col);
        }
    }
    if has_dot_row {
        let n_header_rows = index_length as i64 - nrows as i64;
        let insert_pos = (dot_row_idx + n_header_rows).max(0) as usize;
        let dot_col_pos = if has_dot_col {
            Some((dot_col_idx as usize) + if show_index { 1 } else { 0 })
        } else {
            None
        };
        for (ix, col) in strcols.iter_mut().enumerate() {
            let is_dot_col = dot_col_pos == Some(ix);
            let cwidth = if (dot_row_idx as usize) < col.len() {
                ts_char_len(&col[dot_row_idx as usize])
            } else {
                0
            };
            let dots: &[u8] = if cwidth > 3 || is_dot_col { b"..." } else { b".." };
            let (mut cw, mode) = if ix == 0 && show_index {
                (cwidth, 1i64)
            } else if is_dot_col {
                (4usize, 0i64)
            } else {
                (cwidth, 0i64)
            };
            if is_dot_col {
                cw = 4;
            }
            let dot_str = ts_justify(dots, cw, mode);
            let pos = insert_pos.min(col.len());
            col.insert(pos, dot_str);
        }
    }
    let adjoin_block = |cols: &[Vec<Vec<u8>>]| -> Vec<u8> {
        let widths: Vec<usize> = cols
            .iter()
            .map(|c| c.iter().map(|s| ts_char_len(s)).max().unwrap_or(0))
            .collect();
        let nlines = cols.iter().map(|c| c.len()).max().unwrap_or(0);
        let mut out: Vec<u8> = Vec::new();
        for r in 0..nlines {
            if r > 0 {
                out.push(b'\n');
            }
            for (ci, col) in cols.iter().enumerate() {
                if ci > 0 {
                    out.push(b' ');
                }
                let offset = nlines - col.len();
                let cell: &[u8] = if r >= offset { &col[r - offset] } else { &[] };
                out.extend_from_slice(cell);
                let pad = widths[ci].saturating_sub(ts_char_len(cell));
                out.extend(std::iter::repeat_n(b' ', pad));
            }
        }
        out
    };
    if terminal_width > 0 {
        // StringFormatter._fit_strcols_to_terminal_width
        let lines_now = adjoin_block(&strcols);
        let max_len = lines_now
            .split(|b| *b == b'\n')
            .map(ts_char_len)
            .max()
            .unwrap_or(0) as i64;
        let mut adj_dif = (max_len - terminal_width) + 1;
        let mut col_lens: Vec<i64> = strcols
            .iter()
            .map(|c| c.iter().map(|s| ts_char_len(s)).max().unwrap_or(0) as i64)
            .collect();
        while adj_dif > 0 && col_lens.len() > 1 {
            let ncc = col_lens.len();
            let mid = (ncc as f64 / 2.0).round_ties_even() as usize;
            adj_dif -= col_lens[mid] + 1;
            col_lens.remove(mid);
        }
        let max_cols_fitted =
            ((col_lens.len() as i64) - if show_index { 1 } else { 0 }).max(2);
        let idx_off = if show_index { 1usize } else { 0usize };
        let existing_dot_pos = if has_dot_col {
            Some(dot_col_idx as usize + idx_off)
        } else {
            None
        };
        let data_cols: Vec<Vec<Vec<u8>>> = strcols
            .iter()
            .enumerate()
            .filter(|(i, _)| *i >= idx_off && Some(*i) != existing_dot_pos)
            .map(|(_, c)| c.clone())
            .collect();
        if (max_cols_fitted as usize) < data_cols.len() {
            let col_num = (max_cols_fitted / 2) as usize;
            let mut new_data: Vec<Vec<Vec<u8>>> = Vec::new();
            if col_num >= 1 && 2 * col_num < data_cols.len() {
                let dot_len = data_cols.first().map(|c| c.len()).unwrap_or(index_length);
                let dot_col: Vec<Vec<u8>> =
                    (0..dot_len).map(|_| b" ...".to_vec()).collect();
                new_data.extend(data_cols.iter().take(col_num).cloned());
                new_data.push(dot_col);
                new_data.extend(
                    data_cols
                        .iter()
                        .skip(data_cols.len() - col_num)
                        .cloned(),
                );
            } else {
                new_data.extend(
                    data_cols
                        .iter()
                        .take(max_cols_fitted.max(0) as usize)
                        .cloned(),
                );
            }
            let mut new_strcols: Vec<Vec<Vec<u8>>> = Vec::new();
            if show_index {
                new_strcols.push(strcols[0].clone());
            }
            new_strcols.extend(new_data);
            strcols = new_strcols;
        }
    }
    if line_width >= 0 && terminal_width == 0 {
        // StringFormatter._join_multiline
        let mut cols_all = strcols;
        let idx_col: Option<Vec<Vec<u8>>> = if show_index && !cols_all.is_empty() {
            Some(cols_all.remove(0))
        } else {
            None
        };
        let mut lwidth = line_width;
        if let Some(idx) = &idx_col {
            let iw = idx.iter().map(|s| ts_char_len(s)).max().unwrap_or(0) as i64;
            lwidth -= iw + 1;
        }
        let col_widths: Vec<i64> = cols_all
            .iter()
            .map(|c| c.iter().map(|s| ts_char_len(s)).max().unwrap_or(0) as i64)
            .collect();
        // _binify
        let mut bins: Vec<usize> = Vec::new();
        let mut curr: i64 = 0;
        let ncc = col_widths.len();
        for (i, w) in col_widths.iter().enumerate() {
            let w_adj = w + 1;
            curr += w_adj;
            let wrap = if i == ncc - 1 {
                curr + 1 > lwidth && i > 0
            } else {
                curr + 2 > lwidth && i > 0
            };
            if wrap {
                bins.push(i);
                curr = w_adj;
            }
        }
        bins.push(ncc);
        let nbins = bins.len();
        let mut blocks: Vec<Vec<u8>> = Vec::new();
        let mut start = 0usize;
        for (bi, &end) in bins.iter().enumerate() {
            let mut row: Vec<Vec<Vec<u8>>> = Vec::new();
            if let Some(idx) = &idx_col {
                row.push(idx.clone());
            }
            for c in &cols_all[start..end] {
                row.push(c.clone());
            }
            if nbins > 1 {
                let nrows_b = row.last().map(|c| c.len()).unwrap_or(0);
                let cont: Vec<Vec<u8>> = if end <= cols_all.len() && bi < nbins - 1 {
                    let mut v: Vec<Vec<u8>> = vec![b" \\".to_vec()];
                    for _ in 1..nrows_b {
                        v.push(b"  ".to_vec());
                    }
                    v
                } else {
                    vec![b" ".to_vec(); nrows_b]
                };
                row.push(cont);
            }
            blocks.push(adjoin_block(&row));
            start = end;
        }
        let mut out: Vec<u8> = Vec::new();
        for (i, b) in blocks.iter().enumerate() {
            if i > 0 {
                out.extend_from_slice(b"\n\n");
            }
            out.extend_from_slice(b);
        }
        return Ok(PyBytes::new_bound(py, &out));
    }
    // Adjoin with single space, each block right-padded to visible width.
    let widths: Vec<usize> = strcols
        .iter()
        .map(|c| c.iter().map(|s| ts_char_len(s)).max().unwrap_or(0))
        .collect();
    let nlines = strcols.iter().map(|c| c.len()).max().unwrap_or(0);
    let mut out: Vec<u8> = Vec::new();
    for r in 0..nlines {
        if r > 0 {
            out.push(b'\n');
        }
        for (ci, col) in strcols.iter().enumerate() {
            if ci > 0 {
                out.push(b' ');
            }
            // adjoin top-pads shorter columns with blank lines
            let offset = nlines - col.len();
            let cell: &[u8] = if r >= offset { &col[r - offset] } else { &[] };
            out.extend_from_slice(cell);
            let pad = widths[ci].saturating_sub(ts_char_len(cell));
            out.extend(std::iter::repeat_n(b' ', pad));
        }
    }
    Ok(PyBytes::new_bound(py, &out))
}


/// Per-column valid counts over typed arrays (same packing as
/// valid_row_range_typed): kind 0 u8 validity, 1 f64 !NaN, 2 i64 != MIN,
/// 3 f32 !NaN. has=false columns count as nrows.
#[pyfunction]
fn valid_counts_typed(
    arrays: Vec<Bound<'_, PyAny>>,
    kinds: Vec<i64>,
    has: Vec<bool>,
    nrows: usize,
) -> PyResult<Vec<i64>> {
    let mut out: Vec<i64> = Vec::with_capacity(arrays.len());
    for (obj, (kd, h)) in arrays.iter().zip(kinds.iter().zip(has.iter())) {
        if !*h {
            out.push(nrows as i64);
            continue;
        }
        let bad = || PyValueError::new_err("valid_counts_typed: bad array");
        let count: i64 = match *kd {
            1 => {
                let b = PyBuffer::<f64>::get_bound(obj).map_err(|_| bad())?;
                if !check_buf(&b) {
                    return Err(bad());
                }
                // SAFETY: validated; b outlives the count.
                let sl = unsafe {
                    std::slice::from_raw_parts(b.buf_ptr() as *const f64, b.shape()[0])
                };
                sl.par_iter().filter(|x| !x.is_nan()).count() as i64
            }
            3 => {
                let b = PyBuffer::<f32>::get_bound(obj).map_err(|_| bad())?;
                if !check_buf(&b) {
                    return Err(bad());
                }
                let sl = unsafe {
                    std::slice::from_raw_parts(b.buf_ptr() as *const f32, b.shape()[0])
                };
                sl.par_iter().filter(|x| !x.is_nan()).count() as i64
            }
            2 => {
                let b = i64_buf(obj)?;
                let sl = i64_slice(&b);
                sl.par_iter().filter(|x| **x != i64::MIN).count() as i64
            }
            _ => {
                let b = PyBuffer::<u8>::get_bound(obj).map_err(|_| bad())?;
                if !check_buf(&b) {
                    return Err(bad());
                }
                let sl = unsafe {
                    std::slice::from_raw_parts(b.buf_ptr() as *const u8, b.shape()[0])
                };
                sl.par_iter().filter(|x| **x != 0).count() as i64
            }
        };
        out.push(count);
    }
    Ok(out)
}

/// Assemble DataFrame.info text. mode 0 = empty (0 cols), 1 = verbose
/// table, 2 = non-verbose summary. Lines joined with "\n" (the memory
/// line element carries its own trailing newline, as in pandas).
#[pyfunction]
fn format_info(
    py: Python<'_>,
    first_line: String,
    index_line: String,
    mode: i64,
    headers: Vec<String>,
    rows: Vec<Vec<String>>,
    columns_line: String,
    dtypes_line: String,
    memory_line: String,
) -> PyResult<Bound<'_, PyBytes>> {
    let mut lines: Vec<Vec<u8>> = Vec::new();
    lines.push(first_line.into_bytes());
    lines.push(index_line.into_bytes());
    if mode == 0 {
        lines.push(b"Empty DataFrame\n".to_vec());
    } else if mode == 1 {
        lines.push(format!("Data columns (total {} columns):", rows.len()).into_bytes());
        let ncol = headers.len();
        let mut widths: Vec<usize> = headers.iter().map(|h| ts_char_len(h.as_bytes())).collect();
        for r in &rows {
            for (i, c) in r.iter().enumerate() {
                let w = ts_char_len(c.as_bytes());
                if w > widths[i] {
                    widths[i] = w;
                }
            }
        }
        let _ = ncol;
        let put = |s: &[u8], w: usize| -> Vec<u8> {
            let mut v = ts_truncate_chars(s, w);
            while ts_char_len(&v) < w {
                v.push(b' ');
            }
            v
        };
        let mut header_line: Vec<u8> = Vec::new();
        for (i, h) in headers.iter().enumerate() {
            if i > 0 {
                header_line.extend_from_slice(b"  ");
            }
            header_line.extend_from_slice(&put(h.as_bytes(), widths[i]));
        }
        lines.push(header_line);
        let mut sep_line: Vec<u8> = Vec::new();
        for (i, h) in headers.iter().enumerate() {
            if i > 0 {
                sep_line.extend_from_slice(b"  ");
            }
            let dashes = vec![b'-'; ts_char_len(h.as_bytes())];
            sep_line.extend_from_slice(&put(&dashes, widths[i]));
        }
        lines.push(sep_line);
        for r in &rows {
            let mut line: Vec<u8> = Vec::new();
            for (i, c) in r.iter().enumerate() {
                if i > 0 {
                    line.extend_from_slice(b"  ");
                }
                line.extend_from_slice(&put(c.as_bytes(), widths[i]));
            }
            lines.push(line);
        }
        lines.push(dtypes_line.into_bytes());
        if !memory_line.is_empty() {
            lines.push(memory_line.into_bytes());
        }
    } else {
        lines.push(columns_line.into_bytes());
        lines.push(dtypes_line.into_bytes());
        if !memory_line.is_empty() {
            lines.push(memory_line.into_bytes());
        }
    }
    let mut out: Vec<u8> = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        if i > 0 {
            out.push(b'\n');
        }
        out.extend_from_slice(l);
    }
    Ok(PyBytes::new_bound(py, &out))
}


/// As-of lookup positions: direction 0 = ffill (last src <= tgt),
/// 1 = bfill (first src >= tgt). tolerance < 0 = unlimited, else max
/// label distance. src must be sorted ascending.
#[pyfunction]
fn asof_positions<'py>(
    py: Python<'py>,
    src: Bound<'py, PyAny>,
    tgt: Bound<'py, PyAny>,
    direction: i64,
    tolerance: i64,
) -> PyResult<Bound<'py, PyBytes>> {
    let sbuf = i64_buf(&src)?;
    let tbuf = i64_buf(&tgt)?;
    let s = i64_slice(&sbuf);
    let t = i64_slice(&tbuf);
    let chunk = 65536usize;
    let (s_ref, t_ref): (&[i64], &[i64]) = (s, t);
    let parts: Vec<Vec<i64>> = get_pool().install(|| {
        t_ref
            .par_chunks(chunk)
            .map(|part| {
                part.iter()
                    .map(|&tv| {
                        let pos: i64 = if direction == 0 {
                            let idx = s_ref.partition_point(|&x| x <= tv);
                            if idx == 0 {
                                -1
                            } else {
                                let cand = (idx - 1) as i64;
                                if tolerance >= 0
                                    && tv - s_ref[idx - 1] > tolerance
                                {
                                    -1
                                } else {
                                    cand
                                }
                            }
                        } else if direction == 1 {
                            let idx = s_ref.partition_point(|&x| x < tv);
                            if idx >= s_ref.len()
                                || (tolerance >= 0 && s_ref[idx] - tv > tolerance)
                            {
                                -1
                            } else {
                                idx as i64
                            }
                        } else {
                            let idx = s_ref.partition_point(|&x| x < tv);
                            let right = if idx < s_ref.len() { Some(idx) } else { None };
                            let left = if idx > 0 { Some(idx - 1) } else { None };
                            let cand = match (left, right) {
                                (Some(l), Some(r)) => {
                                    if s_ref[r] - tv <= tv - s_ref[l] {
                                        Some(r)
                                    } else {
                                        Some(l)
                                    }
                                }
                                (Some(l), None) => Some(l),
                                (None, Some(r)) => Some(r),
                                (None, None) => None,
                            };
                            match cand {
                                None => -1,
                                Some(ci) => {
                                    if tolerance >= 0
                                        && (s_ref[ci] - tv).abs() > tolerance
                                    {
                                        -1
                                    } else {
                                        ci as i64
                                    }
                                }
                            }
                        };
                        pos
                    })
                    .collect::<Vec<i64>>()
            })
            .collect()
    });
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out: Vec<i64> = Vec::with_capacity(total);
    for p in &parts {
        out.extend_from_slice(p);
    }
    Ok(positions_bytes(py, &out))
}


/// f64 as-of lookup (see asof_positions); tolerance < 0 = unlimited.
#[pyfunction]
fn asof_positions_f64<'py>(
    py: Python<'py>,
    src: Bound<'py, PyAny>,
    tgt: Bound<'py, PyAny>,
    direction: i64,
    tolerance: f64,
) -> PyResult<Bound<'py, PyBytes>> {
    let sbuf = PyBuffer::<f64>::get_bound(&src)
        .map_err(|_| PyValueError::new_err("asof_positions_f64: f64 src"))?;
    let tbuf = PyBuffer::<f64>::get_bound(&tgt)
        .map_err(|_| PyValueError::new_err("asof_positions_f64: f64 tgt"))?;
    if !check_buf(&sbuf) || !check_buf(&tbuf) {
        return Err(PyValueError::new_err("asof_positions_f64: bad shape"));
    }
    // SAFETY: validated above; buffers outlive the pool work.
    let (s, t): (&[f64], &[f64]) = unsafe {
        (
            std::slice::from_raw_parts(sbuf.buf_ptr() as *const f64, sbuf.shape()[0]),
            std::slice::from_raw_parts(tbuf.buf_ptr() as *const f64, tbuf.shape()[0]),
        )
    };
    let chunk = 65536usize;
    let (s_ref, t_ref): (&[f64], &[f64]) = (s, t);
    let parts: Vec<Vec<i64>> = get_pool().install(|| {
        t_ref
            .par_chunks(chunk)
            .map(|part| {
                part.iter()
                    .map(|&tv| {
                        let pos: i64 = if direction == 0 {
                            let idx = s_ref.partition_point(|&x| x <= tv);
                            if idx == 0
                                || (tolerance >= 0.0 && tv - s_ref[idx - 1] > tolerance)
                            {
                                -1
                            } else {
                                (idx - 1) as i64
                            }
                        } else if direction == 1 {
                            let idx = s_ref.partition_point(|&x| x < tv);
                            if idx >= s_ref.len()
                                || (tolerance >= 0.0 && s_ref[idx] - tv > tolerance)
                            {
                                -1
                            } else {
                                idx as i64
                            }
                        } else {
                            let idx = s_ref.partition_point(|&x| x < tv);
                            let right = if idx < s_ref.len() { Some(idx) } else { None };
                            let left = if idx > 0 { Some(idx - 1) } else { None };
                            let cand = match (left, right) {
                                (Some(l), Some(r)) => {
                                    if s_ref[r] - tv <= tv - s_ref[l] {
                                        Some(r)
                                    } else {
                                        Some(l)
                                    }
                                }
                                (Some(l), None) => Some(l),
                                (None, Some(r)) => Some(r),
                                (None, None) => None,
                            };
                            match cand {
                                None => -1,
                                Some(ci) => {
                                    if tolerance >= 0.0
                                        && (s_ref[ci] - tv).abs() > tolerance
                                    {
                                        -1
                                    } else {
                                        ci as i64
                                    }
                                }
                            }
                        };
                        pos
                    })
                    .collect::<Vec<i64>>()
            })
            .collect()
    });
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out: Vec<i64> = Vec::with_capacity(total);
    for p in &parts {
        out.extend_from_slice(p);
    }
    Ok(positions_bytes(py, &out))
}


/// Gaussian KDE evaluation: density(x) for each grid point with scalar
/// bandwidth h (scipy gaussian_kde 1-D semantics).
#[pyfunction]
fn kde_eval<'py>(
    py: Python<'py>,
    data: Bound<'py, PyAny>,
    grid: Bound<'py, PyAny>,
    h: f64,
) -> PyResult<Bound<'py, PyBytes>> {
    let dbuf = PyBuffer::<f64>::get_bound(&data)
        .map_err(|_| PyValueError::new_err("kde_eval: f64 data"))?;
    let gbuf = PyBuffer::<f64>::get_bound(&grid)
        .map_err(|_| PyValueError::new_err("kde_eval: f64 grid"))?;
    if !check_buf(&dbuf) || !check_buf(&gbuf) || dbuf.shape()[0] == 0 || h <= 0.0 {
        return Err(PyValueError::new_err("kde_eval: bad shapes"));
    }
    // SAFETY: validated above; buffers outlive the pool work.
    let (d, g): (&[f64], &[f64]) = unsafe {
        (
            std::slice::from_raw_parts(dbuf.buf_ptr() as *const f64, dbuf.shape()[0]),
            std::slice::from_raw_parts(gbuf.buf_ptr() as *const f64, gbuf.shape()[0]),
        )
    };
    let n = d.len() as f64;
    let norm = 1.0 / (n * h * (2.0 * std::f64::consts::PI).sqrt());
    let chunk = 4096usize;
    let (d_ref, g_ref): (&[f64], &[f64]) = (d, g);
    let parts: Vec<Vec<f64>> = get_pool().install(|| {
        g_ref
            .par_chunks(chunk)
            .map(|part| {
                part.iter()
                    .map(|&x| {
                        let mut s = 0.0f64;
                        for &xi in d_ref {
                            let z = (x - xi) / h;
                            s += (-0.5 * z * z).exp();
                        }
                        s * norm
                    })
                    .collect::<Vec<f64>>()
            })
            .collect()
    });
    let mut out: Vec<f64> = Vec::with_capacity(g.len());
    for p in &parts {
        out.extend_from_slice(p);
    }
    let mut bytes = Vec::with_capacity(out.len() * 8);
    for v in &out {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(PyBytes::new_bound(py, &bytes))
}


fn ts_format_complex_fixed(re: f64, im: f64, digits: usize, leading: bool, eng: bool) -> Vec<u8> {
    let mut out = fmt_fixed(re, digits, leading, eng);
    if im.is_sign_negative() {
        out.extend_from_slice(&fmt_fixed(im, digits, false, eng));
    } else {
        out.push(b'+');
        out.extend_from_slice(&fmt_fixed(im, digits, false, eng));
    }
    out.push(b'j');
    out
}

fn ts_trim_zeros_complex(strings: &mut [Vec<u8>], dec: &[u8]) {
    if strings.is_empty() {
        return;
    }
    let mut reals: Vec<Vec<u8>> = Vec::with_capacity(strings.len());
    let mut imags: Vec<Vec<u8>> = Vec::with_capacity(strings.len());
    for s in strings.iter() {
        // re.split(r"([j+-])", x) keeping delimiters
        let mut parts: Vec<Vec<u8>> = Vec::new();
        let mut cur: Vec<u8> = Vec::new();
        for &b in s.iter() {
            if b == b'j' || b == b'+' || b == b'-' {
                parts.push(std::mem::take(&mut cur));
                parts.push(vec![b]);
            } else {
                cur.push(b);
            }
        }
        parts.push(cur);
        let n = parts.len();
        if n < 4 {
            reals.push(s.clone());
            imags.push(Vec::new());
            continue;
        }
        let mut real: Vec<u8> = Vec::new();
        for p in &parts[..n - 4] {
            real.extend_from_slice(p);
        }
        let mut imag: Vec<u8> = Vec::new();
        for p in &parts[n - 4..n - 2] {
            imag.extend_from_slice(p);
        }
        reals.push(real);
        imags.push(imag);
    }
    let mut all: Vec<Vec<u8>> = reals.clone();
    all.extend(imags.iter().cloned());
    html_trim_zeros(&mut all, dec);
    let count = strings.len();
    let padded_length = all
        .iter()
        .map(|p| ts_char_len(p))
        .max()
        .unwrap_or(0)
        .saturating_sub(1);
    for i in 0..count {
        let real_pt = &all[i];
        let imag_pt = &all[count + i];
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(real_pt);
        if imag_pt.is_empty() {
            out.push(b'j');
            strings[i] = out;
            continue;
        }
        out.push(imag_pt[0]);
        let rest = &imag_pt[1..];
        let rest_len = ts_char_len(rest);
        if rest_len < padded_length {
            out.extend(std::iter::repeat_n(b' ', padded_length - rest_len));
        }
        out.extend_from_slice(rest);
        out.push(b'j');
        strings[i] = out;
    }
}

fn ts_format_complex_col(
    vals: &[(f64, f64)],
    digits: usize,
    leading_space: bool,
    dec: &[u8],
    na_rep: &[u8],
) -> Vec<Vec<u8>> {
    let render = |eng: bool| -> Vec<Vec<u8>> {
        vals.iter()
            .map(|(re, im)| {
                let (re_nan, im_nan) = (re.is_nan(), im.is_nan());
                if re_nan && im_nan {
                    let mut s: Vec<u8> = Vec::new();
                    s.extend_from_slice(na_rep);
                    s.push(b'+');
                    s.extend_from_slice(na_rep);
                    s.push(b'j');
                    return s;
                }
                if re_nan {
                    let mut imag_s = fmt_fixed(*im, digits, leading_space, eng);
                    ts_decimal_replace(&mut imag_s, dec);
                    let stripped: Vec<u8> = imag_s
                        .iter()
                        .skip_while(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c))
                        .copied()
                        .collect();
                    let mut s: Vec<u8> = Vec::new();
                    s.extend_from_slice(na_rep);
                    if stripped.first() != Some(&b'-') {
                        s.push(b'+');
                    }
                    s.extend_from_slice(&stripped);
                    s.push(b'j');
                    return s;
                }
                if im_nan {
                    let mut s = fmt_fixed(*re, digits, leading_space, eng);
                    ts_decimal_replace(&mut s, dec);
                    s.push(b'+');
                    s.extend_from_slice(na_rep);
                    s.push(b'j');
                    return s;
                }
                let mut s = ts_format_complex_fixed(*re, *im, digits, leading_space, eng);
                ts_decimal_replace(&mut s, dec);
                s
            })
            .collect()
    };
    let mut strings = render(false);
    ts_trim_zeros_complex(&mut strings, dec);
    let maxlen = strings.iter().map(|s| ts_char_len(s)).max().unwrap_or(0);
    let small_thresh = 10f64.powi(-(digits as i32));
    let has_large = vals.iter().any(|(re, im)| re.hypot(*im) > 1e6);
    let has_small = vals
        .iter()
        .any(|(re, im)| {
            let m = re.hypot(*im);
            m < small_thresh && m > 0.0
        });
    if has_small || (maxlen > digits + 6 && has_large) {
        strings = render(true);
        ts_trim_zeros_complex(&mut strings, dec);
    }
    strings
}


/// Total shallow memory accounting (pandas DataFrame.memory_usage
/// semantics): per-column kinds 0=numpy (itemsize*n), 1=object (8*n),
/// 2=masked ((itemsize+1)*n), 3=categorical (itemsize*n + extra),
/// 4=arrow (extra = pyarrow buffer total). Plus index_bytes.
#[pyfunction]
fn memory_usage_total(
    kinds: Vec<i64>,
    itemsizes: Vec<i64>,
    extras: Vec<i64>,
    n: i64,
    index_bytes: i64,
) -> PyResult<i64> {
    if kinds.len() != itemsizes.len() || kinds.len() != extras.len() {
        return Err(PyValueError::new_err("memory_usage_total: arity"));
    }
    let mut total: i64 = index_bytes;
    for i in 0..kinds.len() {
        let b: i64 = match kinds[i] {
            0 => itemsizes[i] * n,
            1 => 8 * n,
            2 => (itemsizes[i] + 1) * n,
            3 => itemsizes[i] * n + extras[i],
            4 => extras[i],
            _ => extras[i],
        };
        total += b;
    }
    Ok(total)
}


/// Row-major flat indices for MultiIndex codes (xarray grid scatter):
/// negative codes wrap to `code + size` (NumPy fancy-index semantics,
/// matching xarray's `data[codes_tuple] = values` assignment).
/// `codes` is the per-level code arrays concatenated (level-major),
/// `shape` the level sizes, `n` the row count.
#[pyfunction]
fn xr_flat_indices<'py>(
    py: Python<'py>,
    codes_obj: Bound<'py, PyAny>,
    shape: Vec<i64>,
    n: i64,
) -> PyResult<Bound<'py, PyBytes>> {
    let levels = shape.len();
    if levels == 0 || n < 0 {
        return Err(PyValueError::new_err("xr_flat_indices: bad shape/n"));
    }
    let n_us = n as usize;
    let buf = PyBuffer::<i64>::get_bound(&codes_obj)
        .map_err(|_| PyValueError::new_err("xr_flat_indices: bad codes"))?;
    if buf.shape().len() != 1 || buf.shape()[0] != levels * n_us {
        return Err(PyValueError::new_err(
            "xr_flat_indices: codes length mismatch",
        ));
    }
    if shape.iter().any(|&s| s <= 0) {
        if n_us == 0 {
            return Ok(PyBytes::new_bound(py, &[]));
        }
        return Err(PyValueError::new_err("xr_flat_indices: bad shape"));
    }
    let mut strides = vec![1i64; levels];
    for l in (0..levels - 1).rev() {
        strides[l] = strides[l + 1] * shape[l + 1];
    }
    let ptr = buf.buf_ptr() as *const i64;
    let mut out: Vec<i64> = Vec::with_capacity(n_us);
    for i in 0..n_us {
        let mut flat: i64 = 0;
        for l in 0..levels {
            let mut c = unsafe { *ptr.add(l * n_us + i) };
            if c < 0 {
                c += shape[l];
            }
            if !(0..shape[l]).contains(&c) {
                return Err(PyValueError::new_err(
                    "xr_flat_indices: code out of range",
                ));
            }
            flat += c * strides[l];
        }
        out.push(flat);
    }
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * 8)
    };
    Ok(PyBytes::new_bound(py, bytes))
}


/// Minimal Parquet writer: PLAIN encoding, UNCOMPRESSED, one row group,
/// flat schema over bool/int64/float64/string columns with RLE
/// definition levels. Used by the gated native to_parquet subset
/// (index=False, compression=None/uncompressed); everything else
/// routes to pyarrow. Footer is Thrift compact protocol.
struct Tw {
    buf: Vec<u8>,
    last_stack: Vec<i64>,
    last: i64,
}

impl Tw {
    fn new() -> Self {
        Tw {
            buf: Vec::new(),
            last_stack: Vec::new(),
            last: 0,
        }
    }
    fn varint(&mut self, mut v: u64) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                self.buf.push(b);
                break;
            }
            self.buf.push(b | 0x80);
        }
    }
    fn zigzag(&mut self, v: i64) {
        self.varint(((v << 1) ^ (v >> 63)) as u64);
    }
    fn field(&mut self, fid: i64, ttype: u8) {
        let delta = fid - self.last;
        if (1..=15).contains(&delta) {
            self.buf.push(((delta as u8) << 4) | ttype);
        } else {
            self.buf.push(ttype);
            self.zigzag(fid);
        }
        self.last = fid;
    }
    fn begin(&mut self) {
        self.last_stack.push(self.last);
        self.last = 0;
    }
    fn end(&mut self) {
        self.buf.push(0);
        self.last = self.last_stack.pop().unwrap_or(0);
    }
    fn f_i32(&mut self, fid: i64, v: i32) {
        self.field(fid, 5);
        self.zigzag(v as i64);
    }
    fn f_i64(&mut self, fid: i64, v: i64) {
        self.field(fid, 6);
        self.zigzag(v);
    }
    fn f_str(&mut self, fid: i64, s: &[u8]) {
        self.field(fid, 8);
        self.varint(s.len() as u64);
        self.buf.extend_from_slice(s);
    }
    fn f_list(&mut self, fid: i64, elem: u8, len: usize) {
        self.field(fid, 9);
        if len < 15 {
            self.buf.push(((len as u8) << 4) | elem);
        } else {
            self.buf.push(0xf0 | elem);
            self.varint(len as u64);
        }
    }
    fn e_i32(&mut self, v: i32) {
        self.zigzag(v as i64);
    }
    fn e_str(&mut self, s: &[u8]) {
        self.varint(s.len() as u64);
        self.buf.extend_from_slice(s);
    }
}

fn pq_levels(values: &[u8], bit_width: u32) -> Vec<u8> {
    let n = values.len();
    let groups = n.div_ceil(8);
    let mut payload: Vec<u8> = Vec::new();
    let mut v = ((groups as u64) << 1) | 1;
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            payload.push(b);
            break;
        }
        payload.push(b | 0x80);
    }
    for chunk in values.chunks(8) {
        let mut acc: u128 = 0;
        for (k2, &val) in chunk.iter().enumerate() {
            acc |= (val as u128) << ((k2 as u32) * bit_width);
        }
        for bi in 0..bit_width as usize {
            payload.push((acc >> (bi * 8)) as u8);
        }
    }
    let mut out: Vec<u8> = Vec::with_capacity(4 + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

fn pq_def_levels(valid: &[u8]) -> Vec<u8> {
    // DataPageV1 definition levels: 4-byte LE length + RLE/bit-packed
    // hybrid payload (matched against parquet-cpp byte layout).
    let n = valid.len();
    let groups = n.div_ceil(8);
    let mut payload: Vec<u8> = Vec::with_capacity(2 + groups);
    let mut v = ((groups as u64) << 1) | 1;
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            payload.push(b);
            break;
        }
        payload.push(b | 0x80);
    }
    for g in 0..groups {
        let mut byte = 0u8;
        for k in 0..8usize {
            let idx = g * 8 + k;
            if idx < n && valid[idx] != 0 {
                byte |= 1 << k;
            }
        }
        payload.push(byte);
    }
    let mut out: Vec<u8> = Vec::with_capacity(4 + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

fn pq_crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *slot = c;
    }
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc = table[((crc ^ b as u32) & 0xff) as usize] ^ (crc >> 8);
    }
    crc ^ 0xffff_ffff
}

/// gzip container with stored (uncompressed) deflate blocks: valid
/// gzip that any inflate decoder accepts, no flate2 dependency.
fn pq_gzip_store(data: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = vec![0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xff];
    if data.is_empty() {
        out.extend_from_slice(&[1, 0, 0, 0xff, 0xff]);
    } else {
        let mut chunks = data.chunks(65535).peekable();
        while let Some(chunk) = chunks.next() {
            out.push(if chunks.peek().is_none() { 1 } else { 0 });
            let len = chunk.len() as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(chunk);
        }
    }
    out.extend_from_slice(&pq_crc32(data).to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

/// Snappy stream of literal runs only (valid snappy, no copies).
fn pq_snappy_literal(out: &mut Vec<u8>, lit: &[u8]) {
    let len = lit.len();
    if len <= 60 {
        out.push(((len - 1) as u8) << 2);
    } else if len <= 256 {
        out.push(60 << 2);
        out.push((len - 1) as u8);
    } else if len <= 65536 {
        out.push(61 << 2);
        out.extend_from_slice(&((len - 1) as u16).to_le_bytes());
    } else {
        out.push(62 << 2);
        out.extend_from_slice(&((len - 1) as u32).to_le_bytes()[..3]);
    }
    out.extend_from_slice(lit);
}

fn pq_snappy_copy(out: &mut Vec<u8>, offset: usize, mut len: usize) {
    while len > 0 {
        if offset < 2048 && (4..=11).contains(&len) {
            out.push((((offset >> 8) as u8) << 5) | (((len - 4) as u8) << 2) | 1);
            out.push((offset & 0xff) as u8);
            return;
        }
        let chunk = len.min(64);
        out.push((((chunk - 1) as u8) << 2) | 2);
        out.extend_from_slice(&(offset as u16).to_le_bytes());
        len -= chunk;
    }
}

/// Snappy block compression with hash-table match search (greedy).
/// Output format is standard Snappy framing (varint length + blocks),
/// identical container to the previous literal-only encoder.
fn pq_snappy_compress(data: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(data.len() / 2 + 16);
    let mut v = data.len() as u64;
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
    for block in data.chunks(65536) {
        let blen = block.len();
        if blen < 4 {
            pq_snappy_literal(&mut out, block);
            continue;
        }
        let mut table_size: usize = 256;
        while table_size < 16384 && table_size < blen {
            table_size <<= 1;
        }
        let shift = 32 - table_size.trailing_zeros();
        let mut table: Vec<u32> = vec![u32::MAX; table_size];
        let load32 = |i: usize| -> u32 {
            u32::from_le_bytes(block[i..i + 4].try_into().unwrap())
        };
        let hash = |x: u32| -> usize {
            (x.wrapping_mul(0x1e35a7bd) >> shift) as usize
        };
        let mut anchor = 0usize;
        let mut pos = 0usize;
        let mut misses = 0usize;
        while pos + 4 <= blen {
            let cur = load32(pos);
            let h = hash(cur);
            let cand = table[h] as usize;
            table[h] = pos as u32;
            if cand != u32::MAX as usize && cand < pos && load32(cand) == cur {
                let mut mlen = 4usize;
                while pos + mlen + 8 <= blen {
                    let a = u64::from_le_bytes(
                        block[cand + mlen..cand + mlen + 8].try_into().unwrap(),
                    );
                    let b = u64::from_le_bytes(
                        block[pos + mlen..pos + mlen + 8].try_into().unwrap(),
                    );
                    let diff = a ^ b;
                    if diff == 0 {
                        mlen += 8;
                    } else {
                        mlen += (diff.trailing_zeros() / 8) as usize;
                        break;
                    }
                }
                while pos + mlen < blen && block[cand + mlen] == block[pos + mlen] {
                    mlen += 1;
                }
                if pos > anchor {
                    pq_snappy_literal(&mut out, &block[anchor..pos]);
                }
                pq_snappy_copy(&mut out, pos - cand, mlen);
                pos += mlen;
                anchor = pos;
                misses = 0;
                continue;
            }
            misses += 1;
            pos += (misses >> 6) + 1;
        }
        if anchor < blen {
            pq_snappy_literal(&mut out, &block[anchor..blen]);
        }
    }
    out
}


fn pq_compress(codec: i64, data: &[u8]) -> Result<Vec<u8>, String> {
    match codec {
        1 => Ok(pq_snappy_compress(data)), // SNAPPY
        2 => Ok(pq_gzip_store(data)),     // GZIP
        4 => {
            // BROTLI (pure-Rust crate, quality 5 / lgwin 22)
            use std::io::Write as _;
            let mut out: Vec<u8> = Vec::with_capacity(data.len() / 2 + 64);
            {
                let mut w = brotli::CompressorWriter::new(&mut out, 4096, 5, 22);
                w.write_all(data).map_err(|e| e.to_string())?;
            }
            Ok(out)
        }
        6 => zstd::bulk::compress(data, 3).map_err(|e| e.to_string()), // ZSTD
        7 => Ok(lz4_flex::block::compress(data)), // LZ4_RAW
        _ => Ok(data.to_vec()),
    }
}

fn pq_page_header(
    page_data_len: usize,
    comp_len: usize,
    num_values: i64,
    encoding: i32,
    dict_values: Option<i32>,
) -> Vec<u8> {
    let mut w = Tw::new();
    // PageHeader {1: type, 2: uncompressed, 3: compressed,
    //             5: data_page_header{...} | 7: dictionary_page_header{...}}
    if let Some(nd) = dict_values {
        w.f_i32(1, 2); // DICTIONARY_PAGE
        w.f_i32(2, page_data_len as i32);
        w.f_i32(3, comp_len as i32);
        w.field(7, 12);
        w.begin();
        w.f_i32(1, nd);
        w.f_i32(2, 0); // PLAIN
        w.end();
        w.end();
        return w.buf;
    }
    w.f_i32(1, 0); // DATA_PAGE
    w.f_i32(2, page_data_len as i32);
    w.f_i32(3, comp_len as i32);
    w.field(5, 12);
    w.begin();
    w.f_i32(1, num_values as i32);
    w.f_i32(2, encoding);
    w.f_i32(3, 3);
    w.f_i32(4, 3);
    w.end();
    w.end();
    w.buf
}

/// Write a simple Parquet file. kinds: 0=bool, 1=int64, 2=float64,
/// 3=string (BYTE_ARRAY). datas: per-column raw bytes (bool: one byte
/// per row 0/1; i64/f64: little-endian fixed width; string: utf8 data).
/// offsets_list: string columns only (int64 LE offsets, nrows+1);
/// empty for other kinds. valids: one byte per row (1 = defined).
/// pandas_meta: bytes of the "pandas" key-value metadata JSON (may be
/// empty). Returns total bytes written.
fn pq_ptype(kind: i64) -> i32 {
    match kind {
        0 => 0,
        1 => 2,
        2 => 5,
        4 | 5 => 1,
        6 => 4,
        7 => 2,
        9 | 21 => 7,
        10 => 1,
        11 => 2,
        14..=17 => 1,
        18 => 2,
        _ => 6,
    }
}

fn pq_write_leaf_schema(w: &mut Tw, kind: i64, name: &[u8], aux: i64, dec_width: i32) {
    w.begin();
        w.f_i32(1, pq_ptype(kind));
        if kind == 9 || kind == 21 {
            w.f_i32(2, dec_width); // type_length (FIXED_LEN_BYTE_ARRAY)
        }
        w.f_i32(3, 1); // OPTIONAL
        w.f_str(4, name);
        if kind == 9 {
            // converted DECIMAL(5) + logical DECIMAL{scale, precision};
            // aux = precision | scale<<32.
            w.f_i32(6, 5);
            w.f_i32(7, (aux >> 32) as i32); // legacy scale
            w.f_i32(8, aux as i32); // legacy precision
            w.field(10, 12);
            w.begin();
            w.field(5, 12);
            w.begin();
            w.f_i32(1, (aux >> 32) as i32);
            w.f_i32(2, aux as i32);
            w.end();
            w.end();
        }
        if kind == 21 {
            w.field(10, 12); // logicalType FLOAT16 union
            w.begin();
            w.field(15, 12);
            w.begin();
            w.end();
            w.end();
        }
        if kind == 10 {
            w.f_i32(6, 6); // converted DATE
            w.field(10, 12);
            w.begin();
            w.field(6, 12); // DATE logical (empty struct)
            w.begin();
            w.end();
            w.end();
        }
        if kind == 7 {
            // logicalType TIMESTAMP(isAdjustedToUTC, unit); aux =
            // unit_member (1=MILLIS 2=MICROS 3=NANOS) | adjusted<<8.
            // converted_type mirrors parquet-cpp (MILLIS=9, MICROS=10).
            let unit_member = aux & 0xff;
            if unit_member == 1 {
                w.f_i32(6, 9);
            } else if unit_member == 2 {
                w.f_i32(6, 10);
            }
            w.field(10, 12);
            w.begin();
            w.field(8, 12);
            w.begin();
            w.field(1, if aux & 0x100 != 0 { 1 } else { 2 });
            w.field(2, 12);
            w.begin();
            w.field(unit_member, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.end();
        }
        if matches!(kind, 5 | 14 | 15 | 16 | 17 | 18) {
            // converted_type + logical INTEGER(bitWidth, isSigned)
            let (converted, bits, signed): (i32, u8, bool) = match kind {
                5 => (13, 32, false),
                14 => (15, 8, true),
                15 => (16, 16, true),
                16 => (11, 8, false),
                17 => (12, 16, false),
                _ => (14, 64, false),
            };
            w.f_i32(6, converted);
            w.field(10, 12);
            w.begin();
            w.field(10, 12);
            w.begin();
            w.field(1, 3); // BYTE bitWidth
            w.buf.push(bits);
            w.field(2, if signed { 1 } else { 2 }); // bool isSigned
            w.end();
            w.end();
        }
        if kind == 3 || kind == 8 {
            w.f_i32(6, 0); // converted_type UTF8
            w.field(10, 12); // logicalType STRING union
            w.begin();
            w.field(1, 12);
            w.begin();
            w.end();
            w.end();
        }
    w.end();
}

#[pyfunction]
fn write_parquet_rust<'py>(
    py: Python<'py>,
    path: String,
    names: Vec<String>,
    kinds: Vec<i64>,
    datas: Vec<Bound<'py, PyAny>>,
    offsets_list: Vec<Bound<'py, PyAny>>,
    valids: Vec<Bound<'py, PyAny>>,
    nrows: i64,
    codec: i64,
    auxs: Vec<i64>,
    codes_list: Vec<Bound<'py, PyAny>>,
    top_kinds: Vec<i64>,
    groups: Vec<i64>,
    leaf_names: Vec<String>,
    arrow_schema: Vec<u8>,
    pandas_meta: Vec<u8>,
) -> PyResult<i64> {
    let bad = |m: &str| PyValueError::new_err(format!("write_parquet_rust: {m}"));
    let ncols = names.len();
    let nleaf = kinds.len();
    if top_kinds.len() != ncols
        || groups.len() != ncols
        || leaf_names.len() != nleaf
        || auxs.len() != nleaf
        || codes_list.len() != nleaf
        || datas.len() != nleaf
        || offsets_list.len() != nleaf
        || valids.len() != nleaf
        || ncols == 0
        || nrows <= 0
        || groups.iter().sum::<i64>() != nleaf as i64
        || groups.iter().any(|&g| g <= 0)
    {
        return Err(bad("bad args"));
    }
    let mut leaf_top: Vec<usize> = Vec::with_capacity(nleaf);
    for (top_i, &g) in groups.iter().enumerate() {
        for _ in 0..g {
            leaf_top.push(top_i);
        }
    }
    if top_kinds
        .iter()
        .zip(groups.iter())
        .any(|(&tk, &g)| tk != 13 && g != 1)
    {
        return Err(bad("non-struct group must be 1"));
    }
    if (0..nleaf).any(|i| top_kinds[leaf_top[i]] == 13 && kinds[i] == 12) {
        return Err(bad("nested struct leaf gate"));
    }
    let n = nrows as usize;
    let grab = |objs: &Vec<Bound<'py, PyAny>>, i: usize| -> PyResult<PyBuffer<u8>> {
        let buf = PyBuffer::<u8>::get_bound(&objs[i])
            .map_err(|_| PyValueError::new_err("write_parquet_rust: bad buffer"))?;
        if buf.shape().len() != 1 {
            return Err(PyValueError::new_err("write_parquet_rust: buffer not 1-D"));
        }
        Ok(buf)
    };
    let mut data_bufs: Vec<PyBuffer<u8>> = Vec::with_capacity(nleaf);
    let mut off_bufs: Vec<PyBuffer<u8>> = Vec::with_capacity(nleaf);
    let mut valid_bufs: Vec<PyBuffer<u8>> = Vec::with_capacity(nleaf);
    let mut code_bufs: Vec<PyBuffer<u8>> = Vec::with_capacity(nleaf);
    for i in 0..nleaf {
        data_bufs.push(grab(&datas, i)?);
        off_bufs.push(grab(&offsets_list, i)?);
        valid_bufs.push(grab(&valids, i)?);
        code_bufs.push(grab(&codes_list, i)?);
    }
    let bytes_of = |buf: &PyBuffer<u8>| -> &[u8] {
        // SAFETY: shape/item_size validated at grab (u8, 1-D); buffers
        // are kept alive in the vectors above for the whole call.
        unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const u8, buf.shape()[0]) }
    };
    // Validate everything before touching the filesystem.
    let mut pages: Vec<(Option<(i32, Vec<u8>)>, Vec<u8>)> = Vec::with_capacity(nleaf);
    let mut dec_widths: Vec<i32> = vec![16; nleaf];
    let mut page_nvals: Vec<i64> = vec![nrows; nleaf];
    // Per-column statistics for the footer: (null_count, min_plain, max_plain).
    let mut col_stats: Vec<(i64, Option<Vec<u8>>, Option<Vec<u8>>)> =
        vec![(0, None, None); nleaf];
    for i in 0..nleaf {
        let valid = bytes_of(&valid_bufs[i]);
        if valid.len() != n {
            return Err(bad("validity length mismatch"));
        }
        let mut page = if top_kinds[leaf_top[i]] == 13 && kinds[i] == 8 {
            // Struct validity travels in bit 32 of the packed dict
            // codes; the dict arm builds the def-level prefix.
            Vec::new()
        } else if top_kinds[leaf_top[i]] == 13 {
            let struct_valid = bytes_of(&code_bufs[i]);
            if struct_valid.len() != n {
                return Err(bad("struct validity length mismatch"));
            }
            let mut def_levels: Vec<u8> = Vec::with_capacity(n);
            for row in 0..n {
                def_levels.push(if struct_valid[row] == 0 {
                    0
                } else if valid[row] != 0 {
                    2
                } else {
                    1
                });
            }
            pq_levels(&def_levels, 2)
        } else {
            pq_def_levels(valid)
        };
        let mut dict_page: Option<(i32, Vec<u8>)> = None;
        match kinds[i] {
            0 => {
                let data = bytes_of(&data_bufs[i]);
                if data.len() != n {
                    return Err(bad("bool data length mismatch"));
                }
                let mut cur = 0u8;
                let mut fill = 0usize;
                for (row, &is_def) in valid.iter().enumerate() {
                    if is_def != 0 {
                        if data[row] != 0 {
                            cur |= 1 << fill;
                        }
                        fill += 1;
                        if fill == 8 {
                            page.push(cur);
                            cur = 0;
                            fill = 0;
                        }
                    }
                }
                if fill > 0 {
                    page.push(cur);
                }
            }
            1 | 2 | 7 | 11 | 18 => {
                let data = bytes_of(&data_bufs[i]);
                if data.len() != n * 8 {
                    return Err(bad("numeric data length mismatch"));
                }
                for row in 0..n {
                    if valid[row] != 0 {
                        page.extend_from_slice(&data[row * 8..row * 8 + 8]);
                    }
                }
            }
            4..=6 | 10 | 14..=17 => {
                let data = bytes_of(&data_bufs[i]);
                if data.len() != n * 4 {
                    return Err(bad("numeric32 data length mismatch"));
                }
                for row in 0..n {
                    if valid[row] != 0 {
                        page.extend_from_slice(&data[row * 4..row * 4 + 4]);
                    }
                }
            }
            3 | 19 => {
                let data = bytes_of(&data_bufs[i]);
                let offb = bytes_of(&off_bufs[i]);
                if offb.len() != (n + 1) * 8 {
                    return Err(bad("string offsets length mismatch"));
                }
                let mut offs: Vec<i64> = Vec::with_capacity(n + 1);
                for c in offb.as_chunks::<8>().0 {
                    offs.push(i64::from_le_bytes(*c));
                }
                if offs[0] != 0 || *offs.last().unwrap_or(&-1) != data.len() as i64 {
                    return Err(bad("string offsets out of range"));
                }
                for row in 0..n {
                    if valid[row] != 0 {
                        let (s0, s1) = (offs[row], offs[row + 1]);
                        if s0 < 0 || s1 < s0 || s1 as usize > data.len() {
                            return Err(bad("string offsets out of range"));
                        }
                        page.extend_from_slice(&(s1 - s0).to_le_bytes()[..4]);
                        page.extend_from_slice(&data[s0 as usize..s1 as usize]);
                    }
                }
            }
            9 => {
                // Decimal FLBA: big-endian two's-complement unscaled
                // values at the precision-derived width (1..16).
                let data = bytes_of(&data_bufs[i]);
                if n == 0 || data.len() % n != 0 {
                    return Err(bad("decimal data length mismatch"));
                }
                let width = data.len() / n;
                if width == 0 || width > 16 {
                    return Err(bad("decimal width out of range"));
                }
                dec_widths[i] = width as i32;
                for row in 0..n {
                    if valid[row] != 0 {
                        page.extend_from_slice(&data[row * width..row * width + width]);
                    }
                }
            }
            27 => {
                // LIST<LIST<LIST<LIST<LIST<LIST<LIST<LIST<element>>>>>>>>:
                // datas = flattened present innermost PLAIN
                // elements; offsets_list = [L8 (c8+1), L7 (c7+1),
                // L6 (c6+1), L5 (c5+1), L4 (c4+1), L3 (c3+1),
                // L2 (c2+1), L1 (n+1)]; codes = seven int64 slot
                // counts (c2..c8) + L2..L8 validity + element
                // validity. Def: 0 null L1, 1 empty L1, 2 null L2,
                // 3 empty L2, 4 null L3, 5 empty L3, 6 null L4,
                // 7 empty L4, 8 null L5, 9 empty L5, 10 null L6,
                // 11 empty L6, 12 null L7, 13 empty L7, 14 null
                // L8, 15 empty L8, 16 null scalar, 17 present.
                // Rep: 0 new row, 1 new L2, 2 new L3, 3 new L4,
                // 4 new L5, 5 new L6, 6 new L7, 7 new L8,
                // 8 subsequent scalar.
                let elem_kind = auxs[i] & 0xff;
                let elem_width: usize = match elem_kind {
                    0 => 1,
                    1 | 2 => 8,
                    4 | 6 => 4,
                    3 => 0,
                    7 => 4,
                    _ => return Err(bad("oct list element kind")),
                };
                let codeb_all = bytes_of(&code_bufs[i]);
                if codeb_all.len() < 56 {
                    return Err(bad("oct list codes short"));
                }
                let rd_i64 = |off: usize| -> i64 {
                    i64::from_le_bytes(codeb_all[off..off + 8].try_into().unwrap())
                };
                let (c2_raw, c3_raw, c4_raw, c5_raw, c6_raw, c7_raw, c8_raw) = (
                    rd_i64(0),
                    rd_i64(8),
                    rd_i64(16),
                    rd_i64(24),
                    rd_i64(32),
                    rd_i64(40),
                    rd_i64(48),
                );
                if c2_raw < 0 || c3_raw < 0 || c4_raw < 0 || c5_raw < 0 || c6_raw < 0 || c7_raw < 0 || c8_raw < 0 {
                    return Err(bad("oct list slot counts negative"));
                }
                let (c2, c3, c4, c5, c6, c7, c8) = (
                    c2_raw as usize,
                    c3_raw as usize,
                    c4_raw as usize,
                    c5_raw as usize,
                    c6_raw as usize,
                    c7_raw as usize,
                    c8_raw as usize,
                );
                let data = bytes_of(&data_bufs[i]);
                let offb = bytes_of(&off_bufs[i]);
                if offb.len() != (c8 + 1 + c7 + 1 + c6 + 1 + c5 + 1 + c4 + 1 + c3 + 1 + c2 + 1 + n + 1) * 8 {
                    return Err(bad("oct list offsets length mismatch"));
                }
                let mut offs_all: Vec<i64> =
                    Vec::with_capacity(c8 + c7 + c6 + c5 + c4 + c3 + c2 + n + 8);
                for ch in offb.as_chunks::<8>().0 {
                    offs_all.push(i64::from_le_bytes(*ch));
                }
                let l8_offs = &offs_all[..c8 + 1];
                let l7_offs = &offs_all[c8 + 1..c8 + 2 + c7];
                let l6_offs = &offs_all[c8 + 2 + c7..c8 + 3 + c7 + c6];
                let l5_offs = &offs_all[c8 + 3 + c7 + c6..c8 + 4 + c7 + c6 + c5];
                let l4_offs =
                    &offs_all[c8 + 4 + c7 + c6 + c5..c8 + 5 + c7 + c6 + c5 + c4];
                let l3_offs = &offs_all
                    [c8 + 5 + c7 + c6 + c5 + c4..c8 + 6 + c7 + c6 + c5 + c4 + c3];
                let l2_offs = &offs_all
                    [c8 + 6 + c7 + c6 + c5 + c4 + c3..c8 + 7 + c7 + c6 + c5 + c4 + c3 + c2];
                let l1_offs = &offs_all[c8 + 7 + c7 + c6 + c5 + c4 + c3 + c2..];
                if *l8_offs.first().unwrap_or(&-1) != 0
                    || *l7_offs.first().unwrap_or(&-1) != 0
                    || *l6_offs.first().unwrap_or(&-1) != 0
                    || *l5_offs.first().unwrap_or(&-1) != 0
                    || *l4_offs.first().unwrap_or(&-1) != 0
                    || *l3_offs.first().unwrap_or(&-1) != 0
                    || *l2_offs.first().unwrap_or(&-1) != 0
                    || *l1_offs.first().unwrap_or(&-1) != 0
                    || l8_offs.windows(2).any(|w| w[1] < w[0])
                    || l7_offs.windows(2).any(|w| w[1] < w[0])
                    || l6_offs.windows(2).any(|w| w[1] < w[0])
                    || l5_offs.windows(2).any(|w| w[1] < w[0])
                    || l4_offs.windows(2).any(|w| w[1] < w[0])
                    || l3_offs.windows(2).any(|w| w[1] < w[0])
                    || l2_offs.windows(2).any(|w| w[1] < w[0])
                    || l1_offs.windows(2).any(|w| w[1] < w[0])
                    || *l7_offs.last().unwrap_or(&-1) != c8 as i64
                    || *l6_offs.last().unwrap_or(&-1) != c7 as i64
                    || *l5_offs.last().unwrap_or(&-1) != c6 as i64
                    || *l4_offs.last().unwrap_or(&-1) != c5 as i64
                    || *l3_offs.last().unwrap_or(&-1) != c4 as i64
                    || *l2_offs.last().unwrap_or(&-1) != c3 as i64
                    || *l1_offs.last().unwrap_or(&-1) != c2 as i64
                {
                    return Err(bad("oct list offsets out of range"));
                }
                let total_elems = *l8_offs.last().unwrap_or(&0) as usize;
                let codeb = &codeb_all[56..];
                if codeb.len() != c2 + c3 + c4 + c5 + c6 + c7 + c8 + total_elems {
                    return Err(bad("oct list codes length mismatch"));
                }
                let (l2_valid, rest1) = codeb.split_at(c2);
                let (l3_valid, rest2) = rest1.split_at(c3);
                let (l4_valid, rest3) = rest2.split_at(c4);
                let (l5_valid, rest4) = rest3.split_at(c5);
                let (l6_valid, rest5) = rest4.split_at(c6);
                let (l7_valid, rest6) = rest5.split_at(c7);
                let (l8_valid, elem_valid) = rest6.split_at(c8);
                let present_count: usize =
                    elem_valid.iter().filter(|&&b| b != 0).count();
                let expected_len = if elem_kind == 0 {
                    present_count.div_ceil(8)
                } else {
                    present_count * elem_width
                };
                if elem_kind != 3 && data.len() != expected_len {
                    return Err(bad("oct list data length mismatch"));
                }
                if elem_kind == 3 {
                    let mut pos = 0usize;
                    let mut seen = 0usize;
                    while pos < data.len() {
                        if pos + 4 > data.len() {
                            return Err(bad("oct list string truncated"));
                        }
                        let ln = i32::from_le_bytes(
                            data[pos..pos + 4].try_into().unwrap(),
                        );
                        if ln < 0 || pos + 4 + ln as usize > data.len() {
                            return Err(bad("oct list string length range"));
                        }
                        pos += 4 + ln as usize;
                        seen += 1;
                    }
                    if seen != present_count {
                        return Err(bad("oct list string count mismatch"));
                    }
                }
                let mut def_levels: Vec<u8> = Vec::new();
                let mut rep_levels: Vec<u8> = Vec::new();
                for row in 0..n {
                    if valid[row] == 0 {
                        def_levels.push(0);
                        rep_levels.push(0);
                    } else if l1_offs[row + 1] == l1_offs[row] {
                        def_levels.push(1);
                        rep_levels.push(0);
                    } else {
                        let mut first2 = true;
                        for j2 in
                            l1_offs[row] as usize..l1_offs[row + 1] as usize
                        {
                            if l2_valid[j2] == 0 {
                                def_levels.push(2);
                                rep_levels.push(if first2 { 0 } else { 1 });
                            } else if l2_offs[j2 + 1] == l2_offs[j2] {
                                def_levels.push(3);
                                rep_levels.push(if first2 { 0 } else { 1 });
                            } else {
                                let mut first3 = true;
                                for j3 in
                                    l2_offs[j2] as usize
                                        ..l2_offs[j2 + 1] as usize
                                {
                                    let rep3: u8 = if first2 && first3 {
                                        0
                                    } else if first3 {
                                        1
                                    } else {
                                        2
                                    };
                                    if l3_valid[j3] == 0 {
                                        def_levels.push(4);
                                        rep_levels.push(rep3);
                                    } else if l3_offs[j3 + 1] == l3_offs[j3] {
                                        def_levels.push(5);
                                        rep_levels.push(rep3);
                                    } else {
                                        let mut first4 = true;
                                        for j4 in l3_offs[j3] as usize
                                            ..l3_offs[j3 + 1] as usize
                                        {
                                            let rep4: u8 = if first4 {
                                                rep3
                                            } else {
                                                3
                                            };
                                            if l4_valid[j4] == 0 {
                                                def_levels.push(6);
                                                rep_levels.push(rep4);
                                            } else if
                                                l4_offs[j4 + 1] == l4_offs[j4]
                                            {
                                                def_levels.push(7);
                                                rep_levels.push(rep4);
                                            } else {
                                                let mut first5 = true;
                                                for j5 in
                                                    l4_offs[j4] as usize
                                                        ..l4_offs[j4 + 1] as usize
                                                {
                                                    let rep5: u8 = if first5 {
                                                        rep4
                                                    } else {
                                                        4
                                                    };
                                                    if l5_valid[j5] == 0 {
                                                        def_levels.push(8);
                                                        rep_levels.push(rep5);
                                                    } else if
                                                        l5_offs[j5 + 1]
                                                            == l5_offs[j5]
                                                    {
                                                        def_levels.push(9);
                                                        rep_levels.push(rep5);
                                                    } else {
                                                        let mut first6 = true;
                                                        for j6 in
                                                            l5_offs[j5] as usize
                                                                ..l5_offs[j5 + 1]
                                                                    as usize
                                                        {
                                                            let rep6: u8 =
                                                                if first6 {
                                                                    rep5
                                                                } else {
                                                                    5
                                                                };
                                                            if l6_valid[j6] == 0 {
                                                                def_levels.push(10);
                                                                rep_levels.push(rep6);
                                                            } else if
                                                                l6_offs[j6 + 1]
                                                                    == l6_offs[j6]
                                                            {
                                                                def_levels.push(11);
                                                                rep_levels.push(rep6);
                                                            } else {
                                                                let mut first7 =
                                                                    true;
                                                                for j7 in
                                                                    l6_offs[j6]
                                                                        as usize
                                                                        ..l6_offs
                                                                            [j6 + 1]
                                                                            as usize
                                                                {
                                                                    let rep7: u8 =
                                                                        if first7 {
                                                                            rep6
                                                                        } else {
                                                                            6
                                                                        };
                                                                    if l7_valid[j7] == 0 {
                                                                        def_levels.push(12);
                                                                        rep_levels.push(rep7);
                                                                    } else if
                                                                        l7_offs[j7 + 1]
                                                                            == l7_offs[j7]
                                                                    {
                                                                        def_levels.push(13);
                                                                        rep_levels.push(rep7);
                                                                    } else {
                                                                        let mut first8 = true;
                                                                        for j8 in
                                                                            l7_offs[j7]
                                                                                as usize
                                                                                ..l7_offs
                                                                                    [j7 + 1]
                                                                                    as usize
                                                                        {
                                                                            let rep8: u8 =
                                                                                if first8 {
                                                                                    rep7
                                                                                } else {
                                                                                    7
                                                                                };
                                                                            if l8_valid[j8] == 0 {
                                                                                def_levels.push(14);
                                                                                rep_levels.push(rep8);
                                                                            } else if
                                                                                l8_offs[j8 + 1]
                                                                                    == l8_offs[j8]
                                                                            {
                                                                                def_levels.push(15);
                                                                                rep_levels.push(rep8);
                                                                            } else {
                                                                                let mut first_elem = true;
                                                                                for k8 in
                                                                                    l8_offs[j8]
                                                                                        as usize
                                                                                        ..l8_offs
                                                                                            [j8 + 1]
                                                                                            as usize
                                                                                {
                                                                                    def_levels.push(
                                                                                        if elem_valid[k8] == 0 {
                                                                                            16
                                                                                        } else {
                                                                                            17
                                                                                        },
                                                                                    );
                                                                                    rep_levels.push(
                                                                                        if first_elem {
                                                                                            rep8
                                                                                        } else {
                                                                                            8
                                                                                        },
                                                                                    );
                                                                                    first_elem = false;
                                                                                }
                                                                            }
                                                                            first8 = false;
                                                                        }
                                                                    }
                                                                    first7 = false;
                                                                }
                                                            }
                                                            first6 = false;
                                                        }
                                                    }
                                                    first5 = false;
                                                }
                                            }
                                            first4 = false;
                                        }
                                    }
                                    first3 = false;
                                }
                            }
                            first2 = false;
                        }
                    }
                }
                page_nvals[i] = def_levels.len() as i64;
                let mut oct_page = pq_levels(&rep_levels, 4);
                oct_page.extend_from_slice(&pq_levels(&def_levels, 5));
                oct_page.extend_from_slice(data);
                page = oct_page;
            }
            26 => {
                // LIST<LIST<LIST<LIST<LIST<LIST<LIST<element>>>>>>>:
                // datas = flattened present innermost PLAIN
                // elements; offsets_list = [L7 (c7+1), L6 (c6+1),
                // L5 (c5+1), L4 (c4+1), L3 (c3+1), L2 (c2+1),
                // L1 (n+1)]; codes = six int64 slot counts
                // (c2..c7) + L2..L7 validity + element validity.
                // Def: 0 null L1, 1 empty L1, 2 null L2, 3 empty
                // L2, 4 null L3, 5 empty L3, 6 null L4, 7 empty L4,
                // 8 null L5, 9 empty L5, 10 null L6, 11 empty L6,
                // 12 null L7, 13 empty L7, 14 null scalar,
                // 15 present scalar. Rep: 0 new row, 1 new L2,
                // 2 new L3, 3 new L4, 4 new L5, 5 new L6, 6 new
                // L7, 7 subsequent scalar.
                let elem_kind = auxs[i] & 0xff;
                let elem_width: usize = match elem_kind {
                    0 => 1,
                    1 | 2 => 8,
                    4 | 6 => 4,
                    3 => 0,
                    7 => 4,
                    _ => return Err(bad("sept list element kind")),
                };
                let codeb_all = bytes_of(&code_bufs[i]);
                if codeb_all.len() < 48 {
                    return Err(bad("sept list codes short"));
                }
                let rd_i64 = |off: usize| -> i64 {
                    i64::from_le_bytes(codeb_all[off..off + 8].try_into().unwrap())
                };
                let (c2_raw, c3_raw, c4_raw, c5_raw, c6_raw, c7_raw) = (
                    rd_i64(0),
                    rd_i64(8),
                    rd_i64(16),
                    rd_i64(24),
                    rd_i64(32),
                    rd_i64(40),
                );
                if c2_raw < 0 || c3_raw < 0 || c4_raw < 0 || c5_raw < 0 || c6_raw < 0 || c7_raw < 0 {
                    return Err(bad("sept list slot counts negative"));
                }
                let (c2, c3, c4, c5, c6, c7) = (
                    c2_raw as usize,
                    c3_raw as usize,
                    c4_raw as usize,
                    c5_raw as usize,
                    c6_raw as usize,
                    c7_raw as usize,
                );
                let data = bytes_of(&data_bufs[i]);
                let offb = bytes_of(&off_bufs[i]);
                if offb.len() != (c7 + 1 + c6 + 1 + c5 + 1 + c4 + 1 + c3 + 1 + c2 + 1 + n + 1) * 8 {
                    return Err(bad("sept list offsets length mismatch"));
                }
                let mut offs_all: Vec<i64> =
                    Vec::with_capacity(c7 + c6 + c5 + c4 + c3 + c2 + n + 7);
                for ch in offb.as_chunks::<8>().0 {
                    offs_all.push(i64::from_le_bytes(*ch));
                }
                let l7_offs = &offs_all[..c7 + 1];
                let l6_offs = &offs_all[c7 + 1..c7 + 2 + c6];
                let l5_offs = &offs_all[c7 + 2 + c6..c7 + 3 + c6 + c5];
                let l4_offs = &offs_all[c7 + 3 + c6 + c5..c7 + 4 + c6 + c5 + c4];
                let l3_offs =
                    &offs_all[c7 + 4 + c6 + c5 + c4..c7 + 5 + c6 + c5 + c4 + c3];
                let l2_offs = &offs_all
                    [c7 + 5 + c6 + c5 + c4 + c3..c7 + 6 + c6 + c5 + c4 + c3 + c2];
                let l1_offs = &offs_all[c7 + 6 + c6 + c5 + c4 + c3 + c2..];
                if *l7_offs.first().unwrap_or(&-1) != 0
                    || *l6_offs.first().unwrap_or(&-1) != 0
                    || *l5_offs.first().unwrap_or(&-1) != 0
                    || *l4_offs.first().unwrap_or(&-1) != 0
                    || *l3_offs.first().unwrap_or(&-1) != 0
                    || *l2_offs.first().unwrap_or(&-1) != 0
                    || *l1_offs.first().unwrap_or(&-1) != 0
                    || l7_offs.windows(2).any(|w| w[1] < w[0])
                    || l6_offs.windows(2).any(|w| w[1] < w[0])
                    || l5_offs.windows(2).any(|w| w[1] < w[0])
                    || l4_offs.windows(2).any(|w| w[1] < w[0])
                    || l3_offs.windows(2).any(|w| w[1] < w[0])
                    || l2_offs.windows(2).any(|w| w[1] < w[0])
                    || l1_offs.windows(2).any(|w| w[1] < w[0])
                    || *l6_offs.last().unwrap_or(&-1) != c7 as i64
                    || *l5_offs.last().unwrap_or(&-1) != c6 as i64
                    || *l4_offs.last().unwrap_or(&-1) != c5 as i64
                    || *l3_offs.last().unwrap_or(&-1) != c4 as i64
                    || *l2_offs.last().unwrap_or(&-1) != c3 as i64
                    || *l1_offs.last().unwrap_or(&-1) != c2 as i64
                {
                    return Err(bad("sept list offsets out of range"));
                }
                let total_elems = *l7_offs.last().unwrap_or(&0) as usize;
                let codeb = &codeb_all[48..];
                if codeb.len() != c2 + c3 + c4 + c5 + c6 + c7 + total_elems {
                    return Err(bad("sept list codes length mismatch"));
                }
                let (l2_valid, rest1) = codeb.split_at(c2);
                let (l3_valid, rest2) = rest1.split_at(c3);
                let (l4_valid, rest3) = rest2.split_at(c4);
                let (l5_valid, rest4) = rest3.split_at(c5);
                let (l6_valid, rest5) = rest4.split_at(c6);
                let (l7_valid, elem_valid) = rest5.split_at(c7);
                let present_count: usize =
                    elem_valid.iter().filter(|&&b| b != 0).count();
                let expected_len = if elem_kind == 0 {
                    present_count.div_ceil(8)
                } else {
                    present_count * elem_width
                };
                if elem_kind != 3 && data.len() != expected_len {
                    return Err(bad("sept list data length mismatch"));
                }
                if elem_kind == 3 {
                    let mut pos = 0usize;
                    let mut seen = 0usize;
                    while pos < data.len() {
                        if pos + 4 > data.len() {
                            return Err(bad("sept list string truncated"));
                        }
                        let ln = i32::from_le_bytes(
                            data[pos..pos + 4].try_into().unwrap(),
                        );
                        if ln < 0 || pos + 4 + ln as usize > data.len() {
                            return Err(bad("sept list string length range"));
                        }
                        pos += 4 + ln as usize;
                        seen += 1;
                    }
                    if seen != present_count {
                        return Err(bad("sept list string count mismatch"));
                    }
                }
                let mut def_levels: Vec<u8> = Vec::new();
                let mut rep_levels: Vec<u8> = Vec::new();
                for row in 0..n {
                    if valid[row] == 0 {
                        def_levels.push(0);
                        rep_levels.push(0);
                    } else if l1_offs[row + 1] == l1_offs[row] {
                        def_levels.push(1);
                        rep_levels.push(0);
                    } else {
                        let mut first2 = true;
                        for j2 in
                            l1_offs[row] as usize..l1_offs[row + 1] as usize
                        {
                            if l2_valid[j2] == 0 {
                                def_levels.push(2);
                                rep_levels.push(if first2 { 0 } else { 1 });
                            } else if l2_offs[j2 + 1] == l2_offs[j2] {
                                def_levels.push(3);
                                rep_levels.push(if first2 { 0 } else { 1 });
                            } else {
                                let mut first3 = true;
                                for j3 in
                                    l2_offs[j2] as usize
                                        ..l2_offs[j2 + 1] as usize
                                {
                                    let rep3: u8 = if first2 && first3 {
                                        0
                                    } else if first3 {
                                        1
                                    } else {
                                        2
                                    };
                                    if l3_valid[j3] == 0 {
                                        def_levels.push(4);
                                        rep_levels.push(rep3);
                                    } else if l3_offs[j3 + 1] == l3_offs[j3] {
                                        def_levels.push(5);
                                        rep_levels.push(rep3);
                                    } else {
                                        let mut first4 = true;
                                        for j4 in l3_offs[j3] as usize
                                            ..l3_offs[j3 + 1] as usize
                                        {
                                            let rep4: u8 = if first4 {
                                                rep3
                                            } else {
                                                3
                                            };
                                            if l4_valid[j4] == 0 {
                                                def_levels.push(6);
                                                rep_levels.push(rep4);
                                            } else if
                                                l4_offs[j4 + 1] == l4_offs[j4]
                                            {
                                                def_levels.push(7);
                                                rep_levels.push(rep4);
                                            } else {
                                                let mut first5 = true;
                                                for j5 in
                                                    l4_offs[j4] as usize
                                                        ..l4_offs[j4 + 1] as usize
                                                {
                                                    let rep5: u8 = if first5 {
                                                        rep4
                                                    } else {
                                                        4
                                                    };
                                                    if l5_valid[j5] == 0 {
                                                        def_levels.push(8);
                                                        rep_levels.push(rep5);
                                                    } else if
                                                        l5_offs[j5 + 1]
                                                            == l5_offs[j5]
                                                    {
                                                        def_levels.push(9);
                                                        rep_levels.push(rep5);
                                                    } else {
                                                        let mut first6 = true;
                                                        for j6 in
                                                            l5_offs[j5] as usize
                                                                ..l5_offs[j5 + 1]
                                                                    as usize
                                                        {
                                                            let rep6: u8 =
                                                                if first6 {
                                                                    rep5
                                                                } else {
                                                                    5
                                                                };
                                                            if l6_valid[j6] == 0 {
                                                                def_levels.push(10);
                                                                rep_levels.push(rep6);
                                                            } else if
                                                                l6_offs[j6 + 1]
                                                                    == l6_offs[j6]
                                                            {
                                                                def_levels.push(11);
                                                                rep_levels.push(rep6);
                                                            } else {
                                                                let mut first7 = true;
                                                                for j7 in
                                                                    l6_offs[j6]
                                                                        as usize
                                                                        ..l6_offs
                                                                            [j6 + 1]
                                                                            as usize
                                                                {
                                                                    let rep7: u8 =
                                                                        if first7 {
                                                                            rep6
                                                                        } else {
                                                                            6
                                                                        };
                                                                    if l7_valid[j7] == 0 {
                                                                        def_levels.push(12);
                                                                        rep_levels.push(rep7);
                                                                    } else if
                                                                        l7_offs[j7 + 1]
                                                                            == l7_offs[j7]
                                                                    {
                                                                        def_levels.push(13);
                                                                        rep_levels.push(rep7);
                                                                    } else {
                                                                        let mut first_elem = true;
                                                                        for k7 in
                                                                            l7_offs[j7]
                                                                                as usize
                                                                                ..l7_offs
                                                                                    [j7 + 1]
                                                                                    as usize
                                                                        {
                                                                            def_levels.push(
                                                                                if elem_valid[k7] == 0 {
                                                                                    14
                                                                                } else {
                                                                                    15
                                                                                },
                                                                            );
                                                                            rep_levels.push(
                                                                                if first_elem {
                                                                                    rep7
                                                                                } else {
                                                                                    7
                                                                                },
                                                                            );
                                                                            first_elem = false;
                                                                        }
                                                                    }
                                                                    first7 = false;
                                                                }
                                                            }
                                                            first6 = false;
                                                        }
                                                    }
                                                    first5 = false;
                                                }
                                            }
                                            first4 = false;
                                        }
                                    }
                                    first3 = false;
                                }
                            }
                            first2 = false;
                        }
                    }
                }
                page_nvals[i] = def_levels.len() as i64;
                let mut sept_page = pq_levels(&rep_levels, 3);
                sept_page.extend_from_slice(&pq_levels(&def_levels, 4));
                sept_page.extend_from_slice(data);
                page = sept_page;
            }
            25 => {
                // LIST<LIST<LIST<LIST<LIST<LIST<element>>>>>>:
                // datas = flattened present innermost PLAIN
                // elements; offsets_list = [L6 (c6+1), L5 (c5+1),
                // L4 (c4+1), L3 (c3+1), L2 (c2+1), L1 (n+1)];
                // codes = five int64 slot counts (c2..c6) +
                // L2..L6 validity + element validity. Def:
                // 0 null L1, 1 empty L1, 2 null L2, 3 empty L2,
                // 4 null L3, 5 empty L3, 6 null L4, 7 empty L4,
                // 8 null L5, 9 empty L5, 10 null L6, 11 empty L6,
                // 12 null scalar, 13 present scalar. Rep: 0 new
                // row, 1 new L2, 2 new L3, 3 new L4, 4 new L5,
                // 5 new L6, 6 subsequent scalar.
                let elem_kind = auxs[i] & 0xff;
                let elem_width: usize = match elem_kind {
                    0 => 1,
                    1 | 2 => 8,
                    4 | 6 => 4,
                    7 => 4,
                    3 => 0,
                    _ => return Err(bad("sext list element kind")),
                };
                let codeb_all = bytes_of(&code_bufs[i]);
                if codeb_all.len() < 40 {
                    return Err(bad("sext list codes short"));
                }
                let rd_i64 = |off: usize| -> i64 {
                    i64::from_le_bytes(codeb_all[off..off + 8].try_into().unwrap())
                };
                let (c2_raw, c3_raw, c4_raw, c5_raw, c6_raw) = (
                    rd_i64(0),
                    rd_i64(8),
                    rd_i64(16),
                    rd_i64(24),
                    rd_i64(32),
                );
                if c2_raw < 0 || c3_raw < 0 || c4_raw < 0 || c5_raw < 0 || c6_raw < 0 {
                    return Err(bad("sext list slot counts negative"));
                }
                let (c2, c3, c4, c5, c6) = (
                    c2_raw as usize,
                    c3_raw as usize,
                    c4_raw as usize,
                    c5_raw as usize,
                    c6_raw as usize,
                );
                let data = bytes_of(&data_bufs[i]);
                let offb = bytes_of(&off_bufs[i]);
                if offb.len() != (c6 + 1 + c5 + 1 + c4 + 1 + c3 + 1 + c2 + 1 + n + 1) * 8 {
                    return Err(bad("sext list offsets length mismatch"));
                }
                let mut offs_all: Vec<i64> =
                    Vec::with_capacity(c6 + c5 + c4 + c3 + c2 + n + 6);
                for ch in offb.as_chunks::<8>().0 {
                    offs_all.push(i64::from_le_bytes(*ch));
                }
                let l6_offs = &offs_all[..c6 + 1];
                let l5_offs = &offs_all[c6 + 1..c6 + 2 + c5];
                let l4_offs = &offs_all[c6 + 2 + c5..c6 + 3 + c5 + c4];
                let l3_offs =
                    &offs_all[c6 + 3 + c5 + c4..c6 + 4 + c5 + c4 + c3];
                let l2_offs =
                    &offs_all[c6 + 4 + c5 + c4 + c3..c6 + 5 + c5 + c4 + c3 + c2];
                let l1_offs = &offs_all[c6 + 5 + c5 + c4 + c3 + c2..];
                if *l6_offs.first().unwrap_or(&-1) != 0
                    || *l5_offs.first().unwrap_or(&-1) != 0
                    || *l4_offs.first().unwrap_or(&-1) != 0
                    || *l3_offs.first().unwrap_or(&-1) != 0
                    || *l2_offs.first().unwrap_or(&-1) != 0
                    || *l1_offs.first().unwrap_or(&-1) != 0
                    || l6_offs.windows(2).any(|w| w[1] < w[0])
                    || l5_offs.windows(2).any(|w| w[1] < w[0])
                    || l4_offs.windows(2).any(|w| w[1] < w[0])
                    || l3_offs.windows(2).any(|w| w[1] < w[0])
                    || l2_offs.windows(2).any(|w| w[1] < w[0])
                    || l1_offs.windows(2).any(|w| w[1] < w[0])
                    || *l5_offs.last().unwrap_or(&-1) != c6 as i64
                    || *l4_offs.last().unwrap_or(&-1) != c5 as i64
                    || *l3_offs.last().unwrap_or(&-1) != c4 as i64
                    || *l2_offs.last().unwrap_or(&-1) != c3 as i64
                    || *l1_offs.last().unwrap_or(&-1) != c2 as i64
                {
                    return Err(bad("sext list offsets out of range"));
                }
                let total_elems = *l6_offs.last().unwrap_or(&0) as usize;
                let codeb = &codeb_all[40..];
                if codeb.len() != c2 + c3 + c4 + c5 + c6 + total_elems {
                    return Err(bad("sext list codes length mismatch"));
                }
                let (l2_valid, rest1) = codeb.split_at(c2);
                let (l3_valid, rest2) = rest1.split_at(c3);
                let (l4_valid, rest3) = rest2.split_at(c4);
                let (l5_valid, rest4) = rest3.split_at(c5);
                let (l6_valid, elem_valid) = rest4.split_at(c6);
                let present_count: usize =
                    elem_valid.iter().filter(|&&b| b != 0).count();
                let expected_len = if elem_kind == 0 {
                    present_count.div_ceil(8)
                } else {
                    present_count * elem_width
                };
                if elem_kind != 3 && data.len() != expected_len {
                    return Err(bad("sext list data length mismatch"));
                }
                if elem_kind == 3 {
                    let mut pos = 0usize;
                    let mut seen = 0usize;
                    while pos < data.len() {
                        if pos + 4 > data.len() {
                            return Err(bad("sext list string truncated"));
                        }
                        let ln = i32::from_le_bytes(
                            data[pos..pos + 4].try_into().unwrap(),
                        );
                        if ln < 0 || pos + 4 + ln as usize > data.len() {
                            return Err(bad("sext list string length range"));
                        }
                        pos += 4 + ln as usize;
                        seen += 1;
                    }
                    if seen != present_count {
                        return Err(bad("sext list string count mismatch"));
                    }
                }
                let mut def_levels: Vec<u8> = Vec::new();
                let mut rep_levels: Vec<u8> = Vec::new();
                for row in 0..n {
                    if valid[row] == 0 {
                        def_levels.push(0);
                        rep_levels.push(0);
                    } else if l1_offs[row + 1] == l1_offs[row] {
                        def_levels.push(1);
                        rep_levels.push(0);
                    } else {
                        let mut first2 = true;
                        for j2 in
                            l1_offs[row] as usize..l1_offs[row + 1] as usize
                        {
                            if l2_valid[j2] == 0 {
                                def_levels.push(2);
                                rep_levels.push(if first2 { 0 } else { 1 });
                            } else if l2_offs[j2 + 1] == l2_offs[j2] {
                                def_levels.push(3);
                                rep_levels.push(if first2 { 0 } else { 1 });
                            } else {
                                let mut first3 = true;
                                for j3 in
                                    l2_offs[j2] as usize
                                        ..l2_offs[j2 + 1] as usize
                                {
                                    let rep3: u8 = if first2 && first3 {
                                        0
                                    } else if first3 {
                                        1
                                    } else {
                                        2
                                    };
                                    if l3_valid[j3] == 0 {
                                        def_levels.push(4);
                                        rep_levels.push(rep3);
                                    } else if l3_offs[j3 + 1] == l3_offs[j3] {
                                        def_levels.push(5);
                                        rep_levels.push(rep3);
                                    } else {
                                        let mut first4 = true;
                                        for j4 in l3_offs[j3] as usize
                                            ..l3_offs[j3 + 1] as usize
                                        {
                                            let rep4: u8 = if first4 {
                                                if first2 && first3 {
                                                    0
                                                } else if first3 {
                                                    1
                                                } else {
                                                    2
                                                }
                                            } else {
                                                3
                                            };
                                            if l4_valid[j4] == 0 {
                                                def_levels.push(6);
                                                rep_levels.push(rep4);
                                            } else if
                                                l4_offs[j4 + 1] == l4_offs[j4]
                                            {
                                                def_levels.push(7);
                                                rep_levels.push(rep4);
                                            } else {
                                                let mut first5 = true;
                                                for j5 in
                                                    l4_offs[j4] as usize
                                                        ..l4_offs[j4 + 1] as usize
                                                {
                                                    let rep5: u8 = if first5 {
                                                        rep4
                                                    } else {
                                                        4
                                                    };
                                                    if l5_valid[j5] == 0 {
                                                        def_levels.push(8);
                                                        rep_levels.push(rep5);
                                                    } else if
                                                        l5_offs[j5 + 1]
                                                            == l5_offs[j5]
                                                    {
                                                        def_levels.push(9);
                                                        rep_levels.push(rep5);
                                                    } else {
                                                        let mut first6 = true;
                                                        for j6 in
                                                            l5_offs[j5] as usize
                                                                ..l5_offs[j5 + 1]
                                                                    as usize
                                                        {
                                                            let rep6: u8 =
                                                                if first6 {
                                                                    rep5
                                                                } else {
                                                                    5
                                                                };
                                                            if l6_valid[j6] == 0 {
                                                                def_levels.push(10);
                                                                rep_levels.push(rep6);
                                                            } else if
                                                                l6_offs[j6 + 1]
                                                                    == l6_offs[j6]
                                                            {
                                                                def_levels.push(11);
                                                                rep_levels.push(rep6);
                                                            } else {
                                                                let mut first_elem = true;
                                                                for k6 in
                                                                    l6_offs[j6]
                                                                        as usize
                                                                        ..l6_offs
                                                                            [j6 + 1]
                                                                            as usize
                                                                {
                                                                    def_levels.push(
                                                                        if elem_valid[k6]
                                                                            == 0
                                                                        {
                                                                            12
                                                                        } else {
                                                                            13
                                                                        },
                                                                    );
                                                                    rep_levels.push(
                                                                        if first_elem {
                                                                            rep6
                                                                        } else {
                                                                            6
                                                                        },
                                                                    );
                                                                    first_elem = false;
                                                                }
                                                            }
                                                            first6 = false;
                                                        }
                                                    }
                                                    first5 = false;
                                                }
                                            }
                                            first4 = false;
                                        }
                                    }
                                    first3 = false;
                                }
                            }
                            first2 = false;
                        }
                    }
                }
                page_nvals[i] = def_levels.len() as i64;
                let mut sext_page = pq_levels(&rep_levels, 3);
                sext_page.extend_from_slice(&pq_levels(&def_levels, 4));
                sext_page.extend_from_slice(data);
                page = sext_page;
            }
            24 => {
                // LIST<LIST<LIST<LIST<LIST<element>>>>>: datas =
                // flattened present innermost PLAIN elements;
                // offsets_list = [L5 (c5+1), L4 (c4+1), L3 (c3+1),
                // L2 (c2+1), L1 (n+1)] int64; codes = four int64
                // slot counts (c2..c5) + L2/L3/L4/L5 validity +
                // element validity. Def: 0 null L1, 1 empty L1,
                // 2 null L2, 3 empty L2, 4 null L3, 5 empty L3,
                // 6 null L4, 7 empty L4, 8 null L5, 9 empty L5,
                // 10 null scalar, 11 present scalar. Rep: 0 new
                // row, 1 new L2, 2 new L3, 3 new L4, 4 new L5,
                // 5 subsequent scalar.
                let elem_kind = auxs[i] & 0xff;
                let elem_width: usize = match elem_kind {
                    0 => 1,
                    1 | 2 => 8,
                    4 | 6 => 4,
                    7 => 4,
                    3 => 0,
                    _ => return Err(bad("quint list element kind")),
                };
                let codeb_all = bytes_of(&code_bufs[i]);
                if codeb_all.len() < 32 {
                    return Err(bad("quint list codes short"));
                }
                let rd_i64 = |off: usize| -> i64 {
                    i64::from_le_bytes(codeb_all[off..off + 8].try_into().unwrap())
                };
                let (c2_raw, c3_raw, c4_raw, c5_raw) =
                    (rd_i64(0), rd_i64(8), rd_i64(16), rd_i64(24));
                if c2_raw < 0 || c3_raw < 0 || c4_raw < 0 || c5_raw < 0 {
                    return Err(bad("quint list slot counts negative"));
                }
                let (c2, c3, c4, c5) = (
                    c2_raw as usize,
                    c3_raw as usize,
                    c4_raw as usize,
                    c5_raw as usize,
                );
                let data = bytes_of(&data_bufs[i]);
                let offb = bytes_of(&off_bufs[i]);
                if offb.len() != (c5 + 1 + c4 + 1 + c3 + 1 + c2 + 1 + n + 1) * 8 {
                    return Err(bad("quint list offsets length mismatch"));
                }
                let mut offs_all: Vec<i64> =
                    Vec::with_capacity(c5 + c4 + c3 + c2 + n + 5);
                for ch in offb.as_chunks::<8>().0 {
                    offs_all.push(i64::from_le_bytes(*ch));
                }
                let l5_offs = &offs_all[..c5 + 1];
                let l4_offs = &offs_all[c5 + 1..c5 + 2 + c4];
                let l3_offs = &offs_all[c5 + 2 + c4..c5 + 3 + c4 + c3];
                let l2_offs =
                    &offs_all[c5 + 3 + c4 + c3..c5 + 4 + c4 + c3 + c2];
                let l1_offs = &offs_all[c5 + 4 + c4 + c3 + c2..];
                if *l5_offs.first().unwrap_or(&-1) != 0
                    || *l4_offs.first().unwrap_or(&-1) != 0
                    || *l3_offs.first().unwrap_or(&-1) != 0
                    || *l2_offs.first().unwrap_or(&-1) != 0
                    || *l1_offs.first().unwrap_or(&-1) != 0
                    || l5_offs.windows(2).any(|w| w[1] < w[0])
                    || l4_offs.windows(2).any(|w| w[1] < w[0])
                    || l3_offs.windows(2).any(|w| w[1] < w[0])
                    || l2_offs.windows(2).any(|w| w[1] < w[0])
                    || l1_offs.windows(2).any(|w| w[1] < w[0])
                    || *l4_offs.last().unwrap_or(&-1) != c5 as i64
                    || *l3_offs.last().unwrap_or(&-1) != c4 as i64
                    || *l2_offs.last().unwrap_or(&-1) != c3 as i64
                    || *l1_offs.last().unwrap_or(&-1) != c2 as i64
                {
                    return Err(bad("quint list offsets out of range"));
                }
                let total_elems = *l5_offs.last().unwrap_or(&0) as usize;
                let codeb = &codeb_all[32..];
                if codeb.len() != c2 + c3 + c4 + c5 + total_elems {
                    return Err(bad("quint list codes length mismatch"));
                }
                let (l2_valid, rest1) = codeb.split_at(c2);
                let (l3_valid, rest2) = rest1.split_at(c3);
                let (l4_valid, rest3) = rest2.split_at(c4);
                let (l5_valid, elem_valid) = rest3.split_at(c5);
                let present_count: usize =
                    elem_valid.iter().filter(|&&b| b != 0).count();
                let expected_len = if elem_kind == 0 {
                    present_count.div_ceil(8)
                } else {
                    present_count * elem_width
                };
                if elem_kind != 3 && data.len() != expected_len {
                    return Err(bad("quint list data length mismatch"));
                }
                if elem_kind == 3 {
                    let mut pos = 0usize;
                    let mut seen = 0usize;
                    while pos < data.len() {
                        if pos + 4 > data.len() {
                            return Err(bad("quint list string truncated"));
                        }
                        let ln = i32::from_le_bytes(
                            data[pos..pos + 4].try_into().unwrap(),
                        );
                        if ln < 0 || pos + 4 + ln as usize > data.len() {
                            return Err(bad("quint list string length range"));
                        }
                        pos += 4 + ln as usize;
                        seen += 1;
                    }
                    if seen != present_count {
                        return Err(bad("quint list string count mismatch"));
                    }
                }
                let mut def_levels: Vec<u8> = Vec::new();
                let mut rep_levels: Vec<u8> = Vec::new();
                for row in 0..n {
                    if valid[row] == 0 {
                        def_levels.push(0);
                        rep_levels.push(0);
                    } else if l1_offs[row + 1] == l1_offs[row] {
                        def_levels.push(1);
                        rep_levels.push(0);
                    } else {
                        let mut first2 = true;
                        for j2 in
                            l1_offs[row] as usize..l1_offs[row + 1] as usize
                        {
                            if l2_valid[j2] == 0 {
                                def_levels.push(2);
                                rep_levels.push(if first2 { 0 } else { 1 });
                            } else if l2_offs[j2 + 1] == l2_offs[j2] {
                                def_levels.push(3);
                                rep_levels.push(if first2 { 0 } else { 1 });
                            } else {
                                let mut first3 = true;
                                for j3 in
                                    l2_offs[j2] as usize
                                        ..l2_offs[j2 + 1] as usize
                                {
                                    let rep3: u8 = if first2 && first3 {
                                        0
                                    } else if first3 {
                                        1
                                    } else {
                                        2
                                    };
                                    if l3_valid[j3] == 0 {
                                        def_levels.push(4);
                                        rep_levels.push(rep3);
                                    } else if l3_offs[j3 + 1] == l3_offs[j3] {
                                        def_levels.push(5);
                                        rep_levels.push(rep3);
                                    } else {
                                        let mut first4 = true;
                                        for j4 in l3_offs[j3] as usize
                                            ..l3_offs[j3 + 1] as usize
                                        {
                                            let rep4: u8 = if first4 {
                                                if first2 && first3 {
                                                    0
                                                } else if first3 {
                                                    1
                                                } else {
                                                    2
                                                }
                                            } else {
                                                3
                                            };
                                            if l4_valid[j4] == 0 {
                                                def_levels.push(6);
                                                rep_levels.push(rep4);
                                            } else if
                                                l4_offs[j4 + 1] == l4_offs[j4]
                                            {
                                                def_levels.push(7);
                                                rep_levels.push(rep4);
                                            } else {
                                                let mut first5 = true;
                                                for j5 in
                                                    l4_offs[j4] as usize
                                                        ..l4_offs[j4 + 1] as usize
                                                {
                                                    let rep5: u8 = if first5 {
                                                        rep4
                                                    } else {
                                                        4
                                                    };
                                                    if l5_valid[j5] == 0 {
                                                        def_levels.push(8);
                                                        rep_levels.push(rep5);
                                                    } else if
                                                        l5_offs[j5 + 1]
                                                            == l5_offs[j5]
                                                    {
                                                        def_levels.push(9);
                                                        rep_levels.push(rep5);
                                                    } else {
                                                        let mut first_elem = true;
                                                        for k5 in
                                                            l5_offs[j5] as usize
                                                                ..l5_offs[j5 + 1]
                                                                    as usize
                                                        {
                                                            def_levels.push(
                                                                if elem_valid[k5]
                                                                    == 0
                                                                {
                                                                    10
                                                                } else {
                                                                    11
                                                                },
                                                            );
                                                            rep_levels.push(
                                                                if first_elem {
                                                                    rep5
                                                                } else {
                                                                    5
                                                                },
                                                            );
                                                            first_elem = false;
                                                        }
                                                    }
                                                    first5 = false;
                                                }
                                            }
                                            first4 = false;
                                        }
                                    }
                                    first3 = false;
                                }
                            }
                            first2 = false;
                        }
                    }
                }
                page_nvals[i] = def_levels.len() as i64;
                let mut quint_page = pq_levels(&rep_levels, 3);
                quint_page.extend_from_slice(&pq_levels(&def_levels, 4));
                quint_page.extend_from_slice(data);
                page = quint_page;
            }
            23 => {
                // LIST<LIST<LIST<LIST<element>>>>: datas =
                // flattened present innermost PLAIN elements;
                // offsets_list = [L4 (c4+1), L3 (c3+1), L2 (c2+1),
                // L1 (n+1)] int64; codes = three int64 slot counts
                // (c2, c3, c4) + L2/L3/L4 validity + element
                // validity. Def: 0 null L1, 1 empty L1, 2 null L2,
                // 3 empty L2, 4 null L3, 5 empty L3, 6 null L4,
                // 7 empty L4, 8 null scalar, 9 present scalar.
                // Rep: 0 new row, 1 new L2, 2 new L3, 3 new L4,
                // 4 subsequent scalar.
                let elem_kind = auxs[i] & 0xff;
                let elem_width: usize = match elem_kind {
                    0 => 1,
                    1 | 2 => 8,
                    4 | 6 => 4,
                    7 => 4,
                    3 => 0,
                    _ => return Err(bad("quad list element kind")),
                };
                let codeb_all = bytes_of(&code_bufs[i]);
                if codeb_all.len() < 24 {
                    return Err(bad("quad list codes short"));
                }
                let rd_i64 = |off: usize| -> i64 {
                    i64::from_le_bytes(codeb_all[off..off + 8].try_into().unwrap())
                };
                let (c2_raw, c3_raw, c4_raw) = (rd_i64(0), rd_i64(8), rd_i64(16));
                if c2_raw < 0 || c3_raw < 0 || c4_raw < 0 {
                    return Err(bad("quad list slot counts negative"));
                }
                let (c2, c3, c4) = (c2_raw as usize, c3_raw as usize, c4_raw as usize);
                let data = bytes_of(&data_bufs[i]);
                let offb = bytes_of(&off_bufs[i]);
                if offb.len() != (c4 + 1 + c3 + 1 + c2 + 1 + n + 1) * 8 {
                    return Err(bad("quad list offsets length mismatch"));
                }
                let mut offs_all: Vec<i64> =
                    Vec::with_capacity(c4 + c3 + c2 + n + 4);
                for ch in offb.as_chunks::<8>().0 {
                    offs_all.push(i64::from_le_bytes(*ch));
                }
                let l4_offs = &offs_all[..c4 + 1];
                let l3_offs = &offs_all[c4 + 1..c4 + 2 + c3];
                let l2_offs = &offs_all[c4 + 2 + c3..c4 + 3 + c3 + c2];
                let l1_offs = &offs_all[c4 + 3 + c3 + c2..];
                if *l4_offs.first().unwrap_or(&-1) != 0
                    || *l3_offs.first().unwrap_or(&-1) != 0
                    || *l2_offs.first().unwrap_or(&-1) != 0
                    || *l1_offs.first().unwrap_or(&-1) != 0
                    || l4_offs.windows(2).any(|w| w[1] < w[0])
                    || l3_offs.windows(2).any(|w| w[1] < w[0])
                    || l2_offs.windows(2).any(|w| w[1] < w[0])
                    || l1_offs.windows(2).any(|w| w[1] < w[0])
                    || *l3_offs.last().unwrap_or(&-1) != c4 as i64
                    || *l2_offs.last().unwrap_or(&-1) != c3 as i64
                    || *l1_offs.last().unwrap_or(&-1) != c2 as i64
                {
                    return Err(bad("quad list offsets out of range"));
                }
                let total_elems = *l4_offs.last().unwrap_or(&0) as usize;
                let codeb = &codeb_all[24..];
                if codeb.len() != c2 + c3 + c4 + total_elems {
                    return Err(bad("quad list codes length mismatch"));
                }
                let (l2_valid, rest1) = codeb.split_at(c2);
                let (l3_valid, rest2) = rest1.split_at(c3);
                let (l4_valid, elem_valid) = rest2.split_at(c4);
                let present_count: usize =
                    elem_valid.iter().filter(|&&b| b != 0).count();
                let expected_len = if elem_kind == 0 {
                    present_count.div_ceil(8)
                } else {
                    present_count * elem_width
                };
                if elem_kind != 3 && data.len() != expected_len {
                    return Err(bad("quad list data length mismatch"));
                }
                if elem_kind == 3 {
                    let mut pos = 0usize;
                    let mut seen = 0usize;
                    while pos < data.len() {
                        if pos + 4 > data.len() {
                            return Err(bad("quad list string truncated"));
                        }
                        let ln = i32::from_le_bytes(
                            data[pos..pos + 4].try_into().unwrap(),
                        );
                        if ln < 0 || pos + 4 + ln as usize > data.len() {
                            return Err(bad("quad list string length range"));
                        }
                        pos += 4 + ln as usize;
                        seen += 1;
                    }
                    if seen != present_count {
                        return Err(bad("quad list string count mismatch"));
                    }
                }
                let mut def_levels: Vec<u8> = Vec::new();
                let mut rep_levels: Vec<u8> = Vec::new();
                for row in 0..n {
                    if valid[row] == 0 {
                        def_levels.push(0);
                        rep_levels.push(0);
                    } else if l1_offs[row + 1] == l1_offs[row] {
                        def_levels.push(1);
                        rep_levels.push(0);
                    } else {
                        let mut first2 = true;
                        for j2 in
                            l1_offs[row] as usize..l1_offs[row + 1] as usize
                        {
                            if l2_valid[j2] == 0 {
                                def_levels.push(2);
                                rep_levels.push(if first2 { 0 } else { 1 });
                            } else if l2_offs[j2 + 1] == l2_offs[j2] {
                                def_levels.push(3);
                                rep_levels.push(if first2 { 0 } else { 1 });
                            } else {
                                let mut first3 = true;
                                for j3 in
                                    l2_offs[j2] as usize..l2_offs[j2 + 1] as usize
                                {
                                    if l3_valid[j3] == 0 {
                                        def_levels.push(4);
                                        rep_levels.push(if first2 && first3 {
                                            0
                                        } else if first3 {
                                            1
                                        } else {
                                            2
                                        });
                                    } else if l3_offs[j3 + 1] == l3_offs[j3] {
                                        def_levels.push(5);
                                        rep_levels.push(if first2 && first3 {
                                            0
                                        } else if first3 {
                                            1
                                        } else {
                                            2
                                        });
                                    } else {
                                        let mut first4 = true;
                                        for j4 in l3_offs[j3] as usize
                                            ..l3_offs[j3 + 1] as usize
                                        {
                                            let rep_first4: u8 =
                                                if first4 {
                                                    if first2 && first3 {
                                                        0
                                                    } else if first3 {
                                                        1
                                                    } else {
                                                        2
                                                    }
                                                } else {
                                                    3
                                                };
                                            if l4_valid[j4] == 0 {
                                                def_levels.push(6);
                                                rep_levels.push(rep_first4);
                                            } else if
                                                l4_offs[j4 + 1] == l4_offs[j4]
                                            {
                                                def_levels.push(7);
                                                rep_levels.push(rep_first4);
                                            } else {
                                                let mut first_elem = true;
                                                for k4 in
                                                    l4_offs[j4] as usize
                                                        ..l4_offs[j4 + 1] as usize
                                                {
                                                    def_levels
                                                        .push(
                                                            if elem_valid[k4] == 0 {
                                                                8
                                                            } else {
                                                                9
                                                            },
                                                        );
                                                    rep_levels.push(
                                                        if first_elem {
                                                            rep_first4
                                                        } else {
                                                            4
                                                        },
                                                    );
                                                    first_elem = false;
                                                }
                                            }
                                            first4 = false;
                                        }
                                    }
                                    first3 = false;
                                }
                            }
                            first2 = false;
                        }
                    }
                }
                page_nvals[i] = def_levels.len() as i64;
                let mut quad_page = pq_levels(&rep_levels, 3);
                quad_page.extend_from_slice(&pq_levels(&def_levels, 4));
                quad_page.extend_from_slice(data);
                page = quad_page;
            }
            22 => {
                // LIST<LIST<LIST<element>>>: datas = flattened
                // present innermost PLAIN elements; offsets_list =
                // [L3_offsets (c+1), L2_offsets (b+1), L1_offsets
                // (n+1)]; codes = L2 validity (b) + L3 validity (c)
                // + per-element validity. auxs: elem_kind | b<<8 |
                // c<<32. Def: 0 null L1, 1 empty L1, 2 null L2,
                // 3 empty L2, 4 null L3, 5 empty L3, 6 null scalar,
                // 7 present scalar. Rep: 0 new row, 1 new L2,
                // 2 new L3, 3 subsequent scalar.
                let elem_kind = auxs[i] & 0xff;
                let elem_width: usize = match elem_kind {
                    0 => 1,
                    1 | 2 => 8,
                    4 | 6 => 4,
                    7 => 4,
                    3 => 0,
                    _ => return Err(bad("triple list element kind")),
                };
                let b_slots = ((auxs[i] >> 8) & 0xff_ffff) as usize;
                let c_slots = (auxs[i] >> 32) as usize;
                let data = bytes_of(&data_bufs[i]);
                let offb = bytes_of(&off_bufs[i]);
                if offb.len() != (c_slots + 1 + b_slots + 1 + n + 1) * 8 {
                    return Err(bad("triple list offsets length mismatch"));
                }
                let mut offs_all: Vec<i64> = Vec::with_capacity(c_slots + b_slots + n + 3);
                for ch in offb.as_chunks::<8>().0 {
                    offs_all.push(i64::from_le_bytes(*ch));
                }
                let l3_offs = &offs_all[..c_slots + 1];
                let l2_offs = &offs_all[c_slots + 1..c_slots + 2 + b_slots];
                let l1_offs = &offs_all[c_slots + 2 + b_slots..];
                if *l3_offs.first().unwrap_or(&-1) != 0
                    || *l2_offs.first().unwrap_or(&-1) != 0
                    || *l1_offs.first().unwrap_or(&-1) != 0
                    || l3_offs.windows(2).any(|w| w[1] < w[0])
                    || l2_offs.windows(2).any(|w| w[1] < w[0])
                    || l1_offs.windows(2).any(|w| w[1] < w[0])
                    || *l2_offs.last().unwrap_or(&-1) != c_slots as i64
                    || *l1_offs.last().unwrap_or(&-1) != b_slots as i64
                {
                    return Err(bad("triple list offsets out of range"));
                }
                let total_elems = *l3_offs.last().unwrap_or(&0) as usize;
                let codeb = bytes_of(&code_bufs[i]);
                if codeb.len() != b_slots + c_slots + total_elems {
                    return Err(bad("triple list codes length mismatch"));
                }
                let (l2_valid, rest_codes) = codeb.split_at(b_slots);
                let (l3_valid, elem_valid) = rest_codes.split_at(c_slots);
                let present_count: usize =
                    elem_valid.iter().filter(|&&b| b != 0).count();
                let expected_len = if elem_kind == 0 {
                    present_count.div_ceil(8)
                } else {
                    present_count * elem_width
                };
                if elem_kind != 3 && data.len() != expected_len {
                    return Err(bad("triple list data length mismatch"));
                }
                if elem_kind == 3 {
                    let mut pos = 0usize;
                    let mut seen = 0usize;
                    while pos < data.len() {
                        if pos + 4 > data.len() {
                            return Err(bad("triple list string truncated"));
                        }
                        let ln = i32::from_le_bytes(
                            data[pos..pos + 4].try_into().unwrap(),
                        );
                        if ln < 0 || pos + 4 + ln as usize > data.len() {
                            return Err(bad("triple list string length range"));
                        }
                        pos += 4 + ln as usize;
                        seen += 1;
                    }
                    if seen != present_count {
                        return Err(bad("triple list string count mismatch"));
                    }
                }
                let mut def_levels: Vec<u8> = Vec::new();
                let mut rep_levels: Vec<u8> = Vec::new();
                for row in 0..n {
                    if valid[row] == 0 {
                        def_levels.push(0);
                        rep_levels.push(0);
                    } else if l1_offs[row + 1] == l1_offs[row] {
                        def_levels.push(1);
                        rep_levels.push(0);
                    } else {
                        let mut first_l2 = true;
                        for j2 in l1_offs[row] as usize..l1_offs[row + 1] as usize {
                            if l2_valid[j2] == 0 {
                                def_levels.push(2);
                                rep_levels.push(if first_l2 { 0 } else { 1 });
                            } else if l2_offs[j2 + 1] == l2_offs[j2] {
                                def_levels.push(3);
                                rep_levels.push(if first_l2 { 0 } else { 1 });
                            } else {
                                let mut first_l3 = true;
                                for j3 in
                                    l2_offs[j2] as usize..l2_offs[j2 + 1] as usize
                                {
                                    let rep_first: u8 = if first_l2 && first_l3 {
                                        0
                                    } else if first_l3 {
                                        1
                                    } else {
                                        2
                                    };
                                    if l3_valid[j3] == 0 {
                                        def_levels.push(4);
                                        rep_levels.push(rep_first);
                                    } else if l3_offs[j3 + 1] == l3_offs[j3] {
                                        def_levels.push(5);
                                        rep_levels.push(rep_first);
                                    } else {
                                        let mut first_elem = true;
                                        for k3 in l3_offs[j3] as usize
                                            ..l3_offs[j3 + 1] as usize
                                        {
                                            def_levels.push(
                                                if elem_valid[k3] == 0 { 6 } else { 7 },
                                            );
                                            rep_levels.push(
                                                if first_elem {
                                                    rep_first
                                                } else {
                                                    3
                                                },
                                            );
                                            first_elem = false;
                                        }
                                    }
                                    first_l3 = false;
                                }
                            }
                            first_l2 = false;
                        }
                    }
                }
                page_nvals[i] = def_levels.len() as i64;
                let mut triple_page = pq_levels(&rep_levels, 2);
                triple_page.extend_from_slice(&pq_levels(&def_levels, 3));
                triple_page.extend_from_slice(data);
                page = triple_page;
            }
            20 => {
                // LIST<LIST<element>>: datas = flattened present
                // innermost PLAIN elements; offsets_list =
                // [inner_offsets (m+1), outer_offsets (n+1)] int64;
                // codes = inner validity (m bytes) followed by
                // per-element validity. auxs: elem_kind | m << 8.
                // Def levels: 0 null outer, 1 empty outer, 2 null
                // inner list, 3 empty inner list, 4 null element,
                // 5 present element. Rep: 0 = first slot of a row.
                let elem_kind = auxs[i] & 0xff;
                let elem_width: usize = match elem_kind {
                    0 => 1,
                    1 | 2 => 8,
                    4 | 6 => 4,
                    7 => 4,
                    3 => 0,
                    _ => return Err(bad("nested list element kind")),
                };
                let m_slots = (auxs[i] >> 8) as usize;
                let data = bytes_of(&data_bufs[i]);
                let offb = bytes_of(&off_bufs[i]);
                if offb.len() != (m_slots + 1 + n + 1) * 8 {
                    return Err(bad("nested list offsets length mismatch"));
                }
                let mut offs_all: Vec<i64> = Vec::with_capacity(m_slots + n + 2);
                for c in offb.as_chunks::<8>().0 {
                    offs_all.push(i64::from_le_bytes(*c));
                }
                let inner_offs = &offs_all[..m_slots + 1];
                let outer_offs = &offs_all[m_slots + 1..];
                if *inner_offs.first().unwrap_or(&-1) != 0
                    || *outer_offs.first().unwrap_or(&-1) != 0
                    || inner_offs.windows(2).any(|w| w[1] < w[0])
                    || outer_offs.windows(2).any(|w| w[1] < w[0])
                    || *outer_offs.last().unwrap_or(&-1) != m_slots as i64
                {
                    return Err(bad("nested list offsets out of range"));
                }
                let total_elems = *inner_offs.last().unwrap_or(&0) as usize;
                let codeb = bytes_of(&code_bufs[i]);
                if codeb.len() != m_slots + total_elems {
                    return Err(bad("nested list codes length mismatch"));
                }
                let (inner_valid, elem_valid) = codeb.split_at(m_slots);
                let present_count: usize =
                    elem_valid.iter().filter(|&&b| b != 0).count();
                let expected_len = if elem_kind == 0 {
                    present_count.div_ceil(8)
                } else {
                    present_count * elem_width
                };
                if elem_kind != 3 && data.len() != expected_len {
                    return Err(bad("nested list data length mismatch"));
                }
                if elem_kind == 3 {
                    let mut pos = 0usize;
                    let mut seen = 0usize;
                    while pos < data.len() {
                        if pos + 4 > data.len() {
                            return Err(bad("nested list string truncated"));
                        }
                        let ln = i32::from_le_bytes(
                            data[pos..pos + 4].try_into().unwrap(),
                        );
                        if ln < 0 || pos + 4 + ln as usize > data.len() {
                            return Err(bad("nested list string length range"));
                        }
                        pos += 4 + ln as usize;
                        seen += 1;
                    }
                    if seen != present_count {
                        return Err(bad("nested list string count mismatch"));
                    }
                }
                let mut def_levels: Vec<u8> = Vec::new();
                let mut rep_levels: Vec<u8> = Vec::new();
                for row in 0..n {
                    if valid[row] == 0 {
                        def_levels.push(0);
                        rep_levels.push(0);
                    } else if outer_offs[row + 1] == outer_offs[row] {
                        def_levels.push(1);
                        rep_levels.push(0);
                    } else {
                        let mut first_in_row = true;
                        for j in outer_offs[row] as usize
                            ..outer_offs[row + 1] as usize
                        {
                            let rep_val: u8 = if first_in_row { 0 } else { 1 };
                            if inner_valid[j] == 0 {
                                def_levels.push(2);
                                rep_levels.push(rep_val);
                            } else if inner_offs[j + 1] == inner_offs[j] {
                                def_levels.push(3);
                                rep_levels.push(rep_val);
                            } else {
                                for k2 in
                                    inner_offs[j] as usize..inner_offs[j + 1] as usize
                                {
                                    def_levels.push(
                                        if elem_valid[k2] == 0 { 4 } else { 5 },
                                    );
                                    rep_levels.push(
                                        if k2 == inner_offs[j] as usize {
                                            rep_val
                                        } else {
                                            2
                                        },
                                    );
                                }
                            }
                            first_in_row = false;
                        }
                    }
                }
                page_nvals[i] = def_levels.len() as i64;
                let mut nested_page = pq_levels(&rep_levels, 2);
                nested_page.extend_from_slice(&pq_levels(&def_levels, 3));
                nested_page.extend_from_slice(data);
                page = nested_page;
            }
            21 => {
                // FLOAT16: FLBA(2) raw half-float bits.
                let data = bytes_of(&data_bufs[i]);
                if data.len() != n * 2 {
                    return Err(bad("float16 data length mismatch"));
                }
                dec_widths[i] = 2;
                for row in 0..n {
                    if valid[row] != 0 {
                        page.extend_from_slice(&data[row * 2..row * 2 + 2]);
                    }
                }
            }
            12 => {
                // LIST<element>: datas = flattened PLAIN elements,
                // offsets_list = int64 element-count offsets (n+1),
                // valids = per-row list validity. auxs & 0xff = element
                // kind (0 bool, 1 i64, 2 f64, 3 str, 4 i32, 6 f32).
                let data = bytes_of(&data_bufs[i]);
                let offb = bytes_of(&off_bufs[i]);
                if offb.len() != (n + 1) * 8 {
                    return Err(bad("list offsets length mismatch"));
                }
                let mut offs: Vec<i64> = Vec::with_capacity(n + 1);
                for c in offb.as_chunks::<8>().0 {
                    offs.push(i64::from_le_bytes(*c));
                }
                if *offs.first().unwrap_or(&-1) != 0
                    || offs.windows(2).any(|w| w[1] < w[0])
                {
                    return Err(bad("list offsets out of range"));
                }
                let total_elems = *offs.last().unwrap_or(&0) as usize;
                let elem_kind = auxs[i] & 0xff;
                let elem_width: usize = match elem_kind {
                    0 => 1,
                    1 | 2 => 8,
                    4 | 6 => 4,
                    7 => 4,
                    3 => 0,
                    _ => return Err(bad("list element kind")),
                };
                // codeb: per-slot element validity (1 present, 0 null
                // element); empty for legacy all-present payloads.
                let codeb = bytes_of(&code_bufs[i]);
                if !codeb.is_empty() && codeb.len() != total_elems {
                    return Err(bad("list element validity length mismatch"));
                }
                let present_count: usize = if codeb.is_empty() {
                    total_elems
                } else {
                    codeb.iter().filter(|&&b| b != 0).count()
                };
                let expected_len = if elem_kind == 0 {
                    present_count.div_ceil(8)
                } else {
                    present_count * elem_width
                };
                if elem_kind != 3 && data.len() != expected_len {
                    return Err(bad("list data length mismatch"));
                }
                if elem_kind == 3 {
                    let mut pos = 0usize;
                    let mut seen = 0usize;
                    while pos < data.len() {
                        if pos + 4 > data.len() {
                            return Err(bad("list string data truncated"));
                        }
                        let ln = i32::from_le_bytes(
                            data[pos..pos + 4].try_into().unwrap(),
                        );
                        if ln < 0 || pos + 4 + ln as usize > data.len() {
                            return Err(bad("list string length out of range"));
                        }
                        pos += 4 + ln as usize;
                        seen += 1;
                    }
                    if seen != present_count {
                        return Err(bad("list string count mismatch"));
                    }
                }
                // parquet-cpp writes def levels per slot: one per
                // element for non-empty lists (def 3, element is
                // OPTIONAL so max def = 3), one per empty (1) or
                // null (0) row. num_values counts these slots.
                let mut def_levels: Vec<u8> = Vec::with_capacity(n);
                let mut rep_levels: Vec<u8> = Vec::with_capacity(total_elems);
                for row in 0..n {
                    let cnt = (offs[row + 1] - offs[row]) as usize;
                    if valid[row] == 0 {
                        def_levels.push(0);
                        rep_levels.push(0);
                    } else if cnt == 0 {
                        def_levels.push(1);
                        rep_levels.push(0);
                    } else {
                        for k2 in 0..cnt {
                            let slot = offs[row] as usize + k2;
                            def_levels.push(
                                if codeb.is_empty() || codeb[slot] != 0 {
                                    3
                                } else {
                                    2
                                },
                            );
                        }
                        rep_levels.push(0);
                        rep_levels.extend(std::iter::repeat_n(1, cnt - 1));
                    }
                }
                page_nvals[i] = def_levels.len() as i64;
                let mut list_page = pq_levels(&rep_levels, 1);
                list_page.extend_from_slice(&pq_levels(&def_levels, 2));
                list_page.extend_from_slice(data);
                page = list_page;
            }
            8 => {
                // Dictionary-encoded strings: datas = dictionary bytes,
                // offsets = dict offsets (n_uniq+1 int64 LE), codes =
                // int64 LE codes per row (placeholder for null rows).
                let data = bytes_of(&data_bufs[i]);
                let offb = bytes_of(&off_bufs[i]);
                let codeb = bytes_of(&code_bufs[i]);
                if offb.len() % 8 != 0 || codeb.len() != n * 8 {
                    return Err(bad("dict offsets/codes length mismatch"));
                }
                let n_uniq = offb.len() / 8 - 1;
                let mut offs: Vec<i64> = Vec::with_capacity(n_uniq + 1);
                for c in offb.as_chunks::<8>().0 {
                    offs.push(i64::from_le_bytes(*c));
                }
                if *offs.first().unwrap_or(&-1) != 0
                    || *offs.last().unwrap_or(&-1) != data.len() as i64
                {
                    return Err(bad("dict offsets out of range"));
                }
                let mut dp: Vec<u8> = Vec::new();
                for j in 0..n_uniq {
                    let (s0, s1) = (offs[j], offs[j + 1]);
                    if s0 < 0 || s1 < s0 || s1 as usize > data.len() {
                        return Err(bad("dict offsets out of range"));
                    }
                    dp.extend_from_slice(&(s1 - s0).to_le_bytes()[..4]);
                    dp.extend_from_slice(&data[s0 as usize..s1 as usize]);
                }
                dict_page = Some((n_uniq as i32, dp));
                let is_struct_dict = top_kinds[leaf_top[i]] == 13;
                if is_struct_dict {
                    let mut def_levels: Vec<u8> = Vec::with_capacity(n);
                    for row in 0..n {
                        let raw = i64::from_le_bytes(
                            codeb[row * 8..row * 8 + 8]
                                .try_into()
                                .unwrap(),
                        );
                        def_levels.push(
                            if (raw >> 32) & 1 == 0 {
                                0
                            } else if valid[row] != 0 {
                                2
                            } else {
                                1
                            },
                        );
                    }
                    page = pq_levels(&def_levels, 2);
                }
                let bw: u32 = if n_uniq <= 1 {
                    0
                } else {
                    64 - (n_uniq as u64 - 1).leading_zeros()
                };
                page.push(bw as u8);
                if bw > 0 {
                    // RLE/bit-packed hybrid: one bit-packed group per
                    // 8 defined values, groups = ceil(defined/8).
                    let mut codes: Vec<i64> = Vec::new();
                    for row in 0..n {
                        if valid[row] != 0 {
                            let raw_code = i64::from_le_bytes(
                                codeb[row * 8..row * 8 + 8].try_into().unwrap(),
                            );
                            let code = if is_struct_dict {
                                raw_code & 0xffff_ffff
                            } else {
                                raw_code
                            };
                            if code < 0 || code as usize >= n_uniq {
                                return Err(bad("dict code out of range"));
                            }
                            codes.push(code);
                        }
                    }
                    let groups = codes.len().div_ceil(8);
                    let mut hv = ((groups as u64) << 1) | 1;
                    loop {
                        let b = (hv & 0x7f) as u8;
                        hv >>= 7;
                        if hv == 0 {
                            page.push(b);
                            break;
                        }
                        page.push(b | 0x80);
                    }
                    for chunk in codes.chunks(8) {
                        let mut acc: u128 = 0;
                        for (k2, &code) in chunk.iter().enumerate() {
                            acc |= (code as u128) << ((k2 as u32) * bw);
                        }
                        for bi in 0..bw as usize {
                            page.push((acc >> (bi * 8)) as u8);
                        }
                    }
                }
            }
            _ => return Err(bad("unknown column kind")),
        }
        pages.push((dict_page, page));
        // Column statistics (PLAIN-encoded min/max + null_count) for
        // the footer; readers such as fastparquet key type promotion
        // off their presence.
        {
            let mut null_count: i64 = 0;
            let mut mn: Option<Vec<u8>> = None;
            let mut mx: Option<Vec<u8>> = None;
            for row in 0..n {
                if valid[row] == 0 {
                    null_count += 1;
                }
            }
            let upd = |mn: &mut Option<Vec<u8>>, mx: &mut Option<Vec<u8>>, lo: &[u8], hi: &[u8]| {
                if mn.as_deref().is_none_or( |c| lo < c) {
                    *mn = Some(lo.to_vec());
                }
                if mx.as_deref().is_none_or( |c| hi > c) {
                    *mx = Some(hi.to_vec());
                }
            };
            match kinds[i] {
                0 => {
                    let data = bytes_of(&data_bufs[i]);
                    let has_false = (0..n).any(|r| valid[r] != 0 && data[r] == 0);
                    let has_true = (0..n).any(|r| valid[r] != 0 && data[r] != 0);
                    if has_false {
                        mn = Some(vec![0]);
                    }
                    if has_true {
                        mx = Some(vec![1]);
                    }
                    if !has_false && has_true {
                        mn = Some(vec![1]);
                    }
                    if !has_true && has_false {
                        mx = Some(vec![0]);
                    }
                }
                1 | 7 | 11 => {
                    let data = bytes_of(&data_bufs[i]);
                    let mut lo: Option<i64> = None;
                    let mut hi: Option<i64> = None;
                    for row in 0..n {
                        if valid[row] != 0 {
                            let v = i64::from_le_bytes(
                                data[row * 8..row * 8 + 8].try_into().unwrap(),
                            );
                            lo = Some(lo.map_or(v, |c| c.min(v)));
                            hi = Some(hi.map_or(v, |c| c.max(v)));
                        }
                    }
                    if let (Some(a), Some(b)) = (lo, hi) {
                        mn = Some(a.to_le_bytes().to_vec());
                        mx = Some(b.to_le_bytes().to_vec());
                    }
                }
                2 => {
                    let data = bytes_of(&data_bufs[i]);
                    let mut lo: Option<f64> = None;
                    let mut hi: Option<f64> = None;
                    for row in 0..n {
                        if valid[row] != 0 {
                            let v = f64::from_le_bytes(
                                data[row * 8..row * 8 + 8].try_into().unwrap(),
                            );
                            if !v.is_nan() {
                                lo = Some(lo.map_or(v, |c| c.min(v)));
                                hi = Some(hi.map_or(v, |c| c.max(v)));
                            }
                        }
                    }
                    if let (Some(a), Some(b)) = (lo, hi) {
                        mn = Some(a.to_le_bytes().to_vec());
                        mx = Some(b.to_le_bytes().to_vec());
                    }
                }
                4 | 14 | 15 => {
                    let data = bytes_of(&data_bufs[i]);
                    let mut lo: Option<i32> = None;
                    let mut hi: Option<i32> = None;
                    for row in 0..n {
                        if valid[row] != 0 {
                            let v = i32::from_le_bytes(
                                data[row * 4..row * 4 + 4].try_into().unwrap(),
                            );
                            lo = Some(lo.map_or(v, |c| c.min(v)));
                            hi = Some(hi.map_or(v, |c| c.max(v)));
                        }
                    }
                    if let (Some(a), Some(b)) = (lo, hi) {
                        mn = Some(a.to_le_bytes().to_vec());
                        mx = Some(b.to_le_bytes().to_vec());
                    }
                }
                5 | 16 | 17 => {
                    let data = bytes_of(&data_bufs[i]);
                    let mut lo: Option<u32> = None;
                    let mut hi: Option<u32> = None;
                    for row in 0..n {
                        if valid[row] != 0 {
                            let v = u32::from_le_bytes(
                                data[row * 4..row * 4 + 4].try_into().unwrap(),
                            );
                            lo = Some(lo.map_or(v, |c| c.min(v)));
                            hi = Some(hi.map_or(v, |c| c.max(v)));
                        }
                    }
                    if let (Some(a), Some(b)) = (lo, hi) {
                        mn = Some(a.to_le_bytes().to_vec());
                        mx = Some(b.to_le_bytes().to_vec());
                    }
                }
                6 => {
                    let data = bytes_of(&data_bufs[i]);
                    let mut lo: Option<f32> = None;
                    let mut hi: Option<f32> = None;
                    for row in 0..n {
                        if valid[row] != 0 {
                            let v = f32::from_le_bytes(
                                data[row * 4..row * 4 + 4].try_into().unwrap(),
                            );
                            if !v.is_nan() {
                                lo = Some(lo.map_or(v, |c| c.min(v)));
                                hi = Some(hi.map_or(v, |c| c.max(v)));
                            }
                        }
                    }
                    if let (Some(a), Some(b)) = (lo, hi) {
                        mn = Some(a.to_le_bytes().to_vec());
                        mx = Some(b.to_le_bytes().to_vec());
                    }
                }
                18 => {
                    let data = bytes_of(&data_bufs[i]);
                    let mut lo: Option<u64> = None;
                    let mut hi: Option<u64> = None;
                    for row in 0..n {
                        if valid[row] != 0 {
                            let v = u64::from_le_bytes(
                                data[row * 8..row * 8 + 8].try_into().unwrap(),
                            );
                            lo = Some(lo.map_or(v, |c| c.min(v)));
                            hi = Some(hi.map_or(v, |c| c.max(v)));
                        }
                    }
                    if let (Some(a), Some(b)) = (lo, hi) {
                        mn = Some(a.to_le_bytes().to_vec());
                        mx = Some(b.to_le_bytes().to_vec());
                    }
                }
                21 => {
                    let data = bytes_of(&data_bufs[i]);
                    let decode_half = |h: u16| -> f32 {
                        let sign: u32 = ((h >> 15) & 1) as u32;
                        let exp: u32 = ((h >> 10) & 0x1f) as u32;
                        let frac: u32 = (h & 0x3ff) as u32;
                        let bits: u32 = if exp == 0 {
                            if frac == 0 {
                                sign << 31
                            } else {
                                // subnormal: normalize
                                let mut e: i32 = -14;
                                let mut f = frac;
                                while f & 0x400 == 0 {
                                    f <<= 1;
                                    e -= 1;
                                }
                                let f2 = f & 0x3ff;
                                (sign << 31)
                                    | (((e + 112) as u32) << 23)
                                    | (f2 << 13)
                            }
                        } else if exp == 31 {
                            (sign << 31) | (0xff << 23) | (frac << 13)
                        } else {
                            (sign << 31) | ((exp + 112) << 23) | (frac << 13)
                        };
                        f32::from_bits(bits)
                    };
                    let mut lo: Option<(f32, [u8; 2])> = None;
                    let mut hi: Option<(f32, [u8; 2])> = None;
                    for row in 0..n {
                        if valid[row] != 0 {
                            let raw: [u8; 2] = data[row * 2..row * 2 + 2]
                                .try_into()
                                .unwrap();
                            let v = decode_half(u16::from_le_bytes(raw));
                            if v.is_nan() {
                                continue;
                            }
                            if lo.as_ref().is_none_or(|(c, _)| v < *c) {
                                lo = Some((v, raw));
                            }
                            if hi.as_ref().is_none_or(|(c, _)| v > *c) {
                                hi = Some((v, raw));
                            }
                        }
                    }
                    if let (Some((_, a)), Some((_, b))) = (lo, hi) {
                        mn = Some(a.to_vec());
                        mx = Some(b.to_vec());
                    }
                }
                3 | 8 | 19 => {
                    let data = bytes_of(&data_bufs[i]);
                    let offb = bytes_of(&off_bufs[i]);
                    let cnt = offb.len() / 8 - 1;
                    let mut offs: Vec<i64> = Vec::with_capacity(cnt + 1);
                    for c in offb.as_chunks::<8>().0 {
                        offs.push(i64::from_le_bytes(*c));
                    }
                    let plain = |s0: i64, s1: i64| -> Vec<u8> {
                        let mut v = Vec::with_capacity(4 + (s1 - s0) as usize);
                        v.extend_from_slice(&((s1 - s0) as i32).to_le_bytes());
                        v.extend_from_slice(&data[s0 as usize..s1 as usize]);
                        v
                    };
                    if kinds[i] == 3 || kinds[i] == 19 {
                        for row in 0..n {
                            if valid[row] != 0 {
                                let b = plain(offs[row], offs[row + 1]);
                                upd(&mut mn, &mut mx, &b, &b);
                            }
                        }
                    } else {
                        for j in 0..cnt {
                            let b = plain(offs[j], offs[j + 1]);
                            upd(&mut mn, &mut mx, &b, &b);
                        }
                    }
                }
                9 => {
                    let data = bytes_of(&data_bufs[i]);
                    let width = data.len() / n.max(1);
                    let read_i128 = |bytes: &[u8]| -> i128 {
                        let mut buf = [0u8; 16];
                        let neg = !bytes.is_empty() && bytes[0] & 0x80 != 0;
                        if neg {
                            buf[..16 - bytes.len()].fill(0xff);
                        }
                        buf[16 - bytes.len()..].copy_from_slice(bytes);
                        i128::from_be_bytes(buf)
                    };
                    let mut lo: Option<(i128, Vec<u8>)> = None;
                    let mut hi: Option<(i128, Vec<u8>)> = None;
                    for row in 0..n {
                        if valid[row] != 0 {
                            let chunk = &data[row * width..row * width + width];
                            let v = read_i128(chunk);
                            if lo.as_ref().is_none_or( |(c, _)| v < *c) {
                                lo = Some((v, chunk.to_vec()));
                            }
                            if hi.as_ref().is_none_or( |(c, _)| v > *c) {
                                hi = Some((v, chunk.to_vec()));
                            }
                        }
                    }
                    if let (Some((_, a)), Some((_, b))) = (lo, hi) {
                        mn = Some(a);
                        mx = Some(b);
                    }
                }
                10 => {
                    let data = bytes_of(&data_bufs[i]);
                    let mut lo: Option<i32> = None;
                    let mut hi: Option<i32> = None;
                    for row in 0..n {
                        if valid[row] != 0 {
                            let v = i32::from_le_bytes(
                                data[row * 4..row * 4 + 4].try_into().unwrap(),
                            );
                            lo = Some(lo.map_or(v, |c| c.min(v)));
                            hi = Some(hi.map_or(v, |c| c.max(v)));
                        }
                    }
                    if let (Some(a), Some(b)) = (lo, hi) {
                        mn = Some(a.to_le_bytes().to_vec());
                        mx = Some(b.to_le_bytes().to_vec());
                    }
                }
                _ => {}
            }
            col_stats[i] = (null_count, mn, mx);
        }
    }
    // Physical types: bool 0, int64 2, double 5, byte_array 6.
    let ptype = |kind: i64| -> i32 {
        match kind {
            0 => 0,
            1 => 2,
            2 => 5,
            4 | 5 => 1,
            6 => 4,
            7 => 2,
            9 | 21 => 7,
            10 => 1,
            11 => 2,
            14..=17 => 1,
            18 => 2,
            _ => 6,
        }
    };
    // (data_off, total_comp+uncomp bytes, file_off, dict_off)
    let mut chunks: Vec<(i64, i64, i64, i64)> = Vec::with_capacity(nleaf);
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"PAR1");
    for (col_idx, (dict_page, page)) in pages.iter().enumerate() {
        let mut dict_off: i64 = -1;
        let mut total: i64 = 0;
        if let Some((nd, dp)) = dict_page {
            let comp: Vec<u8> = pq_compress(codec, dp).map_err(|e| bad(&e))?;
            dict_off = out.len() as i64;
            let hdr = pq_page_header(dp.len(), comp.len(), 0, 0, Some(*nd));
            out.extend_from_slice(&hdr);
            out.extend_from_slice(&comp);
            total += (hdr.len() + comp.len()) as i64;
        }
        let comp: Vec<u8> = pq_compress(codec, page).map_err(|e| bad(&e))?;
        let enc: i32 = if dict_page.is_some() { 8 } else { 0 };
        let hdr = pq_page_header(page.len(), comp.len(), page_nvals[col_idx], enc, None);
        let page_off = out.len() as i64;
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&comp);
        total += (hdr.len() + comp.len()) as i64;
        chunks.push((page_off, total, 0, dict_off));
    }
    for c in chunks.iter_mut() {
        c.2 = c.0 + c.1;
    }
    // Footer FileMetaData.
    let mut w = Tw::new();
    w.f_i32(1, 1);
    let schema_elem_count: usize = 1
        + top_kinds
              .iter()
              .zip(groups.iter())
              .map(|(&tk, &g)| if tk == 13 {
                  1 + g as usize
              } else if tk == 12 {
                  3
              } else if tk == 20 {
                  5
              } else if tk == 22 {
                  7
              } else if tk == 23 {
                  9
              } else if tk == 24 {
                  11
              } else if tk == 25 {
                  13
              } else if tk == 26 {
                  15
              } else if tk == 27 {
                  17
              } else {
                  1
              })
              .sum::<usize>();
    w.f_list(2, 12, schema_elem_count);
    // root schema element
    w.begin();
    w.f_i32(3, 0); // REQUIRED (root group, as parquet-cpp writes)
    w.f_str(4, b"schema");
    w.f_i32(5, ncols as i32);
    w.end();
    let mut leaf_cursor: usize = 0;
    for top_i in 0..ncols {
        if top_kinds[top_i] == 13 {
            w.begin();
            w.f_i32(3, 1); // OPTIONAL group (struct)
            w.f_str(4, names[top_i].as_bytes());
            w.f_i32(5, groups[top_i] as i32);
            w.end();
            for leaf in 0..nleaf {
                if leaf_top[leaf] == top_i {
                    pq_write_leaf_schema(
                        &mut w,
                        kinds[leaf],
                        leaf_names[leaf].as_bytes(),
                        auxs[leaf],
                        dec_widths[leaf],
                    );
                }
            }
            leaf_cursor += groups[top_i] as usize;
        } else if kinds[leaf_cursor] == 12 {
            let i = leaf_cursor;
            w.begin();
            w.f_i32(3, 1); // OPTIONAL (group: no physical type)
            w.f_str(4, names[top_i].as_bytes());
            w.f_i32(5, 1); // num_children
            w.f_i32(6, 3); // converted LIST
            w.field(10, 12);
            w.begin();
            w.field(3, 12); // LIST logical (empty struct)
            w.begin();
            w.end();
            w.end();
            w.end();
            // repeated group "list" + required "element" leaf
            let elem_kind = auxs[i] & 0xff;
            let elem_ptype: i32 = match elem_kind {
                0 => 0,
                1 => 2,
                2 => 5,
                4 => 1,
                6 => 4,
                7 => 1,
                _ => 6,
            };
            w.begin();
            w.f_i32(3, 2); // REPEATED
            w.f_str(4, b"list");
            w.f_i32(5, 1); // num_children
            w.end();
            w.begin();
            w.f_i32(1, elem_ptype);
            w.f_i32(3, 1); // REQUIRED
            w.f_str(4, b"element");
            if elem_kind == 7 {
                w.field(10, 12);
                w.begin();
                w.field(11, 12);
                w.begin();
                w.end();
                w.end();
            } else if elem_kind == 3 {
                w.f_i32(6, 0); // converted UTF8
                w.field(10, 12);
                w.begin();
                w.field(1, 12);
                w.begin();
                w.end();
                w.end();
            }
            w.end();
            leaf_cursor += 1;
        } else if kinds[leaf_cursor] == 20 {
            let i20 = leaf_cursor;
            let elem_kind20 = auxs[i20] & 0xff;
            let elem_ptype20: i32 = match elem_kind20 {
                0 => 0,
                1 => 2,
                2 => 5,
                4 => 1,
                6 => 4,
                7 => 1,
                _ => 6,
            };
            w.begin();
            w.f_i32(3, 1); // OPTIONAL outer LIST group
            w.f_str(4, names[top_i].as_bytes());
            w.f_i32(5, 1);
            w.f_i32(6, 3); // converted LIST
            w.field(10, 12);
            w.begin();
            w.field(3, 12); // LIST logical
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2); // REPEATED list
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1); // OPTIONAL element LIST group
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3); // converted LIST
            w.field(10, 12);
            w.begin();
            w.field(3, 12); // LIST logical
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2); // REPEATED list
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(1, elem_ptype20);
            w.f_i32(3, 1); // OPTIONAL element
            w.f_str(4, b"element");
            if elem_kind20 == 7 {
                w.field(10, 12);
                w.begin();
                w.field(11, 12);
                w.begin();
                w.end();
                w.end();
            }
            if elem_kind20 == 3 {
                w.f_i32(6, 0); // converted UTF8
                w.field(10, 12);
                w.begin();
                w.field(1, 12);
                w.begin();
                w.end();
                w.end();
            }
            w.end();
            leaf_cursor += 1;
        } else if kinds[leaf_cursor] == 22 {
            let i22 = leaf_cursor;
            let elem_kind22 = auxs[i22] & 0xff;
            let elem_ptype22: i32 = match elem_kind22 {
                0 => 0,
                1 => 2,
                2 => 5,
                4 => 1,
                6 => 4,
                7 => 1,
                _ => 6,
            };
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, names[top_i].as_bytes());
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(1, elem_ptype22);
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            if elem_kind22 == 7 {
                w.field(10, 12);
                w.begin();
                w.field(11, 12);
                w.begin();
                w.end();
                w.end();
            }
            if elem_kind22 == 3 {
                w.f_i32(6, 0);
                w.field(10, 12);
                w.begin();
                w.field(1, 12);
                w.begin();
                w.end();
                w.end();
            }
            w.end();
            leaf_cursor += 1;
        } else if kinds[leaf_cursor] == 23 {
            let i23 = leaf_cursor;
            let elem_kind23 = auxs[i23] & 0xff;
            let elem_ptype23: i32 = match elem_kind23 {
                0 => 0,
                1 => 2,
                2 => 5,
                4 => 1,
                6 => 4,
                7 => 1,
                _ => 6,
            };
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, names[top_i].as_bytes());
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(1, elem_ptype23);
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            if elem_kind23 == 7 {
                w.field(10, 12);
                w.begin();
                w.field(11, 12);
                w.begin();
                w.end();
                w.end();
            }
            if elem_kind23 == 3 {
                w.f_i32(6, 0);
                w.field(10, 12);
                w.begin();
                w.field(1, 12);
                w.begin();
                w.end();
                w.end();
            }
            w.end();
            leaf_cursor += 1;
        } else if kinds[leaf_cursor] == 24 {
            let i24 = leaf_cursor;
            let elem_kind24 = auxs[i24] & 0xff;
            let elem_ptype24: i32 = match elem_kind24 {
                0 => 0,
                1 => 2,
                2 => 5,
                4 => 1,
                6 => 4,
                7 => 1,
                _ => 6,
            };
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, names[top_i].as_bytes());
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(1, elem_ptype24);
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            if elem_kind24 == 7 {
                w.field(10, 12);
                w.begin();
                w.field(11, 12);
                w.begin();
                w.end();
                w.end();
            }
            if elem_kind24 == 3 {
                w.f_i32(6, 0);
                w.field(10, 12);
                w.begin();
                w.field(1, 12);
                w.begin();
                w.end();
                w.end();
            }
            w.end();
            leaf_cursor += 1;
        } else if kinds[leaf_cursor] == 25 {
            let i25 = leaf_cursor;
            let elem_kind25 = auxs[i25] & 0xff;
            let elem_ptype25: i32 = match elem_kind25 {
                0 => 0,
                1 => 2,
                2 => 5,
                4 => 1,
                6 => 4,
                7 => 1,
                _ => 6,
            };
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, names[top_i].as_bytes());
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(1, elem_ptype25);
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            if elem_kind25 == 7 {
                w.field(10, 12);
                w.begin();
                w.field(11, 12);
                w.begin();
                w.end();
                w.end();
            }
            if elem_kind25 == 3 {
                w.f_i32(6, 0);
                w.field(10, 12);
                w.begin();
                w.field(1, 12);
                w.begin();
                w.end();
                w.end();
            }
            w.end();
            leaf_cursor += 1;
        } else if kinds[leaf_cursor] == 26 {
            let i26 = leaf_cursor;
            let elem_kind26 = auxs[i26] & 0xff;
            let elem_ptype26: i32 = match elem_kind26 {
                0 => 0,
                1 => 2,
                2 => 5,
                4 => 1,
                6 => 4,
                7 => 1,
                _ => 6,
            };
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, names[top_i].as_bytes());
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(1, elem_ptype26);
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            if elem_kind26 == 7 {
                w.field(10, 12);
                w.begin();
                w.field(11, 12);
                w.begin();
                w.end();
                w.end();
            } else if elem_kind26 == 3 {
                w.f_i32(6, 0);
                w.field(10, 12);
                w.begin();
                w.field(1, 12);
                w.begin();
                w.end();
                w.end();
            }
            w.end();
            leaf_cursor += 1;
        } else if kinds[leaf_cursor] == 27 {
            let i27 = leaf_cursor;
            let elem_kind27 = auxs[i27] & 0xff;
            let elem_ptype27: i32 = match elem_kind27 {
                0 => 0,
                1 => 2,
                2 => 5,
                4 => 1,
                6 => 4,
                7 => 1,
                _ => 6,
            };
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, names[top_i].as_bytes());
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            w.f_i32(5, 1);
            w.f_i32(6, 3);
            w.field(10, 12);
            w.begin();
            w.field(3, 12);
            w.begin();
            w.end();
            w.end();
            w.end();
            w.begin();
            w.f_i32(3, 2);
            w.f_str(4, b"list");
            w.f_i32(5, 1);
            w.end();
            w.begin();
            w.f_i32(1, elem_ptype27);
            w.f_i32(3, 1);
            w.f_str(4, b"element");
            if elem_kind27 == 7 {
                w.field(10, 12);
                w.begin();
                w.field(11, 12);
                w.begin();
                w.end();
                w.end();
            } else if elem_kind27 == 3 {
                w.f_i32(6, 0);
                w.field(10, 12);
                w.begin();
                w.field(1, 12);
                w.begin();
                w.end();
                w.end();
            }
            w.end();
            leaf_cursor += 1;
        } else {
            pq_write_leaf_schema(
                &mut w,
                kinds[leaf_cursor],
                names[top_i].as_bytes(),
                auxs[leaf_cursor],
                dec_widths[leaf_cursor],
            );
            leaf_cursor += 1;
        }
    }
    w.f_i64(3, nrows);
    w.f_list(4, 12, 1); // row_groups
    w.begin();
    w.f_list(1, 12, nleaf);
    let total_byte_size: i64 = chunks.iter().map(|c| c.1).sum();
    for i in 0..nleaf {
        w.begin(); // ColumnChunk
        w.f_i64(2, chunks[i].2);
        w.field(3, 12); // meta_data
        w.begin();
        if kinds[i] == 12 || kinds[i] == 20 || kinds[i] == 22 || kinds[i] == 23 || kinds[i] == 24 || kinds[i] == 25 || kinds[i] == 26 || kinds[i] == 27 {
            let elem_ptype: i32 = match auxs[i] & 0xff {
                0 => 0,
                1 => 2,
                2 => 5,
                4 => 1,
                6 => 4,
                7 => 1,
                _ => 6,
            };
            w.f_i32(1, elem_ptype);
        } else {
            w.f_i32(1, ptype(kinds[i]));
        }
        if kinds[i] == 8 {
            w.f_list(2, 5, 3);
            w.e_i32(0); // PLAIN
            w.e_i32(3); // RLE
            w.e_i32(8); // RLE_DICTIONARY
        } else {
            w.f_list(2, 5, 2);
            w.e_i32(0); // PLAIN
            w.e_i32(3); // RLE
        }
        if kinds[i] == 12 {
            w.f_list(3, 8, 3);
            w.e_str(names[leaf_top[i]].as_bytes());
            w.e_str(b"list");
            w.e_str(b"element");
        } else if kinds[i] == 20 {
            w.f_list(3, 8, 5);
            w.e_str(names[leaf_top[i]].as_bytes());
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
        } else if kinds[i] == 22 {
            w.f_list(3, 8, 7);
            w.e_str(names[leaf_top[i]].as_bytes());
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
        } else if kinds[i] == 23 {
            w.f_list(3, 8, 9);
            w.e_str(names[leaf_top[i]].as_bytes());
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
        } else if kinds[i] == 24 {
            w.f_list(3, 8, 11);
            w.e_str(names[leaf_top[i]].as_bytes());
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
        } else if kinds[i] == 25 {
            w.f_list(3, 8, 13);
            w.e_str(names[leaf_top[i]].as_bytes());
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
        } else if kinds[i] == 26 {
            w.f_list(3, 8, 15);
            w.e_str(names[leaf_top[i]].as_bytes());
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
        } else if kinds[i] == 27 {
            w.f_list(3, 8, 17);
            w.e_str(names[leaf_top[i]].as_bytes());
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
            w.e_str(b"list");
            w.e_str(b"element");
        } else if top_kinds[leaf_top[i]] == 13 {
            w.f_list(3, 8, 2);
            w.e_str(names[leaf_top[i]].as_bytes());
            w.e_str(leaf_names[i].as_bytes());
        } else {
            w.f_list(3, 8, 1);
            w.e_str(names[leaf_top[i]].as_bytes());
        }
        w.f_i32(4, codec as i32); // 0=UNCOMPRESSED 1=SNAPPY 2=GZIP
        w.f_i64(5, page_nvals[i]);
        w.f_i64(6, chunks[i].1);
        w.f_i64(7, chunks[i].1);
        w.f_i64(9, chunks[i].0);
        if chunks[i].3 >= 0 {
            w.f_i64(11, chunks[i].3); // dictionary_page_offset
        }
        {
            let (null_count, mn, mx) = &col_stats[i];
            w.field(12, 12); // statistics
            w.begin();
            w.f_i64(3, *null_count);
            if let Some(bmax) = mx {
                w.f_str(5, bmax);
            }
            if let Some(bmin) = mn {
                w.f_str(6, bmin);
            }
            w.end();
        }
        w.end(); // meta_data
        w.end(); // ColumnChunk
    }
    w.f_i64(2, total_byte_size);
    w.f_i64(3, nrows);
    w.end(); // RowGroup
    let kv_count = (!arrow_schema.is_empty()) as usize + (!pandas_meta.is_empty()) as usize;
    if kv_count > 0 {
        w.f_list(5, 12, kv_count);
        if !arrow_schema.is_empty() {
            w.begin();
            w.f_str(1, b"ARROW:schema");
            w.f_str(2, &arrow_schema);
            w.end();
        }
        if !pandas_meta.is_empty() {
            w.begin();
            w.f_str(1, b"pandas");
            w.f_str(2, &pandas_meta);
            w.end();
        }
    }
    w.f_str(6, b"hybrid-frame rust writer version 0.4.0");
    w.end();
    let footer_len = w.buf.len() as i32;
    out.extend_from_slice(&w.buf);
    out.extend_from_slice(&footer_len.to_le_bytes());
    out.extend_from_slice(b"PAR1");
    std::fs::write(&path, &out)
        .map_err(|e| PyValueError::new_err(format!("write_parquet_rust: {e}")))?;
    let _ = py;
    Ok(out.len() as i64)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(select_engine, m)?)?;
    m.add_function(wrap_pyfunction!(select_target, m)?)?;
    m.add_function(wrap_pyfunction!(select_target_for_frame, m)?)?;
    m.add_function(wrap_pyfunction!(pack_numeric, m)?)?;
    m.add_function(wrap_pyfunction!(policy_version, m)?)?;
    m.add_function(wrap_pyfunction!(set_thread_count, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_columnar, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_groupby, m)?)?;
    m.add_function(wrap_pyfunction!(groupby_int_keys, m)?)?;
    m.add_function(wrap_pyfunction!(groupby_arrow_keys, m)?)?;
    m.add_function(wrap_pyfunction!(native_chain_groupby, m)?)?;
    m.add_function(wrap_pyfunction!(filter_like_mask, m)?)?;
    m.add_function(wrap_pyfunction!(replace_arrow_strings, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_replace, m)?)?;
    m.add_function(wrap_pyfunction!(count_distinct_arrow, m)?)?;
    m.add_function(wrap_pyfunction!(hash_join_indices, m)?)?;
    m.add_function(wrap_pyfunction!(hash_join_numeric, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_rolling, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_rolling2, m)?)?;
    m.add_function(wrap_pyfunction!(resample_agg, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_expanding, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_ewm, m)?)?;
    m.add_function(wrap_pyfunction!(hash_join_decimal, m)?)?;
    m.add_function(wrap_pyfunction!(hash_join_decimal_multi, m)?)?;
    m.add_function(wrap_pyfunction!(select_mask, m)?)?;
    m.add_function(wrap_pyfunction!(select_mask_strings, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_rolling3, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_ewm_times, m)?)?;
    m.add_function(wrap_pyfunction!(external_argsort, m)?)?;
    m.add_function(wrap_pyfunction!(asof_indices, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_interpolate, m)?)?;
    m.add_function(wrap_pyfunction!(groupby_decimal_keys, m)?)?;
    m.add_function(wrap_pyfunction!(resample_agg_var, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_binary, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_binary_np, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_mode, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_corr_cov, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_groupby_median, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_explode, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_explode_strings, m)?)?;
    m.add_function(wrap_pyfunction!(format_tsv, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_melt_values, m)?)?;
    m.add_function(wrap_pyfunction!(value_counts_strings, m)?)?;
    m.add_function(wrap_pyfunction!(value_counts_numeric, m)?)?;
    m.add_function(wrap_pyfunction!(write_stata, m)?)?;
    m.add_function(wrap_pyfunction!(write_hdf5, m)?)?;
    m.add_function(wrap_pyfunction!(write_hdf5_table, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_dedup, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_stack_strings, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_quantile_rows, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_spearman, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_kendall, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_mode_rows, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_moments_rows, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_rows_reduce, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_stack_strings_perm, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_rows_quantile, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_mode_rows_cols, m)?)?;
    m.add_function(wrap_pyfunction!(eval_sql_filter, m)?)?;
    m.add_function(wrap_pyfunction!(parse_sql_filter, m)?)?;
    m.add_function(wrap_pyfunction!(format_json, m)?)?;
    m.add_function(wrap_pyfunction!(format_html, m)?)?;
    m.add_function(wrap_pyfunction!(format_markdown, m)?)?;
    m.add_function(wrap_pyfunction!(format_latex, m)?)?;
    m.add_function(wrap_pyfunction!(format_xml, m)?)?;
    m.add_function(wrap_pyfunction!(format_excel, m)?)?;
    m.add_function(wrap_pyfunction!(valid_row_range, m)?)?;
    m.add_function(wrap_pyfunction!(codes_reindex_positions, m)?)?;
    m.add_function(wrap_pyfunction!(tod_positions, m)?)?;
    m.add_function(wrap_pyfunction!(codes_match_positions, m)?)?;
    m.add_function(wrap_pyfunction!(select_positions_by_flags, m)?)?;
    m.add_function(wrap_pyfunction!(sorted_lookup_positions, m)?)?;
    m.add_function(wrap_pyfunction!(valid_row_range_typed, m)?)?;
    m.add_function(wrap_pyfunction!(matmul_i64, m)?)?;
    m.add_function(wrap_pyfunction!(matmul_f64, m)?)?;
    m.add_function(wrap_pyfunction!(arrays_equal_typed, m)?)?;
    m.add_function(wrap_pyfunction!(arrays_diff_mask_typed, m)?)?;
    m.add_function(wrap_pyfunction!(histogram_counts, m)?)?;
    m.add_function(wrap_pyfunction!(boxplot_stats, m)?)?;
    m.add_function(wrap_pyfunction!(format_string, m)?)?;
    m.add_function(wrap_pyfunction!(valid_counts_typed, m)?)?;
    m.add_function(wrap_pyfunction!(format_info, m)?)?;
    m.add_function(wrap_pyfunction!(asof_positions, m)?)?;
    m.add_function(wrap_pyfunction!(asof_positions_f64, m)?)?;
    m.add_function(wrap_pyfunction!(kde_eval, m)?)?;
    m.add_function(wrap_pyfunction!(memory_usage_total, m)?)?;
    m.add_function(wrap_pyfunction!(xr_flat_indices, m)?)?;
    m.add_function(wrap_pyfunction!(write_parquet_rust, m)?)?;
    m.add_class::<EnsureEngine>()?;
    m.add_class::<WrappedMethod>()?;
    m.add_function(wrap_pyfunction!(parallel_quantile, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_cut_codes, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_isin_strings, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_unstack, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_isin_numeric, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_rank, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_reduce, m)?)?;
    m.add_function(wrap_pyfunction!(hash_join_mixed, m)?)?;
    m.add_function(wrap_pyfunction!(groupby_object_keys, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_argsort, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_argsort2, m)?)?;
    Ok(())
}
