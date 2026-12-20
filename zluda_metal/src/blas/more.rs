//! The rest of cuBLAS's API: the _64 forms of the Ex routines and of the grouped-batched gemms, the mixed-precision
//! batched gemvs (HSH, HSS, TST, TSS: half or bf16 A and x, f32 scalars and arithmetic, y in the data type or f32),
//! RotgEx / RotmEx / RotmgEx, the emulation settings (recorded, without effect: the arithmetic is never emulated),
//! the logger callback (recorded, never called: nothing is logged) and cublasXerbla.
//!
//! A mixed gemv is a GemmEx: y^T (1 x rows) = x^T (1 x inner, leading dimension incx) times op(A)^T, so it runs on
//! the f16 / bf16 gemm kernels with f32 accumulation; increments must be positive there.

use super::*;

// ------------------------------------------------------------------------------------------------ _64 forms

/// the 32-bit forms of a 64-bit grouped batch's per-group arrays (host memory)
unsafe fn groups32(count: i64, sizes: *const i64, arrays: &[*const i64]) -> Result<Vec<Vec<c_int>>, cublasError_t> {
    let g = n32(count)?;
    if g < 0 || (g > 0 && sizes.is_null()) {
        return Err(cublasError_t::INVALID_VALUE);
    }
    let mut out = Vec::with_capacity(arrays.len() + 1);
    for &a in arrays.iter().chain(std::iter::once(&sizes)) {
        if g > 0 && a.is_null() {
            return Err(cublasError_t::INVALID_VALUE);
        }
        out.push((0..g as usize).map(|i| n32(*a.add(i))).collect::<Result<Vec<_>, _>>()?);
    }
    Ok(out)
}

pub(crate) unsafe fn asum_ex_64(h: cublasHandle_t, n: i64, x: *const c_void, xt: cudaDataType, incx: i64, r: *mut c_void, rt: cudaDataType, et: cudaDataType) -> R {
    asum_ex(h, n32(n)?, x, xt, n32(incx)?, r, rt, et)
}

pub(crate) unsafe fn axpy_ex_64(h: cublasHandle_t, n: i64, alpha: *const c_void, at: cudaDataType, x: *const c_void, xt: cudaDataType, incx: i64, y: *mut c_void, yt: cudaDataType, incy: i64, et: cudaDataType) -> R {
    axpy_ex(h, n32(n)?, alpha, at, x, xt, n32(incx)?, y, yt, n32(incy)?, et)
}

pub(crate) unsafe fn copy_ex_64(h: cublasHandle_t, n: i64, x: *const c_void, xt: cudaDataType, incx: i64, y: *mut c_void, yt: cudaDataType, incy: i64) -> R {
    copy_ex(h, n32(n)?, x, xt, n32(incx)?, y, yt, n32(incy)?)
}

pub(crate) unsafe fn swap_ex_64(h: cublasHandle_t, n: i64, x: *mut c_void, xt: cudaDataType, incx: i64, y: *mut c_void, yt: cudaDataType, incy: i64) -> R {
    swap_ex(h, n32(n)?, x, xt, n32(incx)?, y, yt, n32(incy)?)
}

pub(crate) unsafe fn dot_ex_64(h: cublasHandle_t, n: i64, x: *const c_void, xt: cudaDataType, incx: i64, y: *const c_void, yt: cudaDataType, incy: i64, r: *mut c_void, rt: cudaDataType, et: cudaDataType) -> R {
    dot_ex(h, n32(n)?, x, xt, n32(incx)?, y, yt, n32(incy)?, r, rt, et)
}

pub(crate) unsafe fn dotc_ex_64(h: cublasHandle_t, n: i64, x: *const c_void, xt: cudaDataType, incx: i64, y: *const c_void, yt: cudaDataType, incy: i64, r: *mut c_void, rt: cudaDataType, et: cudaDataType) -> R {
    dotc_ex(h, n32(n)?, x, xt, n32(incx)?, y, yt, n32(incy)?, r, rt, et)
}

pub(crate) unsafe fn nrm2_ex_64(h: cublasHandle_t, n: i64, x: *const c_void, xt: cudaDataType, incx: i64, r: *mut c_void, rt: cudaDataType, et: cudaDataType) -> R {
    nrm2_ex(h, n32(n)?, x, xt, n32(incx)?, r, rt, et)
}

pub(crate) unsafe fn scal_ex_64(h: cublasHandle_t, n: i64, alpha: *const c_void, at: cudaDataType, x: *mut c_void, xt: cudaDataType, incx: i64, et: cudaDataType) -> R {
    scal_ex(h, n32(n)?, alpha, at, x, xt, n32(incx)?, et)
}

pub(crate) unsafe fn rot_ex_64(h: cublasHandle_t, n: i64, x: *mut c_void, xt: cudaDataType, incx: i64, y: *mut c_void, yt: cudaDataType, incy: i64, c: *const c_void, s: *const c_void, cst: cudaDataType, et: cudaDataType) -> R {
    rot_ex(h, n32(n)?, x, xt, n32(incx)?, y, yt, n32(incy)?, c, s, cst, et)
}

pub(crate) unsafe fn iamax_ex_64(h: cublasHandle_t, n: i64, x: *const c_void, xt: cudaDataType, incx: i64, r: *mut i64) -> R {
    let (n, incx) = (n32(n)?, n32(incx)?);
    check(h)?;
    let mode = hd(h).pointer_mode;
    let mut r32: c_int = 0;
    hd(h).pointer_mode = 0;
    let st = iamax_ex(h, n, x, xt, incx, &mut r32);
    hd(h).pointer_mode = mode;
    st?;
    result(h, r, r32 as i64)
}

pub(crate) unsafe fn iamin_ex_64(h: cublasHandle_t, n: i64, x: *const c_void, xt: cudaDataType, incx: i64, r: *mut i64) -> R {
    let (n, incx) = (n32(n)?, n32(incx)?);
    check(h)?;
    let mode = hd(h).pointer_mode;
    let mut r32: c_int = 0;
    hd(h).pointer_mode = 0;
    let st = iamin_ex(h, n, x, xt, incx, &mut r32);
    hd(h).pointer_mode = mode;
    st?;
    result(h, r, r32 as i64)
}

pub(crate) unsafe fn sgemm_ex_64(h: cublasHandle_t, ta: cublasOperation_t, tb: cublasOperation_t, m: i64, n: i64, k: i64, alpha: *const f32, a: *const c_void, at: cudaDataType, lda: i64, b: *const c_void, bt: cudaDataType, ldb: i64, beta: *const f32, c: *mut c_void, ct: cudaDataType, ldc: i64) -> R {
    sgemm_ex(h, ta, tb, n32(m)?, n32(n)?, n32(k)?, alpha, a, at, n32(lda)?, b, bt, n32(ldb)?, beta, c, ct, n32(ldc)?)
}

pub(crate) unsafe fn cgemm_ex_64(h: cublasHandle_t, ta: cublasOperation_t, tb: cublasOperation_t, m: i64, n: i64, k: i64, alpha: *const cuComplex, a: *const c_void, at: cudaDataType, lda: i64, b: *const c_void, bt: cudaDataType, ldb: i64, beta: *const cuComplex, c: *mut c_void, ct: cudaDataType, ldc: i64) -> R {
    cgemm_ex(h, ta, tb, n32(m)?, n32(n)?, n32(k)?, alpha, a, at, n32(lda)?, b, bt, n32(ldb)?, beta, c, ct, n32(ldc)?)
}

pub(crate) unsafe fn cgemm3m_ex_64(h: cublasHandle_t, ta: cublasOperation_t, tb: cublasOperation_t, m: i64, n: i64, k: i64, alpha: *const cuComplex, a: *const c_void, at: cudaDataType, lda: i64, b: *const c_void, bt: cudaDataType, ldb: i64, beta: *const cuComplex, c: *mut c_void, ct: cudaDataType, ldc: i64) -> R {
    cgemm_ex(h, ta, tb, n32(m)?, n32(n)?, n32(k)?, alpha, a, at, n32(lda)?, b, bt, n32(ldb)?, beta, c, ct, n32(ldc)?)
}

pub(crate) unsafe fn cgemm3m_batched_64(h: cublasHandle_t, ta: cublasOperation_t, tb: cublasOperation_t, m: i64, n: i64, k: i64, alpha: *const cuComplex, a: *const *const cuComplex, lda: i64, b: *const *const cuComplex, ldb: i64, beta: *const cuComplex, c: *const *mut cuComplex, ldc: i64, batch: i64) -> R {
    cgemm_batched(h, ta, tb, n32(m)?, n32(n)?, n32(k)?, alpha, a, n32(lda)?, b, n32(ldb)?, beta, c, n32(ldc)?, n32(batch)?)
}

pub(crate) unsafe fn cgemm3m_strided_batched_64(h: cublasHandle_t, ta: cublasOperation_t, tb: cublasOperation_t, m: i64, n: i64, k: i64, alpha: *const cuComplex, a: *const cuComplex, lda: i64, sa: i64, b: *const cuComplex, ldb: i64, sb: i64, beta: *const cuComplex, c: *mut cuComplex, ldc: i64, sc: i64, batch: i64) -> R {
    cgemm_strided_batched(h, ta, tb, n32(m)?, n32(n)?, n32(k)?, alpha, a, n32(lda)?, sa, b, n32(ldb)?, sb, beta, c, n32(ldc)?, sc, n32(batch)?)
}

pub(crate) unsafe fn cherk_ex_64(h: cublasHandle_t, uplo: cublasFillMode_t, t: cublasOperation_t, n: i64, k: i64, alpha: *const f32, a: *const c_void, at: cudaDataType, lda: i64, beta: *const f32, c: *mut c_void, ct: cudaDataType, ldc: i64) -> R {
    cherk_ex(h, uplo, t, n32(n)?, n32(k)?, alpha, a, at, n32(lda)?, beta, c, ct, n32(ldc)?)
}

pub(crate) unsafe fn cherk3m_ex_64(h: cublasHandle_t, uplo: cublasFillMode_t, t: cublasOperation_t, n: i64, k: i64, alpha: *const f32, a: *const c_void, at: cudaDataType, lda: i64, beta: *const f32, c: *mut c_void, ct: cudaDataType, ldc: i64) -> R {
    cherk_ex(h, uplo, t, n32(n)?, n32(k)?, alpha, a, at, n32(lda)?, beta, c, ct, n32(ldc)?)
}

pub(crate) unsafe fn csyrk_ex_64(h: cublasHandle_t, uplo: cublasFillMode_t, t: cublasOperation_t, n: i64, k: i64, alpha: *const cuComplex, a: *const c_void, at: cudaDataType, lda: i64, beta: *const cuComplex, c: *mut c_void, ct: cudaDataType, ldc: i64) -> R {
    csyrk_ex(h, uplo, t, n32(n)?, n32(k)?, alpha, a, at, n32(lda)?, beta, c, ct, n32(ldc)?)
}

pub(crate) unsafe fn csyrk3m_ex_64(h: cublasHandle_t, uplo: cublasFillMode_t, t: cublasOperation_t, n: i64, k: i64, alpha: *const cuComplex, a: *const c_void, at: cudaDataType, lda: i64, beta: *const cuComplex, c: *mut c_void, ct: cudaDataType, ldc: i64) -> R {
    csyrk_ex(h, uplo, t, n32(n)?, n32(k)?, alpha, a, at, n32(lda)?, beta, c, ct, n32(ldc)?)
}

pub(crate) unsafe fn hgemm_batched_64(h: cublasHandle_t, ta: cublasOperation_t, tb: cublasOperation_t, m: i64, n: i64, k: i64, alpha: *const __half, a: *const *const __half, lda: i64, b: *const *const __half, ldb: i64, beta: *const __half, c: *const *mut __half, ldc: i64, batch: i64) -> R {
    hgemm_batched(h, ta, tb, n32(m)?, n32(n)?, n32(k)?, alpha, a, n32(lda)?, b, n32(ldb)?, beta, c, n32(ldc)?, n32(batch)?)
}

pub(crate) unsafe fn sgemm_grouped_batched_64(h: cublasHandle_t, ta: *const cublasOperation_t, tb: *const cublasOperation_t, m: *const i64, n: *const i64, k: *const i64, alpha: *const f32, a: *const *const f32, lda: *const i64, b: *const *const f32, ldb: *const i64, beta: *const f32, c: *const *mut f32, ldc: *const i64, groups: i64, sizes: *const i64) -> R {
    let v = groups32(groups, sizes, &[m, n, k, lda, ldb, ldc])?;
    sgemm_grouped_batched(h, ta, tb, v[0].as_ptr(), v[1].as_ptr(), v[2].as_ptr(), alpha, a, v[3].as_ptr(), b, v[4].as_ptr(), beta, c, v[5].as_ptr(), groups as c_int, v[6].as_ptr())
}

pub(crate) unsafe fn dgemm_grouped_batched_64(h: cublasHandle_t, ta: *const cublasOperation_t, tb: *const cublasOperation_t, m: *const i64, n: *const i64, k: *const i64, alpha: *const f64, a: *const *const f64, lda: *const i64, b: *const *const f64, ldb: *const i64, beta: *const f64, c: *const *mut f64, ldc: *const i64, groups: i64, sizes: *const i64) -> R {
    let v = groups32(groups, sizes, &[m, n, k, lda, ldb, ldc])?;
    dgemm_grouped_batched(h, ta, tb, v[0].as_ptr(), v[1].as_ptr(), v[2].as_ptr(), alpha, a, v[3].as_ptr(), b, v[4].as_ptr(), beta, c, v[5].as_ptr(), groups as c_int, v[6].as_ptr())
}

pub(crate) unsafe fn gemm_grouped_batched_ex_64(h: cublasHandle_t, ta: *const cublasOperation_t, tb: *const cublasOperation_t, m: *const i64, n: *const i64, k: *const i64, alpha: *const c_void, a: *const *const c_void, at: cudaDataType_t, lda: *const i64, b: *const *const c_void, bt: cudaDataType_t, ldb: *const i64, beta: *const c_void, c: *const *mut c_void, ct: cudaDataType_t, ldc: *const i64, groups: i64, sizes: *const i64, compute: cublasComputeType_t) -> R {
    let v = groups32(groups, sizes, &[m, n, k, lda, ldb, ldc])?;
    gemm_grouped_batched_ex(h, ta, tb, v[0].as_ptr(), v[1].as_ptr(), v[2].as_ptr(), alpha, a, at, v[3].as_ptr(), b, bt, v[4].as_ptr(), beta, c, ct, v[5].as_ptr(), groups as c_int, v[6].as_ptr(), compute)
}

// ------------------------------------------------------------------------------------------------ mixed gemv

/// y := alpha op(A) x + beta y as the GemmEx y^T = x^T op(A)^T, strided (`ptrs` None) or over pointer arrays
#[allow(clippy::too_many_arguments)]
unsafe fn gemv_mixed(h: cublasHandle_t, dt: cudaDataType, yt: cudaDataType, t: cublasOperation_t, m: c_int, n: c_int,
                     alpha: *const f32, a: u64, lda: c_int, sa: i64, x: u64, incx: c_int, sx: i64, beta: *const f32,
                     y: u64, incy: c_int, sy: i64, batch: c_int, arrays: bool) -> R {
    check(h)?;
    if !op_ok(t.0 as c_int) || m < 0 || n < 0 || batch < 0 || lda < m.max(1) || incx == 0 || incy == 0 {
        return Err(cublasError_t::INVALID_VALUE);
    }
    if incx < 0 || incy < 0 {
        return Err(fail("mixed-precision gemvBatched with a negative increment", cublasError_t::NOT_SUPPORTED));
    }
    let (op_n, op_t) = (cublasOperation_t::CUBLAS_OP_N, cublasOperation_t::CUBLAS_OP_T);
    let (rows, inner) = if t == op_n { (m, n) } else { (n, m) };
    if rows == 0 || batch == 0 {
        return Ok(());
    }
    let tb = if t == op_n { op_t } else { op_n };
    // f32 scalars and accumulation
    let (al, be) = (alpha as *const c_void, beta as *const c_void);
    let (compute, algo) = (cublasComputeType_t::CUBLAS_COMPUTE_32F, cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT);
    if arrays {
        gemm_batched_ex(h, op_n, tb, 1, rows, inner, al, x as _, dt, incx, a as _, dt, lda, be, y as _, yt, incy, batch,
                        compute, algo)
    } else {
        gemm_strided_batched_ex(h, op_n, tb, 1, rows, inner, al, x as _, dt, incx, sx, a as _, dt, lda, sa, be, y as _,
                                yt, incy, sy, batch, compute, algo)
    }
}

macro_rules! gemv_mixed_entries {
    ($($b:ident $b64:ident $sb:ident $sb64:ident: $t:ty, $dt:ident, $yt:ident, $y:ty;)*) => {$(
        pub(crate) unsafe fn $b(h: cublasHandle_t, t: cublasOperation_t, m: c_int, n: c_int, alpha: *const f32, a: *const *const $t, lda: c_int, x: *const *const $t, incx: c_int, beta: *const f32, y: *const *mut $y, incy: c_int, batch: c_int) -> R {
            gemv_mixed(h, cudaDataType::$dt, cudaDataType::$yt, t, m, n, alpha, a as u64, lda, 0, x as u64, incx, 0, beta, y as u64, incy, 0, batch, true)
        }
        pub(crate) unsafe fn $b64(h: cublasHandle_t, t: cublasOperation_t, m: i64, n: i64, alpha: *const f32, a: *const *const $t, lda: i64, x: *const *const $t, incx: i64, beta: *const f32, y: *const *mut $y, incy: i64, batch: i64) -> R {
            gemv_mixed(h, cudaDataType::$dt, cudaDataType::$yt, t, n32(m)?, n32(n)?, alpha, a as u64, n32(lda)?, 0, x as u64, n32(incx)?, 0, beta, y as u64, n32(incy)?, 0, n32(batch)?, true)
        }
        pub(crate) unsafe fn $sb(h: cublasHandle_t, t: cublasOperation_t, m: c_int, n: c_int, alpha: *const f32, a: *const $t, lda: c_int, sa: i64, x: *const $t, incx: c_int, sx: i64, beta: *const f32, y: *mut $y, incy: c_int, sy: i64, batch: c_int) -> R {
            gemv_mixed(h, cudaDataType::$dt, cudaDataType::$yt, t, m, n, alpha, a as u64, lda, sa, x as u64, incx, sx, beta, y as u64, incy, sy, batch, false)
        }
        pub(crate) unsafe fn $sb64(h: cublasHandle_t, t: cublasOperation_t, m: i64, n: i64, alpha: *const f32, a: *const $t, lda: i64, sa: i64, x: *const $t, incx: i64, sx: i64, beta: *const f32, y: *mut $y, incy: i64, sy: i64, batch: i64) -> R {
            gemv_mixed(h, cudaDataType::$dt, cudaDataType::$yt, t, n32(m)?, n32(n)?, alpha, a as u64, n32(lda)?, sa, x as u64, n32(incx)?, sx, beta, y as u64, n32(incy)?, sy, n32(batch)?, false)
        }
    )*};
}

gemv_mixed_entries! {
    h_s_hgemv_batched h_s_hgemv_batched_64 h_s_hgemv_strided_batched h_s_hgemv_strided_batched_64: __half, CUDA_R_16F, CUDA_R_16F, __half;
    h_s_sgemv_batched h_s_sgemv_batched_64 h_s_sgemv_strided_batched h_s_sgemv_strided_batched_64: __half, CUDA_R_16F, CUDA_R_32F, f32;
    t_s_tgemv_batched t_s_tgemv_batched_64 t_s_tgemv_strided_batched t_s_tgemv_strided_batched_64: __nv_bfloat16, CUDA_R_16BF, CUDA_R_16BF, __nv_bfloat16;
    t_s_sgemv_batched t_s_sgemv_batched_64 t_s_sgemv_strided_batched t_s_sgemv_strided_batched_64: __nv_bfloat16, CUDA_R_16BF, CUDA_R_32F, f32;
}

// ------------------------------------------------------------------------------------------------ rotations

/// a real type throughout (rotm, rotmg take no complex data)
fn real_type(name: &str, types: &[c_int]) -> Result<c_int, cublasError_t> {
    let t = types[0];
    if types.iter().all(|&x| x == t) && matches!(t, CUDA_R_32F | CUDA_R_64F) {
        Ok(t)
    } else {
        Err(fail(format!("{name}: types {types:?} (only f32 or f64 throughout)"), cublasError_t::NOT_SUPPORTED))
    }
}

pub(crate) unsafe fn rotg_ex(h: cublasHandle_t, a: *mut c_void, b: *mut c_void, abt: cudaDataType, c: *mut c_void, s: *mut c_void, cst: cudaDataType, et: cudaDataType) -> R {
    let (abt, cst, et) = (abt.0 as c_int, cst.0 as c_int, et.0 as c_int);
    // c is real; s has a and b's type
    let t = ex_type("cublasRotgEx", &[abt, et])?;
    if cst != t && cst != real_of(t) {
        return Err(fail(format!("cublasRotgEx: c / s type {cst} for data {t}"), cublasError_t::NOT_SUPPORTED));
    }
    match t {
        CUDA_R_32F => srotg_v2(h, a as _, b as _, c as _, s as _),
        CUDA_R_64F => drotg_v2(h, a as _, b as _, c as _, s as _),
        CUDA_C_32F => crotg_v2(h, a as _, b as _, c as _, s as _),
        _ => zrotg_v2(h, a as _, b as _, c as _, s as _),
    }
}

pub(crate) unsafe fn rotm_ex(h: cublasHandle_t, n: c_int, x: *mut c_void, xt: cudaDataType, incx: c_int, y: *mut c_void, yt: cudaDataType, incy: c_int, param: *const c_void, pt: cudaDataType, et: cudaDataType) -> R {
    let (xt, yt, pt, et) = (xt.0 as c_int, yt.0 as c_int, pt.0 as c_int, et.0 as c_int);
    match real_type("cublasRotmEx", &[xt, yt, pt, et])? {
        CUDA_R_32F => srotm_v2(h, n, x as _, incx, y as _, incy, param as _),
        _ => drotm_v2(h, n, x as _, incx, y as _, incy, param as _),
    }
}

pub(crate) unsafe fn rotm_ex_64(h: cublasHandle_t, n: i64, x: *mut c_void, xt: cudaDataType, incx: i64, y: *mut c_void, yt: cudaDataType, incy: i64, param: *const c_void, pt: cudaDataType, et: cudaDataType) -> R {
    rotm_ex(h, n32(n)?, x, xt, n32(incx)?, y, yt, n32(incy)?, param, pt, et)
}

pub(crate) unsafe fn rotmg_ex(h: cublasHandle_t, d1: *mut c_void, d1t: cudaDataType, d2: *mut c_void, d2t: cudaDataType, x1: *mut c_void, x1t: cudaDataType, y1: *const c_void, y1t: cudaDataType, param: *mut c_void, pt: cudaDataType, et: cudaDataType) -> R {
    let (d1t, d2t, x1t, y1t, pt, et) = (d1t.0 as c_int, d2t.0 as c_int, x1t.0 as c_int, y1t.0 as c_int, pt.0 as c_int, et.0 as c_int);
    match real_type("cublasRotmgEx", &[d1t, d2t, x1t, y1t, pt, et])? {
        CUDA_R_32F => srotmg_v2(h, d1 as _, d2 as _, x1 as _, y1 as _, param as _),
        _ => drotmg_v2(h, d1 as _, d2 as _, x1 as _, y1 as _, param as _),
    }
}

// ------------------------------------------------------------------------------------------------ settings

unsafe fn emu_set(h: cublasHandle_t, i: usize, v: i64) -> R {
    check(h)?;
    hd(h).emu[i] = v;
    Ok(())
}

unsafe fn emu_get<T: TryFrom<i64>>(h: cublasHandle_t, i: usize, out: *mut T) -> R {
    check(h)?;
    if out.is_null() {
        return Err(cublasError_t::INVALID_VALUE);
    }
    *out = T::try_from(hd(h).emu[i]).map_err(|_| cublasError_t::INTERNAL_ERROR)?;
    Ok(())
}

static LOG_CALLBACK: Mutex<cublasLogCallback> = Mutex::new(None);

pub(crate) unsafe fn set_emulation_strategy(h: cublasHandle_t, v: cublasEmulationStrategy_t) -> R {
    if !matches!(v, cublasEmulationStrategy_t::CUBLAS_EMULATION_STRATEGY_DEFAULT
        | cublasEmulationStrategy_t::CUBLAS_EMULATION_STRATEGY_PERFORMANT
        | cublasEmulationStrategy_t::CUBLAS_EMULATION_STRATEGY_EAGER)
    {
        return Err(cublasError_t::INVALID_VALUE);
    }
    emu_set(h, 0, v.0 as i64)
}

pub(crate) unsafe fn get_emulation_strategy(h: cublasHandle_t, v: &mut cublasEmulationStrategy_t) -> R {
    emu_get(h, 0, &mut v.0)
}

pub(crate) unsafe fn set_logger_callback(cb: cublasLogCallback) -> R {
    *LOG_CALLBACK.lock().unwrap() = cb;
    Ok(())
}

pub(crate) unsafe fn get_logger_callback(cb: &mut cublasLogCallback) -> R {
    *cb = *LOG_CALLBACK.lock().unwrap();
    Ok(())
}

undeclared! {
    fn cublasSetEmulationSpecialValuesSupport(h: cublasHandle_t, v: c_int) {
        emu_set(h, 1, v as i64)
    }
    fn cublasGetEmulationSpecialValuesSupport(h: cublasHandle_t, v: *mut c_int) {
        emu_get(h, 1, v)
    }
    fn cublasSetFixedPointEmulationMantissaControl(h: cublasHandle_t, v: c_int) {
        emu_set(h, 2, v as i64)
    }
    fn cublasGetFixedPointEmulationMantissaControl(h: cublasHandle_t, v: *mut c_int) {
        emu_get(h, 2, v)
    }
    fn cublasSetFixedPointEmulationMaxMantissaBitCount(h: cublasHandle_t, v: c_int) {
        if v < 0 {
            return Err(cublasError_t::INVALID_VALUE);
        }
        emu_set(h, 3, v as i64)
    }
    fn cublasGetFixedPointEmulationMaxMantissaBitCount(h: cublasHandle_t, v: *mut c_int) {
        emu_get(h, 3, v)
    }
    fn cublasSetFixedPointEmulationMantissaBitOffset(h: cublasHandle_t, v: c_int) {
        emu_set(h, 4, v as i64)
    }
    fn cublasGetFixedPointEmulationMantissaBitOffset(h: cublasHandle_t, v: *mut c_int) {
        emu_get(h, 4, v)
    }
    fn cublasSetFixedPointEmulationMantissaBitCountPointer(h: cublasHandle_t, p: *mut c_int) {
        emu_set(h, 5, p as usize as i64)
    }
    fn cublasGetFixedPointEmulationMantissaBitCountPointer(h: cublasHandle_t, p: *mut *mut c_int) {
        check(h)?;
        if p.is_null() {
            return Err(cublasError_t::INVALID_VALUE);
        }
        *p = hd(h).emu[5] as usize as *mut c_int;
        Ok(())
    }
}

/// The reference BLAS error handler's message for parameter `info` of routine `name`
pub(crate) unsafe fn xerbla(name: *const c_char, info: c_int) {
    let n = if name.is_null() { "?".into() } else { std::ffi::CStr::from_ptr(name).to_string_lossy() };
    eprintln!(" ** On entry to {n} parameter number {info} had an illegal value");
}
