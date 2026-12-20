//! cuBLASLt on the AGX backend (ZLUDA_METAL_BACKEND=agx): the cublasLt* entry points of libcublasLt, exported from
//! this library (a `libcublasLt.so.12` link to libzluda_metal.so serves applications linked with cuBLASLt).
//!
//! cublasLtMatmul runs on cuBLAS's GEMM kernels (src/blas.rs: blas/gen_kernels.py's MLIR, GPU -> AIR -> AGX): D =
//! epilogue(alpha op(A) op(B) + beta C). Row-major layouts are the column-major transposes (a row-major D computes
//! D^T = op(B)^T op(A)^T), C is copied to D first when they differ, and the epilogue (bias, ReLU, GELU) is one more
//! kernel over D (blas/gen_kernels.py's lt_epilogue_*). Heuristics return one algorithm with no workspace.
//!
//! Implemented (README, cuBLASLt): handle, version; matmul descriptors (compute and scale type, pointer mode,
//! transposes, epilogues DEFAULT / RELU / BIAS / RELU_BIAS / GELU / GELU_BIAS with the bias pointer and batch
//! stride), matrix layouts (type, order COL / ROW, rows, columns, leading dimension, batch count and stride),
//! preferences, AlgoGetHeuristic, Matmul for f32, f64, and f16 / bf16 data with f32 accumulation (C / D in the data
//! type or f32). src/blaslt/more.rs: the *Init functions (descriptors in the caller's storage), GetProperty, the
//! heuristics cache and CPU mask settings, AlgoGetHeuristicForStream, the emulation descriptor.
#![allow(non_snake_case, non_camel_case_types, clippy::missing_safety_doc, clippy::too_many_arguments)]

use crate::agx::{self, Arg};
use crate::blas::{gemm_launch, i32v, launch};
use cuda_types::cublas::{cublasComputeType_t, cublasError_t, cublasOperation_t, cublasStatus_t};
use cuda_types::cublaslt::*;
use std::os::raw::{c_char, c_int, c_uint, c_void};

// Every entry point of cuda_types' cuBLASLt declarations is exported (as upstream ZLUDA's zluda_blaslt does); the
// ones listed below call `crate::blaslt::<name>` (cublaslt_normalize_fn), the rest return NOT_SUPPORTED (none at
// present: every declared function is implemented).
#[allow(unused_macros)]
macro_rules! unimplemented {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        $(
            #[cfg_attr(not(test), no_mangle)]
            #[allow(improper_ctypes_definitions, unused_variables)]
            pub unsafe extern $abi fn $fn_name ( $( $arg_id : $arg_type),* ) -> $ret_type {
                Err(cublasError_t::NOT_SUPPORTED)
            }
        )*
    };
}

macro_rules! implemented {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        $(
            #[cfg_attr(not(test), no_mangle)]
            #[allow(improper_ctypes_definitions)]
            pub unsafe extern $abi fn $fn_name ( $( $arg_id : $arg_type),* ) -> $ret_type {
                // the work already queued on the context's streams comes first (stream order); refused during a
                // capture
                if !crate::cuda::library_sync(stringify!($fn_name)) {
                    return Err(cublasError_t::NOT_SUPPORTED);
                }
                cuda_macros::cublaslt_normalize_fn!( crate::blaslt::$fn_name )(
                    $(zluda_common::FromCuda::<_, cublasError_t>::from_cuda(&$arg_id)?),*
                )
            }
        )*
    };
}

/// the version getters, the status strings and the CPU mask: the arguments as they come, no synchronization
macro_rules! implemented_unmapped {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        $(
            #[cfg_attr(not(test), no_mangle)]
            #[allow(improper_ctypes_definitions)]
            pub unsafe extern $abi fn $fn_name ( $( $arg_id : $arg_type),* ) -> $ret_type {
                cuda_macros::cublaslt_normalize_fn!( crate::blaslt::$fn_name ) ( $( $arg_id ),* )
            }
        )*
    };
}

cuda_macros::cublaslt_function_declarations!(
    unimplemented,
    implemented_unmapped
        <= [
            cublasLtDisableCpuInstructionsSetMask,
            cublasLtGetCudartVersion,
            cublasLtGetStatusName,
            cublasLtGetStatusString,
            cublasLtGetVersion,
        ],
    implemented
        <= [
            cublasLtCreate,
            cublasLtDestroy,
            cublasLtGetProperty,
            cublasLtHeuristicsCacheGetCapacity,
            cublasLtHeuristicsCacheSetCapacity,
            cublasLtLoggerForceDisable,
            cublasLtLoggerOpenFile,
            cublasLtLoggerSetCallback,
            cublasLtLoggerSetFile,
            cublasLtLoggerSetLevel,
            cublasLtLoggerSetMask,
            cublasLtMatmul,
            cublasLtMatmulAlgoCapGetAttribute,
            cublasLtMatmulAlgoCheck,
            cublasLtMatmulAlgoConfigGetAttribute,
            cublasLtMatmulAlgoConfigSetAttribute,
            cublasLtMatmulAlgoGetHeuristic,
            cublasLtMatmulAlgoGetIds,
            cublasLtMatmulAlgoInit,
            cublasLtMatmulDescCreate,
            cublasLtMatmulDescDestroy,
            cublasLtMatmulDescGetAttribute,
            cublasLtMatmulDescInit_internal,
            cublasLtMatmulDescSetAttribute,
            cublasLtMatmulPreferenceCreate,
            cublasLtMatmulPreferenceDestroy,
            cublasLtMatmulPreferenceGetAttribute,
            cublasLtMatmulPreferenceInit_internal,
            cublasLtMatmulPreferenceSetAttribute,
            cublasLtMatrixLayoutCreate,
            cublasLtMatrixLayoutDestroy,
            cublasLtMatrixLayoutGetAttribute,
            cublasLtMatrixLayoutInit_internal,
            cublasLtMatrixLayoutSetAttribute,
            cublasLtMatrixTransform,
            cublasLtMatrixTransformDescCreate,
            cublasLtMatrixTransformDescDestroy,
            cublasLtMatrixTransformDescGetAttribute,
            cublasLtMatrixTransformDescInit_internal,
            cublasLtMatrixTransformDescSetAttribute,
        ]
);

/// Entry points cuda_types does not declare (the *ForStream variants, the *Init functions without a size, the
/// grouped layouts, the emulation descriptor), exported as the declared ones
macro_rules! undeclared {
    ($(fn $name:ident($($a:ident: $t:ty),*) $body:block)*) => {$(
        #[no_mangle]
        pub unsafe extern "system" fn $name($($a: $t),*) -> cublasStatus_t {
            if !crate::cuda::library_sync(stringify!($name)) {
                return Err(cublasError_t::NOT_SUPPORTED);
            }
            $body
        }
    )*};
}

/// The cuBLASLt release this library stands in for (libcublasLt.so.12): cublasLtGetVersion and cublasLtGetProperty
const VERSION: (c_int, c_int, c_int) = (12, 4, 0);
/// The CUDA runtime version cublasLtGetCudartVersion reports
const CUDART_VERSION: usize = 12040;

const R_32F: cudaDataType = cudaDataType::CUDA_R_32F;
const R_64F: cudaDataType = cudaDataType::CUDA_R_64F;
const R_16F: cudaDataType = cudaDataType::CUDA_R_16F;
const R_16BF: cudaDataType = cudaDataType::CUDA_R_16BF;
const R_8I: cudaDataType = cudaDataType::CUDA_R_8I;
const R_32I: cudaDataType = cudaDataType::CUDA_R_32I;

const ORDER_COL: cublasLtOrder_t = cublasLtOrder_t::CUBLASLT_ORDER_COL;
const ORDER_ROW: cublasLtOrder_t = cublasLtOrder_t::CUBLASLT_ORDER_ROW;

const EPI_DEFAULT: cublasLtEpilogue_t = cublasLtEpilogue_t::CUBLASLT_EPILOGUE_DEFAULT;
const EPI_RELU: cublasLtEpilogue_t = cublasLtEpilogue_t::CUBLASLT_EPILOGUE_RELU;
const EPI_BIAS: cublasLtEpilogue_t = cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS;
const EPI_RELU_BIAS: cublasLtEpilogue_t = cublasLtEpilogue_t::CUBLASLT_EPILOGUE_RELU_BIAS;
const EPI_GELU: cublasLtEpilogue_t = cublasLtEpilogue_t::CUBLASLT_EPILOGUE_GELU;
const EPI_GELU_BIAS: cublasLtEpilogue_t = cublasLtEpilogue_t::CUBLASLT_EPILOGUE_GELU_BIAS;

const OP_N: cublasOperation_t = cublasOperation_t::CUBLAS_OP_N;
const OP_T: cublasOperation_t = cublasOperation_t::CUBLAS_OP_T;

const POINTER_MODE_HOST: cublasLtPointerMode_t = cublasLtPointerMode_t::CUBLASLT_POINTER_MODE_HOST;
const POINTER_MODE_DEVICE: cublasLtPointerMode_t = cublasLtPointerMode_t::CUBLASLT_POINTER_MODE_DEVICE;

type R = cublasStatus_t;

// cuBLAS's helpers (src/blas.rs) report its integer status codes

fn blas_error(e: crate::blas::cublasStatus_t) -> cublasError_t {
    cublasError_t(std::num::NonZeroU32::new(e as u32).unwrap_or(cublasError_t::INTERNAL_ERROR.0))
}

fn blas(r: crate::blas::R) -> R {
    r.map_err(blas_error)
}

/// The status as cuBLAS's integer code
fn status_code(st: cublasStatus_t) -> crate::blas::cublasStatus_t {
    match st {
        Ok(()) => 0,
        Err(e) => e.0.get() as crate::blas::cublasStatus_t,
    }
}

fn fail(msg: impl std::fmt::Display, st: cublasError_t) -> cublasError_t {
    crate::blas::fail(msg, status_code(Err(st)));
    st
}

// ================================================================================================= descriptors

// zluda_metal's own data behind cuda_types' opaque handle and descriptor types

pub struct Handle;

#[derive(Clone)]
pub struct MatmulDesc {
    compute: cublasComputeType_t,
    scale: cudaDataType,
    pointer_mode: cublasLtPointerMode_t,
    ta: cublasOperation_t,
    tb: cublasOperation_t,
    epilogue: cublasLtEpilogue_t,
    bias: u64,
    bias_stride: i64,
}

#[derive(Clone, Copy)]
pub struct Layout {
    ty: cudaDataType,
    order: cublasLtOrder_t,
    rows: u64,
    cols: u64,
    ld: i64,
    batch: i32,
    stride: i64,
}

/// Fits cublasLtMatmulPreferenceOpaque_t (64 bytes), which cublasLtMatmulPreferenceInit fills in place
#[derive(Default)]
pub struct Preference {
    /// every attribute as set (cublasLtMatmulPreferenceGetAttribute reads them back), in pref_slot's slots:
    /// the 4-byte ones and the 8-byte ones
    narrow: [i32; 7],
    wide: [i64; 2],
}

/// cublasLtMatrixTransformDesc: the scale type, pointer mode and the operations on A and B
pub struct TransformDesc {
    scale: cudaDataType,
    pointer_mode: cublasLtPointerMode_t,
    ta: cublasOperation_t,
    tb: cublasOperation_t,
}

/// The data a cuda_types opaque handle or descriptor type points to
trait Opaque {
    type Data;
}

macro_rules! opaque {
    ($($t:ty => $d:ty,)*) => {$(
        impl Opaque for $t {
            type Data = $d;
        }
    )*};
}

opaque! {
    cublasLtContext => Handle,
    cublasLtMatmulDescOpaque_t => MatmulDesc,
    cublasLtMatrixLayoutOpaque_t => Layout,
    cublasLtMatmulPreferenceOpaque_t => Preference,
    cublasLtMatrixTransformDescOpaque_t => TransformDesc,
}

/// The descriptor behind p (INVALID_VALUE for null)
unsafe fn d<'a, T: Opaque>(p: *mut T) -> Result<&'a T::Data, cublasError_t> {
    (p as *const T::Data).as_ref().ok_or(cublasError_t::INVALID_VALUE)
}

/// The descriptor behind p, to change (INVALID_VALUE for null)
unsafe fn d_mut<'a, T: Opaque>(p: *mut T) -> Result<&'a mut T::Data, cublasError_t> {
    (p as *mut T::Data).as_mut().ok_or(cublasError_t::INVALID_VALUE)
}

/// A new descriptor
fn wrap<T: Opaque>(data: T::Data) -> *mut T {
    Box::into_raw(Box::new(data)).cast()
}

/// Frees a descriptor (null: nothing)
unsafe fn free<T: Opaque>(p: *mut T) {
    if !p.is_null() {
        drop(Box::from_raw(p as *mut T::Data));
    }
}

fn new_matmul_desc(compute: cublasComputeType_t, scale: cudaDataType) -> MatmulDesc {
    MatmulDesc { compute, scale, pointer_mode: POINTER_MODE_HOST, ta: OP_N, tb: OP_N, epilogue: EPI_DEFAULT, bias: 0,
                 bias_stride: 0 }
}

fn new_layout(ty: cudaDataType, rows: u64, cols: u64, ld: i64) -> Result<Layout, cublasError_t> {
    type_name(ty).ok_or(cublasError_t::NOT_SUPPORTED)?;
    Ok(Layout { ty, order: ORDER_COL, rows, cols, ld, batch: 1, stride: 0 })
}

fn new_transform_desc(scale: cudaDataType) -> TransformDesc {
    TransformDesc { scale, pointer_mode: POINTER_MODE_HOST, ta: OP_N, tb: OP_N }
}

/// Reads an attribute value of up to 8 bytes (integers of their size, little-endian)
unsafe fn read_attr(buf: *const c_void, size: usize) -> Result<i64, cublasError_t> {
    if buf.is_null() {
        return Err(cublasError_t::INVALID_VALUE);
    }
    Ok(match size {
        1 => *(buf as *const i8) as i64,
        2 => *(buf as *const i16) as i64,
        4 => std::ptr::read_unaligned(buf as *const i32) as i64,
        8 => std::ptr::read_unaligned(buf as *const i64),
        _ => return Err(cublasError_t::INVALID_VALUE),
    })
}

unsafe fn write_attr(buf: *mut c_void, size: usize, written: *mut usize, v: i64, width: usize) -> R {
    if !written.is_null() {
        *written = width;
    }
    if size == 0 && buf.is_null() {
        return Ok(());
    }
    if buf.is_null() || size < width {
        return Err(cublasError_t::INVALID_VALUE);
    }
    match width {
        4 => std::ptr::write_unaligned(buf as *mut i32, v as i32),
        _ => std::ptr::write_unaligned(buf as *mut i64, v),
    }
    Ok(())
}

fn flip(op: cublasOperation_t) -> cublasOperation_t {
    if op == OP_N {
        OP_T
    } else {
        OP_N
    }
}

/// The operation on the stored (column-major) matrix: a row-major matrix is stored as its transpose
fn stored_op(op: cublasOperation_t, order: cublasLtOrder_t) -> cublasOperation_t {
    if order == ORDER_ROW {
        flip(op)
    } else {
        op
    }
}

fn type_name(t: cudaDataType) -> Option<&'static str> {
    match t {
        R_32F => Some("f32"),
        R_64F => Some("f64"),
        R_16F => Some("f16"),
        R_16BF => Some("bf16"),
        R_8I => Some("i8"),
        R_32I => Some("i32"),
        _ => None,
    }
}

fn elem_size(t: cudaDataType) -> u64 {
    match t {
        R_64F => 8,
        R_32F | R_32I => 4,
        R_8I => 1,
        _ => 2,
    }
}

unsafe fn half_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            return f32::from_bits(s) + (if s != 0 { -1.0 } else { 1.0 }) * (m as f32) * 2f32.powi(-24);
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | (((e - 15 + 127) as u32) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// alpha / beta as the GEMM kernels take them: f64 for f64 data, i32 for the int8 GEMM (scale type R_32I only),
/// else f32
unsafe fn scale_bytes(desc: &MatmulDesc, p: *const c_void, f64_gemm: bool, int_gemm: bool)
                      -> Result<Vec<u8>, cublasError_t> {
    if p.is_null() {
        return Err(cublasError_t::INVALID_VALUE);
    }
    let size = elem_size(desc.scale) as usize;
    let mut raw = vec![0u8; size];
    if desc.pointer_mode == POINTER_MODE_DEVICE {
        let (hp, n) = agx::host_pointer(p as u64).ok_or(cublasError_t::INVALID_VALUE)?;
        if (n as usize) < size {
            return Err(cublasError_t::INVALID_VALUE);
        }
        std::ptr::copy_nonoverlapping(hp, raw.as_mut_ptr(), size);
    } else {
        std::ptr::copy_nonoverlapping(p as *const u8, raw.as_mut_ptr(), size);
    }
    if int_gemm {
        return if desc.scale == R_32I { Ok(raw) } else { Err(cublasError_t::NOT_SUPPORTED) };
    }
    let v: f64 = match desc.scale {
        R_64F => f64::from_le_bytes(raw[..8].try_into().unwrap()),
        R_32F => f32::from_le_bytes(raw[..4].try_into().unwrap()) as f64,
        R_16F => half_to_f32(u16::from_le_bytes([raw[0], raw[1]])) as f64,
        R_16BF => f32::from_bits((u16::from_le_bytes([raw[0], raw[1]]) as u32) << 16) as f64,
        _ => return Err(cublasError_t::NOT_SUPPORTED),
    };
    Ok(if f64_gemm { v.to_le_bytes().to_vec() } else { (v as f32).to_le_bytes().to_vec() })
}

fn batch_stride(l: &Layout) -> i64 {
    if l.batch <= 1 {
        0
    } else {
        l.stride
    }
}

/// The epilogue kernel over D's stored m x n matrices (or the copy src -> D, mode 0)
unsafe fn epilogue(t: &str, m: i64, n: i64, batch: i32, src: (u64, i64, i64, i64), dst: (u64, i64, i64, i64),
                   mode: i32, bias: u64, baxis: i32, bstride: i64) -> R {
    let total = m * n * batch as i64;
    if total == 0 {
        return Ok(());
    }
    if total > i32::MAX as i64 {
        return Err(fail("cublasLt: matrices beyond 2^31 elements are not supported", cublasError_t::NOT_SUPPORTED));
    }
    let grid = (total as u64).div_ceil(256).clamp(1, 1 << 16) as u32;
    let bias = if bias == 0 { dst.0 } else { bias };
    blas(launch(&format!("lt_epilogue_{t}"), [grid, 1, 1], [256, 1, 1], &[
        i32v(total as i32), i32v(m as i32), i32v(n as i32), Arg::Addr(src.0), i32v(src.1 as i32), i32v(src.2 as i32),
        i32v(src.3 as i32), Arg::Addr(dst.0), i32v(dst.1 as i32), i32v(dst.2 as i32), i32v(dst.3 as i32), i32v(mode),
        Arg::Addr(bias), i32v(baxis), i32v(bstride as i32),
    ]))
}

/// The GEMM kernel of the data types of A, B, C and D (None: not supported)
fn gemm_name(a: cudaDataType, b: cudaDataType, c: cudaDataType, d: cudaDataType) -> Option<&'static str> {
    Some(match (a, b, c, d) {
        (R_32F, R_32F, R_32F, R_32F) => "sgemm",
        (R_64F, R_64F, R_64F, R_64F) => "dgemm",
        (R_16F, R_16F, R_16F, R_16F) => "gemm_f16_f16",
        (R_16F, R_16F, R_32F, R_32F) => "gemm_f16_f32",
        (R_16BF, R_16BF, R_16BF, R_16BF) => "gemm_bf16_bf16",
        (R_16BF, R_16BF, R_32F, R_32F) => "gemm_bf16_f32",
        // int8 operands, int32 C / D and arithmetic (CUBLAS_COMPUTE_32I; torch._int_mm's matmul)
        (R_8I, R_8I, R_32I, R_32I) => "gemm_i8_i32",
        // int8 operands, f32 C / D (CUBLAS_COMPUTE_32F, f32 scale; any epilogue)
        (R_8I, R_8I, R_32F, R_32F) => "gemm_i8_f32",
        _ => return None,
    })
}

/// (m, n, k, batch) of D = op(A) op(B) + C, if D's and C's shapes and the batch counts agree with op(A) op(B)
fn shape(desc: &MatmulDesc, al: &Layout, bl: &Layout, cl: &Layout, dl: &Layout)
         -> Result<(i64, i64, i64, i32), cublasError_t> {
    if cl.order != dl.order || cl.rows != dl.rows || cl.cols != dl.cols {
        return Err(cublasError_t::INVALID_VALUE);
    }
    let (m, n) = (dl.rows as i64, dl.cols as i64);
    let k = if desc.ta == OP_N { al.cols as i64 } else { al.rows as i64 };
    let a_ok = if desc.ta == OP_N { al.rows as i64 == m } else { al.cols as i64 == m };
    let b_ok = if desc.tb == OP_N { bl.rows as i64 == k && bl.cols as i64 == n } else { bl.cols as i64 == k && bl.rows as i64 == n };
    if !a_ok || !b_ok {
        return Err(cublasError_t::INVALID_VALUE);
    }
    let batch = dl.batch.max(1);
    if [al, bl, cl].iter().any(|l| l.batch > 1 && l.batch != batch) {
        return Err(cublasError_t::INVALID_VALUE);
    }
    Ok((m, n, k, batch))
}

/// What cublasLtMatmul would refuse before running: the data types, D's and C's shapes against op(A) op(B), the
/// batch counts, the orders and the epilogue (none on int32 results)
fn check(desc: &MatmulDesc, al: &Layout, bl: &Layout, cl: &Layout, dl: &Layout) -> R {
    let name = gemm_name(al.ty, bl.ty, cl.ty, dl.ty).ok_or(cublasError_t::NOT_SUPPORTED)?;
    shape(desc, al, bl, cl, dl)?;
    if [al, bl, cl, dl].iter().any(|l| l.order != ORDER_COL && l.order != ORDER_ROW) {
        return Err(cublasError_t::NOT_SUPPORTED);
    }
    match desc.epilogue {
        EPI_DEFAULT => Ok(()),
        EPI_RELU | EPI_BIAS | EPI_RELU_BIAS | EPI_GELU | EPI_GELU_BIAS if name != "gemm_i8_i32" => Ok(()),
        _ => Err(cublasError_t::NOT_SUPPORTED),
    }
}

// The one algorithm (id 0): cublasLtMatmulAlgo_t's 8 words hold the configuration attributes set on it (word k:
// attribute k; the inner and cluster shape ids share word 7), which Matmul does not use

unsafe fn run_matmul(desc: &MatmulDesc, alpha: *const c_void, a: u64, al: &Layout, b: u64, bl: &Layout,
                     beta: *const c_void, c: u64, cl: &Layout, d: u64, dl: &Layout) -> R {
    if !crate::backend::use_agx() {
        return Err(fail("cuBLASLt needs ZLUDA_METAL_BACKEND=agx", cublasError_t::NOT_SUPPORTED));
    }
    let name = gemm_name(al.ty, bl.ty, cl.ty, dl.ty).ok_or_else(|| {
        fail(format!("cublasLtMatmul: data types A {} B {} C {} D {} are not supported", al.ty.0, bl.ty.0, cl.ty.0,
                     dl.ty.0),
             cublasError_t::NOT_SUPPORTED)
    })?;
    let int_gemm = name == "gemm_i8_i32";
    let dt = type_name(dl.ty).ok_or(cublasError_t::NOT_SUPPORTED)?;
    let (m, n, k, batch) = shape(desc, al, bl, cl, dl)?;
    let (mode, has_bias) = match desc.epilogue {
        EPI_DEFAULT => (0, false),
        EPI_RELU => (1, false),
        EPI_BIAS => (2, true),
        EPI_RELU_BIAS => (3, true),
        EPI_GELU => (4, false),
        EPI_GELU_BIAS => (6, true),
        e => {
            return Err(fail(format!("cublasLtMatmul: epilogue {} is not supported", e.0), cublasError_t::NOT_SUPPORTED))
        }
    };
    if has_bias && desc.bias == 0 {
        return Err(cublasError_t::INVALID_VALUE);
    }
    if int_gemm && mode != 0 {
        return Err(fail("cublasLtMatmul: epilogues on int32 results are not supported", cublasError_t::NOT_SUPPORTED));
    }
    let f64g = name == "dgemm";
    let (alb, beb) = (scale_bytes(desc, alpha, f64g, int_gemm)?, scale_bytes(desc, beta, f64g, int_gemm)?);
    let beta_zero = beb.iter().all(|&x| x == 0)
        || (!f64g && !int_gemm && f32::from_le_bytes(beb[..4].try_into().unwrap()) == 0.0);
    // D's stored (column-major) shape, and the operands of the column-major GEMM
    let row = dl.order == ORDER_ROW;
    let (gm, gn) = if row { (n, m) } else { (m, n) };
    let (p0, l0, op0, p1, l1, op1) = if row {
        (b, bl, stored_op(flip(desc.tb), bl.order), a, al, stored_op(flip(desc.ta), al.order))
    } else {
        (a, al, stored_op(desc.ta, al.order), b, bl, stored_op(desc.tb, bl.order))
    };
    if [l0.order, l1.order, dl.order].iter().any(|o| *o != ORDER_COL && *o != ORDER_ROW) {
        return Err(fail("cublasLtMatmul: only the COL and ROW orders are supported", cublasError_t::NOT_SUPPORTED));
    }
    let big = |v: i64| v > i32::MAX as i64;
    if [gm, gn, k, l0.ld, l1.ld, dl.ld, cl.ld].iter().any(|v| big(*v)) {
        return Err(fail("cublasLt: dimensions beyond 2^31 are not supported", cublasError_t::NOT_SUPPORTED));
    }
    // C -> D when beta reads it from another matrix
    if !beta_zero && c != d {
        if int_gemm {
            // (the epilogue kernel computes in floats: int32 columns copied as bytes, in memory the CPU shares)
            let es = elem_size(dl.ty);
            for bi in 0..batch as i64 {
                for j in 0..gn {
                    let at = |p: u64, l: &Layout| p + ((bi * batch_stride(l) + j * l.ld) as u64) * es;
                    let (sp, _) = agx::host_pointer(at(c, cl)).ok_or(cublasError_t::INVALID_VALUE)?;
                    let (dp, _) = agx::host_pointer(at(d, dl)).ok_or(cublasError_t::INVALID_VALUE)?;
                    std::ptr::copy(sp, dp, gm as usize * es as usize);
                }
            }
        } else {
            epilogue(dt, gm, gn, batch, (c, 1, cl.ld, batch_stride(cl)), (d, 1, dl.ld, batch_stride(dl)), 0, 0, 0, 0)?;
        }
    }
    if k == 0 {
        // alpha op(A) op(B) is empty: D = beta C (with beta 1 the copy above; other betas are not supported)
        let one = if int_gemm { 1i32.to_le_bytes().to_vec() } else if f64g { 1f64.to_le_bytes().to_vec() } else { 1f32.to_le_bytes().to_vec() };
        if !beta_zero && beb != one {
            return Err(fail("cublasLtMatmul: k = 0 with beta other than 0 and 1", cublasError_t::NOT_SUPPORTED));
        }
        if beta_zero {
            let z = vec![0u8; (gm * gn) as usize * elem_size(dl.ty) as usize];
            for bi in 0..batch as i64 {
                for j in 0..gn {
                    let (hp, _) = agx::host_pointer(d + ((bi * batch_stride(dl) + j * dl.ld) as u64) * elem_size(dl.ty))
                        .ok_or(cublasError_t::INVALID_VALUE)?;
                    std::ptr::copy_nonoverlapping(z.as_ptr(), hp, gm as usize * elem_size(dl.ty) as usize);
                }
            }
        }
    } else {
        blas(gemm_launch(name, op0.0 as c_int, op1.0 as c_int, gm as c_int, gn as c_int, k as c_int, alb, p0,
                         l0.ld as c_int, batch_stride(l0), p1, l1.ld as c_int, batch_stride(l1), beb, d,
                         dl.ld as c_int, batch_stride(dl), batch))?;
    }
    if mode != 0 {
        // the bias is per row of D: a column index of the stored transpose of a row-major D
        epilogue(dt, gm, gn, batch, (d, 1, dl.ld, batch_stride(dl)), (d, 1, dl.ld, batch_stride(dl)), mode, desc.bias,
                 row as i32, desc.bias_stride)?;
    }
    Ok(())
}

/// The word, bit offset and size of a configuration attribute in cublasLtMatmulAlgo_t: ID (int32), TILE_ID,
/// SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID (uint32; attributes 0 to 6, word k),
/// INNER_SHAPE_ID and CLUSTER_SHAPE_ID (uint16, word 7)
fn config_slot(attr: cublasLtMatmulAlgoConfigAttributes_t) -> Result<(usize, u32, usize), cublasError_t> {
    use cublasLtMatmulAlgoConfigAttributes_t as C;
    Ok(match attr {
        C::CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID => (7, 0, 2),
        C::CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID => (7, 16, 2),
        C(k) if k <= C::CUBLASLT_ALGO_CONFIG_STAGES_ID.0 => (k as usize, 0, 4),
        _ => return Err(cublasError_t::INVALID_VALUE),
    })
}

/// An attribute value of `sz` bytes into buf (with buf null and size 0: only its size into written)
unsafe fn attr_out(v: u64, sz: usize, buf: *mut c_void, size: usize, written: *mut usize) -> R {
    if !written.is_null() {
        *written = sz;
    }
    if buf.is_null() && size == 0 {
        return if written.is_null() { Err(cublasError_t::INVALID_VALUE) } else { Ok(()) };
    }
    if buf.is_null() || size < sz {
        return Err(cublasError_t::INVALID_VALUE);
    }
    std::ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), buf as *mut u8, sz);
    Ok(())
}

unsafe fn algo_check(h: cublasLtHandle_t, desc: cublasLtMatmulDesc_t, a: cublasLtMatrixLayout_t,
                     b: cublasLtMatrixLayout_t, c: cublasLtMatrixLayout_t, d_: cublasLtMatrixLayout_t,
                     algo: *const cublasLtMatmulAlgo_t, result: *mut cublasLtMatmulHeuristicResult_t) -> R {
    if h.is_null() {
        return Err(cublasError_t::NOT_INITIALIZED);
    }
    if desc.is_null() || a.is_null() || b.is_null() || c.is_null() || d_.is_null() || algo.is_null()
        || result.is_null() || (*algo).data[0] as u32 != 0
    {
        return Err(cublasError_t::INVALID_VALUE);
    }
    check(d(desc)?, d(a)?, d(b)?, d(c)?, d(d_)?)?;
    *result = cublasLtMatmulHeuristicResult_t { algo: *algo, workspaceSize: 0, state: Ok(()), wavesCount: 1.0,
                                                reserved: [0; 4] };
    Ok(())
}

/// A scale factor (of the transform's scale type) in its pointer mode, as f64
unsafe fn transform_scalar(d: &TransformDesc, p: *const c_void) -> Result<f64, cublasError_t> {
    if p.is_null() {
        return Err(cublasError_t::INVALID_VALUE);
    }
    let size = elem_size(d.scale) as usize;
    let mut raw = [0u8; 8];
    if d.pointer_mode == POINTER_MODE_DEVICE {
        let (hp, n) = agx::host_pointer(p as u64).ok_or(cublasError_t::INVALID_VALUE)?;
        if (n as usize) < size {
            return Err(cublasError_t::INVALID_VALUE);
        }
        std::ptr::copy_nonoverlapping(hp, raw.as_mut_ptr(), size);
    } else {
        std::ptr::copy_nonoverlapping(p as *const u8, raw.as_mut_ptr(), size);
    }
    Ok(match d.scale {
        R_64F => f64::from_le_bytes(raw),
        R_32F => f32::from_le_bytes(raw[..4].try_into().unwrap()) as f64,
        _ => return Err(cublasError_t::NOT_SUPPORTED),
    })
}

/// (row stride, column stride) of op(X)(i, j) in X's layout
fn layout_strides(l: &Layout, op: cublasOperation_t) -> (i64, i64) {
    let (rs, cs) = if l.order == ORDER_ROW { (l.ld, 1) } else { (1, l.ld) };
    if op == OP_N {
        (rs, cs)
    } else {
        (cs, rs)
    }
}

/// C = alpha op(A) + beta op(B) for f32 / f64 matrices of any of the COL / ROW orders (an order conversion when
/// B is absent), batched as the layouts' strides say: cuBLAS's geam kernel, a launch per batch
unsafe fn transform(d: &TransformDesc, alpha: *const c_void, a: u64, al: &Layout, beta: *const c_void, b: u64,
                    bl: Option<&Layout>, c: u64, cl: &Layout) -> R {
    if !crate::backend::use_agx() {
        return Err(fail("cuBLASLt needs ZLUDA_METAL_BACKEND=agx", cublasError_t::NOT_SUPPORTED));
    }
    let (m, n) = (cl.rows as i64, cl.cols as i64);
    let shape_ok = |l: &Layout, op: cublasOperation_t| if op == OP_N { l.rows as i64 == m && l.cols as i64 == n } else { l.cols as i64 == m && l.rows as i64 == n };
    // (N, T and C)
    if ![d.ta, d.tb].iter().all(|o| o.0 <= 2) || !shape_ok(al, d.ta) || bl.is_some_and(|l| !shape_ok(l, d.tb)) {
        return Err(cublasError_t::INVALID_VALUE);
    }
    let ls: Vec<&Layout> = [Some(al), bl, Some(cl)].into_iter().flatten().collect();
    if ls.iter().any(|l| l.order != ORDER_COL && l.order != ORDER_ROW) {
        return Err(fail("cublasLtMatrixTransform: only the COL and ROW orders are supported",
                        cublasError_t::NOT_SUPPORTED));
    }
    if ls.iter().any(|l| l.ty != cl.ty) || !matches!((cl.ty, d.scale), (R_32F, R_32F) | (R_64F, R_64F)) {
        return Err(fail(format!("cublasLtMatrixTransform: data type {} with scale type {}", cl.ty.0, d.scale.0),
                        cublasError_t::NOT_SUPPORTED));
    }
    let batch = cl.batch.max(1);
    if ls.iter().any(|l| l.batch > 1 && l.batch != batch) {
        return Err(cublasError_t::INVALID_VALUE);
    }
    let al_v = transform_scalar(d, alpha)?;
    let be_v = if bl.is_some() { transform_scalar(d, beta)? } else { 0.0 };
    if m == 0 || n == 0 {
        return Ok(());
    }
    let (ars, acs) = layout_strides(al, d.ta);
    let (brs, bcs) = bl.map_or((0, 0), |l| layout_strides(l, d.tb));
    let (crs, ccs) = layout_strides(cl, OP_N);
    let big = |v: i64| v > i32::MAX as i64;
    if [m, n, ars, acs, brs, bcs, crs, ccs].iter().any(|v| big(*v)) {
        return Err(fail("cuBLASLt: dimensions beyond 2^31 are not supported", cublasError_t::NOT_SUPPORTED));
    }
    // (B not read where beta is 0: A's address stands in for an absent B)
    let (b, bl) = match bl {
        Some(l) if b != 0 => (b, l),
        _ => (a, al),
    };
    let es = elem_size(cl.ty);
    for q in 0..batch as i64 {
        let at = |p: u64, l: &Layout| p + (q * batch_stride(l) * es as i64) as u64;
        let (pa, pb, pc) = (at(a, al), at(b, bl), at(c, cl));
        let (m, n) = (m as i32, n as i32);
        let (ars, acs, brs, bcs, crs, ccs) = (ars as i32, acs as i32, brs as i32, bcs as i32, crs as i32, ccs as i32);
        if cl.ty == R_64F {
            blas(crate::blas::geam_launch::<f64>(m, n, 0, al_v, pa, 0, ars, acs, 0, 0, be_v, pb, 0, brs, bcs, pc, 0,
                                                 crs, ccs))?;
        } else {
            blas(crate::blas::geam_launch::<f32>(m, n, 0, al_v as f32, pa, 0, ars, acs, 0, 0, be_v as f32, pb, 0,
                                                 brs, bcs, pc, 0, crs, ccs))?;
        }
    }
    Ok(())
}

/// cublasLtMatmulAlgoGetHeuristic(ForStream): one algorithm for what Matmul runs, none (NOT_SUPPORTED) for what
/// it refuses
unsafe fn heuristic(h: cublasLtHandle_t, desc: cublasLtMatmulDesc_t, l: [cublasLtMatrixLayout_t; 4],
                    requested: c_int, results: *mut cublasLtMatmulHeuristicResult_t, count: *mut c_int) -> R {
    if h.is_null() {
        return Err(cublasError_t::NOT_INITIALIZED);
    }
    if desc.is_null() || l.iter().any(|p| p.is_null()) || requested < 1 || results.is_null() || count.is_null() {
        return Err(cublasError_t::INVALID_VALUE);
    }
    if let Err(e) = check(d(desc)?, d(l[0])?, d(l[1])?, d(l[2])?, d(l[3])?) {
        *count = 0;
        return Err(e);
    }
    *results = cublasLtMatmulHeuristicResult_t { algo: cublasLtMatmulAlgo_t { data: [0; 8] }, workspaceSize: 0,
                                                 state: Ok(()), wavesCount: 1.0, reserved: [0; 4] };
    *count = 1;
    Ok(())
}

/// A matmul preference attribute's slot (the cuBLASLt documentation's types): search mode, reduction scheme mask,
/// the four minimum alignments (uint32) and the maximum waves count (float, kept as its bits) are 4-byte, the
/// maximum workspace and the implementation mask (uint64) 8-byte
fn pref_slot(attr: cublasLtMatmulPreferenceAttributes_t) -> Result<PrefSlot, cublasError_t> {
    use cublasLtMatmulPreferenceAttributes_t as P;
    Ok(match attr {
        P::CUBLASLT_MATMUL_PREF_SEARCH_MODE => PrefSlot::Narrow(0),
        P::CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK => PrefSlot::Narrow(1),
        P::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES => PrefSlot::Narrow(2),
        P::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES => PrefSlot::Narrow(3),
        P::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES => PrefSlot::Narrow(4),
        P::CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES => PrefSlot::Narrow(5),
        P::CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT => PrefSlot::Narrow(6),
        P::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES => PrefSlot::Wide(0),
        P::CUBLASLT_MATMUL_PREF_IMPL_MASK => PrefSlot::Wide(1),
        _ => return Err(cublasError_t::INVALID_VALUE),
    })
}

#[derive(Clone, Copy)]
enum PrefSlot {
    Narrow(usize),
    Wide(usize),
}

impl Preference {
    /// (value, width in bytes)
    fn get(&self, s: PrefSlot) -> (i64, usize) {
        match s {
            PrefSlot::Narrow(i) => (self.narrow[i] as i64, 4),
            PrefSlot::Wide(i) => (self.wide[i], 8),
        }
    }
    fn set(&mut self, s: PrefSlot, v: i64) {
        match s {
            PrefSlot::Narrow(i) => self.narrow[i] = v as i32,
            PrefSlot::Wide(i) => self.wide[i] = v,
        }
    }
}

// ================================================================================================= entry points

pub(crate) unsafe fn create(h: &mut cublasLtHandle_t) -> R {
    if !crate::backend::use_agx() {
        return Err(fail("cuBLASLt needs ZLUDA_METAL_BACKEND=agx", cublasError_t::NOT_SUPPORTED));
    }
    crate::blas::library().map_err(blas_error)?;
    *h = wrap(Handle);
    Ok(())
}

pub(crate) unsafe fn destroy(h: cublasLtHandle_t) -> R {
    if h.is_null() {
        return Err(cublasError_t::NOT_INITIALIZED);
    }
    free(h);
    Ok(())
}

pub(crate) unsafe fn get_version() -> usize {
    (VERSION.0 * 10000 + VERSION.1 * 100 + VERSION.2) as usize
}

pub(crate) unsafe fn get_cudart_version() -> usize {
    CUDART_VERSION
}

pub(crate) unsafe fn get_status_name(st: cublasStatus_t) -> *const c_char {
    crate::blas::cublasGetStatusName(status_code(st))
}

pub(crate) unsafe fn get_status_string(st: cublasStatus_t) -> *const c_char {
    crate::blas::cublasGetStatusString(status_code(st))
}

pub(crate) unsafe fn matmul_desc_create(d: &mut cublasLtMatmulDesc_t, compute: cublasComputeType_t,
                                        scale: cudaDataType) -> R {
    *d = wrap(new_matmul_desc(compute, scale));
    Ok(())
}

pub(crate) unsafe fn matmul_desc_destroy(d: cublasLtMatmulDesc_t) -> R {
    free(d);
    Ok(())
}

pub(crate) unsafe fn matmul_desc_set_attribute(desc: cublasLtMatmulDesc_t, attr: cublasLtMatmulDescAttributes_t,
                                               buf: *const c_void, size: usize) -> R {
    use cublasLtMatmulDescAttributes_t as A;
    let desc = d_mut(desc)?;
    let v = read_attr(buf, size)?;
    match attr {
        A::CUBLASLT_MATMUL_DESC_COMPUTE_TYPE => desc.compute = cublasComputeType_t(v as u32),
        A::CUBLASLT_MATMUL_DESC_SCALE_TYPE => desc.scale = cudaDataType(v as u32),
        A::CUBLASLT_MATMUL_DESC_POINTER_MODE => desc.pointer_mode = cublasLtPointerMode_t(v as u32),
        A::CUBLASLT_MATMUL_DESC_TRANSA => desc.ta = cublasOperation_t(v as u32),
        A::CUBLASLT_MATMUL_DESC_TRANSB => desc.tb = cublasOperation_t(v as u32),
        A::CUBLASLT_MATMUL_DESC_TRANSC => {
            if v != OP_N.0 as i64 {
                return Err(cublasError_t::NOT_SUPPORTED);
            }
        }
        A::CUBLASLT_MATMUL_DESC_EPILOGUE => desc.epilogue = cublasLtEpilogue_t(v as u32),
        A::CUBLASLT_MATMUL_DESC_BIAS_POINTER => desc.bias = v as u64,
        A::CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE => desc.bias_stride = v,
        // other attributes (fill mode, scale pointers of fp8, ...): accepted, without effect
        _ => {}
    }
    Ok(())
}

pub(crate) unsafe fn matmul_desc_get_attribute(desc: cublasLtMatmulDesc_t, attr: cublasLtMatmulDescAttributes_t,
                                               buf: *mut c_void, size: usize, written: *mut usize) -> R {
    use cublasLtMatmulDescAttributes_t as A;
    let desc = d(desc)?;
    let (v, w) = match attr {
        A::CUBLASLT_MATMUL_DESC_COMPUTE_TYPE => (desc.compute.0 as i64, 4),
        A::CUBLASLT_MATMUL_DESC_SCALE_TYPE => (desc.scale.0 as i64, 4),
        A::CUBLASLT_MATMUL_DESC_POINTER_MODE => (desc.pointer_mode.0 as i64, 4),
        A::CUBLASLT_MATMUL_DESC_TRANSA => (desc.ta.0 as i64, 4),
        A::CUBLASLT_MATMUL_DESC_TRANSB => (desc.tb.0 as i64, 4),
        A::CUBLASLT_MATMUL_DESC_TRANSC => (OP_N.0 as i64, 4),
        A::CUBLASLT_MATMUL_DESC_EPILOGUE => (desc.epilogue.0 as i64, 4),
        A::CUBLASLT_MATMUL_DESC_BIAS_POINTER => (desc.bias as i64, 8),
        A::CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE => (desc.bias_stride, 8),
        _ => return Err(cublasError_t::INVALID_VALUE),
    };
    write_attr(buf, size, written, v, w)
}

pub(crate) unsafe fn matrix_layout_create(l: &mut cublasLtMatrixLayout_t, ty: cudaDataType, rows: u64, cols: u64,
                                          ld: i64) -> R {
    *l = wrap(new_layout(ty, rows, cols, ld)?);
    Ok(())
}

pub(crate) unsafe fn matrix_layout_destroy(l: cublasLtMatrixLayout_t) -> R {
    free(l);
    Ok(())
}

pub(crate) unsafe fn matrix_layout_set_attribute(l: cublasLtMatrixLayout_t, attr: cublasLtMatrixLayoutAttribute_t,
                                                 buf: *const c_void, size: usize) -> R {
    use cublasLtMatrixLayoutAttribute_t as A;
    let l = d_mut(l)?;
    let v = read_attr(buf, size)?;
    match attr {
        A::CUBLASLT_MATRIX_LAYOUT_TYPE => l.ty = cudaDataType(v as u32),
        A::CUBLASLT_MATRIX_LAYOUT_ORDER => l.order = cublasLtOrder_t(v as u32),
        A::CUBLASLT_MATRIX_LAYOUT_ROWS => l.rows = v as u64,
        A::CUBLASLT_MATRIX_LAYOUT_COLS => l.cols = v as u64,
        A::CUBLASLT_MATRIX_LAYOUT_LD => l.ld = v,
        A::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT => l.batch = v as i32,
        A::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET => l.stride = v,
        _ => return Err(cublasError_t::NOT_SUPPORTED),
    }
    Ok(())
}

pub(crate) unsafe fn matrix_layout_get_attribute(l: cublasLtMatrixLayout_t, attr: cublasLtMatrixLayoutAttribute_t,
                                                 buf: *mut c_void, size: usize, written: *mut usize) -> R {
    use cublasLtMatrixLayoutAttribute_t as A;
    let l = d(l)?;
    let (v, w) = match attr {
        A::CUBLASLT_MATRIX_LAYOUT_TYPE => (l.ty.0 as i64, 4),
        A::CUBLASLT_MATRIX_LAYOUT_ORDER => (l.order.0 as i64, 4),
        A::CUBLASLT_MATRIX_LAYOUT_ROWS => (l.rows as i64, 8),
        A::CUBLASLT_MATRIX_LAYOUT_COLS => (l.cols as i64, 8),
        A::CUBLASLT_MATRIX_LAYOUT_LD => (l.ld, 8),
        A::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT => (l.batch as i64, 4),
        A::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET => (l.stride, 8),
        _ => return Err(cublasError_t::INVALID_VALUE),
    };
    write_attr(buf, size, written, v, w)
}

pub(crate) unsafe fn matmul_preference_create(p: &mut cublasLtMatmulPreference_t) -> R {
    *p = wrap(Preference::default());
    Ok(())
}

pub(crate) unsafe fn matmul_preference_destroy(p: cublasLtMatmulPreference_t) -> R {
    free(p);
    Ok(())
}

pub(crate) unsafe fn matmul_preference_set_attribute(p: cublasLtMatmulPreference_t,
                                                     attr: cublasLtMatmulPreferenceAttributes_t, buf: *const c_void,
                                                     size: usize) -> R {
    let p = d_mut(p)?;
    let v = read_attr(buf, size)?;
    // kept for GetAttribute; none has an effect (heuristics return one algorithm with no workspace)
    p.set(pref_slot(attr)?, v);
    Ok(())
}

pub(crate) unsafe fn matmul_preference_get_attribute(p: cublasLtMatmulPreference_t,
                                                     attr: cublasLtMatmulPreferenceAttributes_t, buf: *mut c_void,
                                                     size: usize, written: *mut usize) -> R {
    let p = d(p)?;
    let (v, width) = p.get(pref_slot(attr)?);
    write_attr(buf, size, written, v, width)
}

pub(crate) unsafe fn matmul_algo_get_heuristic(h: cublasLtHandle_t, desc: cublasLtMatmulDesc_t,
                                               a: cublasLtMatrixLayout_t, b: cublasLtMatrixLayout_t,
                                               c: cublasLtMatrixLayout_t, d: cublasLtMatrixLayout_t,
                                               _pref: cublasLtMatmulPreference_t, requested: c_int,
                                               results: *mut cublasLtMatmulHeuristicResult_t, count: *mut c_int) -> R {
    heuristic(h, desc, [a, b, c, d], requested, results, count)
}

pub(crate) unsafe fn matmul_algo_get_ids(h: cublasLtHandle_t, _compute: cublasComputeType_t, _scale: cudaDataType,
                                         at: cudaDataType, bt: cudaDataType, ct: cudaDataType, dt: cudaDataType,
                                         requested: c_int, ids: *mut c_int, count: *mut c_int) -> R {
    if h.is_null() {
        return Err(cublasError_t::NOT_INITIALIZED);
    }
    if requested < 0 || count.is_null() || (requested > 0 && ids.is_null()) {
        return Err(cublasError_t::INVALID_VALUE);
    }
    *count = 0;
    if requested > 0 && gemm_name(at, bt, ct, dt).is_some() {
        *ids = 0;
        *count = 1;
    }
    Ok(())
}

pub(crate) unsafe fn matmul_algo_init(h: cublasLtHandle_t, _compute: cublasComputeType_t, _scale: cudaDataType,
                                      at: cudaDataType, bt: cudaDataType, ct: cudaDataType, dt: cudaDataType,
                                      id: c_int, algo: *mut cublasLtMatmulAlgo_t) -> R {
    if h.is_null() {
        return Err(cublasError_t::NOT_INITIALIZED);
    }
    if algo.is_null() || id != 0 {
        return Err(cublasError_t::INVALID_VALUE);
    }
    gemm_name(at, bt, ct, dt).ok_or(cublasError_t::NOT_SUPPORTED)?;
    *algo = cublasLtMatmulAlgo_t { data: [0; 8] };
    Ok(())
}

pub(crate) unsafe fn matmul_algo_check(h: cublasLtHandle_t, desc: cublasLtMatmulDesc_t, a: cublasLtMatrixLayout_t,
                                       b: cublasLtMatrixLayout_t, c: cublasLtMatrixLayout_t,
                                       d: cublasLtMatrixLayout_t, algo: *const cublasLtMatmulAlgo_t,
                                       result: *mut cublasLtMatmulHeuristicResult_t) -> R {
    algo_check(h, desc, a, b, c, d, algo, result)
}

undeclared! {
    fn cublasLtMatmulAlgoCheckForStream(h: cublasLtHandle_t, desc: cublasLtMatmulDesc_t, a: cublasLtMatrixLayout_t,
                                        b: cublasLtMatrixLayout_t, c: cublasLtMatrixLayout_t,
                                        d: cublasLtMatrixLayout_t, algo: *const cublasLtMatmulAlgo_t,
                                        result: *mut cublasLtMatmulHeuristicResult_t, _stream: cudaStream_t) {
        algo_check(h, desc, a, b, c, d, algo, result)
    }
}

pub(crate) unsafe fn matmul_algo_cap_get_attribute(algo: *const cublasLtMatmulAlgo_t,
                                                   attr: cublasLtMatmulAlgoCapAttributes_t, buf: *mut c_void,
                                                   size: usize, written: *mut usize) -> R {
    use cublasLtMatmulAlgoCapAttributes_t as A;
    if algo.is_null() {
        return Err(cublasError_t::INVALID_VALUE);
    }
    // the one algorithm's capabilities: (value, its size in bytes)
    let (v, sz): (u64, usize) = match attr {
        A::CUBLASLT_ALGO_CAP_SPLITK_SUPPORT => (0, 4),
        A::CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK => (0, 4), // none
        A::CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT => (0, 4),
        A::CUBLASLT_ALGO_CAP_STRIDED_BATCH_SUPPORT => (1, 4),
        A::CUBLASLT_ALGO_CAP_OUT_OF_PLACE_RESULT_SUPPORT => (1, 4),
        A::CUBLASLT_ALGO_CAP_UPLO_SUPPORT => (0, 4),
        A::CUBLASLT_ALGO_CAP_TILE_IDS | A::CUBLASLT_ALGO_CAP_STAGES_IDS => (0, 4), // [UNDEFINED]
        A::CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX => (0, 4),
        A::CUBLASLT_ALGO_CAP_CUSTOM_MEMORY_ORDER => (0, 4),
        A::CUBLASLT_ALGO_CAP_POINTER_MODE_MASK => (1 | 2, 4), // host, device
        A::CUBLASLT_ALGO_CAP_EPILOGUE_MASK => ((EPI_DEFAULT.0 | EPI_RELU.0 | EPI_BIAS.0 | EPI_GELU.0) as u64, 4),
        A::CUBLASLT_ALGO_CAP_LD_NEGATIVE => (0, 4),
        A::CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS => (0, 8),
        A::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES
        | A::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES
        | A::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES
        | A::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES => (1, 4),
        // pointer-array batches, emulation, grouped (23, which cuda_types does not name)
        A::CUBLASLT_ALGO_CAP_POINTER_ARRAY_BATCH_SUPPORT
        | A::CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT
        | A(23) => (0, 4),
        _ => return Err(cublasError_t::INVALID_VALUE),
    };
    attr_out(v, sz, buf, size, written)
}

pub(crate) unsafe fn matmul_algo_config_set_attribute(algo: *mut cublasLtMatmulAlgo_t,
                                                      attr: cublasLtMatmulAlgoConfigAttributes_t,
                                                      buf: *const c_void, size: usize) -> R {
    if algo.is_null() || buf.is_null() {
        return Err(cublasError_t::INVALID_VALUE);
    }
    let (word, shift, sz) = config_slot(attr)?;
    if size != sz {
        return Err(cublasError_t::INVALID_VALUE);
    }
    let mut raw = [0u8; 8];
    std::ptr::copy_nonoverlapping(buf as *const u8, raw.as_mut_ptr(), sz);
    let v = u64::from_le_bytes(raw);
    // the algorithm id: only 0
    if attr == cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_ID && v != 0 {
        return Err(cublasError_t::INVALID_VALUE);
    }
    let mask = if sz == 8 { u64::MAX } else { ((1u64 << (8 * sz)) - 1) << shift };
    let w = &mut (*algo).data[word];
    *w = (*w & !mask) | ((v << shift) & mask);
    Ok(())
}

pub(crate) unsafe fn matmul_algo_config_get_attribute(algo: *const cublasLtMatmulAlgo_t,
                                                      attr: cublasLtMatmulAlgoConfigAttributes_t, buf: *mut c_void,
                                                      size: usize, written: *mut usize) -> R {
    if algo.is_null() {
        return Err(cublasError_t::INVALID_VALUE);
    }
    let (word, shift, sz) = config_slot(attr)?;
    let v = ((*algo).data[word] >> shift) & if sz == 8 { u64::MAX } else { (1u64 << (8 * sz)) - 1 };
    attr_out(v, sz, buf, size, written)
}

// logging: nothing is logged, so the logger's settings are accepted and have no effect

pub(crate) unsafe fn logger_set_level(_level: c_int) -> R {
    Ok(())
}

pub(crate) unsafe fn logger_set_mask(_mask: c_int) -> R {
    Ok(())
}

pub(crate) unsafe fn logger_force_disable() -> R {
    Ok(())
}

pub(crate) unsafe fn logger_set_callback(_cb: cublasLtLoggerCallback_t) -> R {
    Ok(())
}

pub(crate) unsafe fn logger_set_file(_file: *mut cuda_types::FILE) -> R {
    Ok(())
}

pub(crate) unsafe fn logger_open_file(_path: *const c_char) -> R {
    Ok(())
}

pub(crate) unsafe fn matmul(h: cublasLtHandle_t, desc: cublasLtMatmulDesc_t, alpha: *const c_void, a: *const c_void,
                            al: cublasLtMatrixLayout_t, b: *const c_void, bl: cublasLtMatrixLayout_t,
                            beta: *const c_void, c: *const c_void, cl: cublasLtMatrixLayout_t, d_: *mut c_void,
                            dl: cublasLtMatrixLayout_t, _algo: *const cublasLtMatmulAlgo_t, _workspace: *mut c_void,
                            _ws: usize, _stream: cudaStream_t) -> R {
    if h.is_null() {
        return Err(cublasError_t::NOT_INITIALIZED);
    }
    let desc = d(desc)?;
    let (al, bl, cl, dl) = (d(al)?, d(bl)?, d(cl)?, d(dl)?);
    run_matmul(desc, alpha, a as u64, al, b as u64, bl, beta, c as u64, cl, d_ as u64, dl)
}

pub(crate) unsafe fn matrix_transform_desc_create(t: &mut cublasLtMatrixTransformDesc_t, scale: cudaDataType) -> R {
    *t = wrap(new_transform_desc(scale));
    Ok(())
}

pub(crate) unsafe fn matrix_transform_desc_init_internal(t: cublasLtMatrixTransformDesc_t, size: usize,
                                                         scale: cudaDataType) -> R {
    // the caller's storage (cublasLtMatrixTransformDescOpaque_t, 64 bytes)
    if t.is_null() || size < std::mem::size_of::<TransformDesc>() {
        return Err(cublasError_t::INVALID_VALUE);
    }
    std::ptr::write(t as *mut TransformDesc, new_transform_desc(scale));
    Ok(())
}

pub(crate) unsafe fn matrix_transform_desc_destroy(t: cublasLtMatrixTransformDesc_t) -> R {
    free(t);
    Ok(())
}

pub(crate) unsafe fn matrix_transform_desc_set_attribute(t: cublasLtMatrixTransformDesc_t,
                                                         attr: cublasLtMatrixTransformDescAttributes_t,
                                                         buf: *const c_void, size: usize) -> R {
    use cublasLtMatrixTransformDescAttributes_t as A;
    let t = d_mut(t)?;
    let v = read_attr(buf, size)?;
    match attr {
        A::CUBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE => t.scale = cudaDataType(v as u32),
        A::CUBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE => t.pointer_mode = cublasLtPointerMode_t(v as u32),
        A::CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA => t.ta = cublasOperation_t(v as u32),
        A::CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSB => t.tb = cublasOperation_t(v as u32),
        _ => return Err(cublasError_t::INVALID_VALUE),
    }
    Ok(())
}

pub(crate) unsafe fn matrix_transform_desc_get_attribute(t: cublasLtMatrixTransformDesc_t,
                                                         attr: cublasLtMatrixTransformDescAttributes_t,
                                                         buf: *mut c_void, size: usize, written: *mut usize) -> R {
    use cublasLtMatrixTransformDescAttributes_t as A;
    let t = d(t)?;
    let v = match attr {
        A::CUBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE => t.scale.0,
        A::CUBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE => t.pointer_mode.0,
        A::CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA => t.ta.0,
        A::CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSB => t.tb.0,
        _ => return Err(cublasError_t::INVALID_VALUE),
    };
    write_attr(buf, size, written, v as i64, 4)
}

pub(crate) unsafe fn matrix_transform(h: cublasLtHandle_t, t: cublasLtMatrixTransformDesc_t, alpha: *const c_void,
                                      a: *const c_void, al: cublasLtMatrixLayout_t, beta: *const c_void,
                                      b: *const c_void, bl: cublasLtMatrixLayout_t, c: *mut c_void,
                                      cl: cublasLtMatrixLayout_t, _stream: cudaStream_t) -> R {
    if h.is_null() {
        return Err(cublasError_t::NOT_INITIALIZED);
    }
    let t = d(t)?;
    let (al, cl) = (d(al)?, d(cl)?);
    // B absent (a null layout or pointer): C = alpha op(A)
    let bl = if b.is_null() { None } else { (bl as *mut Layout).as_ref() };
    transform(t, alpha, a as u64, al, beta, b as u64, bl, c as u64, cl)
}

mod more;
use more::*;
