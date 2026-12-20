//! cuSPARSE on the AGX backend (ZLUDA_METAL_BACKEND=agx): the generic API's cusparse* entry points, exported from
//! this library (a `libcusparse.so.12` link to libzluda_metal.so serves applications linked with cuSPARSE).
//!
//! The device code is MLIR (sparse/gen_kernels.py, the GPU dialect) compiled by the LLVM fork's MLIR like cuBLAS's
//! (src/blas.rs): GPU -> AIR -> an AGX object. Both products run on a CSR view of op(A): CSR with 32-bit indices
//! and op N is the user's arrays; every other case (CSR transposed, CSC, COO, 64-bit indices) gets a CSR structure
//! of op(A) built here from the index arrays (the device's memory is the host's: a counting sort, O(nnz), at each
//! call, so a descriptor whose arrays change between calls stays right) and reaches the values through a
//! permutation. Rows are summed in their entries' order: results are deterministic. Launches are synchronous, after
//! the work queued on the context's streams (`cuda::library_sync`).
//!
//! Implemented (README, cuSPARSE): handle, stream, pointer mode, version, error names; CSR / CSC / COO matrix
//! descriptors (32- and 64-bit indices), dense vector and matrix descriptors (either order) with their getters and
//! setters; SpMV and SpMM (with _bufferSize and _preprocess) for f32 and f64, every op(A) and op(B);
//! cusparseXcoo2csr and cusparseXcsr2coo; SpSV and SpSM (src/sparse/trsv.rs); SpGEMM (src/sparse/spgemm.rs); SDDMM
//! (src/sparse/sddmm.rs); the tridiagonal and pentadiagonal solvers gtsv2 / gtsv*Batch / gpsvInterleavedBatch
//! (src/sparse/band.rs); the legacy helpers (sorting, nnz / compress, csrgeam2, gemvi, csrilu02 / csric02) on the
//! host (src/sparse/extra/legacy.rs) and the BSR routines (conversions, bsrmv / bsrxmv / bsrmm, bsrsv2 / bsrsm2,
//! bsrilu02 / bsric02; src/sparse/extra/legacy/bsr.rs), and prune / csru2csr / csrcolor / Rot / the logger
//! (src/sparse/extra/legacy/more.rs); the generic BSR, Blocked-ELL and Sliced-ELL descriptors for SpMV, SpMM and
//! SparseToDense (src/sparse/blocked.rs); SpGEAM (src/sparse/extra/legacy/spgeam.rs).
#![allow(non_snake_case, non_camel_case_types, clippy::missing_safety_doc, clippy::too_many_arguments)]

use crate::agx::{self, Arg};
use cuda_types::cusparse::*;
use std::collections::HashMap;
use std::os::raw::{c_char, c_int, c_void};
use std::sync::{Mutex, OnceLock};

// Every entry point of cuda_types' cuSPARSE declarations is exported (as upstream ZLUDA's zluda_sparse does); the
// ones listed below call `crate::sparse::<name>` (cusparse_normalize_fn), the rest return NOT_SUPPORTED.
macro_rules! unimplemented {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        $(
            #[cfg_attr(not(test), no_mangle)]
            #[allow(improper_ctypes_definitions, unused_variables)]
            pub unsafe extern $abi fn $fn_name ( $( $arg_id : $arg_type),* ) -> $ret_type {
                Err(cusparseError_t::NOT_SUPPORTED)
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
                    return Err(cusparseError_t::NOT_SUPPORTED);
                }
                cuda_macros::cusparse_normalize_fn!( crate::sparse::$fn_name )(
                    $(zluda_common::FromCuda::<_, cusparseError_t>::from_cuda(&$arg_id)?),*
                )
            }
        )*
    };
}

/// the error strings, the legacy descriptor's getters (which return the value) and the logger: the arguments as
/// they come, no synchronization
macro_rules! implemented_unmapped {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        $(
            #[cfg_attr(not(test), no_mangle)]
            #[allow(improper_ctypes_definitions)]
            pub unsafe extern $abi fn $fn_name ( $( $arg_id : $arg_type),* ) -> $ret_type {
                cuda_macros::cusparse_normalize_fn!( crate::sparse::$fn_name ) ( $( $arg_id ),* )
            }
        )*
    };
}

cuda_macros::cusparse_function_declarations!(
    unimplemented,
    implemented_unmapped
        <= [
            cusparseGetErrorName,
            cusparseGetErrorString,
            cusparseGetMatDiagType,
            cusparseGetMatFillMode,
            cusparseGetMatIndexBase,
            cusparseGetMatType,
            cusparseLoggerForceDisable,
            cusparseLoggerOpenFile,
            cusparseLoggerSetCallback,
            cusparseLoggerSetFile,
            cusparseLoggerSetLevel,
            cusparseLoggerSetMask,
        ],
    implemented
        <= [
            cusparseAxpby, cusparseBlockedEllGet, cusparseBsrSetStridedBatch, cusparseCbsr2csr, cusparseCbsric02,
            cusparseCbsric02_analysis, cusparseCbsric02_bufferSize, cusparseCbsric02_bufferSizeExt, cusparseCbsrilu02,
            cusparseCbsrilu02_analysis, cusparseCbsrilu02_bufferSize, cusparseCbsrilu02_bufferSizeExt,
            cusparseCbsrilu02_numericBoost, cusparseCbsrmm, cusparseCbsrmv, cusparseCbsrsm2_analysis,
            cusparseCbsrsm2_bufferSize, cusparseCbsrsm2_bufferSizeExt, cusparseCbsrsm2_solve,
            cusparseCbsrsv2_analysis, cusparseCbsrsv2_bufferSize, cusparseCbsrsv2_bufferSizeExt,
            cusparseCbsrsv2_solve, cusparseCbsrxmv, cusparseCcsr2bsr, cusparseCcsr2csr_compress, cusparseCcsr2csru,
            cusparseCcsr2gebsr, cusparseCcsr2gebsr_bufferSize, cusparseCcsr2gebsr_bufferSizeExt, cusparseCcsrcolor,
            cusparseCcsrgeam2, cusparseCcsrgeam2_bufferSizeExt, cusparseCcsric02, cusparseCcsric02_analysis,
            cusparseCcsric02_bufferSize, cusparseCcsric02_bufferSizeExt, cusparseCcsrilu02,
            cusparseCcsrilu02_analysis, cusparseCcsrilu02_bufferSize, cusparseCcsrilu02_bufferSizeExt,
            cusparseCcsrilu02_numericBoost, cusparseCcsru2csr, cusparseCcsru2csr_bufferSizeExt, cusparseCgebsr2csr,
            cusparseCgebsr2gebsc, cusparseCgebsr2gebsc_bufferSize, cusparseCgebsr2gebsc_bufferSizeExt,
            cusparseCgebsr2gebsr, cusparseCgebsr2gebsr_bufferSize, cusparseCgebsr2gebsr_bufferSizeExt, cusparseCgemvi,
            cusparseCgemvi_bufferSize, cusparseCgpsvInterleavedBatch, cusparseCgpsvInterleavedBatch_bufferSizeExt,
            cusparseCgtsv2, cusparseCgtsv2StridedBatch, cusparseCgtsv2StridedBatch_bufferSizeExt,
            cusparseCgtsv2_bufferSizeExt, cusparseCgtsv2_nopivot, cusparseCgtsv2_nopivot_bufferSizeExt,
            cusparseCgtsvInterleavedBatch, cusparseCgtsvInterleavedBatch_bufferSizeExt, cusparseCnnz,
            cusparseCnnz_compress, cusparseConstBlockedEllGet, cusparseConstCooGet, cusparseConstCscGet,
            cusparseConstCsrGet, cusparseConstDnMatGet, cusparseConstDnMatGetValues, cusparseConstDnVecGet,
            cusparseConstDnVecGetValues, cusparseConstSpMatGetValues, cusparseConstSpVecGet,
            cusparseConstSpVecGetValues, cusparseCooGet, cusparseCooSetPointers, cusparseCooSetStridedBatch,
            cusparseCreate, cusparseCreateBlockedEll, cusparseCreateBsr, cusparseCreateBsric02Info,
            cusparseCreateBsrilu02Info, cusparseCreateBsrsm2Info, cusparseCreateBsrsv2Info, cusparseCreateColorInfo,
            cusparseCreateConstBlockedEll, cusparseCreateConstBsr, cusparseCreateConstCoo, cusparseCreateConstCsc,
            cusparseCreateConstCsr, cusparseCreateConstDnMat, cusparseCreateConstDnVec, cusparseCreateConstSlicedEll,
            cusparseCreateConstSpVec, cusparseCreateCoo, cusparseCreateCsc, cusparseCreateCsr,
            cusparseCreateCsric02Info, cusparseCreateCsrilu02Info, cusparseCreateCsru2csrInfo, cusparseCreateDnMat,
            cusparseCreateDnVec, cusparseCreateIdentityPermutation, cusparseCreateMatDescr, cusparseCreatePruneInfo,
            cusparseCreateSlicedEll, cusparseCreateSpVec, cusparseCscGet, cusparseCscSetPointers, cusparseCsr2cscEx2,
            cusparseCsr2cscEx2_bufferSize, cusparseCsrGet, cusparseCsrSetPointers, cusparseCsrSetStridedBatch,
            cusparseDbsr2csr, cusparseDbsric02, cusparseDbsric02_analysis, cusparseDbsric02_bufferSize,
            cusparseDbsric02_bufferSizeExt, cusparseDbsrilu02, cusparseDbsrilu02_analysis,
            cusparseDbsrilu02_bufferSize, cusparseDbsrilu02_bufferSizeExt, cusparseDbsrilu02_numericBoost,
            cusparseDbsrmm, cusparseDbsrmv, cusparseDbsrsm2_analysis, cusparseDbsrsm2_bufferSize,
            cusparseDbsrsm2_bufferSizeExt, cusparseDbsrsm2_solve, cusparseDbsrsv2_analysis,
            cusparseDbsrsv2_bufferSize, cusparseDbsrsv2_bufferSizeExt, cusparseDbsrsv2_solve, cusparseDbsrxmv,
            cusparseDcsr2bsr, cusparseDcsr2csr_compress, cusparseDcsr2csru, cusparseDcsr2gebsr,
            cusparseDcsr2gebsr_bufferSize, cusparseDcsr2gebsr_bufferSizeExt, cusparseDcsrcolor, cusparseDcsrgeam2,
            cusparseDcsrgeam2_bufferSizeExt, cusparseDcsric02, cusparseDcsric02_analysis, cusparseDcsric02_bufferSize,
            cusparseDcsric02_bufferSizeExt, cusparseDcsrilu02, cusparseDcsrilu02_analysis,
            cusparseDcsrilu02_bufferSize, cusparseDcsrilu02_bufferSizeExt, cusparseDcsrilu02_numericBoost,
            cusparseDcsru2csr, cusparseDcsru2csr_bufferSizeExt, cusparseDenseToSparse_analysis,
            cusparseDenseToSparse_bufferSize, cusparseDenseToSparse_convert, cusparseDestroy,
            cusparseDestroyBsric02Info, cusparseDestroyBsrilu02Info, cusparseDestroyBsrsm2Info,
            cusparseDestroyBsrsv2Info, cusparseDestroyColorInfo, cusparseDestroyCsric02Info,
            cusparseDestroyCsrilu02Info, cusparseDestroyCsru2csrInfo, cusparseDestroyDnMat, cusparseDestroyDnVec,
            cusparseDestroyMatDescr, cusparseDestroyPruneInfo, cusparseDestroySpMat, cusparseDestroySpVec,
            cusparseDgebsr2csr, cusparseDgebsr2gebsc, cusparseDgebsr2gebsc_bufferSize,
            cusparseDgebsr2gebsc_bufferSizeExt, cusparseDgebsr2gebsr, cusparseDgebsr2gebsr_bufferSize,
            cusparseDgebsr2gebsr_bufferSizeExt, cusparseDgemvi, cusparseDgemvi_bufferSize,
            cusparseDgpsvInterleavedBatch, cusparseDgpsvInterleavedBatch_bufferSizeExt, cusparseDgtsv2,
            cusparseDgtsv2StridedBatch, cusparseDgtsv2StridedBatch_bufferSizeExt, cusparseDgtsv2_bufferSizeExt,
            cusparseDgtsv2_nopivot, cusparseDgtsv2_nopivot_bufferSizeExt, cusparseDgtsvInterleavedBatch,
            cusparseDgtsvInterleavedBatch_bufferSizeExt, cusparseDnMatGet, cusparseDnMatGetStridedBatch,
            cusparseDnMatGetValues, cusparseDnMatSetStridedBatch, cusparseDnMatSetValues, cusparseDnVecGet,
            cusparseDnVecGetValues, cusparseDnVecSetValues, cusparseDnnz, cusparseDnnz_compress,
            cusparseDpruneCsr2csr, cusparseDpruneCsr2csrByPercentage, cusparseDpruneCsr2csrByPercentage_bufferSizeExt,
            cusparseDpruneCsr2csrNnz, cusparseDpruneCsr2csrNnzByPercentage, cusparseDpruneCsr2csr_bufferSizeExt,
            cusparseDpruneDense2csr, cusparseDpruneDense2csrByPercentage,
            cusparseDpruneDense2csrByPercentage_bufferSizeExt, cusparseDpruneDense2csrNnz,
            cusparseDpruneDense2csrNnzByPercentage, cusparseDpruneDense2csr_bufferSizeExt, cusparseGather,
            cusparseGetPointerMode, cusparseGetProperty, cusparseGetStream, cusparseGetVersion, cusparseRot,
            cusparseSDDMM, cusparseSDDMM_bufferSize, cusparseSDDMM_preprocess, cusparseSbsr2csr, cusparseSbsric02,
            cusparseSbsric02_analysis, cusparseSbsric02_bufferSize, cusparseSbsric02_bufferSizeExt, cusparseSbsrilu02,
            cusparseSbsrilu02_analysis, cusparseSbsrilu02_bufferSize, cusparseSbsrilu02_bufferSizeExt,
            cusparseSbsrilu02_numericBoost, cusparseSbsrmm, cusparseSbsrmv, cusparseSbsrsm2_analysis,
            cusparseSbsrsm2_bufferSize, cusparseSbsrsm2_bufferSizeExt, cusparseSbsrsm2_solve,
            cusparseSbsrsv2_analysis, cusparseSbsrsv2_bufferSize, cusparseSbsrsv2_bufferSizeExt,
            cusparseSbsrsv2_solve, cusparseSbsrxmv, cusparseScatter, cusparseScsr2bsr, cusparseScsr2csr_compress,
            cusparseScsr2csru, cusparseScsr2gebsr, cusparseScsr2gebsr_bufferSize, cusparseScsr2gebsr_bufferSizeExt,
            cusparseScsrcolor, cusparseScsrgeam2, cusparseScsrgeam2_bufferSizeExt, cusparseScsric02,
            cusparseScsric02_analysis, cusparseScsric02_bufferSize, cusparseScsric02_bufferSizeExt, cusparseScsrilu02,
            cusparseScsrilu02_analysis, cusparseScsrilu02_bufferSize, cusparseScsrilu02_bufferSizeExt,
            cusparseScsrilu02_numericBoost, cusparseScsru2csr, cusparseScsru2csr_bufferSizeExt,
            cusparseSetMatDiagType, cusparseSetMatFillMode, cusparseSetMatIndexBase, cusparseSetMatType,
            cusparseSetPointerMode, cusparseSetStream, cusparseSgebsr2csr, cusparseSgebsr2gebsc,
            cusparseSgebsr2gebsc_bufferSize, cusparseSgebsr2gebsc_bufferSizeExt, cusparseSgebsr2gebsr,
            cusparseSgebsr2gebsr_bufferSize, cusparseSgebsr2gebsr_bufferSizeExt, cusparseSgemvi,
            cusparseSgemvi_bufferSize, cusparseSgpsvInterleavedBatch, cusparseSgpsvInterleavedBatch_bufferSizeExt,
            cusparseSgtsv2, cusparseSgtsv2StridedBatch, cusparseSgtsv2StridedBatch_bufferSizeExt,
            cusparseSgtsv2_bufferSizeExt, cusparseSgtsv2_nopivot, cusparseSgtsv2_nopivot_bufferSizeExt,
            cusparseSgtsvInterleavedBatch, cusparseSgtsvInterleavedBatch_bufferSizeExt, cusparseSnnz,
            cusparseSnnz_compress, cusparseSpGEMM_compute, cusparseSpGEMM_copy, cusparseSpGEMM_createDescr,
            cusparseSpGEMM_destroyDescr, cusparseSpGEMM_estimateMemory, cusparseSpGEMM_getNumProducts,
            cusparseSpGEMM_workEstimation, cusparseSpGEMMreuse_compute, cusparseSpGEMMreuse_copy,
            cusparseSpGEMMreuse_nnz, cusparseSpGEMMreuse_workEstimation, cusparseSpMM, cusparseSpMM_bufferSize,
            cusparseSpMM_preprocess, cusparseSpMV, cusparseSpMV_bufferSize, cusparseSpMV_preprocess,
            cusparseSpMatGetAttribute, cusparseSpMatGetFormat, cusparseSpMatGetIndexBase, cusparseSpMatGetSize,
            cusparseSpMatGetStridedBatch, cusparseSpMatGetValues, cusparseSpMatSetAttribute, cusparseSpMatSetValues,
            cusparseSpSM_analysis, cusparseSpSM_bufferSize, cusparseSpSM_createDescr, cusparseSpSM_destroyDescr,
            cusparseSpSM_solve, cusparseSpSM_updateMatrix, cusparseSpSV_analysis, cusparseSpSV_bufferSize,
            cusparseSpSV_createDescr, cusparseSpSV_destroyDescr, cusparseSpSV_solve, cusparseSpSV_updateMatrix,
            cusparseSpVV, cusparseSpVV_bufferSize, cusparseSpVecGet, cusparseSpVecGetIndexBase,
            cusparseSpVecGetValues, cusparseSpVecSetValues, cusparseSparseToDense, cusparseSparseToDense_bufferSize,
            cusparseSpruneCsr2csr, cusparseSpruneCsr2csrByPercentage, cusparseSpruneCsr2csrByPercentage_bufferSizeExt,
            cusparseSpruneCsr2csrNnz, cusparseSpruneCsr2csrNnzByPercentage, cusparseSpruneCsr2csr_bufferSizeExt,
            cusparseSpruneDense2csr, cusparseSpruneDense2csrByPercentage,
            cusparseSpruneDense2csrByPercentage_bufferSizeExt, cusparseSpruneDense2csrNnz,
            cusparseSpruneDense2csrNnzByPercentage, cusparseSpruneDense2csr_bufferSizeExt, cusparseXbsric02_zeroPivot,
            cusparseXbsrilu02_zeroPivot, cusparseXbsrsm2_zeroPivot, cusparseXbsrsv2_zeroPivot, cusparseXcoo2csr,
            cusparseXcoosortByColumn, cusparseXcoosortByRow, cusparseXcoosort_bufferSizeExt, cusparseXcscsort,
            cusparseXcscsort_bufferSizeExt, cusparseXcsr2bsrNnz, cusparseXcsr2coo, cusparseXcsr2gebsrNnz,
            cusparseXcsrgeam2Nnz, cusparseXcsric02_zeroPivot, cusparseXcsrilu02_zeroPivot, cusparseXcsrsort,
            cusparseXcsrsort_bufferSizeExt, cusparseXgebsr2csr, cusparseXgebsr2gebsrNnz, cusparseZbsr2csr,
            cusparseZbsric02, cusparseZbsric02_analysis, cusparseZbsric02_bufferSize, cusparseZbsric02_bufferSizeExt,
            cusparseZbsrilu02, cusparseZbsrilu02_analysis, cusparseZbsrilu02_bufferSize,
            cusparseZbsrilu02_bufferSizeExt, cusparseZbsrilu02_numericBoost, cusparseZbsrmm, cusparseZbsrmv,
            cusparseZbsrsm2_analysis, cusparseZbsrsm2_bufferSize, cusparseZbsrsm2_bufferSizeExt,
            cusparseZbsrsm2_solve, cusparseZbsrsv2_analysis, cusparseZbsrsv2_bufferSize,
            cusparseZbsrsv2_bufferSizeExt, cusparseZbsrsv2_solve, cusparseZbsrxmv, cusparseZcsr2bsr,
            cusparseZcsr2csr_compress, cusparseZcsr2csru, cusparseZcsr2gebsr, cusparseZcsr2gebsr_bufferSize,
            cusparseZcsr2gebsr_bufferSizeExt, cusparseZcsrcolor, cusparseZcsrgeam2, cusparseZcsrgeam2_bufferSizeExt,
            cusparseZcsric02, cusparseZcsric02_analysis, cusparseZcsric02_bufferSize, cusparseZcsric02_bufferSizeExt,
            cusparseZcsrilu02, cusparseZcsrilu02_analysis, cusparseZcsrilu02_bufferSize,
            cusparseZcsrilu02_bufferSizeExt, cusparseZcsrilu02_numericBoost, cusparseZcsru2csr,
            cusparseZcsru2csr_bufferSizeExt, cusparseZgebsr2csr, cusparseZgebsr2gebsc,
            cusparseZgebsr2gebsc_bufferSize, cusparseZgebsr2gebsc_bufferSizeExt, cusparseZgebsr2gebsr,
            cusparseZgebsr2gebsr_bufferSize, cusparseZgebsr2gebsr_bufferSizeExt, cusparseZgemvi,
            cusparseZgemvi_bufferSize, cusparseZgpsvInterleavedBatch, cusparseZgpsvInterleavedBatch_bufferSizeExt,
            cusparseZgtsv2, cusparseZgtsv2StridedBatch, cusparseZgtsv2StridedBatch_bufferSizeExt,
            cusparseZgtsv2_bufferSizeExt, cusparseZgtsv2_nopivot, cusparseZgtsv2_nopivot_bufferSizeExt,
            cusparseZgtsvInterleavedBatch, cusparseZgtsvInterleavedBatch_bufferSizeExt, cusparseZnnz,
            cusparseZnnz_compress,
        ]
);

/// Entry points cuda_types does not declare (SpGEAM, the half-precision prune routines), exported as the declared ones
macro_rules! undeclared {
    ($(fn $name:ident($($a:ident: $t:ty),*) $body:block)*) => {$(
        #[no_mangle]
        pub unsafe extern "system" fn $name($($a: $t),*) -> cusparseStatus_t {
            if !crate::cuda::library_sync(stringify!($name)) {
                return Err(cusparseError_t::NOT_SUPPORTED);
            }
            $body
        }
    )*};
}

/// The implementations of declared entry points, written by a macro (the prune routines)
macro_rules! implementations {
    ($(fn $name:ident($($a:ident: $t:ty),*) $body:block)*) => {$(
        pub(crate) unsafe fn $name($($a: $t),*) -> cusparseStatus_t $body
    )*};
}

/// The cuSPARSE release this library stands in for (libcusparse.so.12): cusparseGetVersion and cusparseGetProperty
const VERSION: (c_int, c_int, c_int) = (12, 5, 0);

const OP_N: cusparseOperation_t = cusparseOperation_t::CUSPARSE_OPERATION_NON_TRANSPOSE;
const OP_C: cusparseOperation_t = cusparseOperation_t::CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE;
const INDEX_32I: cusparseIndexType_t = cusparseIndexType_t::CUSPARSE_INDEX_32I;
const INDEX_64I: cusparseIndexType_t = cusparseIndexType_t::CUSPARSE_INDEX_64I;
const ORDER_COL: cusparseOrder_t = cusparseOrder_t::CUSPARSE_ORDER_COL;
const ORDER_ROW: cusparseOrder_t = cusparseOrder_t::CUSPARSE_ORDER_ROW;
const CUDA_R_32F: cudaDataType = cudaDataType::CUDA_R_32F;
const CUDA_R_64F: cudaDataType = cudaDataType::CUDA_R_64F;
const CUDA_C_32F: cudaDataType = cudaDataType::CUDA_C_32F;
const CUDA_C_64F: cudaDataType = cudaDataType::CUDA_C_64F;
const POINTER_MODE_DEVICE: cusparsePointerMode_t = cusparsePointerMode_t::CUSPARSE_POINTER_MODE_DEVICE;

type R = cusparseStatus_t;

fn fail(msg: impl std::fmt::Display, st: cusparseError_t) -> cusparseError_t {
    if std::env::var_os("ZLUDA_SPARSE_TRACE").is_some() || st == cusparseError_t::EXECUTION_FAILED {
        eprintln!("[zluda sparse] {msg}");
    }
    st
}

fn library() -> Result<&'static agx::Library, cusparseError_t> {
    static LIB: OnceLock<Result<agx::Library, String>> = OnceLock::new();
    LIB.get_or_init(|| agx::Library::from_object(include_bytes!(concat!(env!("OUT_DIR"), "/zluda_sparse.agx.o"))))
        .as_ref()
        .map_err(|e| fail(format!("cannot load the sparse kernels: {e}"), cusparseError_t::NOT_INITIALIZED))
}

fn kernel(name: &str) -> Result<agx::Kernel, cusparseError_t> {
    static CACHE: OnceLock<Mutex<HashMap<String, agx::Kernel>>> = OnceLock::new();
    let c = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(k) = c.lock().unwrap().get(name) {
        return Ok(k.clone());
    }
    let k = library()?.kernel(name).map_err(|e| fail(e, cusparseError_t::INTERNAL_ERROR))?;
    c.lock().unwrap().insert(name.to_string(), k.clone());
    Ok(k)
}

const BLOCK: u32 = 256;

fn launch(name: &str, threads: u64, args: &[Arg]) -> R {
    if !crate::backend::use_agx() {
        return Err(fail("cuSPARSE needs ZLUDA_METAL_BACKEND=agx", cusparseError_t::NOT_SUPPORTED));
    }
    if crate::cuda::current_sticky() != 0 {
        return Err(cusparseError_t::EXECUTION_FAILED);
    }
    let grid = threads.div_ceil(BLOCK as u64).clamp(1, 1 << 16) as u32;
    crate::cuda::launch_result(kernel(name)?.launch_args([grid, 1, 1], [BLOCK, 1, 1], args, 0))
        .map_err(|crate::cuda::CUerror(e)| {
            fail(format!("{name}: launch failed ({e})"), cusparseError_t::EXECUTION_FAILED)
        })
}

fn i32v(v: i64) -> Arg<'static> {
    Arg::Value((v as i32).to_le_bytes().to_vec())
}

struct Tmp(u64);
impl Tmp {
    fn new(bytes: u64) -> Result<Tmp, cusparseError_t> {
        agx::alloc(bytes.max(16)).map(Tmp).map_err(|_| cusparseError_t::ALLOC_FAILED)
    }
    unsafe fn from_i32(v: &[i32]) -> Result<Tmp, cusparseError_t> {
        let t = Tmp::new(v.len() as u64 * 4)?;
        let (p, n) = agx::host_pointer(t.0).ok_or(cusparseError_t::INTERNAL_ERROR)?;
        if (n as usize) < v.len() * 4 {
            return Err(cusparseError_t::INTERNAL_ERROR);
        }
        std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, p, v.len() * 4);
        Ok(t)
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        agx::free(self.0);
    }
}

/// Reads count indices of the given type from device memory (the host's memory)
unsafe fn read_idx(addr: u64, count: i64, ty: cusparseIndexType_t) -> Result<Vec<i64>, cusparseError_t> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let w = if ty == INDEX_64I { 8 } else { 4 };
    let (p, n) = agx::host_pointer(addr).ok_or(cusparseError_t::INVALID_VALUE)?;
    if n < (count * w) as u64 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    Ok((0..count as usize)
        .map(|k| {
            if w == 8 {
                std::ptr::read_unaligned((p as *const i64).add(k))
            } else {
                std::ptr::read_unaligned((p as *const i32).add(k)) as i64
            }
        })
        .collect())
}

unsafe fn write_i32(addr: u64, v: &[i64]) -> R {
    let (p, n) = agx::host_pointer(addr).ok_or(cusparseError_t::INVALID_VALUE)?;
    if n < v.len() as u64 * 4 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    for (k, x) in v.iter().enumerate() {
        std::ptr::write_unaligned((p as *mut i32).add(k), *x as i32);
    }
    Ok(())
}

// ================================================================================================= descriptors

// zluda_metal's own data behind cuda_types' opaque handle and descriptor types

pub struct Handle {
    stream: cudaStream_t,
    pointer_mode: cusparsePointerMode_t,
}

/// The data a cuda_types opaque descriptor type points to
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
    cusparseSpMatDescr => SpMat,
    cusparseDnVecDescr => DnVec,
    cusparseDnMatDescr => DnMat,
}

/// The descriptor behind p (INVALID_VALUE for null)
unsafe fn d<'a, T: Opaque>(p: *const T) -> Result<&'a mut T::Data, cusparseError_t> {
    (p as *mut T::Data).as_mut().ok_or(cusparseError_t::INVALID_VALUE)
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

#[derive(Clone, Copy, PartialEq, Debug)]
enum Format {
    Csr,
    Csc,
    Coo,
    /// generic BSR (src/sparse/blocked.rs): p0 block row offsets, p1 block column indices, ext (row block size,
    /// column block size, block order)
    Bsr,
    /// Blocked-ELL: p1 the block column indices, ext (block size, ellCols, 0)
    BlockedEll,
    /// Sliced ELLPACK: p0 slice offsets, p1 column indices, ext (slice size, values size, 0)
    SlicedEll,
}

impl Format {
    /// the formats only SpMV, SpMM and SparseToDense take (through view_any)
    fn blocked(self) -> bool {
        matches!(self, Format::Bsr | Format::BlockedEll | Format::SlicedEll)
    }
}

pub struct SpMat {
    format: Format,
    rows: i64,
    cols: i64,
    nnz: i64,
    /// CSR: row offsets, CSC: column offsets, COO: row indices
    p0: u64,
    /// CSR: column indices, CSC: row indices, COO: column indices
    p1: u64,
    vals: u64,
    p0_type: cusparseIndexType_t,
    p1_type: cusparseIndexType_t,
    base: cusparseIndexBase_t,
    vtype: cudaDataType,
    /// cusparseSpMatSetAttribute's fill mode and diagonal type (SpSV and SpSM read them)
    attrs: [c_int; 2],
    /// the blocked formats' sizes (Format)
    ext: [i64; 3],
}

pub struct DnVec {
    size: i64,
    values: u64,
    vtype: cudaDataType,
}

pub struct DnMat {
    rows: i64,
    cols: i64,
    ld: i64,
    values: u64,
    vtype: cudaDataType,
    order: cusparseOrder_t,
}

fn elem(vtype: cudaDataType) -> Result<(&'static str, u64), cusparseError_t> {
    match vtype {
        CUDA_R_32F => Ok(("s", 4)),
        CUDA_R_64F => Ok(("d", 8)),
        _ => Err(fail(format!("cuSPARSE: data type {} is not supported", vtype.0), cusparseError_t::NOT_SUPPORTED)),
    }
}

/// The CSR structure of op(A) the kernels read: the user's arrays or one built here
struct View {
    rows: i64,
    cols: i64,
    rowptr: u64,
    colind: u64,
    perm: u64,
    usep: bool,
    base: i64,
    /// the entries of op(A) (the stored elements of a blocked format, padding left out)
    nnz: i64,
    /// the elements of the values array the permutation reaches into
    nvals: i64,
    _keep: Vec<Tmp>,
}

/// A CSR structure (base 0) of `out_rows` rows from entries (row, column) in storage order: a stable counting sort,
/// perm[k] the storage index of the k-th entry
fn csr_of(out_rows: i64, entries: impl Iterator<Item = (i64, i64)>, nnz: usize)
    -> Result<(Vec<i32>, Vec<i32>, Vec<i32>), cusparseError_t> {
    let ent: Vec<(i64, i64)> = entries.collect();
    if ent.len() != nnz {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let mut rowptr = vec![0i32; out_rows as usize + 1];
    for &(r, _) in &ent {
        if r < 0 || r >= out_rows {
            return Err(cusparseError_t::INVALID_VALUE);
        }
        rowptr[r as usize + 1] += 1;
    }
    for k in 0..out_rows as usize {
        rowptr[k + 1] += rowptr[k];
    }
    let mut next = rowptr.clone();
    let mut colind = vec![0i32; nnz];
    let mut perm = vec![0i32; nnz];
    for (k, &(r, c)) in ent.iter().enumerate() {
        let d = next[r as usize] as usize;
        next[r as usize] += 1;
        colind[d] = c as i32;
        perm[d] = k as i32;
    }
    Ok((rowptr, colind, perm))
}

/// op(A)'s CSR view for the routines that take every format: the blocked ones expanded to their elements
unsafe fn view_any(a: &SpMat, op: cusparseOperation_t) -> Result<View, cusparseError_t> {
    if a.format.blocked() {
        blocked::view(a, op)
    } else {
        view(a, op)
    }
}

/// op(A)'s CSR view of a CSR, CSC or COO matrix (NOT_SUPPORTED for the blocked formats)
unsafe fn view(a: &SpMat, op: cusparseOperation_t) -> Result<View, cusparseError_t> {
    if a.format.blocked() {
        return Err(fail(format!("cuSPARSE: this routine does not take the {:?} format", a.format),
                        cusparseError_t::NOT_SUPPORTED));
    }
    let trans = op != OP_N;
    let base = a.base.0 as i64;
    let (rows, cols) = if trans { (a.cols, a.rows) } else { (a.rows, a.cols) };
    // the stored compressed dimension is already op(A)'s rows: the user's arrays
    let direct = match a.format {
        Format::Csr => !trans,
        Format::Csc => trans,
        Format::Coo | Format::Bsr | Format::BlockedEll | Format::SlicedEll => false,
    };
    if direct && a.p0_type == INDEX_32I && a.p1_type == INDEX_32I {
        return Ok(View { rows, cols, rowptr: a.p0, colind: a.p1, perm: a.p0, usep: false, base, nnz: a.nnz,
                         nvals: a.nnz, _keep: vec![] });
    }
    // (outer index, inner index) of each stored entry
    let (outer_n, outer, inner): (i64, Vec<i64>, Vec<i64>) = match a.format {
        Format::Csr | Format::Csc => {
            let n = if a.format == Format::Csr { a.rows } else { a.cols };
            let ptr = read_idx(a.p0, n + 1, a.p0_type)?;
            let idx = read_idx(a.p1, a.nnz, a.p1_type)?;
            let mut outer = vec![0i64; a.nnz as usize];
            for r in 0..n as usize {
                let (s, e) = (ptr[r] - base, ptr[r + 1] - base);
                if s < 0 || e < s || e > a.nnz {
                    return Err(cusparseError_t::INVALID_VALUE);
                }
                for k in s..e {
                    outer[k as usize] = r as i64;
                }
            }
            (n, outer, idx.into_iter().map(|c| c - base).collect())
        }
        Format::Coo => {
            let r = read_idx(a.p0, a.nnz, a.p0_type)?.into_iter().map(|x| x - base).collect();
            let c = read_idx(a.p1, a.nnz, a.p1_type)?.into_iter().map(|x| x - base).collect();
            (a.rows, r, c)
        }
        Format::Bsr | Format::BlockedEll | Format::SlicedEll => return Err(cusparseError_t::NOT_SUPPORTED),
    };
    let _ = outer_n;
    // op(A)'s rows: the outer index when it is op(A)'s row dimension, else the inner one
    let outer_is_row = match a.format {
        Format::Csr | Format::Coo | Format::Bsr | Format::BlockedEll | Format::SlicedEll => !trans,
        Format::Csc => trans,
    };
    let it = outer.iter().zip(inner.iter()).map(|(&o, &i)| if outer_is_row { (o, i) } else { (i, o) });
    let (rowptr, colind, perm) = csr_of(rows, it, a.nnz as usize)?;
    let (rp, ci, pm) = (Tmp::from_i32(&rowptr)?, Tmp::from_i32(&colind)?, Tmp::from_i32(&perm)?);
    Ok(View { rows, cols, rowptr: rp.0, colind: ci.0, perm: pm.0, usep: true, base: 0, nnz: a.nnz, nvals: a.nnz,
              _keep: vec![rp, ci, pm] })
}

/// The values of a permuted view gathered in its order (the host reads them as it built the structure: the device then
/// reads them contiguously, not through the permutation: transposed CSR SpMV, 65536^2 16 / row, 60.9 -> 37.4 us, CSC 61.1 -> 37.0, COO 36.8 -> 33.8);
/// None for a direct view or ZLUDA_SPARSE_PERM_VALS=1
unsafe fn gathered_vals(v: &View, vals: u64, nnz: i64, e: u64) -> Result<Option<Tmp>, cusparseError_t> {
    if !v.usep || nnz == 0 || std::env::var("ZLUDA_SPARSE_PERM_VALS").as_deref() == Ok("1") {
        return Ok(None);
    }
    let (pp, pn) = agx::host_pointer(v.perm).ok_or(cusparseError_t::INTERNAL_ERROR)?;
    let (vp, vn) = agx::host_pointer(vals).ok_or(cusparseError_t::INVALID_VALUE)?;
    let n = nnz as usize;
    if (pn as usize) < n * 4 || (vn as usize) < v.nvals as usize * e as usize {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let perm = std::slice::from_raw_parts(pp as *const i32, n);
    let t = Tmp::new(nnz as u64 * e)?;
    let (tp, _) = agx::host_pointer(t.0).ok_or(cusparseError_t::INTERNAL_ERROR)?;
    if e == 4 {
        let (src, dst) = (vp as *const u32, tp as *mut u32);
        for (k, &q) in perm.iter().enumerate() {
            *dst.add(k) = *src.add(q as usize);
        }
    } else {
        let (src, dst) = (vp as *const u64, tp as *mut u64);
        for (k, &q) in perm.iter().enumerate() {
            *dst.add(k) = *src.add(q as usize);
        }
    }
    Ok(Some(t))
}

unsafe fn scalar(h: &Handle, p: *const c_void, e: u64) -> Result<Vec<u8>, cusparseError_t> {
    if p.is_null() {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    if h.pointer_mode == POINTER_MODE_DEVICE {
        let (hp, n) = agx::host_pointer(p as u64).ok_or(cusparseError_t::INVALID_VALUE)?;
        if n < e {
            return Err(cusparseError_t::INVALID_VALUE);
        }
        Ok(std::slice::from_raw_parts(hp, e as usize).to_vec())
    } else {
        Ok(std::slice::from_raw_parts(p as *const u8, e as usize).to_vec())
    }
}

unsafe fn handle<'a>(h: cusparseHandle_t) -> Result<&'a mut Handle, cusparseError_t> {
    (h as *mut Handle).as_mut().ok_or(cusparseError_t::NOT_INITIALIZED)
}

/// Skewed rows (some far longer than the average, which sizes the SpMV kernel's cluster per row; SpMM's thread per
/// element of C walks its whole row): where the longest row exceeds max(16 avg, 512), the row pointer of virtual rows
/// of at most C entries (C = ZLUDA_SPMV_CHUNK, default max(2 avg, 128)) over the same entries, and the CSR row
/// pointer summing each row's virtual rows (ZLUDA_SPMV_SKEW=0 disables)
unsafe fn skew_split(rowptr: u64, rows: i64, avg: i64) -> Result<Option<(Vec<i32>, Vec<i32>)>, cusparseError_t> {
    if rows < 2 || std::env::var("ZLUDA_SPMV_SKEW").as_deref() == Ok("0") {
        return Ok(None);
    }
    let c = std::env::var("ZLUDA_SPMV_CHUNK").ok().and_then(|s| s.parse::<i64>().ok()).unwrap_or((2 * avg).max(128)).max(1);
    let ptr = read_idx(rowptr, rows + 1, INDEX_32I)?;
    let maxl = ptr.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
    if maxl <= (16 * avg).max(512) || maxl <= c {
        return Ok(None);
    }
    let mut vr: Vec<i32> = Vec::with_capacity(rows as usize + (ptr[rows as usize] - ptr[0]) as usize / c as usize + 1);
    let mut srp: Vec<i32> = Vec::with_capacity(rows as usize + 1);
    srp.push(0);
    for w in ptr.windows(2) {
        let (b, e) = (w[0], w[1]);
        for q in 0..((e - b + c - 1) / c).max(1) {
            vr.push((b + q * c) as i32);
        }
        srp.push(vr.len() as i32);
    }
    vr.push(ptr[rows as usize] as i32);
    Ok(Some((vr, srp)))
}

/// How a split's slices P[0, np) are summed per row (one thread adding a row's slices one dependent load after another):
/// while a row has more than T entries, a level adds its entries in runs of at most T into new slots of P past np
/// (only those rows; each level a row pointer and column indices over P, and its first slot); then per row the row
/// pointer and column indices of the final sum over P; and the slots of P in all. T: ZLUDA_SPMV_SUM_T, default 16.
/// Simulated, 65536 rows of 1 and 32 rows of 16384 (128 slices): SpMV 70.2 -> 51.4 us, SpMM (16 columns) 254.3 ->
/// 236.9; Zipf(1.6) lengths SpMV 239.3 -> 224.3, SpMM 1608.2 -> 1451.4. (Levels that copied every row as well:
/// SpMV 56.2, SpMM 276.7; T 32 59.0, 8 62.0)
struct SumPlan {
    levels: Vec<(Vec<i32>, Vec<i32>, i64)>,
    rp: Vec<i32>,
    ci: Vec<i32>,
    slots: i64,
}

fn sum_plan(srp: &[i32]) -> SumPlan {
    let t = std::env::var("ZLUDA_SPMV_SUM_T").ok().and_then(|s| s.parse::<i32>().ok()).unwrap_or(16).max(2) as usize;
    let rows = srp.len() - 1;
    let np = srp[rows] as i64;
    // a row's entries: its own range of slices (None) or a list of slots
    let mut lists: Vec<Option<Vec<i32>>> = vec![None; rows];
    let len = |l: &Option<Vec<i32>>, r: usize| l.as_ref().map_or((srp[r + 1] - srp[r]) as usize, |v| v.len());
    let mut slots = np;
    let mut levels = Vec::new();
    loop {
        let long: Vec<usize> = (0..rows).filter(|&r| len(&lists[r], r) > t).collect();
        if long.is_empty() {
            break;
        }
        let first = slots;
        let (mut rp, mut ci) = (vec![0i32], Vec::new());
        for r in long {
            let l = lists[r].take().unwrap_or_else(|| (srp[r]..srp[r + 1]).collect());
            let mut nl = Vec::with_capacity(l.len().div_ceil(t));
            for run in l.chunks(t) {
                ci.extend_from_slice(run);
                rp.push(ci.len() as i32);
                nl.push(slots as i32);
                slots += 1;
            }
            lists[r] = Some(nl);
        }
        levels.push((rp, ci, first));
    }
    let (mut rp, mut ci) = (Vec::with_capacity(rows + 1), Vec::with_capacity(np as usize));
    rp.push(0);
    for (r, l) in lists.iter().enumerate() {
        match l {
            Some(v) => ci.extend_from_slice(v),
            None => ci.extend(srp[r]..srp[r + 1]),
        }
        rp.push(ci.len() as i32);
    }
    SumPlan { levels, rp, ci, slots }
}

/// n ones of an element of e bytes, as i32 words
fn ones_i32(n: i64, e: u64) -> Vec<i32> {
    if e == 4 {
        vec![1f32.to_bits() as i32; n as usize]
    } else {
        (0..n).flat_map(|_| [0i32, (1f64.to_bits() >> 32) as i32]).collect()
    }
}

unsafe fn spmv(h: cusparseHandle_t, op: cusparseOperation_t, alpha: *const c_void, a: cusparseConstSpMatDescr_t,
               x: cusparseConstDnVecDescr_t, beta: *const c_void, y: cusparseDnVecDescr_t, compute: cudaDataType) -> R {
    let h = handle(h)?;
    let (a, x, y) = (d(a)?, d(x)?, d(y)?);
    if op.0 > 2 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    if matches!(a.vtype, CUDA_C_32F | CUDA_C_64F) {
        return extra::complex_spmv(h, op, alpha, a, x, beta, y, compute);
    }
    let (p, e) = elem(a.vtype)?;
    if x.vtype != a.vtype || y.vtype != a.vtype || compute != a.vtype {
        return Err(fail("cuSPARSE SpMV: mixed data types are not supported", cusparseError_t::NOT_SUPPORTED));
    }
    let mut v = view_any(a, op)?;
    if x.size != v.cols || y.size != v.rows {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let gv = gathered_vals(&v, a.vals, v.nnz, e)?;
    let avals = match &gv {
        Some(t) => {
            v.usep = false;
            t.0
        }
        None => a.vals,
    };
    let (al, be) = (scalar(h, alpha, e)?, scalar(h, beta, e)?);
    if v.rows == 0 {
        return Ok(());
    }
    // a cluster of lanes per row (1: one thread per row) from the average row length: rows under 8 entries the power
    // of two above it, longer ones half the one below it, at most 32 (simulated: ~3 entries 4 lanes, ~8 4 or 8,
    // ~32 16, ~128 32); then doubled while the grid has under 32768 threads and the cluster under 2 avg lanes, so
    // that few rows still fill the cores (1000 x 1000, 20 / row: 8 lanes 5.3 us, 32 4.5; 4000 x 4000, 4 / row: 4
    // lanes 5.0, 8 4.7); ZLUDA_SPMV_LANES overrides
    let lanes_of = |avg: i64, rows: i64| std::env::var("ZLUDA_SPMV_LANES").ok().and_then(|s| s.parse::<i64>().ok()).unwrap_or_else(|| {
        let mut l = match avg {
            0 | 1 => 1,
            2..=7 => (avg as u64).next_power_of_two() as i64,
            _ => ((1i64 << (63 - avg.leading_zeros())) / 2).min(32),
        };
        while l < 32 && l < 2 * avg && rows * l < 32768 {
            l *= 2;
        }
        l
    });
    let csrmv = |rows: i64, avg: i64, al: &[u8], rowptr: u64, colind: u64, vals: u64, perm: u64, usep: bool, base: i64,
                 xv: u64, yv: u64| {
        let lanes = lanes_of(avg, rows);
        let name = if lanes > 1 { format!("{p}csrmv_l{lanes}") } else { format!("{p}csrmv") };
        launch(&name, (rows * lanes) as u64, &[
            i32v(rows), Arg::Value(al.to_vec()), Arg::Value(be.clone()), Arg::Addr(rowptr), Arg::Addr(colind),
            Arg::Addr(vals), Arg::Addr(perm), i32v(usep as i64), i32v(base), Arg::Addr(xv), i32v(0), i32v(1), Arg::Addr(yv),
            i32v(0), i32v(1),
        ])
    };
    let avg = v.nnz / v.rows.max(1);
    // few long rows (a cluster of at most 32 lanes each): each row cut into S virtual rows (a new row pointer over the
    // same entries) into a scratch P, then y = alpha (P summed by S) + beta y as a CSR of ones over P
    // (ZLUDA_SPMV_SPLIT=0 disables)
    if v.rows < 2048 && avg >= 4096 && std::env::var("ZLUDA_SPMV_SPLIT").as_deref() != Ok("0") {
        let s_ = (4096 / v.rows).clamp(2, avg / 1024);
        let ptr = read_idx(v.rowptr, v.rows + 1, INDEX_32I)?;
        let mut vr = Vec::with_capacity((v.rows * s_ + 1) as usize);
        for r in 0..v.rows as usize {
            let (b, e) = (ptr[r], ptr[r + 1]);
            for q in 0..s_ {
                vr.push((b + (e - b) * q / s_) as i32);
            }
        }
        vr.push(ptr[v.rows as usize] as i32);
        let vrp = Tmp::from_i32(&vr)?;
        let np = v.rows * s_;
        let pbuf = Tmp::new(np as u64 * e)?;
        let (zero, one) = if e == 4 { (vec![0u8; 4], 1f32.to_le_bytes().to_vec()) } else { (vec![0u8; 8], 1f64.to_le_bytes().to_vec()) };
        // the slices: alpha A x, beta 0
        let lanes = lanes_of(avg / s_, np);
        let name = if lanes > 1 { format!("{p}csrmv_l{lanes}") } else { format!("{p}csrmv") };
        launch(&name, (np * lanes) as u64, &[
            i32v(np), Arg::Value(al.clone()), Arg::Value(zero), Arg::Addr(vrp.0), Arg::Addr(v.colind), Arg::Addr(avals),
            Arg::Addr(v.perm), i32v(v.usep as i64), i32v(v.base), Arg::Addr(x.values), i32v(0), i32v(1), Arg::Addr(pbuf.0),
            i32v(0), i32v(1),
        ])?;
        // the sums: rows of S ones over P
        let srp: Vec<i32> = (0..=v.rows).map(|r| (r * s_) as i32).collect();
        let sci: Vec<i32> = (0..np as i32).collect();
        let ones: Vec<i32> = if e == 4 {
            vec![1f32.to_bits() as i32; np as usize]
        } else {
            (0..np).flat_map(|_| [0i32, (1f64.to_bits() >> 32) as i32]).collect()
        };
        let (srp, sci, ones) = (Tmp::from_i32(&srp)?, Tmp::from_i32(&sci)?, Tmp::from_i32(&ones)?);
        return csrmv(v.rows, s_, &one, srp.0, sci.0, ones.0, srp.0, false, 0, pbuf.0, y.values);
    }
    // skewed rows: every row's slices of at most C entries (skew_split) into a scratch P (alpha A x, beta 0), then
    // y = (P summed per row) + beta y as a CSR of ones over P. Simulated, 65536 rows: 1 / row and 32 rows of 16384
    // 1661.0 -> 41.8 us, 4 / row and 256 of 2048 239.4 -> 47.2, Zipf(1.6) lengths 1797.1 -> 219.3 (C = max(16 avg,
    // 256): 28.9, 83.5, 293.8; 1024: 242.8, -, 321.4)
    if let Some((vr, srp)) = skew_split(v.rowptr, v.rows, avg)? {
        let np = vr.len() as i64 - 1;
        let vrp = Tmp::from_i32(&vr)?;
        let sp = sum_plan(&srp);
        let pbuf = Tmp::new(sp.slots as u64 * e)?;
        let (zero, one) = if e == 4 { (vec![0u8; 4], 1f32.to_le_bytes().to_vec()) } else { (vec![0u8; 8], 1f64.to_le_bytes().to_vec()) };
        let lanes = lanes_of(v.nnz / np.max(1), np);
        let name = if lanes > 1 { format!("{p}csrmv_l{lanes}") } else { format!("{p}csrmv") };
        launch(&name, (np * lanes) as u64, &[
            i32v(np), Arg::Value(al.clone()), Arg::Value(zero.clone()), Arg::Addr(vrp.0), Arg::Addr(v.colind), Arg::Addr(avals),
            Arg::Addr(v.perm), i32v(v.usep as i64), i32v(v.base), Arg::Addr(x.values), i32v(0), i32v(1), Arg::Addr(pbuf.0),
            i32v(0), i32v(1),
        ])?;
        let ones = Tmp::from_i32(&ones_i32(sp.slots, e))?;
        for (rp, ci, first) in &sp.levels {
            let n2 = rp.len() as i64 - 1;
            let lanes = lanes_of(ci.len() as i64 / n2.max(1), n2);
            let (rp, ci) = (Tmp::from_i32(rp)?, Tmp::from_i32(ci)?);
            let name = if lanes > 1 { format!("{p}csrmv_l{lanes}") } else { format!("{p}csrmv") };
            launch(&name, (n2 * lanes) as u64, &[
                i32v(n2), Arg::Value(one.clone()), Arg::Value(zero.clone()), Arg::Addr(rp.0), Arg::Addr(ci.0),
                Arg::Addr(ones.0), Arg::Addr(rp.0), i32v(0), i32v(0), Arg::Addr(pbuf.0), i32v(0), i32v(1),
                Arg::Addr(pbuf.0 + *first as u64 * e), i32v(0), i32v(1),
            ])?;
        }
        let n_last = sp.ci.len() as i64;
        let (rp, ci) = (Tmp::from_i32(&sp.rp)?, Tmp::from_i32(&sp.ci)?);
        return csrmv(v.rows, n_last / v.rows, &one, rp.0, ci.0, ones.0, rp.0, false, 0, pbuf.0, y.values);
    }
    csrmv(v.rows, avg, &al, v.rowptr, v.colind, avals, v.perm, v.usep, v.base, x.values, y.values)
}

/// (row stride, column stride) of a dense matrix, of its transpose for op != N
fn dn_strides(m: &DnMat, op: cusparseOperation_t) -> (i64, i64, i64, i64) {
    let (rs, cs) = if m.order == ORDER_ROW { (m.ld, 1) } else { (1, m.ld) };
    if op == OP_N {
        (m.rows, m.cols, rs, cs)
    } else {
        (m.cols, m.rows, cs, rs)
    }
}

unsafe fn spmm(h: cusparseHandle_t, opa: cusparseOperation_t, opb: cusparseOperation_t, alpha: *const c_void,
               a: cusparseConstSpMatDescr_t, b: cusparseConstDnMatDescr_t, beta: *const c_void, c: cusparseDnMatDescr_t,
               compute: cudaDataType) -> R {
    let h = handle(h)?;
    let (a, b, c) = (d(a)?, d(b)?, d(c)?);
    if opa.0 > 2 || opb.0 > 2 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    if matches!(a.vtype, CUDA_C_32F | CUDA_C_64F) {
        return extra::complex_spmm(h, opa, opb, alpha, a, b, beta, c, compute);
    }
    let (p, e) = elem(a.vtype)?;
    if b.vtype != a.vtype || c.vtype != a.vtype || compute != a.vtype {
        return Err(fail("cuSPARSE SpMM: mixed data types are not supported", cusparseError_t::NOT_SUPPORTED));
    }
    let mut v = view_any(a, opa)?;
    let gv = gathered_vals(&v, a.vals, v.nnz, e)?;
    let avals = match &gv {
        Some(t) => {
            v.usep = false;
            t.0
        }
        None => a.vals,
    };
    let (bk, bn, brs, bcs) = dn_strides(b, opb);
    let (cm, cn, crs, ccs) = dn_strides(c, OP_N);
    if bk != v.cols || cm != v.rows || cn != bn {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let (al, be) = (scalar(h, alpha, e)?, scalar(h, beta, e)?);
    if v.rows == 0 || cn == 0 {
        return Ok(());
    }
    // column-major B goes through a row-major work copy: the kernel's adjacent threads walk a row of C and read a
    // row of B, so one dense transpose beats the strided gathers (4000 x 4000 ~16/row x 64: 100.1 -> 59.0 us).
    // C is written in place whatever its layout (a work copy of column-major C measured 70.2, the strided stores
    // cost nothing extra)
    // Only for enough strided reads (nnz x columns from 2^19): the copy's launch costs more than it saves below
    // (1000 x 16 x 1000, 10 / row: 14.4 -> 9.8 us untransposed; 2000 x 32, 16 / row: 21.8 against 26.0)
    let tr = std::env::var("ZLUDA_SPMM_TRANSPOSE").map(|v| v != "0").unwrap_or(v.nnz * cn >= 1 << 19) && cn > 1;
    let copy = |rows: i64, cols: i64, x: u64, xrs: i64, xcs: i64, y: u64, yrs: i64, ycs: i64| {
        launch(&format!("{p}dcopy"), (rows * cols) as u64, &[i32v(rows), i32v(cols), Arg::Addr(x), i32v(xrs),
               i32v(xcs), Arg::Addr(y), i32v(yrs), i32v(ycs)])
    };
    let tb = if tr && bcs != 1 && bk > 0 {
        let t = Tmp::new((bk * bn) as u64 * e)?;
        copy(bk, bn, b.values, brs, bcs, t.0, bn, 1)?;
        Some(t)
    } else {
        None
    };
    let (bv, brs, bcs) = tb.as_ref().map_or((b.values, brs, bcs), |t| (t.0, bn, 1));
    let cf = std::env::var("ZLUDA_SPMM_CF").ok().and_then(|v| v.parse::<i64>().ok()).unwrap_or(1);
    let csrmm = |rows: i64, al: &[u8], be: &[u8], rowptr: u64, colind: u64, vals: u64, perm: u64, usep: bool, base: i64,
                 bv: u64, brs: i64, bcs: i64, cv: u64, crs: i64, ccs: i64| {
        launch(&format!("{p}csrmm"), (rows * cn) as u64, &[
            i32v(rows), i32v(cn), Arg::Value(al.to_vec()), Arg::Value(be.to_vec()), Arg::Addr(rowptr), Arg::Addr(colind),
            Arg::Addr(vals), Arg::Addr(perm), i32v(usep as i64), i32v(base), Arg::Addr(bv), i32v(brs), i32v(bcs),
            Arg::Addr(cv), i32v(crs), i32v(ccs), i32v(cf),
        ])
    };
    // few long rows and few columns (a thread per element of C): rows cut into S virtual rows into a row-major
    // scratch P (beta 0), then C = (P summed by S) + beta C as a CSR of ones over P (ZLUDA_SPMV_SPLIT=0 disables)
    let avg = v.nnz / v.rows.max(1);
    if v.rows * cn < 4096 && avg >= 2048 && std::env::var("ZLUDA_SPMV_SPLIT").as_deref() != Ok("0") {
        let s_ = (8192 / (v.rows * cn)).clamp(2, avg / 256);
        let ptr = read_idx(v.rowptr, v.rows + 1, INDEX_32I)?;
        let mut vr = Vec::with_capacity((v.rows * s_ + 1) as usize);
        for r in 0..v.rows as usize {
            let (b0, e0) = (ptr[r], ptr[r + 1]);
            for q in 0..s_ {
                vr.push((b0 + (e0 - b0) * q / s_) as i32);
            }
        }
        vr.push(ptr[v.rows as usize] as i32);
        let vrp = Tmp::from_i32(&vr)?;
        let np = v.rows * s_;
        let pbuf = Tmp::new((np * cn) as u64 * e)?;
        let (zero, one) = if e == 4 { (vec![0u8; 4], 1f32.to_le_bytes().to_vec()) } else { (vec![0u8; 8], 1f64.to_le_bytes().to_vec()) };
        csrmm(np, &al, &zero, vrp.0, v.colind, avals, v.perm, v.usep, v.base, bv, brs, bcs, pbuf.0, cn, 1)?;
        let srp: Vec<i32> = (0..=v.rows).map(|r| (r * s_) as i32).collect();
        let sci: Vec<i32> = (0..np as i32).collect();
        let ones: Vec<i32> = if e == 4 {
            vec![1f32.to_bits() as i32; np as usize]
        } else {
            (0..np).flat_map(|_| [0i32, (1f64.to_bits() >> 32) as i32]).collect()
        };
        let (srp, sci, ones) = (Tmp::from_i32(&srp)?, Tmp::from_i32(&sci)?, Tmp::from_i32(&ones)?);
        return csrmm(v.rows, &one, &be, srp.0, sci.0, ones.0, srp.0, false, 0, pbuf.0, cn, 1, c.values, crs, ccs);
    }
    // skewed rows (a thread per element of C walks its whole row): as SpMV, the rows' slices into a row-major scratch
    // P, then C = (P summed per row) + beta C. Simulated, 65536 rows x 16 columns: 1 / row and 32 rows of 16384
    // 4749.7 -> 254.0 us, 4 / row and 256 of 2048 2055.2 -> 262.9, Zipf(1.6) lengths 32888.8 -> 1608.4
    if let Some((vr, srp)) = skew_split(v.rowptr, v.rows, avg)? {
        let np = vr.len() as i64 - 1;
        let vrp = Tmp::from_i32(&vr)?;
        let sp = sum_plan(&srp);
        let pbuf = Tmp::new((sp.slots * cn) as u64 * e)?;
        let (zero, one) = if e == 4 { (vec![0u8; 4], 1f32.to_le_bytes().to_vec()) } else { (vec![0u8; 8], 1f64.to_le_bytes().to_vec()) };
        csrmm(np, &al, &zero, vrp.0, v.colind, avals, v.perm, v.usep, v.base, bv, brs, bcs, pbuf.0, cn, 1)?;
        let ones = Tmp::from_i32(&ones_i32(sp.slots, e))?;
        for (rp, ci, first) in &sp.levels {
            let n2 = rp.len() as i64 - 1;
            let (rp, ci) = (Tmp::from_i32(rp)?, Tmp::from_i32(ci)?);
            csrmm(n2, &one, &zero, rp.0, ci.0, ones.0, rp.0, false, 0, pbuf.0, cn, 1, pbuf.0 + (*first * cn) as u64 * e, cn, 1)?;
        }
        let (rp, ci) = (Tmp::from_i32(&sp.rp)?, Tmp::from_i32(&sp.ci)?);
        return csrmm(v.rows, &one, &be, rp.0, ci.0, ones.0, rp.0, false, 0, pbuf.0, cn, 1, c.values, crs, ccs);
    }
    launch(&format!("{p}csrmm"), (v.rows * cn) as u64, &[
        i32v(v.rows), i32v(cn), Arg::Value(al), Arg::Value(be), Arg::Addr(v.rowptr), Arg::Addr(v.colind),
        Arg::Addr(avals), Arg::Addr(v.perm), i32v(v.usep as i64), i32v(v.base), Arg::Addr(bv), i32v(brs),
        i32v(bcs), Arg::Addr(c.values), i32v(crs), i32v(ccs), // adjacent threads along a row of C (sharing the row of A; simulated 4000 x 4000 ~16/row times 64
        // columns: 272 -> 47 us with B row-major, 282 -> 100 column-major); ZLUDA_SPMM_CF=0 the other way
        i32v(std::env::var("ZLUDA_SPMM_CF").ok().and_then(|v| v.parse::<i64>().ok()).unwrap_or(1)),
    ])
}

unsafe fn new_mat<T>(out: &mut *mut T, m: SpMat) -> R
where
    T: Opaque<Data = SpMat>,
{
    if m.rows < 0 || m.cols < 0 || m.nnz < 0 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    for t in [m.p0_type, m.p1_type] {
        if t != INDEX_32I && t != INDEX_64I {
            return Err(cusparseError_t::NOT_SUPPORTED);
        }
    }
    if m.base.0 > 1 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    *out = wrap(m);
    Ok(())
}

/// A CSR, CSC or COO matrix descriptor
#[allow(clippy::too_many_arguments)]
/// A new descriptor of a const matrix
unsafe fn new_const_mat(out: &mut cusparseConstSpMatDescr_t, m: SpMat) -> R {
    let mut p = std::ptr::null_mut();
    new_mat(&mut p, m)?;
    *out = p;
    Ok(())
}

fn sp_mat(format: Format, rows: i64, cols: i64, nnz: i64, p0: *const c_void, p1: *const c_void, vals: *const c_void,
          p0_type: cusparseIndexType_t, p1_type: cusparseIndexType_t, base: cusparseIndexBase_t, vtype: cudaDataType)
    -> SpMat {
    SpMat { format, rows, cols, nnz, p0: p0 as u64, p1: p1 as u64, vals: vals as u64, p0_type, p1_type, base, vtype,
            attrs: [0; 2], ext: [0; 3] }
}

// ================================================================================================= entry points

pub(crate) unsafe fn create(h: &mut cusparseHandle_t) -> cusparseStatus_t {
    if !crate::backend::use_agx() {
        return Err(fail("cuSPARSE needs ZLUDA_METAL_BACKEND=agx", cusparseError_t::NOT_SUPPORTED));
    }
    library()?;
    let data = Handle { stream: cuda_types::cuda::CUstream(std::ptr::null_mut()),
                        pointer_mode: cusparsePointerMode_t::CUSPARSE_POINTER_MODE_HOST };
    *h = Box::into_raw(Box::new(data)).cast();
    Ok(())
}

pub(crate) unsafe fn destroy(h: cusparseHandle_t) -> cusparseStatus_t {
    handle(h)?;
    drop(Box::from_raw(h as *mut Handle));
    Ok(())
}

pub(crate) unsafe fn set_stream(h: cusparseHandle_t, s: cudaStream_t) -> cusparseStatus_t {
    handle(h)?.stream = s;
    Ok(())
}

pub(crate) unsafe fn get_stream(h: cusparseHandle_t, s: &mut cudaStream_t) -> cusparseStatus_t {
    *s = handle(h)?.stream;
    Ok(())
}

pub(crate) unsafe fn set_pointer_mode(h: cusparseHandle_t, m: cusparsePointerMode_t) -> cusparseStatus_t {
    if m.0 > 1 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    handle(h)?.pointer_mode = m;
    Ok(())
}

pub(crate) unsafe fn get_pointer_mode(h: cusparseHandle_t, m: &mut cusparsePointerMode_t) -> cusparseStatus_t {
    *m = handle(h)?.pointer_mode;
    Ok(())
}

pub(crate) unsafe fn get_version(h: cusparseHandle_t, v: *mut c_int) -> cusparseStatus_t {
    handle(h)?;
    if v.is_null() {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    *v = VERSION.0 * 1000 + VERSION.1 * 100 + VERSION.2;
    Ok(())
}

pub(crate) unsafe fn get_property(kind: libraryPropertyType, v: *mut c_int) -> cusparseStatus_t {
    if v.is_null() {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    *v = match kind {
        libraryPropertyType::MAJOR_VERSION => VERSION.0,
        libraryPropertyType::MINOR_VERSION => VERSION.1,
        libraryPropertyType::PATCH_LEVEL => VERSION.2,
        _ => return Err(cusparseError_t::INVALID_VALUE),
    };
    Ok(())
}

pub(crate) unsafe fn create_csr(d: &mut cusparseSpMatDescr_t, rows: i64, cols: i64, nnz: i64, offsets: *mut c_void,
                                cols_ind: *mut c_void, vals: *mut c_void, off_type: cusparseIndexType_t,
                                ind_type: cusparseIndexType_t, base: cusparseIndexBase_t,
                                vtype: cudaDataType) -> cusparseStatus_t {
    new_mat(d, sp_mat(Format::Csr, rows, cols, nnz, offsets, cols_ind, vals, off_type, ind_type, base, vtype))
}

pub(crate) unsafe fn create_const_csr(d: &mut cusparseConstSpMatDescr_t, rows: i64, cols: i64, nnz: i64,
                                      offsets: *const c_void, cols_ind: *const c_void, vals: *const c_void,
                                      off_type: cusparseIndexType_t, ind_type: cusparseIndexType_t,
                                      base: cusparseIndexBase_t, vtype: cudaDataType) -> cusparseStatus_t {
    new_const_mat(d, sp_mat(Format::Csr, rows, cols, nnz, offsets, cols_ind, vals, off_type, ind_type, base, vtype))
}

pub(crate) unsafe fn create_csc(d: &mut cusparseSpMatDescr_t, rows: i64, cols: i64, nnz: i64, offsets: *mut c_void,
                                rows_ind: *mut c_void, vals: *mut c_void, off_type: cusparseIndexType_t,
                                ind_type: cusparseIndexType_t, base: cusparseIndexBase_t,
                                vtype: cudaDataType) -> cusparseStatus_t {
    new_mat(d, sp_mat(Format::Csc, rows, cols, nnz, offsets, rows_ind, vals, off_type, ind_type, base, vtype))
}

pub(crate) unsafe fn create_const_csc(d: &mut cusparseConstSpMatDescr_t, rows: i64, cols: i64, nnz: i64,
                                      offsets: *const c_void, rows_ind: *const c_void, vals: *const c_void,
                                      off_type: cusparseIndexType_t, ind_type: cusparseIndexType_t,
                                      base: cusparseIndexBase_t, vtype: cudaDataType) -> cusparseStatus_t {
    new_const_mat(d, sp_mat(Format::Csc, rows, cols, nnz, offsets, rows_ind, vals, off_type, ind_type, base, vtype))
}

pub(crate) unsafe fn create_coo(d: &mut cusparseSpMatDescr_t, rows: i64, cols: i64, nnz: i64, row_ind: *mut c_void,
                                col_ind: *mut c_void, vals: *mut c_void, ind_type: cusparseIndexType_t,
                                base: cusparseIndexBase_t, vtype: cudaDataType) -> cusparseStatus_t {
    new_mat(d, sp_mat(Format::Coo, rows, cols, nnz, row_ind, col_ind, vals, ind_type, ind_type, base, vtype))
}

pub(crate) unsafe fn create_const_coo(d: &mut cusparseConstSpMatDescr_t, rows: i64, cols: i64, nnz: i64,
                                      row_ind: *const c_void, col_ind: *const c_void, vals: *const c_void,
                                      ind_type: cusparseIndexType_t, base: cusparseIndexBase_t,
                                      vtype: cudaDataType) -> cusparseStatus_t {
    new_const_mat(d, sp_mat(Format::Coo, rows, cols, nnz, row_ind, col_ind, vals, ind_type, ind_type, base, vtype))
}

pub(crate) unsafe fn destroy_sp_mat(d: cusparseConstSpMatDescr_t) -> cusparseStatus_t {
    free(d.cast_mut());
    Ok(())
}

pub(crate) unsafe fn sp_mat_get_size(d: cusparseConstSpMatDescr_t, rows: *mut i64, cols: *mut i64,
                                     nnz: *mut i64) -> cusparseStatus_t {
    let d = self::d(d)?;
    if rows.is_null() || cols.is_null() || nnz.is_null() {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    (*rows, *cols, *nnz) = (d.rows, d.cols, d.nnz);
    Ok(())
}

pub(crate) unsafe fn sp_mat_get_values(d: cusparseSpMatDescr_t, v: *mut *mut c_void) -> cusparseStatus_t {
    let d = self::d(d)?;
    if v.is_null() {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    *v = d.vals as *mut c_void;
    Ok(())
}

pub(crate) unsafe fn sp_mat_set_values(d: cusparseSpMatDescr_t, v: *mut c_void) -> cusparseStatus_t {
    self::d(d)?.vals = v as u64;
    Ok(())
}

pub(crate) unsafe fn csr_set_pointers(d: cusparseSpMatDescr_t, offsets: *mut c_void, ind: *mut c_void,
                                      vals: *mut c_void) -> cusparseStatus_t {
    let d = self::d(d)?;
    (d.p0, d.p1, d.vals) = (offsets as u64, ind as u64, vals as u64);
    Ok(())
}

pub(crate) unsafe fn csc_set_pointers(d: cusparseSpMatDescr_t, offsets: *mut c_void, ind: *mut c_void,
                                      vals: *mut c_void) -> cusparseStatus_t {
    let d = self::d(d)?;
    (d.p0, d.p1, d.vals) = (offsets as u64, ind as u64, vals as u64);
    Ok(())
}

pub(crate) unsafe fn coo_set_pointers(d: cusparseSpMatDescr_t, rows: *mut c_void, cols: *mut c_void,
                                      vals: *mut c_void) -> cusparseStatus_t {
    let d = self::d(d)?;
    (d.p0, d.p1, d.vals) = (rows as u64, cols as u64, vals as u64);
    Ok(())
}

pub(crate) unsafe fn create_dn_vec(d: &mut cusparseDnVecDescr_t, size: i64, values: *mut c_void,
                                   vtype: cudaDataType) -> cusparseStatus_t {
    if size < 0 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    *d = wrap(DnVec { size, values: values as u64, vtype });
    Ok(())
}

pub(crate) unsafe fn create_const_dn_vec(d: &mut cusparseConstDnVecDescr_t, size: i64, values: *const c_void,
                                         vtype: cudaDataType) -> cusparseStatus_t {
    if size < 0 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    *d = wrap::<cusparseDnVecDescr>(DnVec { size, values: values as u64, vtype });
    Ok(())
}

pub(crate) unsafe fn destroy_dn_vec(d: cusparseConstDnVecDescr_t) -> cusparseStatus_t {
    free(d.cast_mut());
    Ok(())
}

pub(crate) unsafe fn dn_vec_get_values(d: cusparseDnVecDescr_t, v: *mut *mut c_void) -> cusparseStatus_t {
    let d = self::d(d)?;
    if v.is_null() {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    *v = d.values as *mut c_void;
    Ok(())
}

pub(crate) unsafe fn dn_vec_set_values(d: cusparseDnVecDescr_t, v: *mut c_void) -> cusparseStatus_t {
    self::d(d)?.values = v as u64;
    Ok(())
}

pub(crate) unsafe fn create_dn_mat(d: &mut cusparseDnMatDescr_t, rows: i64, cols: i64, ld: i64, values: *mut c_void,
                                   vtype: cudaDataType, order: cusparseOrder_t) -> cusparseStatus_t {
    let lead = if order == ORDER_ROW { cols } else { rows };
    if rows < 0 || cols < 0 || ld < lead.max(1) || (order != ORDER_ROW && order != ORDER_COL) {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    *d = wrap(DnMat { rows, cols, ld, values: values as u64, vtype, order });
    Ok(())
}

pub(crate) unsafe fn create_const_dn_mat(d: &mut cusparseConstDnMatDescr_t, rows: i64, cols: i64, ld: i64,
                                         values: *const c_void, vtype: cudaDataType,
                                         order: cusparseOrder_t) -> cusparseStatus_t {
    let mut m = std::ptr::null_mut();
    create_dn_mat(&mut m, rows, cols, ld, values.cast_mut(), vtype, order)?;
    *d = m;
    Ok(())
}

pub(crate) unsafe fn destroy_dn_mat(d: cusparseConstDnMatDescr_t) -> cusparseStatus_t {
    free(d.cast_mut());
    Ok(())
}

pub(crate) unsafe fn dn_mat_get_values(d: cusparseDnMatDescr_t, v: *mut *mut c_void) -> cusparseStatus_t {
    let d = self::d(d)?;
    if v.is_null() {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    *v = d.values as *mut c_void;
    Ok(())
}

pub(crate) unsafe fn dn_mat_set_values(d: cusparseDnMatDescr_t, v: *mut c_void) -> cusparseStatus_t {
    self::d(d)?.values = v as u64;
    Ok(())
}

pub(crate) unsafe fn sp_m_v_buffer_size(h: cusparseHandle_t, _op: cusparseOperation_t, _alpha: *const c_void,
                                        _a: cusparseConstSpMatDescr_t, _x: cusparseConstDnVecDescr_t,
                                        _beta: *const c_void, _y: cusparseDnVecDescr_t, _compute: cudaDataType,
                                        _alg: cusparseSpMVAlg_t, size: *mut usize) -> cusparseStatus_t {
    handle(h)?;
    if size.is_null() {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    *size = 0;
    Ok(())
}

pub(crate) unsafe fn sp_m_v_preprocess(h: cusparseHandle_t, _op: cusparseOperation_t, _alpha: *const c_void,
                                       _a: cusparseConstSpMatDescr_t, _x: cusparseConstDnVecDescr_t,
                                       _beta: *const c_void, _y: cusparseDnVecDescr_t, _compute: cudaDataType,
                                       _alg: cusparseSpMVAlg_t, _buffer: *mut c_void) -> cusparseStatus_t {
    handle(h)?;
    Ok(())
}

pub(crate) unsafe fn sp_m_v(h: cusparseHandle_t, op: cusparseOperation_t, alpha: *const c_void,
                            a: cusparseConstSpMatDescr_t, x: cusparseConstDnVecDescr_t, beta: *const c_void,
                            y: cusparseDnVecDescr_t, compute: cudaDataType, _alg: cusparseSpMVAlg_t,
                            _buffer: *mut c_void) -> cusparseStatus_t {
    spmv(h, op, alpha, a, x, beta, y, compute)
}

pub(crate) unsafe fn sp_m_m_buffer_size(h: cusparseHandle_t, _opa: cusparseOperation_t, _opb: cusparseOperation_t,
                                        _alpha: *const c_void, _a: cusparseConstSpMatDescr_t,
                                        _b: cusparseConstDnMatDescr_t, _beta: *const c_void, _c: cusparseDnMatDescr_t,
                                        _compute: cudaDataType, _alg: cusparseSpMMAlg_t,
                                        size: *mut usize) -> cusparseStatus_t {
    handle(h)?;
    if size.is_null() {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    *size = 0;
    Ok(())
}

pub(crate) unsafe fn sp_m_m_preprocess(h: cusparseHandle_t, _opa: cusparseOperation_t, _opb: cusparseOperation_t,
                                       _alpha: *const c_void, _a: cusparseConstSpMatDescr_t,
                                       _b: cusparseConstDnMatDescr_t, _beta: *const c_void, _c: cusparseDnMatDescr_t,
                                       _compute: cudaDataType, _alg: cusparseSpMMAlg_t,
                                       _buffer: *mut c_void) -> cusparseStatus_t {
    handle(h)?;
    Ok(())
}

pub(crate) unsafe fn sp_m_m(h: cusparseHandle_t, opa: cusparseOperation_t, opb: cusparseOperation_t,
                            alpha: *const c_void, a: cusparseConstSpMatDescr_t, b: cusparseConstDnMatDescr_t,
                            beta: *const c_void, c: cusparseDnMatDescr_t, compute: cudaDataType,
                            _alg: cusparseSpMMAlg_t, _buffer: *mut c_void) -> cusparseStatus_t {
    spmm(h, opa, opb, alpha, a, b, beta, c, compute)
}

pub(crate) unsafe fn xcoo2csr(h: cusparseHandle_t, coo_rows: *const c_int, nnz: c_int, m: c_int, csr_ptr: *mut c_int,
                              base: cusparseIndexBase_t) -> cusparseStatus_t {
    handle(h)?;
    if nnz < 0 || m < 0 || base.0 > 1 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    // the row indices are sorted (cuSPARSE's requirement): offsets by counting
    let rows = read_idx(coo_rows as u64, nnz as i64, INDEX_32I)?;
    let b = base.0 as i64;
    let mut ptr = vec![0i64; m as usize + 1];
    for r in rows {
        let r = r - b;
        if r < 0 || r >= m as i64 {
            return Err(cusparseError_t::INVALID_VALUE);
        }
        ptr[r as usize + 1] += 1;
    }
    for k in 0..m as usize {
        ptr[k + 1] += ptr[k];
    }
    write_i32(csr_ptr as u64, &ptr.into_iter().map(|x| x + b).collect::<Vec<_>>())
}

pub(crate) unsafe fn xcsr2coo(h: cusparseHandle_t, csr_ptr: *const c_int, nnz: c_int, m: c_int, coo_rows: *mut c_int,
                              base: cusparseIndexBase_t) -> cusparseStatus_t {
    handle(h)?;
    if nnz < 0 || m < 0 || base.0 > 1 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let ptr = read_idx(csr_ptr as u64, m as i64 + 1, INDEX_32I)?;
    let b = base.0 as i64;
    let mut rows = vec![0i64; nnz as usize];
    for r in 0..m as usize {
        let (s, e) = ((ptr[r] - b).max(0), (ptr[r + 1] - b).min(nnz as i64));
        for k in s..e {
            rows[k as usize] = r as i64 + b;
        }
    }
    write_i32(coo_rows as u64, &rows)
}

pub(crate) unsafe fn get_error_name(s: cusparseStatus_t) -> *const c_char {
    (match s {
        Ok(()) => "CUSPARSE_STATUS_SUCCESS\0",
        Err(cusparseError_t::NOT_INITIALIZED) => "CUSPARSE_STATUS_NOT_INITIALIZED\0",
        Err(cusparseError_t::ALLOC_FAILED) => "CUSPARSE_STATUS_ALLOC_FAILED\0",
        Err(cusparseError_t::INVALID_VALUE) => "CUSPARSE_STATUS_INVALID_VALUE\0",
        Err(cusparseError_t::ARCH_MISMATCH) => "CUSPARSE_STATUS_ARCH_MISMATCH\0",
        Err(cusparseError_t::EXECUTION_FAILED) => "CUSPARSE_STATUS_EXECUTION_FAILED\0",
        Err(cusparseError_t::INTERNAL_ERROR) => "CUSPARSE_STATUS_INTERNAL_ERROR\0",
        Err(cusparseError_t::NOT_SUPPORTED) => "CUSPARSE_STATUS_NOT_SUPPORTED\0",
        Err(_) => "CUSPARSE_STATUS_UNKNOWN\0",
    })
    .as_ptr() as *const c_char
}

pub(crate) unsafe fn get_error_string(s: cusparseStatus_t) -> *const c_char {
    get_error_name(s)
}

#[cfg(test)]
mod tests {
    use super::csr_of;

    #[test]
    fn counting_sort_is_stable() {
        let (p, c, m) = csr_of(3, [(2, 0), (0, 1), (2, 2), (0, 0)].into_iter(), 4).unwrap();
        assert_eq!(p, vec![0, 2, 2, 4]);
        assert_eq!(c, vec![1, 0, 0, 2]);
        assert_eq!(m, vec![1, 3, 0, 2]);
    }
}

mod band;
mod blocked;
mod extra;
mod sddmm;
mod spgemm;
mod trsv;
pub(crate) use extra::legacy_descr;
use {band::*, blocked::*, extra::*, sddmm::*, spgemm::*, trsv::*};
