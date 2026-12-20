//! The conversions between the CUDA types and HIP's / the ROCm libraries' (the `hip` feature)
use super::*;
use hip_runtime_sys::*;
use hipblaslt_sys::*;
use miopen_sys::*;
use rocblas_sys::*;
use rocsparse_sys::*;

impl CudaErrorType for rocblas_error {
    const INVALID_VALUE: Self = Self::invalid_value;
    const NOT_SUPPORTED: Self = Self::not_implemented;
}

impl CudaErrorType for miopen_sys::miopenError_t {
    const INVALID_VALUE: Self = Self::InvalidValue;
    const NOT_SUPPORTED: Self = Self::NotImplemented;
}

impl CudaErrorType for rocsparse_error {
    const INVALID_VALUE: Self = Self::invalid_value;
    const NOT_SUPPORTED: Self = Self::not_implemented;
}

macro_rules! from_cuda_transmute {
    ($($from:ty => $to:ty),*) => {
        $(
            #[cfg(target_pointer_width = "64")]
            impl<'a, E: CudaErrorType> FromCuda<'a, $from, E> for $to {
                fn from_cuda(x: &'a $from) -> Result<Self, E> {
                    Ok(unsafe { std::mem::transmute(*x) })
                }
            }

            impl<'a, E: CudaErrorType> FromCuda<'a, *mut $from, E> for &'a mut $to {
                fn from_cuda(x: &'a *mut $from) -> Result<Self, E> {
                    match unsafe { x.cast::<$to>().as_mut() } {
                        Some(x) => Ok(x),
                        None => Err(E::INVALID_VALUE),
                    }
                }
            }

            impl<'a, E: CudaErrorType> FromCuda<'a, *const $from, E> for * const $to {
                fn from_cuda(x: &'a *const $from) -> Result<Self, E> {
                    Ok(x.cast::<$to>())
                }
            }

            impl<'a, E: CudaErrorType> FromCuda<'a, *mut $from, E> for * mut $to {
                fn from_cuda(x: &'a *mut $from) -> Result<Self, E> {
                    Ok(x.cast::<$to>())
                }
            }

            impl<'a, E: CudaErrorType> FromCuda<'a, *mut *const $from, E> for *mut *const $to {
                fn from_cuda(x: &'a *mut *const $from) -> Result<Self, E> {
                    Ok(x.cast::<*const $to>())
                }
            }

            impl<'a, E: CudaErrorType> FromCuda<'a, *const $from, E> for &'a $to {
                fn from_cuda(x: &'a *const $from) -> Result<Self, E> {
                    match unsafe { x.cast::<$to>().as_ref() } {
                        Some(x) => Ok(x),
                        None => Err(E::INVALID_VALUE),
                    }
                }
            }
        )*
    };
}

from_cuda_transmute!(
    CUuuid => hipUUID,
    CUstream => hipStream_t,
    CUpointer_attribute => hipPointer_attribute,
    CUdeviceptr_v2 => hipDeviceptr_t,
    CUevent => hipEvent_t,
    // This is safe because HIP's enum is the subset of CUDA's enum and
    // this type is used purely as a function result
    CUstreamCaptureStatus => hipStreamCaptureStatus,
    CUgraph => hipGraph_t,
    CUstreamCaptureMode => hipStreamCaptureMode,
    CUgraphNode => hipGraphNode_t,
    CUgraphExec => hipGraphExec_t,
    cublasLtMatmulDesc_t => hipblasLtMatmulDesc_t,
    cublasLtMatmulPreference_t => hipblasLtMatmulPreference_t,
    cublasLtMatrixLayout_t => hipblasLtMatrixLayout_t,
    cublasPointerMode_t => rocblas_pointer_mode,
    cudnn9::cudnnTensorDescriptor_t => miopenTensorDescriptor_t,
    cudnn9::cudnnFilterDescriptor_t => miopenTensorDescriptor_t,
    cudnn9::cudnnConvolutionDescriptor_t => miopenConvolutionDescriptor_t,
    cudnn9::cudnnDropoutDescriptor_t => miopenDropoutDescriptor_t,
    cusparseHandle_t => rocsparse_handle,
    cusparseMatrixType_t => rocsparse_matrix_type,
    cusparseConstSpMatDescr_t => rocsparse_const_spmat_descr,
    cusparseDnMatDescr_t => rocsparse_dnmat_descr,
    cusparseConstDnMatDescr_t => rocsparse_const_dnmat_descr,
    cusparseIndexType_t => rocsparse_indextype,
    cusparseIndexBase_t => rocsparse_index_base,
    cusparseMatDescr_t => rocsparse_mat_descr,
    CUtexObject => hipTextureObject_t,
    CUDA_RESOURCE_DESC => HIP_RESOURCE_DESC,
    CUDA_TEXTURE_DESC => HIP_TEXTURE_DESC,
    CUDA_RESOURCE_VIEW_DESC => HIP_RESOURCE_VIEW_DESC,
    CUarray => hipArray_t,
    CUDA_ARRAY_DESCRIPTOR => HIP_ARRAY_DESCRIPTOR,
    CUDA_ARRAY3D_DESCRIPTOR => HIP_ARRAY3D_DESCRIPTOR,
    CUtexref => *mut textureReference,
    CUarray_format => hipArray_Format,
    CUaddress_mode => hipTextureAddressMode,
    CUfilter_mode => hipTextureFilterMode,
    cufftType_t => hipfft_sys::hipfftType,
    CUgraphicsResource => hipGraphicsResource_t
);

impl<'a, E: CudaErrorType> FromCuda<'a, *const CUDA_MEMCPY3D, E> for HIP_MEMCPY3D {
    fn from_cuda(memcpy: &'a *const CUDA_MEMCPY3D) -> Result<Self, E> {
        let memcpy = unsafe { memcpy.as_ref() }.ok_or(E::INVALID_VALUE)?;
        Ok(HIP_MEMCPY3D {
            srcXInBytes: memcpy.srcXInBytes,
            srcY: memcpy.srcY,
            srcZ: memcpy.srcZ,
            srcLOD: memcpy.srcLOD,
            srcMemoryType: from_memory_type(memcpy.srcMemoryType)?,
            srcHost: memcpy.srcHost,
            srcDevice: hipDeviceptr_t(memcpy.srcDevice.0),
            srcArray: memcpy.srcArray as hipArray_t,
            srcPitch: memcpy.srcPitch,
            srcHeight: memcpy.srcHeight,
            dstXInBytes: memcpy.dstXInBytes,
            dstY: memcpy.dstY,
            dstZ: memcpy.dstZ,
            dstLOD: memcpy.dstLOD,
            dstMemoryType: from_memory_type(memcpy.dstMemoryType)?,
            dstHost: memcpy.dstHost,
            dstDevice: hipDeviceptr_t(memcpy.dstDevice.0),
            dstArray: memcpy.dstArray as hipArray_t,
            dstPitch: memcpy.dstPitch,
            dstHeight: memcpy.dstHeight,
            WidthInBytes: memcpy.WidthInBytes,
            Height: memcpy.Height,
            Depth: memcpy.Depth,
        })
    }
}

fn from_memory_type<E: CudaErrorType>(cuda: CUmemorytype) -> Result<hipMemoryType, E> {
    Ok(match cuda {
        CUmemorytype::CU_MEMORYTYPE_HOST => hipMemoryType::hipMemoryTypeHost,
        CUmemorytype::CU_MEMORYTYPE_DEVICE => hipMemoryType::hipMemoryTypeDevice,
        CUmemorytype::CU_MEMORYTYPE_ARRAY => hipMemoryType::hipMemoryTypeArray,
        CUmemorytype::CU_MEMORYTYPE_UNIFIED => hipMemoryType::hipMemoryTypeUnified,
        _ => return Err(E::NOT_SUPPORTED),
    })
}

impl<'a, E: CudaErrorType> FromCuda<'a, cusparseSpMMAlg_t, E> for rocsparse_spmm_alg {
    fn from_cuda(alg: &'a cusparseSpMMAlg_t) -> Result<Self, E> {
        Ok(match *alg {
            cusparseSpMMAlg_t::CUSPARSE_SPMM_BLOCKED_ELL_ALG1 => {
                rocsparse_spmm_alg::rocsparse_spmm_alg_default
            }
            cusparseSpMMAlg_t::CUSPARSE_SPMM_BSR_ALG1 => rocsparse_spmm_alg::rocsparse_spmm_alg_bsr,
            _ => rocsparse_spmm_alg::rocsparse_spmm_alg_default,
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cusparseOperation_t, E> for rocsparse_operation {
    fn from_cuda(operation: &'a cusparseOperation_t) -> Result<Self, E> {
        Ok(match *operation {
            cusparseOperation_t::CUSPARSE_OPERATION_NON_TRANSPOSE => {
                rocsparse_operation::rocsparse_operation_none
            }
            cusparseOperation_t::CUSPARSE_OPERATION_TRANSPOSE => {
                rocsparse_operation::rocsparse_operation_transpose
            }
            cusparseOperation_t::CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE => {
                rocsparse_operation::rocsparse_operation_conjugate_transpose
            }
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cusparseOrder_t, E> for rocsparse_order {
    fn from_cuda(order: &'a cusparseOrder_t) -> Result<Self, E> {
        Ok(match *order {
            cusparseOrder_t::CUSPARSE_ORDER_COL => rocsparse_order::rocsparse_order_column,
            cusparseOrder_t::CUSPARSE_ORDER_ROW => rocsparse_order::rocsparse_order_row,
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, CUjit_option, E> for hipJitOption {
    fn from_cuda(option: &'a CUjit_option) -> Result<Self, E> {
        Ok(match *option {
            CUjit_option::CU_JIT_MAX_REGISTERS => hipJitOption::hipJitOptionMaxRegisters,
            CUjit_option::CU_JIT_THREADS_PER_BLOCK => hipJitOption::hipJitOptionThreadsPerBlock,
            CUjit_option::CU_JIT_WALL_TIME => hipJitOption::hipJitOptionWallTime,
            CUjit_option::CU_JIT_INFO_LOG_BUFFER => hipJitOption::hipJitOptionInfoLogBuffer,
            CUjit_option::CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES => {
                hipJitOption::hipJitOptionInfoLogBufferSizeBytes
            }
            CUjit_option::CU_JIT_ERROR_LOG_BUFFER => hipJitOption::hipJitOptionErrorLogBuffer,
            CUjit_option::CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES => {
                hipJitOption::hipJitOptionErrorLogBufferSizeBytes
            }
            CUjit_option::CU_JIT_OPTIMIZATION_LEVEL => hipJitOption::hipJitOptionOptimizationLevel,
            CUjit_option::CU_JIT_TARGET_FROM_CUCONTEXT => {
                hipJitOption::hipJitOptionTargetFromContext
            }
            CUjit_option::CU_JIT_TARGET => hipJitOption::hipJitOptionTarget,
            CUjit_option::CU_JIT_FALLBACK_STRATEGY => hipJitOption::hipJitOptionFallbackStrategy,
            CUjit_option::CU_JIT_GENERATE_DEBUG_INFO => hipJitOption::hipJitOptionGenerateDebugInfo,
            CUjit_option::CU_JIT_LOG_VERBOSE => hipJitOption::hipJitOptionLogVerbose,
            CUjit_option::CU_JIT_GENERATE_LINE_INFO => hipJitOption::hipJitOptionGenerateLineInfo,
            CUjit_option::CU_JIT_CACHE_MODE => hipJitOption::hipJitOptionCacheMode,
            CUjit_option::CU_JIT_NEW_SM3X_OPT => hipJitOption::hipJitOptionSm3xOpt,
            CUjit_option::CU_JIT_FAST_COMPILE => hipJitOption::hipJitOptionFastCompile,
            CUjit_option::CU_JIT_GLOBAL_SYMBOL_NAMES => hipJitOption::hipJitOptionGlobalSymbolNames,
            CUjit_option::CU_JIT_GLOBAL_SYMBOL_ADDRESSES => {
                hipJitOption::hipJitOptionGlobalSymbolAddresses
            }
            CUjit_option::CU_JIT_GLOBAL_SYMBOL_COUNT => hipJitOption::hipJitOptionGlobalSymbolCount,
            CUjit_option::CU_JIT_LTO => hipJitOption::hipJitOptionLto,
            CUjit_option::CU_JIT_FTZ => hipJitOption::hipJitOptionFtz,
            CUjit_option::CU_JIT_PREC_DIV => hipJitOption::hipJitOptionPrecDiv,
            CUjit_option::CU_JIT_PREC_SQRT => hipJitOption::hipJitOptionPrecSqrt,
            CUjit_option::CU_JIT_FMA => hipJitOption::hipJitOptionFma,
            CUjit_option::CU_JIT_POSITION_INDEPENDENT_CODE => {
                hipJitOption::hipJitOptionPositionIndependentCode
            }
            CUjit_option::CU_JIT_MIN_CTA_PER_SM => hipJitOption::hipJitOptionMinCTAPerSM,
            CUjit_option::CU_JIT_MAX_THREADS_PER_BLOCK => {
                hipJitOption::hipJitOptionMaxThreadsPerBlock
            }
            CUjit_option::CU_JIT_OVERRIDE_DIRECTIVE_VALUES => {
                hipJitOption::hipJitOptionOverrideDirectiveValues
            }
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cudaDataType, E> for rocsparse_datatype {
    fn from_cuda(type_: &'a cudaDataType) -> Result<Self, E> {
        Ok(match *type_ {
            cudaDataType::CUDA_R_32F => rocsparse_datatype::rocsparse_datatype_f32_r,
            cudaDataType::CUDA_R_64F => rocsparse_datatype::rocsparse_datatype_f64_r,
            cudaDataType::CUDA_C_32F => rocsparse_datatype::rocsparse_datatype_f32_c,
            cudaDataType::CUDA_C_64F => rocsparse_datatype::rocsparse_datatype_f64_c,
            cudaDataType::CUDA_R_8I => rocsparse_datatype::rocsparse_datatype_i8_r,
            cudaDataType::CUDA_R_8U => rocsparse_datatype::rocsparse_datatype_u8_r,
            cudaDataType::CUDA_R_32I => rocsparse_datatype::rocsparse_datatype_i32_r,
            cudaDataType::CUDA_R_32U => rocsparse_datatype::rocsparse_datatype_u32_r,
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, CUlimit, E> for hipLimit_t {
    fn from_cuda(limit: &'a CUlimit) -> Result<Self, E> {
        Ok(match *limit {
            CUlimit::CU_LIMIT_STACK_SIZE => hipLimit_t::hipLimitStackSize,
            CUlimit::CU_LIMIT_PRINTF_FIFO_SIZE => hipLimit_t::hipLimitPrintfFifoSize,
            CUlimit::CU_LIMIT_MALLOC_HEAP_SIZE => hipLimit_t::hipLimitMallocHeapSize,
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cublasOperation_t, E> for rocblas_operation {
    fn from_cuda(t: &'a cublasOperation_t) -> Result<Self, E> {
        Ok(match *t {
            cublasOperation_t::CUBLAS_OP_N => rocblas_operation::rocblas_operation_none,
            cublasOperation_t::CUBLAS_OP_T => rocblas_operation::rocblas_operation_transpose,
            cublasOperation_t::CUBLAS_OP_C => {
                rocblas_operation::rocblas_operation_conjugate_transpose
            }
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cublasMath_t, E> for rocblas_math_mode {
    fn from_cuda(mode: &'a cublasMath_t) -> Result<Self, E> {
        Ok(match *mode {
            cublasMath_t::CUBLAS_DEFAULT_MATH => rocblas_math_mode_::rocblas_default_math,
            cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH => rocblas_math_mode::rocblas_xf32_xdl_math_op,
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, rocblas_math_mode, E> for cublasMath_t {
    fn from_cuda(mode: &'a rocblas_math_mode) -> Result<Self, E> {
        Ok(match *mode {
            rocblas_math_mode_::rocblas_default_math => cublasMath_t::CUBLAS_DEFAULT_MATH,
            rocblas_math_mode::rocblas_xf32_xdl_math_op => cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH,
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cuda_types::cublas::cudaDataType, E> for rocblas_datatype {
    fn from_cuda(mode: &'a cuda_types::cublas::cudaDataType) -> Result<Self, E> {
        Ok(match *mode {
            cudaDataType_t::CUDA_R_16F => rocblas_datatype::rocblas_datatype_f16_r,
            cudaDataType_t::CUDA_R_32F => rocblas_datatype::rocblas_datatype_f32_r,
            cudaDataType_t::CUDA_R_64F => rocblas_datatype::rocblas_datatype_f64_r,
            cudaDataType_t::CUDA_C_16F => rocblas_datatype::rocblas_datatype_f16_c,
            cudaDataType_t::CUDA_C_32F => rocblas_datatype::rocblas_datatype_f32_c,
            cudaDataType_t::CUDA_C_64F => rocblas_datatype::rocblas_datatype_f64_c,
            cudaDataType_t::CUDA_R_8I => rocblas_datatype::rocblas_datatype_i8_r,
            cudaDataType_t::CUDA_R_8U => rocblas_datatype::rocblas_datatype_u8_r,
            cudaDataType_t::CUDA_R_32I => rocblas_datatype::rocblas_datatype_i32_r,
            cudaDataType_t::CUDA_R_32U => rocblas_datatype::rocblas_datatype_u32_r,
            cudaDataType_t::CUDA_C_8I => rocblas_datatype::rocblas_datatype_i8_c,
            cudaDataType_t::CUDA_C_8U => rocblas_datatype::rocblas_datatype_u8_c,
            cudaDataType_t::CUDA_C_32I => rocblas_datatype::rocblas_datatype_i32_c,
            cudaDataType_t::CUDA_C_32U => rocblas_datatype::rocblas_datatype_u32_c,
            cudaDataType_t::CUDA_R_16BF => rocblas_datatype::rocblas_datatype_bf16_r,
            cudaDataType_t::CUDA_C_16BF => rocblas_datatype::rocblas_datatype_bf16_c,
            cudaDataType_t::CUDA_R_8F_UE4M3 => rocblas_datatype::rocblas_datatype_f8_r,
            cudaDataType_t::CUDA_R_8F_E5M2 => rocblas_datatype::rocblas_datatype_bf8_r,
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cuda_types::cublas::cublasComputeType_t, E>
    for rocblas_computetype
{
    fn from_cuda(mode: &'a cuda_types::cublas::cublasComputeType_t) -> Result<Self, E> {
        Ok(match *mode {
            cublasComputeType_t::CUBLAS_COMPUTE_32F => {
                rocblas_computetype::rocblas_compute_type_f32
            }
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cuda_types::cublas::cublasComputeType_t, E>
    for rocblas_datatype
{
    fn from_cuda(mode: &'a cuda_types::cublas::cublasComputeType_t) -> Result<Self, E> {
        Ok(match *mode {
            cublasComputeType_t::CUBLAS_COMPUTE_16F => rocblas_datatype::rocblas_datatype_f16_r,
            cublasComputeType_t::CUBLAS_COMPUTE_32F => rocblas_datatype::rocblas_datatype_f32_r,
            cublasComputeType_t::CUBLAS_COMPUTE_64F => rocblas_datatype::rocblas_datatype_f64_r,
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cuda_types::cublas::cublasGemmAlgo_t, E>
    for rocblas_gemm_algo
{
    fn from_cuda(_: &'a cuda_types::cublas::cublasGemmAlgo_t) -> Result<Self, E> {
        Ok(rocblas_gemm_algo::rocblas_gemm_algo_standard)
    }
}

// These have the same values, so it might be okay to use from_cuda_transmute
impl<'a, E: CudaErrorType> FromCuda<'a, cudaDataType, E> for hipDataType {
    fn from_cuda(t: &'a cudaDataType) -> Result<Self, E> {
        Ok(match *t {
            cudaDataType::CUDA_R_16F => hipDataType::HIP_R_16F,
            cudaDataType::CUDA_C_16F => hipDataType::HIP_C_16F,
            cudaDataType::CUDA_R_16BF => hipDataType::HIP_R_16BF,
            cudaDataType::CUDA_C_16BF => hipDataType::HIP_C_16BF,
            cudaDataType::CUDA_R_32F => hipDataType::HIP_R_32F,
            cudaDataType::CUDA_C_32F => hipDataType::HIP_C_32F,
            cudaDataType::CUDA_R_64F => hipDataType::HIP_R_64F,
            cudaDataType::CUDA_C_64F => hipDataType::HIP_C_64F,
            cudaDataType::CUDA_R_8I => hipDataType::HIP_R_8I,
            cudaDataType::CUDA_C_8I => hipDataType::HIP_C_8I,
            cudaDataType::CUDA_R_8U => hipDataType::HIP_R_8U,
            cudaDataType::CUDA_C_8U => hipDataType::HIP_C_8U,
            cudaDataType::CUDA_R_32I => hipDataType::HIP_R_32I,
            cudaDataType::CUDA_C_32I => hipDataType::HIP_C_32I,
            cudaDataType::CUDA_R_8F_E4M3 => hipDataType::HIP_R_8F_E4M3,
            cudaDataType::CUDA_R_8F_E5M2 => hipDataType::HIP_R_8F_E5M2,
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cublasComputeType_t, E> for hipblasComputeType_t {
    fn from_cuda(t: &'a cublasComputeType_t) -> Result<Self, E> {
        Ok(match *t {
            cublasComputeType_t::CUBLAS_COMPUTE_16F => hipblasComputeType_t::HIPBLAS_COMPUTE_16F,
            cublasComputeType_t::CUBLAS_COMPUTE_16F_PEDANTIC => {
                hipblasComputeType_t::HIPBLAS_COMPUTE_16F_PEDANTIC
            }
            cublasComputeType_t::CUBLAS_COMPUTE_32F => hipblasComputeType_t::HIPBLAS_COMPUTE_32F,
            cublasComputeType_t::CUBLAS_COMPUTE_32F_PEDANTIC => {
                hipblasComputeType_t::HIPBLAS_COMPUTE_32F_PEDANTIC
            }
            cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_16F => {
                hipblasComputeType_t::HIPBLAS_COMPUTE_32F_FAST_16F
            }
            cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_16BF => {
                hipblasComputeType_t::HIPBLAS_COMPUTE_32F_FAST_16BF
            }
            cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32 => {
                hipblasComputeType_t::HIPBLAS_COMPUTE_32F_FAST_TF32
            }
            cublasComputeType_t::CUBLAS_COMPUTE_64F => hipblasComputeType_t::HIPBLAS_COMPUTE_64F,
            cublasComputeType_t::CUBLAS_COMPUTE_64F_PEDANTIC => {
                hipblasComputeType_t::HIPBLAS_COMPUTE_64F_PEDANTIC
            }
            cublasComputeType_t::CUBLAS_COMPUTE_32I => hipblasComputeType_t::HIPBLAS_COMPUTE_32I,
            cublasComputeType_t::CUBLAS_COMPUTE_32I_PEDANTIC => {
                hipblasComputeType_t::HIPBLAS_COMPUTE_32I_PEDANTIC
            }
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cublasLtMatmulDescAttributes_t, E>
    for hipblasLtMatmulDescAttributes_t
{
    fn from_cuda(t: &'a cuda_types::cublaslt::cublasLtMatmulDescAttributes_t) -> Result<Self, E> {
        Ok(match *t {
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA => {
                hipblasLtMatmulDescAttributes_t::HIPBLASLT_MATMUL_DESC_TRANSA
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB => {
                hipblasLtMatmulDescAttributes_t::HIPBLASLT_MATMUL_DESC_TRANSB
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE => {
                hipblasLtMatmulDescAttributes_t::HIPBLASLT_MATMUL_DESC_EPILOGUE
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER => {
                hipblasLtMatmulDescAttributes_t::HIPBLASLT_MATMUL_DESC_BIAS_POINTER
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE => {
                hipblasLtMatmulDescAttributes_t::HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER => {
                hipblasLtMatmulDescAttributes_t::HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER => {
                hipblasLtMatmulDescAttributes_t::HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_C_SCALE_POINTER => {
                hipblasLtMatmulDescAttributes_t::HIPBLASLT_MATMUL_DESC_C_SCALE_POINTER
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_D_SCALE_POINTER => {
                hipblasLtMatmulDescAttributes_t::HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER => {
                hipblasLtMatmulDescAttributes_t::HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER => {
                hipblasLtMatmulDescAttributes_t::HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD => {
                hipblasLtMatmulDescAttributes_t::HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE => {
                hipblasLtMatmulDescAttributes_t::HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_POINTER_MODE => {
                hipblasLtMatmulDescAttributes_t::HIPBLASLT_MATMUL_DESC_POINTER_MODE
            }
            cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_AMAX_D_POINTER => {
                hipblasLtMatmulDescAttributes_t::HIPBLASLT_MATMUL_DESC_AMAX_D_POINTER
            }
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cublasLtMatrixLayoutAttribute_t, E>
    for hipblasLtMatrixLayoutAttribute_t
{
    fn from_cuda(t: &'a cublasLtMatrixLayoutAttribute_t) -> Result<Self, E> {
        Ok(match *t {
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_TYPE => {
                hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_TYPE
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_ORDER => {
                hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_ROWS => {
                hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ROWS
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_COLS => {
                hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_COLS
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_LD => {
                hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_LD
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT => {
                hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT
            }
            cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET => {
                hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET
            }
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cublasLtMatmulPreferenceAttributes_t, E>
    for hipblasLtMatmulPreferenceAttributes_t
{
    fn from_cuda(t: &'a cublasLtMatmulPreferenceAttributes_t) -> Result<Self, E> {
        Ok(match *t {
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_SEARCH_MODE => {
                hipblasLtMatmulPreferenceAttributes_t::HIPBLASLT_MATMUL_PREF_SEARCH_MODE
            }
            cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES => {
                hipblasLtMatmulPreferenceAttributes_t::HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
            }
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, *const cublasLtMatmulAlgo_t, E> for hipblasLtMatmulAlgo_t {
    fn from_cuda(t: &'a *const cublasLtMatmulAlgo_t) -> Result<Self, E> {
        // We assume the algo came from hip_algo_to_cuda so we can discard the last six bytes
        let cuda_algo = match unsafe { t.as_ref() } {
            Some(algo) => algo,
            None => return Err(E::INVALID_VALUE),
        };
        let mut hip = hipblasLtMatmulAlgo_t {
            data: [0; 16],
            max_workspace_bytes: cuda_algo.data[2] as usize,
        };
        hip.data[..8].copy_from_slice(&cuda_algo.data[0].to_ne_bytes());
        hip.data[8..].copy_from_slice(&cuda_algo.data[1].to_ne_bytes());
        Ok(hip)
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cublasOperation_t, E> for hipblasOperation_t {
    fn from_cuda(t: &'a cublasOperation_t) -> Result<Self, E> {
        Ok(match *t {
            cublasOperation_t::CUBLAS_OP_N => hipblasOperation_t::HIPBLAS_OP_N,
            cublasOperation_t::CUBLAS_OP_T => hipblasOperation_t::HIPBLAS_OP_T,
            cublasOperation_t::CUBLAS_OP_C => hipblasOperation_t::HIPBLAS_OP_C,
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cublasLtEpilogue_t, E> for hipblasLtEpilogue_t {
    fn from_cuda(t: &'a cublasLtEpilogue_t) -> Result<Self, E> {
        Ok(match *t {
            cublasLtEpilogue_t::CUBLASLT_EPILOGUE_DEFAULT => {
                hipblasLtEpilogue_t::HIPBLASLT_EPILOGUE_DEFAULT
            }
            cublasLtEpilogue_t::CUBLASLT_EPILOGUE_RELU => {
                hipblasLtEpilogue_t::HIPBLASLT_EPILOGUE_RELU
            }
            cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS => {
                hipblasLtEpilogue_t::HIPBLASLT_EPILOGUE_BIAS
            }
            cublasLtEpilogue_t::CUBLASLT_EPILOGUE_RELU_BIAS => {
                hipblasLtEpilogue_t::HIPBLASLT_EPILOGUE_RELU_BIAS
            }
            cublasLtEpilogue_t::CUBLASLT_EPILOGUE_GELU => {
                hipblasLtEpilogue_t::HIPBLASLT_EPILOGUE_GELU
            }
            cublasLtEpilogue_t::CUBLASLT_EPILOGUE_GELU_AUX => {
                hipblasLtEpilogue_t::HIPBLASLT_EPILOGUE_GELU_AUX
            }
            cublasLtEpilogue_t::CUBLASLT_EPILOGUE_GELU_BIAS => {
                hipblasLtEpilogue_t::HIPBLASLT_EPILOGUE_GELU_BIAS
            }
            cublasLtEpilogue_t::CUBLASLT_EPILOGUE_GELU_AUX_BIAS => {
                hipblasLtEpilogue_t::HIPBLASLT_EPILOGUE_GELU_AUX_BIAS
            }
            cublasLtEpilogue_t::CUBLASLT_EPILOGUE_DGELU => {
                hipblasLtEpilogue_t::HIPBLASLT_EPILOGUE_DGELU
            }
            cublasLtEpilogue_t::CUBLASLT_EPILOGUE_DGELU_BGRAD => {
                hipblasLtEpilogue_t::HIPBLASLT_EPILOGUE_DGELU_BGRAD
            }
            cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BGRADA => {
                hipblasLtEpilogue_t::HIPBLASLT_EPILOGUE_BGRADA
            }
            cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BGRADB => {
                hipblasLtEpilogue_t::HIPBLASLT_EPILOGUE_BGRADB
            }
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, *mut cublasLtMatmulHeuristicResult_t, E>
    for &'a mut cublasLtMatmulHeuristicResult_t
{
    fn from_cuda(x: &'a *mut cublasLtMatmulHeuristicResult_t) -> Result<Self, E> {
        match unsafe { x.as_mut() } {
            Some(x) => Ok(x),
            None => Err(E::INVALID_VALUE),
        }
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cudnn9::cudnnTensorFormat_t, E> for miopenTensorLayout_t {
    fn from_cuda(format: &'a cudnn9::cudnnTensorFormat_t) -> Result<Self, E> {
        Ok(match *format {
            cudnn9::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW => {
                miopenTensorLayout_t::miopenTensorNCHW
            }
            cudnn9::cudnnTensorFormat_t::CUDNN_TENSOR_NHWC => {
                miopenTensorLayout_t::miopenTensorNHWC
            }
            cudnn9::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW_VECT_C => {
                miopenTensorLayout_t::miopenTensorNCHWc4
            }
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cudnn9::cudnnDataType_t, E> for miopenDataType_t {
    fn from_cuda(format: &'a cudnn9::cudnnDataType_t) -> Result<Self, E> {
        Ok(match *format {
            cudnn9::cudnnDataType_t::CUDNN_DATA_HALF => miopenDataType_t::miopenHalf,
            cudnn9::cudnnDataType_t::CUDNN_DATA_FLOAT => miopenDataType_t::miopenFloat,
            cudnn9::cudnnDataType_t::CUDNN_DATA_INT32 => miopenDataType_t::miopenInt32,
            cudnn9::cudnnDataType_t::CUDNN_DATA_INT8 => miopenDataType_t::miopenInt8,
            cudnn9::cudnnDataType_t::CUDNN_DATA_BFLOAT16 => miopenDataType_t::miopenBFloat16,
            cudnn9::cudnnDataType_t::CUDNN_DATA_DOUBLE => miopenDataType_t::miopenDouble,
            cudnn9::cudnnDataType_t::CUDNN_DATA_FP8_E4M3 => miopenDataType_t::miopenFloat8,
            cudnn9::cudnnDataType_t::CUDNN_DATA_FP8_E5M2 => miopenDataType_t::miopenBFloat8,
            cudnn9::cudnnDataType_t::CUDNN_DATA_INT64 => miopenDataType_t::miopenInt64,
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cudnn9::cudnnConvolutionMode_t, E>
    for miopenConvolutionMode_t
{
    fn from_cuda(format: &'a cudnn9::cudnnConvolutionMode_t) -> Result<Self, E> {
        Ok(match *format {
            cudnn9::cudnnConvolutionMode_t::CUDNN_CROSS_CORRELATION => {
                miopenConvolutionMode_t::miopenConvolution
            }
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cudnn9::cudnnConvolutionFwdAlgo_t, E>
    for miopenConvFwdAlgorithm_t
{
    fn from_cuda(format: &'a cudnn9::cudnnConvolutionFwdAlgo_t) -> Result<Self, E> {
        Ok(match *format {
            cudnn9::cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM => {
                miopenConvFwdAlgorithm_t::miopenConvolutionFwdAlgoImplicitGEMM
            }
            cudnn9::cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM => {
                // No direct MIOpen equivalent; map to closest available
                miopenConvFwdAlgorithm_t::miopenConvolutionFwdAlgoImplicitGEMM
            }
            cudnn9::cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_GEMM => {
                miopenConvFwdAlgorithm_t::miopenConvolutionFwdAlgoGEMM
            }
            cudnn9::cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_DIRECT => {
                miopenConvFwdAlgorithm_t::miopenConvolutionFwdAlgoDirect
            }
            cudnn9::cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_FFT => {
                miopenConvFwdAlgorithm_t::miopenConvolutionFwdAlgoFFT
            }
            cudnn9::cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING => {
                // No direct MIOpen equivalent; map to FFT variant
                miopenConvFwdAlgorithm_t::miopenConvolutionFwdAlgoFFT
            }
            cudnn9::cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD => {
                miopenConvFwdAlgorithm_t::miopenConvolutionFwdAlgoWinograd
            }
            cudnn9::cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED => {
                // No direct MIOpen equivalent; map to Winograd variant
                miopenConvFwdAlgorithm_t::miopenConvolutionFwdAlgoWinograd
            }
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cudnn9::cudnnConvolutionBwdDataAlgo_t, E>
    for miopenConvBwdDataAlgorithm_t
{
    fn from_cuda(format: &'a cudnn9::cudnnConvolutionBwdDataAlgo_t) -> Result<Self, E> {
        Ok(match *format {
            cudnn9::cudnnConvolutionBwdDataAlgo_t::CUDNN_CONVOLUTION_BWD_DATA_ALGO_0 => {
                miopenConvBwdDataAlgorithm_t::miopenConvolutionBwdDataAlgoGEMM
            }
            cudnn9::cudnnConvolutionBwdDataAlgo_t::CUDNN_CONVOLUTION_BWD_DATA_ALGO_1 => {
                miopenConvBwdDataAlgorithm_t::miopenConvolutionBwdDataAlgoDirect
            }
            cudnn9::cudnnConvolutionBwdDataAlgo_t::CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT => {
                miopenConvBwdDataAlgorithm_t::miopenConvolutionBwdDataAlgoFFT
            }
            cudnn9::cudnnConvolutionBwdDataAlgo_t::CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING => {
                // No direct MIOpen equivalent; map to FFT variant
                miopenConvBwdDataAlgorithm_t::miopenConvolutionBwdDataAlgoFFT
            }
            cudnn9::cudnnConvolutionBwdDataAlgo_t::CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD => {
                miopenConvBwdDataAlgorithm_t::miopenConvolutionBwdDataAlgoWinograd
            }
            cudnn9::cudnnConvolutionBwdDataAlgo_t::CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED => {
                // No direct MIOpen equivalent; map to Winograd variant
                miopenConvBwdDataAlgorithm_t::miopenConvolutionBwdDataAlgoWinograd
            }
            cudnn9::cudnnConvolutionBwdDataAlgo_t(bwd_algo) => {
                if bwd_algo == cudnn9::cudnnConvolutionBwdDataAlgo_t::CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT.0 + 1 {
                    miopenConvBwdDataAlgorithm_t::miopenConvolutionBwdDataAlgoImplicitGEMM
                } else {
                    return Err(E::NOT_SUPPORTED)
                }
            },
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, cudnn9::cudnnConvolutionBwdFilterAlgo_t, E>
    for miopenConvBwdWeightsAlgorithm_t
{
    fn from_cuda(format: &'a cudnn9::cudnnConvolutionBwdFilterAlgo_t) -> Result<Self, E> {
        Ok(match *format {
            cudnn9::cudnnConvolutionBwdFilterAlgo_t::CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0 => {
                miopenConvBwdWeightsAlgorithm_t::miopenConvolutionBwdWeightsAlgoGEMM
            }
            cudnn9::cudnnConvolutionBwdFilterAlgo_t::CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1 => {
                miopenConvBwdWeightsAlgorithm_t::miopenConvolutionBwdWeightsAlgoDirect
            }
            cudnn9::cudnnConvolutionBwdFilterAlgo_t::CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT => {
                miopenConvBwdWeightsAlgorithm_t::miopenConvolutionBwdWeightsAlgoGEMM
            }
            cudnn9::cudnnConvolutionBwdFilterAlgo_t::CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING => {
                miopenConvBwdWeightsAlgorithm_t::miopenConvolutionBwdWeightsAlgoGEMM
            }
            cudnn9::cudnnConvolutionBwdFilterAlgo_t::CUDNN_CONVOLUTION_BWD_FILTER_ALGO_3 => {
                miopenConvBwdWeightsAlgorithm_t::miopenConvolutionBwdWeightsAlgoImplicitGEMM
            }
            cudnn9::cudnnConvolutionBwdFilterAlgo_t::CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD => {
                miopenConvBwdWeightsAlgorithm_t::miopenConvolutionBwdWeightsAlgoWinograd
            }
            cudnn9::cudnnConvolutionBwdFilterAlgo_t::CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED => {
                miopenConvBwdWeightsAlgorithm_t::miopenConvolutionBwdWeightsAlgoWinograd
            }
            _ => return Err(E::NOT_SUPPORTED),
        })
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, *const CUDA_MEMCPY2D_v2, E>
    for hip_runtime_sys::hip_Memcpy2D
{
    fn from_cuda(format: &'a *const CUDA_MEMCPY2D_v2) -> Result<Self, E> {
        let format = unsafe { format.as_ref() }.ok_or(E::INVALID_VALUE)?;
        Ok(hip_Memcpy2D {
            srcXInBytes: format.srcXInBytes,
            srcY: format.srcY,
            srcMemoryType: from_memory_type(format.srcMemoryType)?,
            srcHost: format.srcHost,
            srcDevice: hipDeviceptr_t(format.srcDevice.0),
            srcArray: format.srcArray.cast(),
            srcPitch: format.srcPitch,
            dstXInBytes: format.dstXInBytes,
            dstY: format.dstY,
            dstMemoryType: from_memory_type(format.dstMemoryType)?,
            dstHost: format.dstHost,
            dstDevice: hipDeviceptr_t(format.dstDevice.0),
            dstArray: format.dstArray.cast(),
            dstPitch: format.dstPitch,
            WidthInBytes: format.WidthInBytes,
            Height: format.Height,
        })
    }
}
