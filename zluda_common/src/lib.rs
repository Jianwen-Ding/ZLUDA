use cuda_types::{
    cublas::*,
    cublaslt::*,
    cuda::*,
    cudnn9,
    cufft::*,
    cusparse::*,
    dark_api::{FatbinHeader, FatbincWrapper},
    nvml::*,
};
use dark_api::fatbin::{Fatbin, FatbinError, FatbinFile, FatbinSubmodule};
use std::{
    ffi::{c_void, CStr},
    mem::{self, ManuallyDrop, MaybeUninit},
    ptr,
    str::Utf8Error,
};

pub mod constants;
use constants::*;
#[cfg_attr(windows, path = "os_win.rs")]
#[cfg_attr(not(windows), path = "os_unix.rs")]
pub mod os;
pub mod test;

pub fn append_suffix(name: *mut ::core::ffi::c_char, len: usize) {
    let buffer = unsafe { std::slice::from_raw_parts(name, len) };
    let Some(first_zero) = buffer.iter().position(|c| *c == 0) else {
        return;
    };
    if (first_zero + PROJECT_SUFFIX.len()) > len {
        return;
    }
    unsafe {
        ptr::copy_nonoverlapping(
            PROJECT_SUFFIX.as_ptr() as _,
            name.add(first_zero),
            PROJECT_SUFFIX.len(),
        )
    };
}

pub trait CudaErrorType {
    const INVALID_VALUE: Self;
    const NOT_SUPPORTED: Self;
}

impl CudaErrorType for CUerror {
    const INVALID_VALUE: Self = Self::INVALID_VALUE;
    const NOT_SUPPORTED: Self = Self::NOT_SUPPORTED;
}

impl CudaErrorType for cublasError_t {
    const INVALID_VALUE: Self = Self::INVALID_VALUE;
    const NOT_SUPPORTED: Self = Self::NOT_SUPPORTED;
}

impl CudaErrorType for nvmlError_t {
    const INVALID_VALUE: Self = Self::INVALID_ARGUMENT;
    const NOT_SUPPORTED: Self = Self::NOT_SUPPORTED;
}

impl CudaErrorType for cudnn9::cudnnError_t {
    const INVALID_VALUE: Self = Self::INVALID_VALUE;
    const NOT_SUPPORTED: Self = Self::NOT_SUPPORTED;
}

impl CudaErrorType for cusparseError_t {
    const INVALID_VALUE: Self = Self::INVALID_VALUE;
    const NOT_SUPPORTED: Self = Self::NOT_SUPPORTED;
}

impl CudaErrorType for cufftError_t {
    const INVALID_VALUE: Self = Self::INVALID_VALUE;
    const NOT_SUPPORTED: Self = Self::NOT_SUPPORTED;
}

/// Used to try to convert CUDA API values into our internal representation.
///
/// Similar to [`TryFrom`], but we can implement this for primitive types. We also provide conversions from pointers to references.
pub trait FromCuda<'a, T, E: CudaErrorType>: Sized {
    /// Tries to convert to this type.
    fn from_cuda(t: &'a T) -> Result<Self, E>;
}

macro_rules! from_cuda_nop {
    ($($type_:ty),*) => {
        $(
            impl<'a, E: CudaErrorType> FromCuda<'a, $type_, E> for $type_ {
                fn from_cuda(x: &'a $type_) -> Result<Self, E> {
                    Ok(*x)
                }
            }

            impl<'a, E: CudaErrorType> FromCuda<'a, *mut $type_, E> for &'a mut $type_ {
                fn from_cuda(x: &'a *mut $type_) -> Result<Self, E> {
                    match unsafe { x.as_mut() } {
                        Some(x) => Ok(x),
                        None => Err(E::INVALID_VALUE),
                    }
                }
            }

            impl<'a, E: CudaErrorType> FromCuda<'a, *const $type_, E> for &'a $type_ {
                fn from_cuda(x: &'a *const $type_) -> Result<Self, E> {
                    match unsafe { x.as_ref() } {
                        Some(x) => Ok(x),
                        None => Err(E::INVALID_VALUE),
                    }
                }
            }

            impl<'a, E: CudaErrorType> FromCuda<'a, *mut $type_, E> for Option<&'a mut $type_> {
                fn from_cuda(x: &'a *mut $type_) -> Result<Self, E> {
                    Ok(unsafe { x.as_mut() })
                }
            }
        )*
    };
}

/// Implement the [`FromCuda`] trait for a [`ZludaObject`].
#[macro_export]
macro_rules! from_cuda_object {
    ($($type_:ty),*) => {
        $(
            #[allow(unused_imports)]
            impl<'a> $crate::FromCuda<'a, <$type_ as $crate::ZludaObject>::CudaHandle, <$type_ as $crate::ZludaObject>::Error> for &'a $type_ {
                fn from_cuda(handle: &'a <$type_ as $crate::ZludaObject>::CudaHandle) -> Result<&'a $type_, <$type_ as $crate::ZludaObject>::Error> {
                    use $crate::CudaErrorType;
                    Ok($crate::as_ref(handle).ok_or(<$type_ as $crate::ZludaObject>::Error::INVALID_VALUE)?.as_result()?)
                }
            }

            // If the CUDA handle is not pointer sized it will break assumptions in `as_ref`
            const _: fn() = || {
                let _ = std::mem::transmute::<<$type_ as $crate::ZludaObject>::CudaHandle, usize>;
            };
        )*
    };
}

from_cuda_nop!(
    *mut i8,
    *mut i32,
    *const i32,
    *mut i64,
    *mut u64,
    *mut usize,
    *const f32,
    *mut f32,
    *mut f64,
    *mut float2,
    *mut double2,
    *const ::core::ffi::c_void,
    *const *const ::core::ffi::c_void,
    *const *mut ::core::ffi::c_void,
    *const ::core::ffi::c_char,
    *mut ::core::ffi::c_void,
    *mut *mut ::core::ffi::c_void,
    u8,
    u16,
    i32,
    u32,
    u64,
    i64,
    f32,
    usize,
    cuda_types::cuda::CUdevprop,
    CUdevice_attribute,
    CUdriverProcAddressQueryResult,
    CUjit_option,
    CUlibraryOption,
    CUmoduleLoadingMode,
    CUuuid,
    CUlibrary,
    CUmodule,
    CUcontext,
    CUoccupancyB2DSize,
    cublasHandle_t,
    cublasStatus_t,
    CUlaunchConfig,
    cublasMath_t,
    nvmlDevice_t,
    nvmlProcessInfo_v1_t,
    nvmlFieldValue_t,
    nvmlGpuFabricInfo_t,
    nvmlMemory_t,
    nvmlMemory_v2_t,
    nvmlPciInfo_t,
    nvmlProcessInfo_v2_t,
    nvmlUtilization_t,
    nvmlClockType_t,
    nvmlComputeMode_t,
    nvmlEnableState_t,
    nvmlTemperatureSensors_t,
    nvmlGpuP2PCapsIndex_t,
    nvmlGpuP2PStatus_t,
    cublasLtHandle_t,
    cublasLtMatmulDesc_t,
    cublasLtMatmulPreference_t,
    cublasLtMatrixLayout_t,
    cublasLtMatmulDescAttributes_t,
    CUmemAllocationGranularity_flags,
    CUmemAllocationProp,
    CUresult,
    CUfunction_attribute,
    CUgraphExecUpdateResultInfo,
    *mut *const cuda_types::cuda::CUgraphEdgeData,
    *mut cudnn9::cudnnHandle_t,
    cudnn9::cudnnHandle_t,
    cudnn9::cudnnMathType_t,
    cudnn9::cudnnConvolutionFwdAlgoPerfStruct,
    *mut cuda_types::cublas::__half,
    *const cuda_types::cublas::__half,
    cudnn9::cudnnDataType_t,
    cudnn9::cudnnTensorFormat_t,
    cudnn9::cudnnConvolutionBwdDataAlgoPerf_t,
    cudnn9::cudnnConvolutionBwdFilterAlgoPerf_t,
    *mut cudnn9::cudnnConvolutionFwdAlgoPerf_t,
    *mut cudnn9::cudnnConvolutionBwdDataAlgoPerf_t,
    *mut cudnn9::cudnnConvolutionBwdFilterAlgoPerf_t,
    cudnn9::cudnnStatus_t,
    cudnn9::cudnnCallback_t,
    *mut cudnn9::cudnnRuntimeTag_t,
    cudnn9::cudnnErrQueryMode_t,
    cudnn9::cudnnTensorDescriptor_t,
    cudnn9::cudnnFilterDescriptor_t,
    cudnn9::cudnnConvolutionDescriptor_t,
    cudnn9::cudnnActivationDescriptor_t,
    cudnn9::cudnnPoolingDescriptor_t,
    cudnn9::cudnnOpTensorDescriptor_t,
    cudnn9::cudnnReduceTensorDescriptor_t,
    cudnn9::cudnnDropoutDescriptor_t,
    cudnn9::cudnnLRNDescriptor_t,
    cudnn9::cudnnRNNDescriptor_t,
    cudnn9::cudnnRNNDataDescriptor_t,
    cudnn9::cudnnConvolutionMode_t,
    cudnn9::cudnnConvolutionFwdAlgo_t,
    cudnn9::cudnnConvolutionBwdDataAlgo_t,
    cudnn9::cudnnConvolutionBwdFilterAlgo_t,
    cudnn9::cudnnReorderType_t,
    cudnn9::cudnnNanPropagation_t,
    cudnn9::cudnnActivationMode_t,
    cudnn9::cudnnSoftmaxAlgorithm_t,
    cudnn9::cudnnSoftmaxMode_t,
    cudnn9::cudnnPoolingMode_t,
    cudnn9::cudnnOpTensorOp_t,
    cudnn9::cudnnReduceTensorOp_t,
    cudnn9::cudnnReduceTensorIndices_t,
    cudnn9::cudnnIndicesType_t,
    cudnn9::cudnnBatchNormMode_t,
    cudnn9::cudnnBatchNormOps_t,
    cudnn9::cudnnLRNMode_t,
    cudnn9::cudnnRNNAlgo_t,
    cudnn9::cudnnRNNMode_t,
    cudnn9::cudnnRNNBiasMode_t,
    cudnn9::cudnnDirectionMode_t,
    cudnn9::cudnnRNNInputMode_t,
    cudnn9::cudnnRNNClipMode_t,
    cudnn9::cudnnRNNDataLayout_t,
    cudnn9::cudnnForwardMode_t,
    cudnn9::cudnnWgradMode_t,
    cudnn9::cudnnBackendDescriptorType_t,
    cudnn9::cudnnBackendAttributeName_t,
    cudnn9::cudnnBackendAttributeType_t,
    cublasLtMatmulPreferenceAttributes_t,
    CUfunc_cache,
    CUctxCreateParams,
    cufftHandle,
    cufftType,
    cufftProperty,
    cufftXtSubFormat,
    cufftXtCopyType,
    cufftXtQueryType,
    cufftXtWorkAreaPolicy,
    cufftXtCallbackType,
    *mut cudaLibXtDesc,
    cusparseHandle_t,
    cusparseMatDescr_t,
    cusparseSpMatDescr_t,
    cusparseConstSpMatDescr_t,
    cusparseSpVecDescr_t,
    cusparseConstSpVecDescr_t,
    cusparseDnVecDescr_t,
    cusparseConstDnVecDescr_t,
    cusparseDnMatDescr_t,
    cusparseConstDnMatDescr_t,
    cusparseSpSVDescr_t,
    cusparseSpSMDescr_t,
    cusparseSpGEMMDescr_t,
    csrilu02Info_t,
    csric02Info_t,
    bsrsv2Info_t,
    bsrsm2Info_t,
    bsrilu02Info_t,
    bsric02Info_t,
    csru2csrInfo_t,
    cusparseColorInfo_t,
    pruneInfo_t,
    cusparseOperation_t,
    cusparseIndexType_t,
    cusparseIndexBase_t,
    cusparseOrder_t,
    cusparseFormat_t,
    cusparsePointerMode_t,
    cusparseAction_t,
    cusparseDirection_t,
    cusparseSolvePolicy_t,
    cusparseMatrixType_t,
    cusparseFillMode_t,
    cusparseDiagType_t,
    cusparseSpMatAttribute_t,
    cusparseCsr2CscAlg_t,
    cusparseSparseToDenseAlg_t,
    cusparseDenseToSparseAlg_t,
    cusparseSpMVAlg_t,
    cusparseSpMMAlg_t,
    cusparseSpSVAlg_t,
    cusparseSpSMAlg_t,
    cusparseSpSVUpdate_t,
    cusparseSpSMUpdate_t,
    cusparseSpGEMMAlg_t,
    cusparseSDDMMAlg_t,
    f64,
    float2,
    double2,
    *const f64,
    *const float2,
    *const double2,
    *mut *const ::core::ffi::c_void,
    cublasOperation_t,
    cublasFillMode_t,
    cublasDiagType_t,
    cublasSideMode_t,
    cublasPointerMode_t,
    cublasAtomicsMode_t,
    cublasGemmAlgo_t,
    cublasEmulationStrategy_t,
    cublasLogCallback,
    *const cublasOperation_t,
    *const i64,
    *const *const f32,
    *const *const f64,
    *const *const float2,
    *const *const double2,
    *const *mut f32,
    *const *mut f64,
    *const *mut float2,
    *const *mut double2,
    *const *const cuda_types::cublas::__half,
    *const *mut cuda_types::cublas::__half,
    cublasComputeType_t,
    cublasLtMatrixTransformDesc_t,
    cublasLtMatrixLayoutAttribute_t,
    cublasLtMatrixTransformDescAttributes_t,
    cublasLtMatmulAlgoCapAttributes_t,
    cublasLtMatmulAlgoConfigAttributes_t,
    cublasLtLoggerCallback_t,
    *const cublasLtMatmulAlgo_t,
    *mut cublasLtMatmulAlgo_t,
    *mut cublasLtMatmulHeuristicResult_t,
    *mut cuda_types::FILE,
    cuda_types::cuda::cudaDataType,
    cuda_types::cuda::libraryPropertyType,
    CUgraphicsResource,
    CUsharedconfig,
    CUstream,
    CUfunction,
    CUdeviceptr,
    CUevent,
    CUgraph,
    CUgraphNode,
    CUgraphExec,
    CUkernel,
    CUarray,
    CUmipmappedArray,
    CUmemoryPool,
    CUlinkState,
    CUlimit,
    CUstreamCaptureMode,
    CUstreamCaptureStatus,
    CUstreamCallback,
    CUhostFn,
    CUpointer_attribute,
    CUmem_advise,
    CUmemPool_attribute,
    CUmemLocation,
    CUjitInputType,
    CUexecAffinityType,
    CUexecAffinityParam,
    CUdevice_P2PAttribute,
    CUflushGPUDirectRDMAWritesTarget,
    CUflushGPUDirectRDMAWritesScope,
    CUfunctionLoadingState,
    CUgraphNodeType,
    CUstreamBatchMemOpParams,
    CUDA_ARRAY_DESCRIPTOR,
    CUDA_ARRAY3D_DESCRIPTOR,
    CUDA_MEMCPY2D,
    CUDA_MEMCPY3D,
    CUDA_RESOURCE_DESC,
    CUDA_TEXTURE_DESC,
    CUDA_RESOURCE_VIEW_DESC,
    CUDA_KERNEL_NODE_PARAMS,
    CUDA_KERNEL_NODE_PARAMS_v1,
    CUDA_HOST_NODE_PARAMS,
    CUDA_MEMSET_NODE_PARAMS,
    CUDA_GRAPH_INSTANTIATE_PARAMS,
    *const CUgraphNode,
    *mut CUgraphNode,
    *mut *const CUgraphNode,
    *mut CUjit_option,
    *mut CUlibraryOption,
    *mut CUfunction,
    *mut CUkernel,
    *mut CUexecAffinityParam,
    *mut CUpointer_attribute,
    *mut CUstreamBatchMemOpParams,
    *const CUDA_RESOURCE_VIEW_DESC,
    *mut *const ::core::ffi::c_char
);

impl<'a, E: CudaErrorType> FromCuda<'a, *const ::core::ffi::c_char, E> for &CStr {
    fn from_cuda(s: &'a *const ::core::ffi::c_char) -> Result<Self, E> {
        if *s != ptr::null() {
            Ok(unsafe { CStr::from_ptr(*s) })
        } else {
            Err(E::INVALID_VALUE)
        }
    }
}

impl<'a, E: CudaErrorType> FromCuda<'a, *const ::core::ffi::c_void, E> for &'a ::core::ffi::c_void {
    fn from_cuda(x: &'a *const ::core::ffi::c_void) -> Result<Self, E> {
        match unsafe { x.as_ref() } {
            Some(x) => Ok(x),
            None => Err(E::INVALID_VALUE),
        }
    }
}

#[cfg(feature = "hip")]
mod hip;

/// Represents an object that can be sent across the API boundary.
///
/// Some CUDA calls operate on an opaque handle. For example, `cuModuleLoadData` will load a
/// module's data and set the `module` output argument to a new `CUmodule`. Then, other functions
/// like `cuModuleGetFunction` can take that `CUmodule` as an argument.
pub trait ZludaObject: Sized + Send + Sync {
    /// This is a unique identifier used by [`LiveCheck`] for runtime type and lifetime checking.
    ///
    /// You can generate a new one with Python:
    ///
    /// ```python
    /// import random
    /// hex(random.getrandbits(64))
    /// ```
    const COOKIE: usize;

    /// The value of [`Self::Error`] used to represent a type check failure or use after free.
    const LIVENESS_FAIL: Self::Error = Self::Error::INVALID_VALUE;

    /// The error type that should be used. This is generally specific to the library this trait
    /// is being implemented in – for example, a [`ZludaObject`] in `zluda` should use the
    /// [`CUerror`] type, and a [`ZludaObject`] in `zluda_blas` should use the [`cublasStatus_t`]
    /// type.
    type Error: CudaErrorType;
    /// The handle type that an object of this trait should should be wrapped as.
    type CudaHandle: Sized;

    /// Executes the destructor for this type.
    fn drop_checked(&mut self) -> Result<(), Self::Error>;

    /// Wraps an object of this trait in a [`LiveCheck`] that can be used for runtime type and
    /// lifetime checking, and returns it as an opaque [`Self::CudaHandle`] that can be passed to
    /// the API caller.
    fn wrap(self) -> Self::CudaHandle {
        unsafe { mem::transmute_copy(&LiveCheck::wrap(self)) }
    }
}

/// Wraps a [`ZludaObject`] and provides runtime type and lifetime checking.
///
/// Arbitrary memory can be cast to a value of this type, and then [`LiveCheck::as_result`] can be
/// used to get the wrapped [`ZludaObject`] value, if it is valid.
#[repr(C)]
pub struct LiveCheck<T: ZludaObject> {
    cookie: usize,
    /// The wrapped [`ZludaObject`].
    pub data: MaybeUninit<T>,
}

impl<T: ZludaObject> LiveCheck<T> {
    /// Wraps `data` as a valid, initialized `LiveCheck`.
    pub fn new(data: T) -> Self {
        LiveCheck {
            cookie: T::COOKIE,
            data: MaybeUninit::new(data),
        }
    }

    /// Returns this value as an opaque `T::CudaHandle`.
    pub fn as_handle(&self) -> T::CudaHandle {
        unsafe { mem::transmute_copy(&self) }
    }

    fn wrap(data: T) -> *mut Self {
        Box::into_raw(Box::new(Self::new(data)))
    }

    /// Checks if this value represents a valid and initialized value of `T` and returns it.
    /// Returns `T::LIVENESS_FAIL` if it does not.
    pub fn as_result(&self) -> Result<&T, T::Error> {
        if self.cookie == T::COOKIE {
            Ok(unsafe { self.data.assume_init_ref() })
        } else {
            Err(T::LIVENESS_FAIL)
        }
    }

    // This looks like nonsense, but it's not. There are two cases:
    // Err(CUerror) -> meaning that the object is invalid, this pointer does not point into valid memory
    // Ok(maybe_error) -> meaning that the object is valid, we dropped everything, but there *might*
    //                    an error in the underlying runtime that we want to propagate
    #[must_use]
    fn drop_checked(&mut self) -> Result<Result<(), T::Error>, T::Error> {
        if self.cookie == T::COOKIE {
            self.cookie = 0;
            let result = unsafe { self.data.assume_init_mut().drop_checked() };
            unsafe { MaybeUninit::assume_init_drop(&mut self.data) };
            Ok(result)
        } else {
            Err(T::LIVENESS_FAIL)
        }
    }
}

/// Cast a `T::CudaHandle` reference to a [`LiveCheck`] reference, preserving the lifetime.
pub fn as_ref<'a, T: ZludaObject>(handle: &'a T::CudaHandle) -> Option<&'a LiveCheck<T>> {
    if unsafe { mem::transmute_copy::<_, usize>(handle) } == 0 {
        return None;
    }
    let option_box = unsafe { mem::transmute::<_, &'a ManuallyDrop<Box<LiveCheck<T>>>>(handle) };
    Some(option_box)
}

/// Try to drop `handle`.
///
/// Returns an error if `handle` is not initialized, not a value of `T`, or if `T::drop_checked`
/// returns an error.
pub fn drop_checked<T: ZludaObject>(handle: T::CudaHandle) -> Result<(), T::Error> {
    let mut wrapped_object: ManuallyDrop<Box<LiveCheck<T>>> =
        unsafe { mem::transmute_copy(&handle) };
    let underlying_error = LiveCheck::drop_checked(&mut wrapped_object)?;
    unsafe { ManuallyDrop::drop(&mut wrapped_object) };
    underlying_error
}

/*
pub struct CodeModuleRef<'a> {
    pub kind: CodeModuleKind,
    pub data: &'a [u8],
}

impl<'a> CodeModule<'a> {
    /// Interprets `data` as a code module of some kind.
    ///
    /// This does not validate the contents of `data`, it only looks at the headers to determine
    /// what kind of data it is.
    pub fn parse(data: *mut c_void) -> Result<Self, CUerror> {
        if data.len() >= 4 {
            let kind = match &data[0..4] {
                FatbincWrapper::MAGIC => CodeModuleKind::FatbincWrapper,
                FatbinHeader::MAGIC => CodeModuleKind::FatbinHeader,
                elf64::header::ELFMAG => CodeModuleKind::Elf,
                _ => {
                    if data.ends_with(&[0]) && data.iter().all(|&c| c != 0) {
                        CodeModuleKind::Ptx
                    } else {
                        CodeModuleKind::ForeignElf
                    }
                }
            };
            Ok(CodeModule { kind, data })
        } else {
            Err(CUerror::INVALID_VALUE)
        }
    }
}
     */

// We receive module as an opaque pointer. We want to handle three different
// lifetime-related scenarios:
// * The module has a 'static lifetime, but we don't want to use it just yet
//   (`cuLibraryLoadData` with CU_LIBRARY_BINARY_IS_PRESERVED = 1), we might
//   never use it.
//       In this case we just keep the void pointer, we can pass it to
//       the consuming function later
// * The module has a non-'static lifetime, and we will use it in the future
//   (`cuLibraryLoadData` with CU_LIBRARY_BINARY_IS_PRESERVED = 0)
//       In this case we need to copy the data into its own buffers
// * The module lifetime is scoped to the current function. E.g. zluda_trace
//   might to parse a module to inspect and save it or it's cuModuleLoadData
//        In this case we need to return either the compatible ELF or the
//        iterator over `Cow` with decompressed PTX strings
//            Even here there are two cases:
//            * The consumer is cuModuleLoadData, if it's our ELF then it wants
//              to load it directly from the pointer
//            * The consumer is zluda_trace, it wants to compute the length of
//              the ELF and save it to a file
#[derive(Clone, Copy)]
pub enum CodeLibraryRef<'a> {
    FatbincWrapper(Fatbin<'a>),
    FatbinHeader(FatbinSubmodule<'a>),
    Text(&'a str),
    Elf(&'a c_void),
    Archive(&'a c_void),
}

impl<'a> CodeLibraryRef<'a> {
    const ELFMAG: [u8; 4] = *b"\x7FELF";
    const AR_MAGIC: [u8; 8] = *b"!<arch>\x0A";

    pub unsafe fn try_load(ptr: *const c_void) -> Result<Self, Utf8Error> {
        Ok(match *ptr.cast::<[u8; 4]>() {
            FatbincWrapper::MAGIC => Self::FatbincWrapper(Fatbin {
                wrapper: &*(ptr.cast()),
            }),
            FatbinHeader::MAGIC => Self::FatbinHeader(FatbinSubmodule {
                header: &*(ptr.cast()),
            }),
            Self::ELFMAG => Self::Elf(&*ptr),
            _ => match *ptr.cast::<[u8; 8]>() {
                Self::AR_MAGIC => Self::Archive(&*ptr),
                _ => CStr::from_ptr(ptr.cast()).to_str().map(Self::Text)?,
            },
        })
    }

    pub unsafe fn iterate_modules(
        self,
        mut fn_: impl FnMut(Option<(usize, Option<usize>)>, Result<CodeModuleRef<'a>, FatbinError>),
    ) {
        match self {
            CodeLibraryRef::FatbincWrapper(fatbin) => {
                let module_iter = fatbin.get_submodules();
                match module_iter {
                    Ok(mut iter) => {
                        let mut module_index = if iter.multi_module() {
                            None
                        } else {
                            Some(0usize)
                        };
                        while let Some(maybe_submodule) = iter.next() {
                            match maybe_submodule {
                                Ok(submodule) => iterate_modules_fatbin_header(
                                    |subindex, module| {
                                        let index = match module_index {
                                            Some(index) => (index, Some(subindex)),
                                            None => (subindex, None),
                                        };
                                        fn_(Some(index), module)
                                    },
                                    submodule,
                                ),
                                Err(err) => fn_(
                                    module_index.map(|module_index| (module_index, None)),
                                    Err(FatbinError::ParseFailure(err)),
                                ),
                            }
                            module_index = module_index.map(|index| index + 1);
                        }
                    }
                    Err(err) => fn_(None, Err(err)),
                }
            }
            CodeLibraryRef::FatbinHeader(submodule) => iterate_modules_fatbin_header(
                |index, module| fn_(Some((index, None)), module),
                submodule,
            ),
            CodeLibraryRef::Text(text) => fn_(None, Ok(CodeModuleRef::Text(text))),
            CodeLibraryRef::Elf(elf) => fn_(None, Ok(CodeModuleRef::Elf(elf))),
            CodeLibraryRef::Archive(ar) => fn_(None, Ok(CodeModuleRef::Archive(ar))),
        }
    }
}

unsafe fn iterate_modules_fatbin_header<'x>(
    mut fn_: impl FnMut(usize, Result<CodeModuleRef<'x>, FatbinError>),
    submodule: FatbinSubmodule<'x>,
) {
    let mut iter = submodule.get_files();
    let mut index = 0;
    while let Some(file) = iter.next() {
        fn_(
            index,
            file.map(CodeModuleRef::File)
                .map_err(FatbinError::ParseFailure),
        );
        index += 1;
    }
}

#[derive(Clone, Copy)]
pub enum CodeModuleRef<'a> {
    File(FatbinFile<'a>),
    Text(&'a str),
    Elf(*const c_void),
    Archive(*const c_void),
}
