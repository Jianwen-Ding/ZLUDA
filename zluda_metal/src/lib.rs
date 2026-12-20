//! ZLUDA on Metal: a PTX -> AIR -> metallib compiler and a CUDA driver API
//! implementation on top of metal-cpp.
//!
//! Build with `ZLUDA_SYSTEM_LLVM_CONFIG=llvm-config-18 cargo build -p zluda_metal`;
//! the resulting `libzluda_metal.so` (or `.dylib`) exports the CUDA driver API
//! and can be used as `libcuda.so.1`.
/// Exports `fn name(args) { body }` items, written as returning `Result<(), Status>`, as C entry points
/// returning `Status`: work already queued on the context's streams runs first (stream order), and a
/// call refused during a stream capture returns `$refused`. Used by the hand-written libraries that have
/// no `cuda_types` bindings (cuRAND, cuSOLVER).
macro_rules! library_entries {
    ($st:ty, $ok:expr, $refused:expr; $(fn $name:ident($($a:ident: $t:ty),*) $body:block)*) => {$(
        #[no_mangle]
        pub unsafe extern "system" fn $name($($a: $t),*) -> $st {
            if !crate::cuda::library_sync(stringify!($name)) {
                return $refused;
            }
            match (|| -> Result<(), $st> { $body })() {
                Ok(()) => $ok,
                Err(e) => e,
            }
        }
    )*};
}

/// Writes `v` through a caller's out-pointer, or fails with `null` if the pointer is null.
unsafe fn out<T, E>(p: *mut T, v: T, null: E) -> Result<(), E> {
    if p.is_null() {
        return Err(null);
    }
    *p = v;
    Ok(())
}

pub mod agx;
pub mod blas;
pub mod fft;
pub mod sparse;
pub mod rand;
pub mod dnn;
pub mod blaslt;
pub mod nvml;
pub mod mlirlib;
pub mod solver;
mod backend;
mod remote;
pub mod compile;
pub mod cuda;
pub mod device_rt;
mod ffi;

// The CUDA driver API: every entry point of cuda_types' declarations is exported (as upstream ZLUDA's
// zluda/src/lib.rs does), the ones listed below call `crate::cuda::<module>::<name>` (cuda_normalize_fn), the
// rest return CUDA_ERROR_NOT_SUPPORTED.
macro_rules! unimplemented {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        $(
            #[cfg_attr(not(test), no_mangle)]
            #[allow(improper_ctypes, improper_ctypes_definitions, unused_variables)]
            pub unsafe extern $abi fn $fn_name ( $( $arg_id : $arg_type),* ) -> $ret_type {
                Err(cuda_types::cuda::CUerror::NOT_SUPPORTED)
            }
        )*
    };
}

macro_rules! implemented {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        $(
            #[cfg_attr(not(test), no_mangle)]
            #[allow(improper_ctypes, improper_ctypes_definitions)]
            pub unsafe extern $abi fn $fn_name ( $( $arg_id : $arg_type),* ) -> $ret_type {
                cuda_macros::cuda_normalize_fn!( crate::cuda::$fn_name ) ($(zluda_common::FromCuda::<_, cuda_types::cuda::CUerror>::from_cuda(&$arg_id)?),*)
            }
        )*
    };
}

cuda_macros::cuda_function_declarations!(
    unimplemented,
    implemented
        <= [
            cuArray3DCreate_v2,
            cuArray3DGetDescriptor_v2,
            cuArrayCreate_v2,
            cuArrayDestroy,
            cuArrayGetDescriptor_v2,
            cuCtxCreate_v2,
            cuCtxCreate_v3,
            cuCtxCreate_v4,
            cuCtxDestroy_v2,
            cuCtxDisablePeerAccess,
            cuCtxEnablePeerAccess,
            cuCtxGetApiVersion,
            cuCtxGetCacheConfig,
            cuCtxGetCurrent,
            cuCtxGetDevice,
            cuCtxGetExecAffinity,
            cuCtxGetFlags,
            cuCtxGetId,
            cuCtxGetLimit,
            cuCtxGetSharedMemConfig,
            cuCtxGetStreamPriorityRange,
            cuCtxPopCurrent_v2,
            cuCtxPushCurrent_v2,
            cuCtxResetPersistingL2Cache,
            cuCtxSetCacheConfig,
            cuCtxSetCurrent,
            cuCtxSetFlags,
            cuCtxSetLimit,
            cuCtxSetSharedMemConfig,
            cuCtxSynchronize,
            cuDeviceCanAccessPeer,
            cuDeviceComputeCapability,
            cuDeviceGet,
            cuDeviceGetAttribute,
            cuDeviceGetByPCIBusId,
            cuDeviceGetCount,
            cuDeviceGetDefaultMemPool,
            cuDeviceGetExecAffinitySupport,
            cuDeviceGetMemPool,
            cuDeviceGetName,
            cuDeviceGetP2PAttribute,
            cuDeviceGetPCIBusId,
            cuDeviceGetProperties,
            cuDeviceGetUuid,
            cuDeviceGetUuid_v2,
            cuDevicePrimaryCtxGetState,
            cuDevicePrimaryCtxRelease,
            cuDevicePrimaryCtxRelease_v2,
            cuDevicePrimaryCtxReset,
            cuDevicePrimaryCtxReset_v2,
            cuDevicePrimaryCtxRetain,
            cuDevicePrimaryCtxSetFlags,
            cuDevicePrimaryCtxSetFlags_v2,
            cuDeviceSetMemPool,
            cuDeviceTotalMem_v2,
            cuDriverGetVersion,
            cuEventCreate,
            cuEventDestroy_v2,
            cuEventElapsedTime,
            cuEventElapsedTime_v2,
            cuEventQuery,
            cuEventRecord,
            cuEventRecordWithFlags,
            cuEventSynchronize,
            cuFlushGPUDirectRDMAWrites,
            cuFuncGetAttribute,
            cuFuncGetModule,
            cuFuncGetName,
            cuFuncGetParamInfo,
            cuFuncIsLoaded,
            cuFuncLoad,
            cuFuncSetAttribute,
            cuFuncSetCacheConfig,
            cuFuncSetSharedMemConfig,
            cuGetErrorName,
            cuGetErrorString,
            cuGetProcAddress,
            cuGetProcAddress_v2,
            cuGraphAddDependencies,
            cuGraphAddEmptyNode,
            cuGraphAddEventRecordNode,
            cuGraphAddEventWaitNode,
            cuGraphAddHostNode,
            cuGraphAddKernelNode,
            cuGraphAddKernelNode_v2,
            cuGraphAddMemcpyNode,
            cuGraphAddMemsetNode,
            cuGraphClone,
            cuGraphCreate,
            cuGraphDestroy,
            cuGraphExecDestroy,
            cuGraphGetEdges,
            cuGraphGetNodes,
            cuGraphGetRootNodes,
            cuGraphInstantiate,
            cuGraphInstantiateWithFlags,
            cuGraphInstantiateWithParams,
            cuGraphInstantiate_v2,
            cuGraphLaunch,
            cuGraphNodeGetDependencies,
            cuGraphNodeGetDependentNodes,
            cuGraphNodeGetType,
            cuGraphUpload,
            cuInit,
            cuKernelGetAttribute,
            cuKernelGetFunction,
            cuKernelGetLibrary,
            cuKernelGetName,
            cuKernelGetParamInfo,
            cuKernelSetAttribute,
            cuKernelSetCacheConfig,
            cuLaunchCooperativeKernel,
            cuLaunchHostFunc,
            cuLaunchKernel,
            cuLaunchKernelEx,
            cuLibraryEnumerateKernels,
            cuLibraryGetGlobal,
            cuLibraryGetKernel,
            cuLibraryGetKernelCount,
            cuLibraryGetManaged,
            cuLibraryGetModule,
            cuLibraryLoadData,
            cuLibraryLoadFromFile,
            cuLibraryUnload,
            cuLinkAddData_v2,
            cuLinkAddFile_v2,
            cuLinkComplete,
            cuLinkCreate_v2,
            cuLinkDestroy,
            cuMemAdvise,
            cuMemAdvise_v2,
            cuMemAllocAsync,
            cuMemAllocFromPoolAsync,
            cuMemAllocHost_v2,
            cuMemAllocManaged,
            cuMemAllocPitch_v2,
            cuMemAlloc_v2,
            cuMemFreeAsync,
            cuMemFreeHost,
            cuMemFree_v2,
            cuMemGetAddressRange_v2,
            cuMemGetInfo_v2,
            cuMemHostAlloc,
            cuMemHostGetDevicePointer_v2,
            cuMemHostGetFlags,
            cuMemHostRegister,
            cuMemHostRegister_v2,
            cuMemHostUnregister,
            cuMemPoolGetAttribute,
            cuMemPoolSetAttribute,
            cuMemPoolTrimTo,
            cuMemPrefetchAsync,
            cuMemPrefetchAsync_v2,
            cuMemcpy,
            cuMemcpy2DAsync_v2,
            cuMemcpy2DUnaligned_v2,
            cuMemcpy2D_v2,
            cuMemcpy3DAsync_v2,
            cuMemcpy3D_v2,
            cuMemcpyAsync,
            cuMemcpyAtoA_v2,
            cuMemcpyAtoD_v2,
            cuMemcpyAtoHAsync_v2,
            cuMemcpyAtoH_v2,
            cuMemcpyDtoA_v2,
            cuMemcpyDtoDAsync_v2,
            cuMemcpyDtoD_v2,
            cuMemcpyDtoHAsync_v2,
            cuMemcpyDtoH_v2,
            cuMemcpyHtoAAsync_v2,
            cuMemcpyHtoA_v2,
            cuMemcpyHtoDAsync_v2,
            cuMemcpyHtoD_v2,
            cuMemcpyPeer,
            cuMemcpyPeerAsync,
            cuMemsetD16Async,
            cuMemsetD16_v2,
            cuMemsetD2D16Async,
            cuMemsetD2D16_v2,
            cuMemsetD2D32Async,
            cuMemsetD2D32_v2,
            cuMemsetD2D8Async,
            cuMemsetD2D8_v2,
            cuMemsetD32Async,
            cuMemsetD32_v2,
            cuMemsetD8Async,
            cuMemsetD8_v2,
            cuMipmappedArrayCreate,
            cuMipmappedArrayDestroy,
            cuMipmappedArrayGetLevel,
            cuModuleEnumerateFunctions,
            cuModuleGetFunction,
            cuModuleGetFunctionCount,
            cuModuleGetGlobal_v2,
            cuModuleGetLoadingMode,
            cuModuleLoad,
            cuModuleLoadData,
            cuModuleLoadDataEx,
            cuModuleLoadFatBinary,
            cuModuleUnload,
            cuOccupancyAvailableDynamicSMemPerBlock,
            cuOccupancyMaxActiveBlocksPerMultiprocessor,
            cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags,
            cuOccupancyMaxPotentialBlockSize,
            cuOccupancyMaxPotentialBlockSizeWithFlags,
            cuPointerGetAttribute,
            cuPointerGetAttributes,
            cuPointerSetAttribute,
            cuProfilerStart,
            cuProfilerStop,
            cuStreamAddCallback,
            cuStreamAttachMemAsync,
            cuStreamBatchMemOp,
            cuStreamBatchMemOp_v2,
            cuStreamBeginCapture,
            cuStreamBeginCapture_v2,
            cuStreamCreate,
            cuStreamCreateWithPriority,
            cuStreamDestroy_v2,
            cuStreamEndCapture,
            cuStreamGetCaptureInfo,
            cuStreamGetCaptureInfo_v2,
            cuStreamGetCaptureInfo_v3,
            cuStreamGetCtx,
            cuStreamGetDevice,
            cuStreamGetFlags,
            cuStreamGetId,
            cuStreamGetPriority,
            cuStreamIsCapturing,
            cuStreamQuery,
            cuStreamSynchronize,
            cuStreamWaitEvent,
            cuStreamWaitValue32,
            cuStreamWaitValue32_v2,
            cuStreamWaitValue64,
            cuStreamWaitValue64_v2,
            cuStreamWriteValue32,
            cuStreamWriteValue32_v2,
            cuStreamWriteValue64,
            cuStreamWriteValue64_v2,
            cuSurfObjectCreate,
            cuSurfObjectDestroy,
            cuSurfObjectGetResourceDesc,
            cuTexObjectCreate,
            cuTexObjectDestroy,
            cuTexObjectGetResourceDesc,
            cuTexObjectGetResourceViewDesc,
            cuTexObjectGetTextureDesc,
            cuThreadExchangeStreamCaptureMode,
        ]
);
