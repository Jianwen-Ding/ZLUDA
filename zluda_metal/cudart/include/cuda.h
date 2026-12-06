/* Open CUDA driver API header subset, from the public CUDA Driver API documentation. Our own code.
 * In CUDA (-x cuda) sources it also brings the runtime API, as nvcc's implicit include does. */
#pragma once
#ifdef __CUDA__
#include "cuda_runtime.h"
#endif
#include <stddef.h>
#include <stdint.h>
#ifndef CUDA_VERSION
#define CUDA_VERSION 12000
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef struct CUevent_st *CUevent;
#define CUDA_SUCCESS 0
CUresult cuInit(unsigned int flags);
CUresult cuDriverGetVersion(int *v);
CUresult cuDeviceGet(CUdevice *dev, int ordinal);
CUresult cuDeviceGetCount(int *count);
CUresult cuGetErrorName(CUresult e, const char **s);
CUresult cuGetErrorString(CUresult e, const char **s);
#ifdef __cplusplus
}
#endif
