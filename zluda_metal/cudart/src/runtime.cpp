// libzcudart: the CUDA runtime API on top of the CUDA driver API (libzluda_metal.so as libcuda.so.1).
// Written from the public CUDA Runtime / Driver API documentation; our own code, no NVIDIA component.
//
// Programs are compiled by cudart/zcc with clang: the device code to PTX (sm_70), embedded as the "GPU binary"
// clang's host compilation registers (-fcuda-include-gpubinary): a NUL-terminated PTX text. Modules are loaded on
// first use of one of their kernels or variables, so a program pays the PTX -> AGX compile only for what it runs.
#include <cuda_runtime.h>

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// ---- driver API (declared from the documentation) ----
extern "C" {
typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef struct CUevent_st *CUevent;
typedef struct CUgraph_st *CUgraph;
typedef struct CUgraphExec_st *CUgraphExec;
struct CUDA_MEMCPY2D_st {
  size_t srcXInBytes, srcY;
  int srcMemoryType;
  const void *srcHost;
  CUdeviceptr srcDevice;
  void *srcArray;
  size_t srcPitch;
  size_t dstXInBytes, dstY;
  int dstMemoryType;
  void *dstHost;
  CUdeviceptr dstDevice;
  void *dstArray;
  size_t dstPitch;
  size_t WidthInBytes, Height;
};
enum { CU_MEMORYTYPE_HOST = 1, CU_MEMORYTYPE_DEVICE = 2, CU_MEMORYTYPE_UNIFIED = 4 };
CUresult cuInit(unsigned);
CUresult cuDriverGetVersion(int *);
CUresult cuDeviceGet(CUdevice *, int);
CUresult cuDeviceGetCount(int *);
CUresult cuDeviceGetName(char *, int, CUdevice);
CUresult cuDeviceGetAttribute(int *, int, CUdevice);
CUresult cuDeviceTotalMem_v2(size_t *, CUdevice);
CUresult cuDeviceGetUuid(void *, CUdevice);
CUresult cuDevicePrimaryCtxRetain(CUcontext *, CUdevice);
CUresult cuDevicePrimaryCtxReset_v2(CUdevice);
CUresult cuCtxSetCurrent(CUcontext);
CUresult cuCtxSynchronize(void);
CUresult cuCtxSetLimit(int, size_t);
CUresult cuCtxGetLimit(size_t *, int);
CUresult cuCtxSetCacheConfig(int);
CUresult cuCtxGetCacheConfig(int *);
CUresult cuCtxGetStreamPriorityRange(int *, int *);
CUresult cuModuleLoadData(CUmodule *, const void *);
CUresult cuModuleUnload(CUmodule);
CUresult cuModuleGetFunction(CUfunction *, CUmodule, const char *);
CUresult cuModuleGetGlobal_v2(CUdeviceptr *, size_t *, CUmodule, const char *);
CUresult cuFuncGetAttribute(int *, int, CUfunction);
CUresult cuFuncSetAttribute(CUfunction, int, int);
CUresult cuFuncSetCacheConfig(CUfunction, int);
CUresult cuLaunchKernel(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream,
                        void **, void **);
CUresult cuLaunchCooperativeKernel(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                   CUstream, void **);
CUresult cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int *, CUfunction, int, size_t, unsigned);
CUresult cuMemAlloc_v2(CUdeviceptr *, size_t);
CUresult cuMemFree_v2(CUdeviceptr);
CUresult cuMemAllocHost_v2(void **, size_t);
CUresult cuMemHostAlloc(void **, size_t, unsigned);
CUresult cuMemFreeHost(void *);
CUresult cuMemHostRegister_v2(void *, size_t, unsigned);
CUresult cuMemHostUnregister(void *);
CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr *, void *, unsigned);
CUresult cuMemHostGetFlags(unsigned *, void *);
CUresult cuMemAllocManaged(CUdeviceptr *, size_t, unsigned);
CUresult cuMemAllocPitch_v2(CUdeviceptr *, size_t *, size_t, size_t, unsigned);
CUresult cuMemAllocAsync(CUdeviceptr *, size_t, CUstream);
CUresult cuMemFreeAsync(CUdeviceptr, CUstream);
CUresult cuMemGetInfo_v2(size_t *, size_t *);
CUresult cuMemcpy(CUdeviceptr, CUdeviceptr, size_t);
CUresult cuMemcpyAsync(CUdeviceptr, CUdeviceptr, size_t, CUstream);
CUresult cuMemcpyHtoD_v2(CUdeviceptr, const void *, size_t);
CUresult cuMemcpyDtoH_v2(void *, CUdeviceptr, size_t);
CUresult cuMemcpyDtoD_v2(CUdeviceptr, CUdeviceptr, size_t);
CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr, const void *, size_t, CUstream);
CUresult cuMemcpyDtoHAsync_v2(void *, CUdeviceptr, size_t, CUstream);
CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr, CUdeviceptr, size_t, CUstream);
CUresult cuMemcpy2D_v2(const CUDA_MEMCPY2D_st *);
CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D_st *, CUstream);
CUresult cuMemsetD8_v2(CUdeviceptr, unsigned char, size_t);
CUresult cuMemsetD8Async(CUdeviceptr, unsigned char, size_t, CUstream);
CUresult cuMemsetD2D8_v2(CUdeviceptr, size_t, unsigned char, size_t, size_t);
CUresult cuMemsetD2D8Async(CUdeviceptr, size_t, unsigned char, size_t, size_t, CUstream);
CUresult cuMemPrefetchAsync(CUdeviceptr, size_t, CUdevice, CUstream);
CUresult cuMemAdvise(CUdeviceptr, size_t, int, CUdevice);
CUresult cuPointerGetAttribute(void *, int, CUdeviceptr);
CUresult cuStreamCreate(CUstream *, unsigned);
CUresult cuStreamCreateWithPriority(CUstream *, unsigned, int);
CUresult cuStreamDestroy_v2(CUstream);
CUresult cuStreamSynchronize(CUstream);
CUresult cuStreamQuery(CUstream);
CUresult cuStreamWaitEvent(CUstream, CUevent, unsigned);
CUresult cuStreamGetPriority(CUstream, int *);
CUresult cuStreamGetFlags(CUstream, unsigned *);
CUresult cuStreamAttachMemAsync(CUstream, CUdeviceptr, size_t, unsigned);
CUresult cuLaunchHostFunc(CUstream, void (*)(void *), void *);
CUresult cuStreamBeginCapture_v2(CUstream, int);
CUresult cuStreamEndCapture(CUstream, CUgraph *);
CUresult cuGraphInstantiateWithFlags(CUgraphExec *, CUgraph, unsigned long long);
CUresult cuGraphLaunch(CUgraphExec, CUstream);
CUresult cuGraphDestroy(CUgraph);
CUresult cuGraphExecDestroy(CUgraphExec);
CUresult cuEventCreate(CUevent *, unsigned);
CUresult cuEventRecord(CUevent, CUstream);
CUresult cuEventRecordWithFlags(CUevent, CUstream, unsigned);
CUresult cuEventQuery(CUevent);
CUresult cuEventSynchronize(CUevent);
CUresult cuEventDestroy_v2(CUevent);
CUresult cuEventElapsedTime(float *, CUevent, CUevent);
CUresult cuProfilerStart(void);
CUresult cuProfilerStop(void);
}

namespace {

// ---- errors ----
thread_local cudaError_t g_last = cudaSuccess;
std::atomic<int> g_sticky{0}; // a launch failure that corrupts the context stays (documented "sticky" errors)

inline cudaError_t set(cudaError_t e) {
  if (e != cudaSuccess)
    g_last = e;
  return e;
}
// CUresult and cudaError_t share their numbering for every code the driver returns (the runtime documentation
// lists each runtime error's driver counterpart); a few driver-only codes map to the documented runtime ones.
inline cudaError_t fromCu(CUresult r) {
  switch (r) {
  case 0:
    return cudaSuccess;
  case 4: // CUDA_ERROR_DEINITIALIZED
    return cudaErrorCudartUnloading;
  case 201: // CUDA_ERROR_INVALID_CONTEXT
    return cudaErrorDeviceUninitialized;
  case 301:
    return cudaErrorFileNotFound;
  case 500: // CUDA_ERROR_NOT_FOUND
    return cudaErrorSymbolNotFound;
  default:
    return (cudaError_t)r;
  }
}
inline cudaError_t chk(CUresult r) { return set(fromCu(r)); }

// ---- context ----
CUcontext g_ctx = nullptr;
std::once_flag g_init_once;
cudaError_t g_init_err = cudaSuccess;
thread_local bool t_current = false;
int g_device_flags = 0;

cudaError_t ensure() {
  if (__builtin_expect(t_current, 1))
    return cudaSuccess;
  std::call_once(g_init_once, [] {
    CUresult r = cuInit(0);
    CUdevice d = 0;
    if (!r)
      r = cuDeviceGet(&d, 0);
    if (!r)
      r = cuDevicePrimaryCtxRetain(&g_ctx, d);
    g_init_err = r ? (r == 100 ? cudaErrorNoDevice : cudaErrorInitializationError) : cudaSuccess;
  });
  if (g_init_err)
    return set(g_init_err);
  if (CUresult r = cuCtxSetCurrent(g_ctx))
    return chk(r);
  t_current = true;
  return cudaSuccess;
}
#define ENSURE()                                                                                                \
  do {                                                                                                          \
    if (cudaError_t e_ = ensure())                                                                              \
      return e_;                                                                                                \
  } while (0)

// ---- registered modules, kernels, variables ----
struct Image {
  const char *ptx = nullptr;
  std::string key; // "ZLPTX:<id>": the PTX is registered separately by __zlRegisterPtx
  CUmodule mod = nullptr;
  cudaError_t err = cudaSuccess;
  std::once_flag once;
};
struct Kernel {
  Image *img;
  std::string name;
  std::atomic<CUfunction> fn{nullptr};
};
struct Var {
  Image *img;
  std::string name;
  size_t size;
  CUdeviceptr addr = 0;
  bool resolved = false;
};
std::mutex g_mu;
std::unordered_map<const void *, Kernel *> g_kernels;
std::unordered_map<const void *, Var *> g_vars;
std::unordered_map<std::string, const char *> g_ptx_by_key;

cudaError_t loadImage(Image *img) {
  ENSURE();
  std::call_once(img->once, [img] {
    if (!img->key.empty()) {
      std::lock_guard<std::mutex> l(g_mu);
      auto it = g_ptx_by_key.find(img->key);
      img->ptx = it == g_ptx_by_key.end() ? nullptr : it->second;
    }
    if (!img->ptx) {
      img->err = cudaErrorNoKernelImageForDevice;
      return;
    }
    CUresult r = cuModuleLoadData(&img->mod, img->ptx);
    img->err = fromCu(r);
    if (r && getenv("ZCUDART_LOG"))
      fprintf(stderr, "zcudart: cuModuleLoadData failed: %d\n", r);
  });
  return set(img->err);
}

cudaError_t kernelFn(const void *hostFun, CUfunction *out) {
  Kernel *k;
  {
    std::lock_guard<std::mutex> l(g_mu);
    auto it = g_kernels.find(hostFun);
    if (it == g_kernels.end())
      return set(cudaErrorInvalidDeviceFunction);
    k = it->second;
  }
  CUfunction f = k->fn.load(std::memory_order_acquire);
  if (!f) {
    if (cudaError_t e = loadImage(k->img))
      return e;
    if (CUresult r = cuModuleGetFunction(&f, k->img->mod, k->name.c_str()))
      return set(r == 500 ? cudaErrorInvalidDeviceFunction : fromCu(r));
    k->fn.store(f, std::memory_order_release);
  }
  *out = f;
  return cudaSuccess;
}

cudaError_t symbolAddr(const void *sym, CUdeviceptr *addr, size_t *size) {
  Var *v;
  {
    std::lock_guard<std::mutex> l(g_mu);
    auto it = g_vars.find(sym);
    if (it == g_vars.end())
      return set(cudaErrorInvalidSymbol);
    v = it->second;
  }
  if (!v->resolved) {
    if (cudaError_t e = loadImage(v->img))
      return e;
    size_t sz = 0;
    if (CUresult r = cuModuleGetGlobal_v2(&v->addr, &sz, v->img->mod, v->name.c_str()))
      return set(r == 500 ? cudaErrorInvalidSymbol : fromCu(r));
    v->resolved = true;
  }
  *addr = v->addr;
  if (size)
    *size = v->size;
  return cudaSuccess;
}

// ---- launch configuration stack (<<<...>>>) ----
struct Config {
  dim3 grid, block;
  size_t shmem;
  cudaStream_t stream;
};
thread_local std::vector<Config> t_configs;

inline CUstream cs(cudaStream_t s) { return (CUstream)s; }
inline CUdeviceptr dp(const void *p) { return (CUdeviceptr)(uintptr_t)p; }

cudaError_t copy(void *dst, const void *src, size_t n, cudaMemcpyKind kind, cudaStream_t s, bool async) {
  ENSURE();
  if (n == 0)
    return cudaSuccess;
  CUresult r;
  switch (kind) {
  case cudaMemcpyHostToHost:
    if (async && s) {
      if ((r = cuStreamSynchronize(cs(s))))
        return chk(r);
    }
    memcpy(dst, src, n);
    return cudaSuccess;
  case cudaMemcpyHostToDevice:
    r = async ? cuMemcpyHtoDAsync_v2(dp(dst), src, n, cs(s)) : cuMemcpyHtoD_v2(dp(dst), src, n);
    break;
  case cudaMemcpyDeviceToHost:
    r = async ? cuMemcpyDtoHAsync_v2(dst, dp(src), n, cs(s)) : cuMemcpyDtoH_v2(dst, dp(src), n);
    break;
  case cudaMemcpyDeviceToDevice:
    r = async ? cuMemcpyDtoDAsync_v2(dp(dst), dp(src), n, cs(s)) : cuMemcpyDtoD_v2(dp(dst), dp(src), n);
    if (!r && !async)
      r = cuCtxSynchronize(); // documented: cudaMemcpy returns once the copy completes
    break;
  case cudaMemcpyDefault:
    r = async ? cuMemcpyAsync(dp(dst), dp(src), n, cs(s)) : cuMemcpy(dp(dst), dp(src), n);
    break;
  default:
    return set(cudaErrorInvalidMemcpyDirection);
  }
  return chk(r);
}

cudaError_t copy2D(void *dst, size_t dpitch, const void *src, size_t spitch, size_t w, size_t h, cudaMemcpyKind kind,
                   cudaStream_t s, bool async) {
  ENSURE();
  if (w > dpitch || w > spitch)
    return set(cudaErrorInvalidPitchValue);
  CUDA_MEMCPY2D_st c;
  memset(&c, 0, sizeof c);
  bool srcDev = kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice;
  bool dstDev = kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice;
  if (kind == cudaMemcpyHostToHost) {
    for (size_t y = 0; y < h; y++)
      memcpy((char *)dst + y * dpitch, (const char *)src + y * spitch, w);
    return cudaSuccess;
  }
  if (kind == cudaMemcpyDefault) {
    c.srcMemoryType = c.dstMemoryType = CU_MEMORYTYPE_UNIFIED;
    c.srcDevice = dp(src);
    c.dstDevice = dp(dst);
  } else {
    c.srcMemoryType = srcDev ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST;
    c.dstMemoryType = dstDev ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST;
    if (srcDev)
      c.srcDevice = dp(src);
    else
      c.srcHost = src;
    if (dstDev)
      c.dstDevice = dp(dst);
    else
      c.dstHost = dst;
  }
  c.srcPitch = spitch;
  c.dstPitch = dpitch;
  c.WidthInBytes = w;
  c.Height = h;
  return chk(async ? cuMemcpy2DAsync_v2(&c, cs(s)) : cuMemcpy2D_v2(&c));
}

} // namespace

extern "C" {

// ---- registration ----
struct FatbinWrapper {
  int magic;
  int version;
  const void *data;
  void *filename;
};

void **__cudaRegisterFatBinary(void *fatCubin) {
  auto *w = (FatbinWrapper *)fatCubin;
  auto *img = new Image;
  const char *d = (const char *)w->data;
  if (strncmp(d, "ZLPTX:", 6) == 0)
    img->key = d + 6;
  else
    img->ptx = d;
  return (void **)img;
}
void __zlRegisterPtx(const char *key, const char *ptx) {
  std::lock_guard<std::mutex> l(g_mu);
  g_ptx_by_key[key] = ptx;
}
void __cudaRegisterFatBinaryEnd(void **) {}
void __cudaUnregisterFatBinary(void **) {
  // modules stay loaded until exit (the driver's exit handler releases them)
}
void __cudaRegisterFunction(void **h, const char *hostFun, char *deviceFun, const char *, int, uint3 *, uint3 *,
                            dim3 *, dim3 *, int *) {
  auto *k = new Kernel;
  k->img = (Image *)h;
  k->name = deviceFun;
  std::lock_guard<std::mutex> l(g_mu);
  g_kernels[hostFun] = k;
}
void __cudaRegisterVar(void **h, char *hostVar, char *deviceAddress, const char *, int, size_t size, int, int) {
  auto *v = new Var;
  v->img = (Image *)h;
  v->name = deviceAddress;
  v->size = size;
  std::lock_guard<std::mutex> l(g_mu);
  g_vars[hostVar] = v;
}
void __cudaRegisterManagedVar(void **h, void **hostVarPtrAddress, char *deviceAddress, const char *name, int ext,
                              size_t size, int constant, int global) {
  __cudaRegisterVar(h, (char *)hostVarPtrAddress, deviceAddress, name, ext, size, constant, global);
}

unsigned __cudaPushCallConfiguration(dim3 grid, dim3 block, size_t shmem, cudaStream_t stream) {
  t_configs.push_back({grid, block, shmem, stream});
  return 0;
}
cudaError_t __cudaPopCallConfiguration(dim3 *grid, dim3 *block, size_t *shmem, cudaStream_t *stream) {
  if (t_configs.empty())
    return set(cudaErrorMissingConfiguration);
  Config c = t_configs.back();
  t_configs.pop_back();
  *grid = c.grid;
  *block = c.block;
  *shmem = c.shmem;
  *stream = c.stream;
  return cudaSuccess;
}

static cudaError_t launch(const void *func, dim3 g, dim3 b, void **args, size_t shmem, cudaStream_t s, bool coop) {
  ENSURE();
  if (g.x == 0 || g.y == 0 || g.z == 0 || b.x == 0 || b.y == 0 || b.z == 0)
    return set(cudaErrorInvalidConfiguration);
  CUfunction f;
  if (cudaError_t e = kernelFn(func, &f))
    return e;
  CUresult r = coop ? cuLaunchCooperativeKernel(f, g.x, g.y, g.z, b.x, b.y, b.z, (unsigned)shmem, cs(s), args)
                    : cuLaunchKernel(f, g.x, g.y, g.z, b.x, b.y, b.z, (unsigned)shmem, cs(s), args, nullptr);
  if (r == 1) // CUDA_ERROR_INVALID_VALUE from the launch limits: the runtime reports a configuration error
    return set(cudaErrorInvalidConfiguration);
  return chk(r);
}
cudaError_t cudaLaunchKernel(const void *func, dim3 g, dim3 b, void **args, size_t shmem, cudaStream_t s) {
  return launch(func, g, b, args, shmem, s, false);
}
cudaError_t cudaLaunchCooperativeKernel(const void *func, dim3 g, dim3 b, void **args, size_t shmem, cudaStream_t s) {
  return launch(func, g, b, args, shmem, s, true);
}

// ---- errors ----
cudaError_t cudaGetLastError(void) {
  cudaError_t e = g_last;
  g_last = cudaSuccess;
  return e;
}
cudaError_t cudaPeekAtLastError(void) { return g_last; }
const char *cudaGetErrorName(cudaError_t e) {
  switch (e) {
#define N(x)                                                                                                    \
  case x:                                                                                                       \
    return #x;
    N(cudaSuccess) N(cudaErrorInvalidValue) N(cudaErrorMemoryAllocation) N(cudaErrorInitializationError)
    N(cudaErrorCudartUnloading) N(cudaErrorInvalidConfiguration) N(cudaErrorInvalidPitchValue)
    N(cudaErrorInvalidSymbol) N(cudaErrorInvalidHostPointer) N(cudaErrorInvalidDevicePointer)
    N(cudaErrorInvalidMemcpyDirection) N(cudaErrorMissingConfiguration) N(cudaErrorInvalidDeviceFunction)
    N(cudaErrorNoDevice) N(cudaErrorInvalidDevice) N(cudaErrorInvalidKernelImage) N(cudaErrorDeviceUninitialized)
    N(cudaErrorNoKernelImageForDevice) N(cudaErrorInvalidPtx) N(cudaErrorUnsupportedPtxVersion)
    N(cudaErrorInvalidSource) N(cudaErrorFileNotFound) N(cudaErrorInvalidResourceHandle) N(cudaErrorIllegalState)
    N(cudaErrorSymbolNotFound) N(cudaErrorNotReady) N(cudaErrorIllegalAddress) N(cudaErrorLaunchOutOfResources)
    N(cudaErrorLaunchTimeout) N(cudaErrorContextIsDestroyed) N(cudaErrorAssert)
    N(cudaErrorHostMemoryAlreadyRegistered) N(cudaErrorHostMemoryNotRegistered) N(cudaErrorIllegalInstruction)
    N(cudaErrorMisalignedAddress) N(cudaErrorInvalidAddressSpace) N(cudaErrorInvalidPc) N(cudaErrorLaunchFailure)
    N(cudaErrorCooperativeLaunchTooLarge) N(cudaErrorNotPermitted) N(cudaErrorNotSupported)
    N(cudaErrorStreamCaptureUnsupported) N(cudaErrorStreamCaptureInvalidated) N(cudaErrorUnknown)
#undef N
  default:
    return "cudaErrorUnknown";
  }
}
const char *cudaGetErrorString(cudaError_t e) {
  switch (e) {
  case cudaSuccess:
    return "no error";
  case cudaErrorInvalidValue:
    return "invalid argument";
  case cudaErrorMemoryAllocation:
    return "out of memory";
  case cudaErrorInitializationError:
    return "initialization error";
  case cudaErrorInvalidConfiguration:
    return "invalid configuration argument";
  case cudaErrorInvalidSymbol:
    return "invalid device symbol";
  case cudaErrorInvalidDevicePointer:
    return "invalid device pointer";
  case cudaErrorInvalidMemcpyDirection:
    return "invalid copy direction for memcpy";
  case cudaErrorInvalidDeviceFunction:
    return "invalid device function";
  case cudaErrorNoDevice:
    return "no CUDA-capable device is detected";
  case cudaErrorInvalidDevice:
    return "invalid device ordinal";
  case cudaErrorInvalidPtx:
    return "a PTX JIT compilation failed";
  case cudaErrorInvalidResourceHandle:
    return "invalid resource handle";
  case cudaErrorNotReady:
    return "device not ready";
  case cudaErrorIllegalAddress:
    return "an illegal memory access was encountered";
  case cudaErrorLaunchOutOfResources:
    return "too many resources requested for launch";
  case cudaErrorLaunchFailure:
    return "unspecified launch failure";
  case cudaErrorNotSupported:
    return "operation not supported";
  default:
    return cudaGetErrorName(e);
  }
}

// ---- devices ----
cudaError_t cudaGetDeviceCount(int *count) {
  if (!count)
    return set(cudaErrorInvalidValue);
  if (ensure()) {
    *count = 0;
    return set(cudaErrorNoDevice);
  }
  return chk(cuDeviceGetCount(count));
}
cudaError_t cudaGetDevice(int *device) {
  if (!device)
    return set(cudaErrorInvalidValue);
  *device = 0;
  return cudaSuccess;
}
cudaError_t cudaSetDevice(int device) {
  if (device != 0)
    return set(cudaErrorInvalidDevice);
  return ensure();
}
cudaError_t cudaSetDeviceFlags(unsigned int flags) {
  g_device_flags = flags;
  return ensure();
}
cudaError_t cudaGetDeviceFlags(unsigned int *flags) {
  if (!flags)
    return set(cudaErrorInvalidValue);
  *flags = g_device_flags;
  return cudaSuccess;
}
cudaError_t cudaChooseDevice(int *device, const cudaDeviceProp *) {
  if (!device)
    return set(cudaErrorInvalidValue);
  *device = 0;
  return cudaSuccess;
}
cudaError_t cudaDeviceGetAttribute(int *value, cudaDeviceAttr attr, int device) {
  ENSURE();
  if (device != 0)
    return set(cudaErrorInvalidDevice);
  return chk(cuDeviceGetAttribute(value, (int)attr, 0));
}
cudaError_t cudaGetDeviceProperties(cudaDeviceProp *p, int device) {
  ENSURE();
  if (!p)
    return set(cudaErrorInvalidValue);
  if (device != 0)
    return set(cudaErrorInvalidDevice);
  memset(p, 0, sizeof *p);
  cuDeviceGetName(p->name, sizeof p->name, 0);
  cuDeviceGetUuid(p->uuid, 0);
  cuDeviceTotalMem_v2(&p->totalGlobalMem, 0);
  auto a = [](int attr) {
    int v = 0;
    cuDeviceGetAttribute(&v, attr, 0);
    return v;
  };
  p->sharedMemPerBlock = a(cudaDevAttrMaxSharedMemoryPerBlock);
  p->regsPerBlock = a(cudaDevAttrMaxRegistersPerBlock);
  p->warpSize = a(cudaDevAttrWarpSize);
  p->memPitch = a(cudaDevAttrMaxPitch);
  p->maxThreadsPerBlock = a(cudaDevAttrMaxThreadsPerBlock);
  for (int i = 0; i < 3; i++) {
    p->maxThreadsDim[i] = a(cudaDevAttrMaxBlockDimX + i);
    p->maxGridSize[i] = a(cudaDevAttrMaxGridDimX + i);
  }
  p->clockRate = a(cudaDevAttrClockRate);
  p->totalConstMem = a(cudaDevAttrTotalConstantMemory);
  p->major = a(cudaDevAttrComputeCapabilityMajor);
  p->minor = a(cudaDevAttrComputeCapabilityMinor);
  p->textureAlignment = a(cudaDevAttrTextureAlignment);
  p->texturePitchAlignment = a(cudaDevAttrTexturePitchAlignment);
  p->deviceOverlap = a(cudaDevAttrGpuOverlap);
  p->multiProcessorCount = a(cudaDevAttrMultiProcessorCount);
  p->kernelExecTimeoutEnabled = a(cudaDevAttrKernelExecTimeout);
  p->integrated = a(cudaDevAttrIntegrated);
  p->canMapHostMemory = a(cudaDevAttrCanMapHostMemory);
  p->computeMode = a(cudaDevAttrComputeMode);
  p->concurrentKernels = a(cudaDevAttrConcurrentKernels);
  p->ECCEnabled = a(cudaDevAttrEccEnabled);
  p->pciBusID = a(cudaDevAttrPciBusId);
  p->pciDeviceID = a(cudaDevAttrPciDeviceId);
  p->pciDomainID = a(cudaDevAttrPciDomainId);
  p->asyncEngineCount = a(cudaDevAttrAsyncEngineCount);
  p->unifiedAddressing = a(cudaDevAttrUnifiedAddressing);
  p->memoryClockRate = a(cudaDevAttrMemoryClockRate);
  p->memoryBusWidth = a(cudaDevAttrGlobalMemoryBusWidth);
  p->l2CacheSize = a(cudaDevAttrL2CacheSize);
  p->persistingL2CacheMaxSize = a(cudaDevAttrMaxPersistingL2CacheSize);
  p->maxThreadsPerMultiProcessor = a(cudaDevAttrMaxThreadsPerMultiProcessor);
  p->streamPrioritiesSupported = a(cudaDevAttrStreamPrioritiesSupported);
  p->globalL1CacheSupported = a(cudaDevAttrGlobalL1CacheSupported);
  p->localL1CacheSupported = a(cudaDevAttrLocalL1CacheSupported);
  p->sharedMemPerMultiprocessor = a(cudaDevAttrMaxSharedMemoryPerMultiprocessor);
  p->regsPerMultiprocessor = a(cudaDevAttrMaxRegistersPerMultiprocessor);
  p->managedMemory = a(cudaDevAttrManagedMemory);
  p->isMultiGpuBoard = a(cudaDevAttrIsMultiGpuBoard);
  p->hostNativeAtomicSupported = a(cudaDevAttrHostNativeAtomicSupported);
  p->singleToDoublePrecisionPerfRatio = a(cudaDevAttrSingleToDoublePrecisionPerfRatio);
  p->pageableMemoryAccess = a(cudaDevAttrPageableMemoryAccess);
  p->concurrentManagedAccess = a(cudaDevAttrConcurrentManagedAccess);
  p->computePreemptionSupported = a(cudaDevAttrComputePreemptionSupported);
  p->canUseHostPointerForRegisteredMem = a(cudaDevAttrCanUseHostPointerForRegisteredMem);
  p->cooperativeLaunch = a(cudaDevAttrCooperativeLaunch);
  p->sharedMemPerBlockOptin = a(cudaDevAttrMaxSharedMemoryPerBlockOptin);
  p->pageableMemoryAccessUsesHostPageTables = a(cudaDevAttrPageableMemoryAccessUsesHostPageTables);
  p->directManagedMemAccessFromHost = a(cudaDevAttrDirectManagedMemAccessFromHost);
  p->maxBlocksPerMultiProcessor = a(cudaDevAttrMaxBlocksPerMultiprocessor);
  p->accessPolicyMaxWindowSize = a(cudaDevAttrMaxAccessPolicyWindowSize);
  p->reservedSharedMemPerBlock = a(cudaDevAttrReservedSharedMemoryPerBlock);
  p->hostRegisterSupported = a(cudaDevAttrHostRegisterSupported);
  p->memoryPoolsSupported = a(cudaDevAttrMemoryPoolsSupported);
  return cudaSuccess;
}
cudaError_t cudaDeviceSynchronize(void) {
  ENSURE();
  return chk(cuCtxSynchronize());
}
cudaError_t cudaThreadSynchronize(void) { return cudaDeviceSynchronize(); }
cudaError_t cudaDeviceReset(void) {
  ENSURE();
  // keep the registrations; their modules belong to the reset context and are reloaded on next use
  {
    std::lock_guard<std::mutex> l(g_mu);
    std::unordered_map<Image *, bool> imgs;
    for (auto &kv : g_kernels) {
      kv.second->fn.store(nullptr);
      imgs[kv.second->img] = true;
    }
    for (auto &kv : g_vars) {
      kv.second->resolved = false;
      imgs[kv.second->img] = true;
    }
    for (auto &kv : imgs) {
      Image *img = kv.first;
      img->mod = nullptr;
      img->err = cudaSuccess;
      new (&img->once) std::once_flag();
    }
  }
  CUresult r = cuDevicePrimaryCtxReset_v2(0);
  CUcontext c;
  if (!r)
    r = cuDevicePrimaryCtxRetain(&c, 0);
  if (!r) {
    g_ctx = c;
    r = cuCtxSetCurrent(c);
  }
  g_last = cudaSuccess;
  return chk(r);
}
cudaError_t cudaThreadExit(void) { return cudaDeviceReset(); }
cudaError_t cudaDeviceSetCacheConfig(cudaFuncCache c) {
  ENSURE();
  return chk(cuCtxSetCacheConfig((int)c));
}
cudaError_t cudaDeviceGetCacheConfig(cudaFuncCache *c) {
  ENSURE();
  return chk(cuCtxGetCacheConfig((int *)c));
}
cudaError_t cudaDeviceSetSharedMemConfig(cudaSharedMemConfig) { return ensure(); }
cudaError_t cudaDeviceGetSharedMemConfig(cudaSharedMemConfig *c) {
  if (!c)
    return set(cudaErrorInvalidValue);
  *c = cudaSharedMemBankSizeFourByte;
  return cudaSuccess;
}
cudaError_t cudaDeviceSetLimit(cudaLimit l, size_t v) {
  ENSURE();
  return chk(cuCtxSetLimit((int)l, v));
}
cudaError_t cudaDeviceGetLimit(size_t *v, cudaLimit l) {
  ENSURE();
  return chk(cuCtxGetLimit(v, (int)l));
}
cudaError_t cudaDeviceGetStreamPriorityRange(int *lo, int *hi) {
  ENSURE();
  return chk(cuCtxGetStreamPriorityRange(lo, hi));
}
cudaError_t cudaDeviceCanAccessPeer(int *can, int, int) {
  if (!can)
    return set(cudaErrorInvalidValue);
  *can = 0;
  return cudaSuccess;
}
cudaError_t cudaDeviceEnablePeerAccess(int, unsigned) { return set(cudaErrorInvalidDevice); }
cudaError_t cudaDeviceDisablePeerAccess(int) { return set(cudaErrorInvalidDevice); }
cudaError_t cudaDriverGetVersion(int *v) {
  if (!v)
    return set(cudaErrorInvalidValue);
  return chk(cuDriverGetVersion(v));
}
cudaError_t cudaRuntimeGetVersion(int *v) {
  if (!v)
    return set(cudaErrorInvalidValue);
  *v = CUDART_VERSION;
  return cudaSuccess;
}

// ---- memory ----
cudaError_t cudaMalloc(void **p, size_t n) {
  ENSURE();
  if (!p)
    return set(cudaErrorInvalidValue);
  if (n == 0) {
    *p = nullptr;
    return cudaSuccess;
  }
  CUdeviceptr d = 0;
  CUresult r = cuMemAlloc_v2(&d, n);
  if (r)
    return set(r == 2 ? cudaErrorMemoryAllocation : fromCu(r));
  *p = (void *)(uintptr_t)d;
  return cudaSuccess;
}
cudaError_t cudaFree(void *p) {
  ENSURE();
  if (!p)
    return cudaSuccess;
  return chk(cuMemFree_v2(dp(p)));
}
cudaError_t cudaMallocHost(void **p, size_t n) {
  ENSURE();
  return chk(cuMemAllocHost_v2(p, n));
}
cudaError_t cudaHostAlloc(void **p, size_t n, unsigned flags) {
  ENSURE();
  return chk(cuMemHostAlloc(p, n, flags));
}
cudaError_t cudaFreeHost(void *p) {
  ENSURE();
  if (!p)
    return cudaSuccess;
  return chk(cuMemFreeHost(p));
}
cudaError_t cudaHostRegister(void *p, size_t n, unsigned flags) {
  ENSURE();
  return chk(cuMemHostRegister_v2(p, n, flags));
}
cudaError_t cudaHostUnregister(void *p) {
  ENSURE();
  return chk(cuMemHostUnregister(p));
}
cudaError_t cudaHostGetDevicePointer(void **pd, void *ph, unsigned flags) {
  ENSURE();
  CUdeviceptr d;
  CUresult r = cuMemHostGetDevicePointer_v2(&d, ph, flags);
  if (!r)
    *pd = (void *)(uintptr_t)d;
  return chk(r);
}
cudaError_t cudaHostGetFlags(unsigned *f, void *h) {
  ENSURE();
  return chk(cuMemHostGetFlags(f, h));
}
cudaError_t cudaMallocManaged(void **p, size_t n, unsigned flags) {
  ENSURE();
  if (!p)
    return set(cudaErrorInvalidValue);
  CUdeviceptr d;
  CUresult r = cuMemAllocManaged(&d, n, flags);
  if (!r)
    *p = (void *)(uintptr_t)d;
  return chk(r);
}
cudaError_t cudaMallocPitch(void **p, size_t *pitch, size_t w, size_t h) {
  ENSURE();
  CUdeviceptr d;
  CUresult r = cuMemAllocPitch_v2(&d, pitch, w, h, 16);
  if (!r)
    *p = (void *)(uintptr_t)d;
  return chk(r);
}
cudaError_t cudaMalloc3D(cudaPitchedPtr *pp, cudaExtent e) {
  ENSURE();
  size_t pitch = 0;
  void *p = nullptr;
  if (cudaError_t err = cudaMallocPitch(&p, &pitch, e.width, e.height * e.depth))
    return err;
  *pp = make_cudaPitchedPtr(p, pitch, e.width, e.height);
  return cudaSuccess;
}
cudaError_t cudaMallocAsync(void **p, size_t n, cudaStream_t s) {
  ENSURE();
  CUdeviceptr d;
  CUresult r = cuMemAllocAsync(&d, n, cs(s));
  if (!r)
    *p = (void *)(uintptr_t)d;
  return chk(r);
}
cudaError_t cudaFreeAsync(void *p, cudaStream_t s) {
  ENSURE();
  return chk(cuMemFreeAsync(dp(p), cs(s)));
}
cudaError_t cudaMemGetInfo(size_t *fr, size_t *total) {
  ENSURE();
  return chk(cuMemGetInfo_v2(fr, total));
}
cudaError_t cudaMemcpy(void *d, const void *s, size_t n, cudaMemcpyKind k) { return copy(d, s, n, k, 0, false); }
cudaError_t cudaMemcpyAsync(void *d, const void *s, size_t n, cudaMemcpyKind k, cudaStream_t st) {
  return copy(d, s, n, k, st, true);
}
cudaError_t cudaMemcpy2D(void *d, size_t dp_, const void *s, size_t sp, size_t w, size_t h, cudaMemcpyKind k) {
  return copy2D(d, dp_, s, sp, w, h, k, 0, false);
}
cudaError_t cudaMemcpy2DAsync(void *d, size_t dp_, const void *s, size_t sp, size_t w, size_t h, cudaMemcpyKind k,
                              cudaStream_t st) {
  return copy2D(d, dp_, s, sp, w, h, k, st, true);
}
static cudaError_t copy3D(const cudaMemcpy3DParms *p, cudaStream_t st, bool async) {
  if (!p || p->srcArray || p->dstArray)
    return set(p ? cudaErrorNotSupported : cudaErrorInvalidValue);
  const cudaPitchedPtr &s = p->srcPtr, &d = p->dstPtr;
  size_t sSlice = s.pitch * s.ysize, dSlice = d.pitch * d.ysize;
  for (size_t z = 0; z < p->extent.depth; z++) {
    const char *src = (const char *)s.ptr + (p->srcPos.z + z) * sSlice + p->srcPos.y * s.pitch + p->srcPos.x;
    char *dst = (char *)d.ptr + (p->dstPos.z + z) * dSlice + p->dstPos.y * d.pitch + p->dstPos.x;
    if (cudaError_t e = copy2D(dst, d.pitch, src, s.pitch, p->extent.width, p->extent.height, p->kind, st, async))
      return e;
  }
  return cudaSuccess;
}
cudaError_t cudaMemcpy3D(const cudaMemcpy3DParms *p) { return copy3D(p, 0, false); }
cudaError_t cudaMemcpy3DAsync(const cudaMemcpy3DParms *p, cudaStream_t s) { return copy3D(p, s, true); }
cudaError_t cudaMemcpyPeer(void *d, int, const void *s, int, size_t n) {
  return copy(d, s, n, cudaMemcpyDeviceToDevice, 0, false);
}
cudaError_t cudaMemcpyPeerAsync(void *d, int, const void *s, int, size_t n, cudaStream_t st) {
  return copy(d, s, n, cudaMemcpyDeviceToDevice, st, true);
}
cudaError_t cudaMemset(void *p, int v, size_t n) {
  ENSURE();
  if (n == 0)
    return cudaSuccess;
  return chk(cuMemsetD8_v2(dp(p), (unsigned char)v, n));
}
cudaError_t cudaMemsetAsync(void *p, int v, size_t n, cudaStream_t s) {
  ENSURE();
  if (n == 0)
    return cudaSuccess;
  return chk(cuMemsetD8Async(dp(p), (unsigned char)v, n, cs(s)));
}
cudaError_t cudaMemset2D(void *p, size_t pitch, int v, size_t w, size_t h) {
  ENSURE();
  return chk(cuMemsetD2D8_v2(dp(p), pitch, (unsigned char)v, w, h));
}
cudaError_t cudaMemset2DAsync(void *p, size_t pitch, int v, size_t w, size_t h, cudaStream_t s) {
  ENSURE();
  return chk(cuMemsetD2D8Async(dp(p), pitch, (unsigned char)v, w, h, cs(s)));
}
cudaError_t cudaMemset3D(cudaPitchedPtr p, int v, cudaExtent e) {
  ENSURE();
  for (size_t z = 0; z < e.depth; z++)
    if (CUresult r = cuMemsetD2D8_v2(dp((char *)p.ptr + z * p.pitch * p.ysize), p.pitch, (unsigned char)v, e.width,
                                     e.height))
      return chk(r);
  return cudaSuccess;
}
cudaError_t cudaMemPrefetchAsync(const void *p, size_t n, int dev, cudaStream_t s) {
  ENSURE();
  return chk(cuMemPrefetchAsync(dp(p), n, dev, cs(s)));
}
cudaError_t cudaMemAdvise(const void *p, size_t n, cudaMemoryAdvise a, int dev) {
  ENSURE();
  return chk(cuMemAdvise(dp(p), n, (int)a, dev));
}
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes *a, const void *p) {
  ENSURE();
  if (!a)
    return set(cudaErrorInvalidValue);
  unsigned type = 0;
  memset(a, 0, sizeof *a);
  a->device = 0;
  if (cuPointerGetAttribute(&type, 2 /* CU_POINTER_ATTRIBUTE_MEMORY_TYPE */, dp(p))) {
    a->type = cudaMemoryTypeUnregistered;
    g_last = cudaSuccess;
    return cudaSuccess;
  }
  int managed = 0;
  cuPointerGetAttribute(&managed, 8 /* CU_POINTER_ATTRIBUTE_IS_MANAGED */, dp(p));
  a->type = managed ? cudaMemoryTypeManaged : type == CU_MEMORYTYPE_HOST ? cudaMemoryTypeHost : cudaMemoryTypeDevice;
  CUdeviceptr d = 0;
  void *h = nullptr;
  if (!cuPointerGetAttribute(&d, 3 /* DEVICE_POINTER */, dp(p)))
    a->devicePointer = (void *)(uintptr_t)d;
  if (!cuPointerGetAttribute(&h, 4 /* HOST_POINTER */, dp(p)))
    a->hostPointer = h;
  return cudaSuccess;
}

// ---- symbols ----
cudaError_t cudaGetSymbolAddress(void **p, const void *sym) {
  ENSURE();
  CUdeviceptr a;
  if (cudaError_t e = symbolAddr(sym, &a, nullptr))
    return e;
  *p = (void *)(uintptr_t)a;
  return cudaSuccess;
}
cudaError_t cudaGetSymbolSize(size_t *n, const void *sym) {
  ENSURE();
  CUdeviceptr a;
  return symbolAddr(sym, &a, n);
}
static cudaError_t symCopy(const void *sym, void *host, size_t n, size_t off, cudaMemcpyKind k, bool to,
                           cudaStream_t s, bool async) {
  ENSURE();
  CUdeviceptr a;
  size_t size;
  if (cudaError_t e = symbolAddr(sym, &a, &size))
    return e;
  if (off + n > size)
    return set(cudaErrorInvalidValue);
  void *dev = (void *)(uintptr_t)(a + off);
  if (to) {
    if (k != cudaMemcpyHostToDevice && k != cudaMemcpyDeviceToDevice && k != cudaMemcpyDefault)
      return set(cudaErrorInvalidMemcpyDirection);
    return copy(dev, host, n, k == cudaMemcpyDefault ? cudaMemcpyDefault : k, s, async);
  }
  if (k != cudaMemcpyDeviceToHost && k != cudaMemcpyDeviceToDevice && k != cudaMemcpyDefault)
    return set(cudaErrorInvalidMemcpyDirection);
  return copy(host, dev, n, k, s, async);
}
cudaError_t cudaMemcpyToSymbol(const void *sym, const void *src, size_t n, size_t off, cudaMemcpyKind k) {
  return symCopy(sym, (void *)src, n, off, k, true, 0, false);
}
cudaError_t cudaMemcpyFromSymbol(void *dst, const void *sym, size_t n, size_t off, cudaMemcpyKind k) {
  return symCopy(sym, dst, n, off, k, false, 0, false);
}
cudaError_t cudaMemcpyToSymbolAsync(const void *sym, const void *src, size_t n, size_t off, cudaMemcpyKind k,
                                    cudaStream_t s) {
  return symCopy(sym, (void *)src, n, off, k, true, s, true);
}
cudaError_t cudaMemcpyFromSymbolAsync(void *dst, const void *sym, size_t n, size_t off, cudaMemcpyKind k,
                                      cudaStream_t s) {
  return symCopy(sym, dst, n, off, k, false, s, true);
}

// ---- streams and events ----
cudaError_t cudaStreamCreate(cudaStream_t *s) {
  ENSURE();
  return chk(cuStreamCreate((CUstream *)s, 0));
}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *s, unsigned f) {
  ENSURE();
  return chk(cuStreamCreate((CUstream *)s, f));
}
cudaError_t cudaStreamCreateWithPriority(cudaStream_t *s, unsigned f, int prio) {
  ENSURE();
  return chk(cuStreamCreateWithPriority((CUstream *)s, f, prio));
}
cudaError_t cudaStreamDestroy(cudaStream_t s) {
  ENSURE();
  return chk(cuStreamDestroy_v2(cs(s)));
}
cudaError_t cudaStreamSynchronize(cudaStream_t s) {
  ENSURE();
  return chk(cuStreamSynchronize(cs(s)));
}
cudaError_t cudaStreamQuery(cudaStream_t s) {
  ENSURE();
  CUresult r = cuStreamQuery(cs(s));
  return r == 600 ? cudaErrorNotReady : chk(r);
}
cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned f) {
  ENSURE();
  return chk(cuStreamWaitEvent(cs(s), (CUevent)e, f));
}
struct CallbackData {
  cudaStreamCallback_t cb;
  cudaStream_t s;
  void *user;
};
static void runCallback(void *p) {
  auto *d = (CallbackData *)p;
  d->cb(d->s, cudaSuccess, d->user);
  delete d;
}
cudaError_t cudaStreamAddCallback(cudaStream_t s, cudaStreamCallback_t cb, void *user, unsigned) {
  ENSURE();
  return chk(cuLaunchHostFunc(cs(s), runCallback, new CallbackData{cb, s, user}));
}
cudaError_t cudaLaunchHostFunc(cudaStream_t s, cudaHostFn_t fn, void *user) {
  ENSURE();
  return chk(cuLaunchHostFunc(cs(s), fn, user));
}
cudaError_t cudaStreamGetPriority(cudaStream_t s, int *p) {
  ENSURE();
  return chk(cuStreamGetPriority(cs(s), p));
}
cudaError_t cudaStreamGetFlags(cudaStream_t s, unsigned *f) {
  ENSURE();
  return chk(cuStreamGetFlags(cs(s), f));
}
cudaError_t cudaStreamAttachMemAsync(cudaStream_t s, void *p, size_t n, unsigned f) {
  ENSURE();
  return chk(cuStreamAttachMemAsync(cs(s), dp(p), n, f));
}
cudaError_t cudaEventCreate(cudaEvent_t *e) {
  ENSURE();
  return chk(cuEventCreate((CUevent *)e, 0));
}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *e, unsigned f) {
  ENSURE();
  return chk(cuEventCreate((CUevent *)e, f));
}
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) {
  ENSURE();
  return chk(cuEventRecord((CUevent)e, cs(s)));
}
cudaError_t cudaEventRecordWithFlags(cudaEvent_t e, cudaStream_t s, unsigned f) {
  ENSURE();
  return chk(cuEventRecordWithFlags((CUevent)e, cs(s), f));
}
cudaError_t cudaEventQuery(cudaEvent_t e) {
  ENSURE();
  CUresult r = cuEventQuery((CUevent)e);
  return r == 600 ? cudaErrorNotReady : chk(r);
}
cudaError_t cudaEventSynchronize(cudaEvent_t e) {
  ENSURE();
  return chk(cuEventSynchronize((CUevent)e));
}
cudaError_t cudaEventDestroy(cudaEvent_t e) {
  ENSURE();
  return chk(cuEventDestroy_v2((CUevent)e));
}
cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t a, cudaEvent_t b) {
  ENSURE();
  CUresult r = cuEventElapsedTime(ms, (CUevent)a, (CUevent)b);
  return r == 600 ? set(cudaErrorNotReady) : chk(r);
}

// ---- functions ----
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes *a, const void *func) {
  ENSURE();
  CUfunction f;
  if (cudaError_t e = kernelFn(func, &f))
    return e;
  memset(a, 0, sizeof *a);
  int v;
  // CUfunction_attribute numbering (driver API documentation)
  if (!cuFuncGetAttribute(&v, 0, f)) a->maxThreadsPerBlock = v;
  if (!cuFuncGetAttribute(&v, 1, f)) a->sharedSizeBytes = v;
  if (!cuFuncGetAttribute(&v, 2, f)) a->constSizeBytes = v;
  if (!cuFuncGetAttribute(&v, 3, f)) a->localSizeBytes = v;
  if (!cuFuncGetAttribute(&v, 4, f)) a->numRegs = v;
  if (!cuFuncGetAttribute(&v, 5, f)) a->ptxVersion = v;
  if (!cuFuncGetAttribute(&v, 6, f)) a->binaryVersion = v;
  if (!cuFuncGetAttribute(&v, 7, f)) a->cacheModeCA = v;
  if (!cuFuncGetAttribute(&v, 8, f)) a->maxDynamicSharedSizeBytes = v;
  if (!cuFuncGetAttribute(&v, 9, f)) a->preferredShmemCarveout = v;
  return cudaSuccess;
}
cudaError_t cudaFuncSetAttribute(const void *func, cudaFuncAttribute attr, int value) {
  ENSURE();
  CUfunction f;
  if (cudaError_t e = kernelFn(func, &f))
    return e;
  return chk(cuFuncSetAttribute(f, (int)attr, value));
}
cudaError_t cudaFuncSetCacheConfig(const void *func, cudaFuncCache c) {
  ENSURE();
  CUfunction f;
  if (cudaError_t e = kernelFn(func, &f))
    return e;
  return chk(cuFuncSetCacheConfig(f, (int)c));
}
cudaError_t cudaFuncSetSharedMemConfig(const void *, cudaSharedMemConfig) { return ensure(); }
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int *n, const void *func, int bs, size_t smem,
                                                                   unsigned flags) {
  ENSURE();
  CUfunction f;
  if (cudaError_t e = kernelFn(func, &f))
    return e;
  return chk(cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(n, f, bs, smem, flags));
}
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int *n, const void *func, int bs, size_t smem) {
  return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(n, func, bs, smem, 0);
}
cudaError_t cudaProfilerStart(void) { return ensure() ? g_last : chk(cuProfilerStart()); }
cudaError_t cudaProfilerStop(void) { return ensure() ? g_last : chk(cuProfilerStop()); }

// ---- graphs ----
cudaError_t cudaStreamBeginCapture(cudaStream_t s, cudaStreamCaptureMode m) {
  ENSURE();
  return chk(cuStreamBeginCapture_v2(cs(s), (int)m));
}
cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t *g) {
  ENSURE();
  return chk(cuStreamEndCapture(cs(s), (CUgraph *)g));
}
cudaError_t cudaGraphInstantiate(cudaGraphExec_t *e, cudaGraph_t g, unsigned long long flags) {
  ENSURE();
  return chk(cuGraphInstantiateWithFlags((CUgraphExec *)e, (CUgraph)g, flags));
}
cudaError_t cudaGraphLaunch(cudaGraphExec_t e, cudaStream_t s) {
  ENSURE();
  return chk(cuGraphLaunch((CUgraphExec)e, cs(s)));
}
cudaError_t cudaGraphDestroy(cudaGraph_t g) {
  ENSURE();
  return chk(cuGraphDestroy((CUgraph)g));
}
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t e) {
  ENSURE();
  return chk(cuGraphExecDestroy((CUgraphExec)e));
}

} // extern "C"
