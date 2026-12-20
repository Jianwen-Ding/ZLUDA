//! Device management (CUDA Driver API reference, "Device Management"): one device, ordinal 0.
//! Its limits describe the AGX simulator's device (M2 Max, `agx_sim::dispatch` occupancy model).
use super::*;
use super::context::{teardown, valid_flags};
use super::memory::{MemPool, default_pool};

pub(crate) const MAX_BLOCK: [u32; 3] = [1024, 1024, 64];
pub(crate) const MAX_GRID: [u32; 3] = [i32::MAX as u32, 65535, 65535];
/// shared memory per block without / with opt-in (cuFuncSetAttribute MAX_DYNAMIC_SHARED_SIZE_BYTES)
pub(crate) const SHARED_PER_BLOCK: u32 = 48 << 10;
pub(crate) const SHARED_PER_BLOCK_OPTIN: u32 = 64 << 10;
pub(crate) const SHARED_PER_SM: u32 = 64 << 10;
/// resident SIMD groups per core (96) x 32 lanes
pub(crate) const THREADS_PER_SM: u32 = 96 * 32;
/// a core's register file in 32-bit registers (3328 16-bit halves per lane slot x 32 lanes / 2)
pub(crate) const REGISTERS_PER_SM: u32 = 1664 * 32;
/// resident workgroups per core (32-thread workgroups cap at 55 resident SIMD groups)
pub(crate) const BLOCKS_PER_SM: u32 = 55;
pub(crate) const MAX_PERSISTING_L2: u64 = 0;
/// cuDeviceGetUuid's bytes (NVML formats them as GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx)
pub(crate) const UUID: [u8; 16] = *b"ZLUDA-METAL-0000";
/// clock rates (kHz) reported by cuDeviceGetAttribute and NVML
pub(crate) const CLOCK_KHZ: c_int = 1_398_000;
pub(crate) const MEMORY_CLOCK_KHZ: c_int = 3_200_000;
/// the last CUdevice_attribute value + 1 (attributes past the ones below report 0)
const ATTRIBUTE_MAX: c_uint = 150;

pub(crate) fn multiprocessors() -> u32 {
    crate::agx::CORES
}

/// cuDevicePrimaryCtxRetain: increments the primary context's reference count (initializing it)
pub(crate) unsafe fn primary_context_retain(ctx: &mut CUcontext, dev: CUdevice) -> CUresult {
    let g = check_device(dev)?;
    let mut st = g.primary.state.lock().unwrap();
    st.refs += 1;
    st.active = true;
    *ctx = CUcontext((&*g.primary as *const Context as *mut Context).cast());
    Ok(())
}

/// cuDevicePrimaryCtxRelease: decrements the count; at zero the primary context is destroyed (its resources
/// freed). It is not popped from any context stack. Releasing a context that is not retained:
/// CUDA_ERROR_INVALID_CONTEXT.
pub(crate) unsafe fn primary_context_release_v2(dev: CUdevice) -> CUresult {
    let g = check_device(dev)?;
    {
        let mut st = g.primary.state.lock().unwrap();
        if st.refs == 0 {
            return Err(CUerror::INVALID_CONTEXT);
        }
        st.refs -= 1;
        if st.refs > 0 {
            return Ok(());
        }
        st.active = false;
    }
    teardown(&g.primary);
    Ok(())
}

pub(crate) unsafe fn primary_context_release(dev: CUdevice) -> CUresult {
    primary_context_release_v2(dev)
}

/// cuDevicePrimaryCtxReset: "Destroy all allocations and reset all state on the primary context" (its sticky
/// error too). "Resetting the primary context does not release it": the reference count stays and the next use
/// initializes it again.
pub(crate) unsafe fn primary_context_reset_v2(dev: CUdevice) -> CUresult {
    let g = check_device(dev)?;
    teardown(&g.primary);
    let mut st = g.primary.state.lock().unwrap();
    st.active = false;
    st.cache_config = 0;
    st.shmem_config = 0;
    Ok(())
}

pub(crate) unsafe fn primary_context_reset(dev: CUdevice) -> CUresult {
    primary_context_reset_v2(dev)
}

/// cuDevicePrimaryCtxGetState: the flags and whether the primary context is active
pub(crate) unsafe fn primary_context_get_state(
    dev: CUdevice,
    flags: &mut c_uint,
    active: &mut c_int,
) -> CUresult {
    let g = check_device(dev)?;
    let st = g.primary.state.lock().unwrap();
    *flags = g.primary.flags.load(Ordering::Relaxed);
    *active = (st.refs > 0 && st.active) as c_int;
    Ok(())
}

/// cuDevicePrimaryCtxSetFlags: the flags the primary context uses (since CUDA 11 also while it is active);
/// invalid flags: CUDA_ERROR_INVALID_VALUE
pub(crate) unsafe fn primary_context_set_flags_v2(dev: CUdevice, flags: c_uint) -> CUresult {
    let g = check_device(dev)?;
    if !valid_flags(flags) {
        return Err(CUerror::INVALID_VALUE);
    }
    g.primary.flags.store(flags, Ordering::Relaxed);
    Ok(())
}

pub(crate) unsafe fn primary_context_set_flags(dev: CUdevice, flags: c_uint) -> CUresult {
    primary_context_set_flags_v2(dev, flags)
}

pub(crate) unsafe fn get_count(count: &mut c_int) -> CUresult {
    global()?;
    *count = 1;
    Ok(())
}

pub(crate) unsafe fn get(device: &mut CUdevice, ordinal: c_int) -> CUresult {
    global()?;
    if ordinal != 0 {
        return Err(CUerror::INVALID_DEVICE);
    }
    *device = 0;
    Ok(())
}

pub(crate) unsafe fn get_name(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult {
    let g = check_device(dev)?;
    if name.is_null() || len <= 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    let bytes = g.device.name.as_bytes();
    let n = bytes.len().min(len as usize - 1);
    ptr::copy_nonoverlapping(bytes.as_ptr(), name as *mut u8, n);
    *name.add(n) = 0;
    Ok(())
}

pub(crate) unsafe fn total_mem_v2(bytes: &mut usize, dev: CUdevice) -> CUresult {
    let g = check_device(dev)?;
    *bytes = g.device.total_memory as usize;
    Ok(())
}

pub(crate) unsafe fn compute_capability(major: &mut c_int, minor: &mut c_int, dev: CUdevice) -> CUresult {
    check_device(dev)?;
    *major = CC_MAJOR;
    *minor = CC_MINOR;
    Ok(())
}

/// cuDeviceGetAttribute: every CUdevice_attribute; CUDA_ERROR_INVALID_VALUE for values outside the enumeration
pub(crate) unsafe fn get_attribute(value: &mut c_int, attrib: CUdevice_attribute, dev: CUdevice) -> CUresult {
    let g = check_device(dev)?;
    let agx = backend::use_agx() as c_int;
    let max_threads = g.device.max_threads_per_threadgroup.min(1024) as c_int;
    *value = match attrib.0 {
        1 => max_threads,                                 // MAX_THREADS_PER_BLOCK
        2 => MAX_BLOCK[0].min(max_threads as u32) as c_int, // MAX_BLOCK_DIM_X
        3 => MAX_BLOCK[1].min(max_threads as u32) as c_int, // MAX_BLOCK_DIM_Y
        4 => MAX_BLOCK[2] as c_int,                       // MAX_BLOCK_DIM_Z
        5 => MAX_GRID[0] as c_int,                        // MAX_GRID_DIM_X
        6 => MAX_GRID[1] as c_int,                        // MAX_GRID_DIM_Y
        7 => MAX_GRID[2] as c_int,                        // MAX_GRID_DIM_Z
        8 => SHARED_PER_BLOCK as c_int,                   // MAX_SHARED_MEMORY_PER_BLOCK
        9 => 65536,                                       // TOTAL_CONSTANT_MEMORY
        10 => 32,                                         // WARP_SIZE
        11 => i32::MAX,                                   // MAX_PITCH
        12 => REGISTERS_PER_SM as c_int,                  // MAX_REGISTERS_PER_BLOCK
        13 => CLOCK_KHZ,                                  // CLOCK_RATE (kHz)
        14 => 512,                                        // TEXTURE_ALIGNMENT
        15 => 0,                                          // GPU_OVERLAP (copies and kernels do not overlap)
        16 => multiprocessors() as c_int,                 // MULTIPROCESSOR_COUNT
        17 => 0,                                          // KERNEL_EXEC_TIMEOUT
        18 => g.device.unified_memory as c_int,           // INTEGRATED
        19 => agx,                                        // CAN_MAP_HOST_MEMORY
        20 => 0,                                          // COMPUTE_MODE (default)
        21..=29 => 0,                                     // texture limits (no textures)
        30 => 0,                                          // SURFACE_ALIGNMENT
        31 => 0,                                          // CONCURRENT_KERNELS (one kernel at a time)
        32 => 0,                                          // ECC_ENABLED
        33 | 34 => 0,                                     // PCI_BUS_ID, PCI_DEVICE_ID
        35 => 0,                                          // TCC_DRIVER
        36 => MEMORY_CLOCK_KHZ,                           // MEMORY_CLOCK_RATE (kHz)
        37 => 512,                                        // GLOBAL_MEMORY_BUS_WIDTH
        38 => 8 << 20,                                    // L2_CACHE_SIZE
        39 => THREADS_PER_SM as c_int,                    // MAX_THREADS_PER_MULTIPROCESSOR
        40 => 0,                                          // ASYNC_ENGINE_COUNT
        41 => 1,                                          // UNIFIED_ADDRESSING
        42..=49 => 0,                                     // texture limits
        50 => 0,                                          // PCI_DOMAIN_ID
        51 => 32,                                         // TEXTURE_PITCH_ALIGNMENT
        52..=74 => 0,                                     // texture / surface limits
        75 => CC_MAJOR,                                   // COMPUTE_CAPABILITY_MAJOR
        76 => CC_MINOR,                                   // COMPUTE_CAPABILITY_MINOR
        77 => 0,                                          // MAXIMUM_TEXTURE1D_MIPMAPPED_WIDTH
        78 => 1,                                          // STREAM_PRIORITIES_SUPPORTED
        79 | 80 => 1,                                     // GLOBAL / LOCAL_L1_CACHE_SUPPORTED
        81 => SHARED_PER_SM as c_int,                     // MAX_SHARED_MEMORY_PER_MULTIPROCESSOR
        82 => REGISTERS_PER_SM as c_int,                  // MAX_REGISTERS_PER_MULTIPROCESSOR
        83 => agx,                                        // MANAGED_MEMORY
        84 | 85 => 0,                                     // MULTI_GPU_BOARD(_GROUP_ID)
        86 => 0,                                          // HOST_NATIVE_ATOMIC_SUPPORTED
        87 => 64,                                         // SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO (software f64)
        88 => 0,                                          // PAGEABLE_MEMORY_ACCESS
        89 => agx,                                        // CONCURRENT_MANAGED_ACCESS
        90 => 0,                                          // COMPUTE_PREEMPTION_SUPPORTED
        91 => agx,                                        // CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM
        92..=94 => 0,                                     // stream memory operations (v1)
        95 | 96 => 0,                                     // COOPERATIVE_(MULTI_DEVICE_)LAUNCH
        97 => SHARED_PER_BLOCK_OPTIN as c_int,            // MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
        98 => 0,                                          // CAN_FLUSH_REMOTE_WRITES
        99 => agx,                                        // HOST_REGISTER_SUPPORTED
        100 => 0,                                         // PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES
        101 => agx,                                       // DIRECT_MANAGED_MEM_ACCESS_FROM_HOST
        102 => 0,                                         // VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
        103..=105 => 0,                                   // HANDLE_TYPE_*_SUPPORTED
        106 => BLOCKS_PER_SM as c_int,                    // MAX_BLOCKS_PER_MULTIPROCESSOR
        107 => 0,                                         // GENERIC_COMPRESSION_SUPPORTED
        108 => MAX_PERSISTING_L2 as c_int,                // MAX_PERSISTING_L2_CACHE_SIZE
        109 => 0,                                         // MAX_ACCESS_POLICY_WINDOW_SIZE
        110 => 0,                                         // GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED
        111 => 0,                                         // RESERVED_SHARED_MEMORY_PER_BLOCK
        112 => 0,                                         // SPARSE_CUDA_ARRAY_SUPPORTED
        113 => agx,                                       // READ_ONLY_HOST_REGISTER_SUPPORTED
        114 => 0,                                         // TIMELINE_SEMAPHORE_INTEROP_SUPPORTED
        115 => 1,                                         // MEMORY_POOLS_SUPPORTED
        116..=119 => 0,                                   // GPU_DIRECT_RDMA_*, MEMPOOL_SUPPORTED_HANDLE_TYPES
        120 => 0,                                         // CLUSTER_LAUNCH (launch-time clusters)
        121..=125 => 0,                                   // DEFERRED_MAPPING, 64-bit stream mem ops, DMA_BUF, IPC events
        126 => 1,                                         // MEM_SYNC_DOMAIN_COUNT
        127..=130 => 0,                                   // TENSOR_MAP_ACCESS, FABRIC, UNIFIED_FUNCTION_POINTERS, NUMA_CONFIG
        131 => -1,                                        // NUMA_ID
        132 | 133 => 0,                                   // MULTICAST_SUPPORTED, MPS_ENABLED
        134 => -1,                                        // HOST_NUMA_ID
        135..=149 => 0,
        _ => return Err(CUerror::INVALID_VALUE),
    };
    debug_assert!(attrib.0 < ATTRIBUTE_MAX);
    Ok(())
}

pub(crate) unsafe fn get_uuid(uuid: &mut CUuuid, dev: CUdevice) -> CUresult {
    check_device(dev)?;
    *uuid = CUuuid { bytes: UUID };
    Ok(())
}

pub(crate) unsafe fn get_uuid_v2(uuid: &mut CUuuid, dev: CUdevice) -> CUresult {
    get_uuid(uuid, dev)
}

/// cuDeviceGetPCIBusId: "[domain]:[bus]:[device].[function]", at most len - 1 characters
pub(crate) unsafe fn get_p_c_i_bus_id(bus_id: *mut c_char, len: c_int, dev: CUdevice) -> CUresult {
    check_device(dev)?;
    if bus_id.is_null() || len <= 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    let s = b"0000:00:00.0";
    let n = s.len().min(len as usize - 1);
    ptr::copy_nonoverlapping(s.as_ptr(), bus_id as *mut u8, n);
    *bus_id.add(n) = 0;
    Ok(())
}

pub(crate) unsafe fn get_by_p_c_i_bus_id(dev: &mut CUdevice, bus_id: &CStr) -> CUresult {
    global()?;
    let s = bus_id.to_string_lossy().to_ascii_lowercase();
    if s == "0000:00:00.0" || s == "00:00.0" || s == "0000:00:00" {
        *dev = 0;
        Ok(())
    } else {
        Err(CUerror::INVALID_DEVICE)
    }
}

pub(crate) unsafe fn get_properties(prop: &mut CUdevprop, dev: CUdevice) -> CUresult {
    check_device(dev)?;
    let a = |i| {
        let mut v = 0;
        let _ = get_attribute(&mut v, CUdevice_attribute(i), dev);
        v
    };
    *prop = CUdevprop {
        maxThreadsPerBlock: a(1),
        maxThreadsDim: [a(2), a(3), a(4)],
        maxGridSize: [a(5), a(6), a(7)],
        sharedMemPerBlock: a(8),
        totalConstantMemory: a(9),
        SIMDWidth: a(10),
        memPitch: a(11),
        regsPerBlock: a(12),
        clockRate: a(13),
        textureAlign: a(14),
    };
    Ok(())
}

/// cuDeviceCanAccessPeer: 0, there is no other device
pub(crate) unsafe fn can_access_peer(can: &mut c_int, dev: CUdevice, peer: CUdevice) -> CUresult {
    check_device(dev)?;
    check_device(peer)?;
    *can = 0;
    Ok(())
}

/// cuDeviceGetP2PAttribute: the source and destination must be different devices (CUDA_ERROR_INVALID_DEVICE)
pub(crate) unsafe fn get_p2_p_attribute(
    _value: &mut c_int,
    _attrib: CUdevice_P2PAttribute,
    src: CUdevice,
    dst: CUdevice,
) -> CUresult {
    check_device(src)?;
    check_device(dst)?;
    Err(CUerror::INVALID_DEVICE)
}

/// cuDeviceGetExecAffinitySupport: no execution affinity types
pub(crate) unsafe fn get_exec_affinity_support(
    pi: &mut c_int,
    ty: CUexecAffinityType,
    dev: CUdevice,
) -> CUresult {
    check_device(dev)?;
    if ty.0 != 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    *pi = 0;
    Ok(())
}

pub(crate) unsafe fn get_default_memory_pool(pool: &mut CUmemoryPool, dev: CUdevice) -> CUresult {
    check_device(dev)?;
    *pool = (default_pool() as *const MemPool as *mut MemPool).cast();
    Ok(())
}

pub(crate) unsafe fn get_memory_pool(pool: &mut CUmemoryPool, dev: CUdevice) -> CUresult {
    get_default_memory_pool(pool, dev)
}

/// cuDeviceSetMemPool: only the default pool exists
pub(crate) unsafe fn set_memory_pool(dev: CUdevice, pool: CUmemoryPool) -> CUresult {
    check_device(dev)?;
    if pool as *const MemPool != default_pool() {
        return Err(CUerror::INVALID_VALUE);
    }
    Ok(())
}
