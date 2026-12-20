//! Entry points without a module of their own: initialization, versions, errors, launches, occupancy,
//! mipmapped arrays, the profiler and cuGetProcAddress
use super::*;
use super::errors::error_text;
use super::graph::{valid_mode, THREAD_MODE};
use super::occupancy::blocks_per_sm;
use super::stream::{Op, submit_to};
use super::texture::{ARRAYS, Array, MIPMAPS, MipmappedArray, alloc_zeroed, layers_of, validate_desc};

/// cuInit: "Currently, the Flags parameter must be 0" (CUDA_ERROR_INVALID_VALUE otherwise)
pub(crate) unsafe fn init(flags: c_uint) -> CUresult {
    if flags != 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    if DEINITIALIZED.load(Ordering::Relaxed) {
        return Err(CUerror::DEINITIALIZED);
    }
    let mut first = false;
    let g = GLOBAL.get_or_init(|| {
        first = true;
        backend::init().map(|device| Global {
            device,
            primary: Box::new(Context::new(true, 0)),
            last_error: Mutex::new(String::new()),
        })
    });
    match g {
        Ok(g) => {
            if first {
                context::register(&*g.primary);
                // the driver is torn down at exit: later calls (from other atexit handlers or destructors)
                // return CUDA_ERROR_DEINITIALIZED
                atexit(mark_deinitialized);
            }
            Ok(())
        }
        Err(e) => {
            if std::env::var_os("ZLUDA_METAL_LOG").is_some() {
                eprintln!("[zluda metal] cuInit failed: {e}");
            }
            Err(CUerror::NO_DEVICE)
        }
    }
}

/// cuDriverGetVersion works before cuInit
pub(crate) unsafe fn get_version(version: &mut c_int) -> CUresult {
    *version = DRIVER_VERSION;
    Ok(())
}

pub(crate) unsafe fn launch_kernel(
    func: CUfunction,
    grid_x: c_uint,
    grid_y: c_uint,
    grid_z: c_uint,
    block_x: c_uint,
    block_y: c_uint,
    block_z: c_uint,
    shared_mem_bytes: c_uint,
    stream: CUstream,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> CUresult {
    ensure_current()?;
    let l = prepare_launch(func.0.cast(), [grid_x, grid_y, grid_z], [block_x, block_y, block_z], shared_mem_bytes,
                                kernel_params, extra, None)?;
    stream::submit_to(stream.0.cast(), stream::Op::Kernel(l))
}

/// cuLaunchCooperativeKernel: as cuLaunchKernel, and the grid must be co-resident on the device
/// (CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE otherwise, the bound cuOccupancyMaxActiveBlocksPerMultiprocessor x
/// multiprocessors). The functional model runs blocks one after another: grid-wide barriers are not supported.
pub(crate) unsafe fn launch_cooperative_kernel(
    func: CUfunction,
    grid_x: c_uint,
    grid_y: c_uint,
    grid_z: c_uint,
    block_x: c_uint,
    block_y: c_uint,
    block_z: c_uint,
    shared_mem_bytes: c_uint,
    stream: CUstream,
    kernel_params: *mut *mut c_void,
) -> CUresult {
    ensure_current()?;
    let l = prepare_launch(func.0.cast(), [grid_x, grid_y, grid_z], [block_x, block_y, block_z], shared_mem_bytes,
                                kernel_params, ptr::null_mut(), None)?;
    occupancy::check_cooperative(&l)?;
    stream::submit_to(stream.0.cast(), stream::Op::Kernel(l))
}

/// cuLaunchKernelEx: the launch attributes COOPERATIVE (2, checked as cuLaunchCooperativeKernel) and
/// CLUSTER_DIMENSION (4, only 1 x 1 x 1 or the kernel's own `.reqnctapercluster`) change the launch; the
/// scheduling hints (access policy window, priority, synchronization policy, ...) are accepted and ignored
pub(crate) unsafe fn launch_kernel_ex(
    c: &CUlaunchConfig,
    func: CUfunction,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> CUresult {
    ensure_current()?;
    if c.numAttrs > 0 && c.attrs.is_null() {
        return Err(CUerror::INVALID_VALUE);
    }
    let attrs = std::slice::from_raw_parts(c.attrs, c.numAttrs as usize);
    let cluster = |a: &CUlaunchAttribute| [a.value.clusterDim.x, a.value.clusterDim.y, a.value.clusterDim.z];
    // CLUSTER_DIMENSION given at launch (an .explicitcluster kernel needs it, or its own .reqnctapercluster)
    let launch_cluster =
        attrs.iter().filter(|a| a.id == CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION).map(cluster).last();
    let grid = [c.gridDimX, c.gridDimY, c.gridDimZ];
    let block = [c.blockDimX, c.blockDimY, c.blockDimZ];
    let l = prepare_launch(func.0.cast(), grid, block, c.sharedMemBytes, kernel_params, extra, launch_cluster)?;
    for a in attrs {
        match a.id {
            CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_COOPERATIVE => {
                if a.value.cooperative != 0 {
                    occupancy::check_cooperative(&l)?;
                }
            }
            CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION => {
                let d = cluster(a);
                if d.iter().product::<u32>() > 1 && (*(l.f as *const Function)).info.cluster != d {
                    return Err(report("launch-time thread block clusters are not supported".into(),
                                  CUerror::NOT_SUPPORTED));
                }
            }
            CUlaunchAttributeID(0..=20) => {}
            _ => return Err(CUerror::INVALID_VALUE),
        }
    }
    submit_to(c.hStream.0.cast(), Op::Kernel(l))
}

pub(crate) unsafe fn profiler_start() -> CUresult {
    ensure_current()?;
    Ok(())
}

pub(crate) unsafe fn profiler_stop() -> CUresult {
    ensure_current()?;
    Ok(())
}

pub(crate) unsafe fn flush_g_p_u_direct_r_d_m_a_writes(
    _target: CUflushGPUDirectRDMAWritesTarget,
    _scope: CUflushGPUDirectRDMAWritesScope,
) -> CUresult {
    context::current()?;
    Ok(())
}

pub(crate) unsafe fn get_error_name(e: CUresult, out: *mut *const c_char) -> CUresult {
    error_text(e, out, false)
}

pub(crate) unsafe fn get_error_string(e: CUresult, out: *mut *const c_char) -> CUresult {
    error_text(e, out, true)
}

/// cuThreadExchangeStreamCaptureMode: swaps this thread's capture interaction mode
pub(crate) unsafe fn thread_exchange_stream_capture_mode(mode: &mut CUstreamCaptureMode) -> CUresult {
    global()?;
    if !valid_mode(*mode) {
        return Err(CUerror::INVALID_VALUE);
    }
    *mode = THREAD_MODE.with(|m| m.replace(*mode));
    Ok(())
}

/// cuOccupancyMaxActiveBlocksPerMultiprocessor(WithFlags): flags CU_OCCUPANCY_DEFAULT (0) or
/// CU_OCCUPANCY_DISABLE_CACHING_OVERRIDE (1); a block size of 0 is CUDA_ERROR_INVALID_VALUE
pub(crate) unsafe fn occupancy_max_active_blocks_per_multiprocessor_with_flags(
    blocks: &mut c_int,
    func: CUfunction,
    block_size: c_int,
    dynamic: usize,
    flags: c_uint,
) -> CUresult {
    global()?;
    if block_size <= 0 || flags & !1 != 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    let f = function(func.0.cast())?;
    *blocks = if dynamic > f.attrs.lock().unwrap().max_dynamic_shared as usize {
        0
    } else {
        blocks_per_sm(f, block_size as u32, dynamic as u32) as c_int
    };
    Ok(())
}

pub(crate) unsafe fn occupancy_max_active_blocks_per_multiprocessor(
    blocks: &mut c_int,
    func: CUfunction,
    block_size: c_int,
    dynamic: usize,
) -> CUresult {
    occupancy_max_active_blocks_per_multiprocessor_with_flags(blocks, func, block_size, dynamic, 0)
}

/// cuOccupancyMaxPotentialBlockSize(WithFlags): the block size (a multiple of the warp size, at most
/// blockSizeLimit if non-zero) with the highest occupancy (the larger one on a tie), and the minimum grid size
/// that reaches it (blocks per multiprocessor x multiprocessors). blockSizeToDynamicSMemSize, if not NULL, gives
/// the dynamic shared memory of each block size instead of dynamicSMemSize.
pub(crate) unsafe fn occupancy_max_potential_block_size_with_flags(
    min_grid: &mut c_int,
    block_size: &mut c_int,
    func: CUfunction,
    to_smem: CUoccupancyB2DSize,
    dynamic: usize,
    limit: c_int,
    flags: c_uint,
) -> CUresult {
    global()?;
    if limit < 0 || flags & !1 != 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    let f = function(func.0.cast())?;
    let max_dyn = f.attrs.lock().unwrap().max_dynamic_shared as usize;
    let mut top = f.max_threads() as c_int;
    if limit > 0 {
        top = top.min(limit);
    }
    let (mut best, mut best_blocks, mut best_threads) = (0, 0, 0u64);
    let sizes: Vec<c_int> = if top >= 32 { (1..=top / 32).rev().map(|k| k * 32).collect() } else { vec![top] };
    for t in sizes {
        let smem = to_smem.map_or(dynamic, |cb| cb(t));
        let b = if smem > max_dyn { 0 } else { blocks_per_sm(f, t as u32, smem as u32) };
        let active = b as u64 * t as u64;
        if active > best_threads {
            (best, best_blocks, best_threads) = (t, b, active);
        }
    }
    *block_size = best;
    *min_grid = (best_blocks * device::multiprocessors()) as c_int;
    Ok(())
}

pub(crate) unsafe fn occupancy_max_potential_block_size(
    min_grid: &mut c_int,
    block_size: &mut c_int,
    func: CUfunction,
    to_smem: CUoccupancyB2DSize,
    dynamic: usize,
    limit: c_int,
) -> CUresult {
    occupancy_max_potential_block_size_with_flags(min_grid, block_size, func, to_smem, dynamic, limit, 0)
}

/// cuOccupancyAvailableDynamicSMemPerBlock: the most dynamic shared memory per block with which numBlocks blocks
/// of blockSize threads still fit on one multiprocessor
pub(crate) unsafe fn occupancy_available_dynamic_s_memory_per_block(
    dynamic: &mut usize,
    func: CUfunction,
    num_blocks: c_int,
    block_size: c_int,
) -> CUresult {
    global()?;
    if num_blocks <= 0 || block_size <= 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    let f = function(func.0.cast())?;
    if blocks_per_sm(f, block_size as u32, 0) < num_blocks as u32 {
        *dynamic = 0;
        return Ok(());
    }
    let per_block = (device::SHARED_PER_SM / num_blocks as u32).saturating_sub(f.static_shared());
    *dynamic = per_block.min(f.attrs.lock().unwrap().max_dynamic_shared) as usize;
    Ok(())
}

/// cuGetProcAddress_v2 (CUDA 12.0): CUDA_ERROR_INVALID_VALUE for unknown flags (CU_GET_PROC_ADDRESS_DEFAULT 0,
/// LEGACY_STREAM 1, PER_THREAD_DEFAULT_STREAM 2); CUDA_ERROR_NOT_FOUND (and *pfn = NULL) for an unknown symbol or
/// one newer than the requested version, with the reason in symbolStatus. As upstream ZLUDA: the versions come
/// from zluda_bindgen's table of the driver's entry points.
pub(crate) unsafe fn get_proc_address_v2(
    symbol: &CStr,
    pfn: &mut *mut c_void,
    cuda_version: c_int,
    flags: u64,
    symbol_status: Option<&mut CUdriverProcAddressQueryResult>,
) -> CUresult {
    fn raw_match(name: &[u8], flag: u64, version: i32) -> *mut c_void {
        use crate::*;
        include!("../../../zluda_bindgen/src/process_table.rs")
    }
    if flags > 2 {
        return Err(CUerror::INVALID_VALUE);
    }
    let fn_ptr = raw_match(symbol.to_bytes(), flags, cuda_version);
    let (status, result) = match fn_ptr as usize {
        0 => (CUdriverProcAddressQueryResult::CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND, Err(CUerror::NOT_FOUND)),
        usize::MAX => (CUdriverProcAddressQueryResult::CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT, Err(CUerror::NOT_FOUND)),
        _ => (CUdriverProcAddressQueryResult::CU_GET_PROC_ADDRESS_SUCCESS, Ok(())),
    };
    if let Some(s) = symbol_status {
        *s = status;
    }
    *pfn = if result.is_ok() { fn_ptr } else { ptr::null_mut() };
    result
}

/// cuGetProcAddress (CUDA 11.3)
pub(crate) unsafe fn get_proc_address(symbol: &CStr, pfn: &mut *mut c_void, cuda_version: c_int, flags: u64) -> CUresult {
    get_proc_address_v2(symbol, pfn, cuda_version, flags, None)
}

/// cuLaunchHostFunc: the function runs on a driver thread after the stream's earlier work; later work of the
/// stream waits for it
pub(crate) unsafe fn launch_host_function(stream: CUstream, f: CUhostFn, data: *mut c_void) -> CUresult {
    context::current()?;
    let Some(f) = f else { return Err(CUerror::INVALID_VALUE) };
    submit_to(stream.0.cast(), Op::Host(f, data as usize))
}

pub(crate) unsafe fn mipmapped_array_create(
    out: &mut CUmipmappedArray,
    p: &CUDA_ARRAY3D_DESCRIPTOR,
    levels: c_uint,
) -> CUresult {
    context::current()?;
    if levels == 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    let d = *p;
    validate_desc(&d)?;
    let layers = layers_of(&d);
    let proto = Array { base: 0, owner: None, desc: d, layers };
    let max_levels = (usize::BITS - proto.w().max(proto.h()).max(proto.d()).leading_zeros()) as usize;
    let levels = (levels as usize).min(max_levels).min(16);
    let total: usize = (0..levels).map(|l| proto.bytes_level(l)).sum();
    let base = alloc_zeroed(total)?;
    let mut level_arrays = Vec::new();
    let mut off = 0;
    for l in 0..levels {
        let mut ld = d;
        ld.Width = (d.Width >> l).max(1);
        if d.Height != 0 {
            ld.Height = (d.Height >> l).max(1);
        }
        if d.Depth != 0 && d.Flags & (CUDA_ARRAY3D_LAYERED | CUDA_ARRAY3D_CUBEMAP) == 0 {
            ld.Depth = (d.Depth >> l).max(1);
        }
        level_arrays.push(ARRAYS.insert(Arc::new(Array { base: base + off as u64, owner: None, desc: ld, layers })));
        off += proto.bytes_level(l);
    }
    *out = MIPMAPS.insert(Arc::new(MipmappedArray { base, desc: d, layers, levels, level_arrays }));
    Ok(())
}

pub(crate) unsafe fn mipmapped_array_get_level(
    out: &mut CUarray,
    m: CUmipmappedArray,
    level: c_uint,
) -> CUresult {
    let Some(mm) = MIPMAPS.get(m) else { return Err(CUerror::INVALID_HANDLE) };
    if level as usize >= mm.levels {
        return Err(CUerror::INVALID_VALUE);
    }
    *out = mm.level_arrays[level as usize];
    Ok(())
}

pub(crate) unsafe fn mipmapped_array_destroy(m: CUmipmappedArray) -> CUresult {
    let Some(mm) = MIPMAPS.remove(m) else { return Err(CUerror::INVALID_HANDLE) };
    for a in &mm.level_arrays {
        ARRAYS.remove(*a);
    }
    memory::free_v2(devptr(mm.base))
}
