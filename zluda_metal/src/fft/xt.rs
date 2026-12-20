//! The rest of cufftXt on one GPU: XtSetGPUs (device 0), the descriptor API (XtMalloc / XtFree / XtMemcpy and
//! XtExecDescriptor*: a descriptor holds one device buffer, sized for the plan's input, output or in-place data),
//! XtSetWorkArea / XtSetWorkAreaPolicy (recorded: execution allocates its own buffers), the int64 plan properties
//! (recorded, no effect), and the callbacks: XtClearCallback succeeds (none can be set), XtSetCallback,
//! XtSetCallbackSharedSize and XtSetJITCallback return CUFFT_NOT_SUPPORTED (a callback is device code of the
//! application's, or LTO-IR, which the transforms here cannot call), as does XtQueryPlan (multi-GPU factors).

use super::*;
use std::os::raw::c_char;

/// The bytes of a plan's data for a descriptor format
fn desc_bytes(plan: cufftHandle, format: cufftXtSubFormat) -> Result<usize, cufftError_t> {
    let (kind, half, dims, batch, inl, outl, elem) = with_plan(plan, |p| {
        (p.kind, p.half, p.dims, p.batch, p.inl.map(|l| (l.stride, l.dist, l.e1, l.e2)),
         p.outl.map(|l| (l.stride, l.dist, l.e1, l.e2)), p.elem())
    })?;
    let lay = |l: (i64, i64, i64, i64)| Layout { stride: l.0, dist: l.1, e1: l.2, e2: l.3 };
    // 0 complex, 1 real, 2 half-spectrum complex
    let (in_mode, out_mode) = match kind {
        cufftType::CUFFT_R2C | cufftType::CUFFT_D2Z => (1, 2),
        cufftType::CUFFT_C2R | cufftType::CUFFT_Z2D => (2, 1),
        _ => (0, 0),
    };
    let last = |mode: i32| if mode == 2 { dims[2] / 2 + 1 } else { dims[2] };
    let side = |l: Option<(i64, i64, i64, i64)>, mode: i32, in_place: bool| {
        let lo = l.map(lay).unwrap_or_else(|| default_layout(dims, mode == 2, mode == 1 && in_place));
        span(&lo, dims, last(mode), batch, mode != 1)
    };
    let scalars = match format {
        cufftXtSubFormat::CUFFT_XT_FORMAT_INPUT
        | cufftXtSubFormat::CUFFT_XT_FORMAT_1D_INPUT_SHUFFLED
        | cufftXtSubFormat::CUFFT_XT_FORMAT_DISTRIBUTED_INPUT => side(inl, in_mode, false),
        cufftXtSubFormat::CUFFT_XT_FORMAT_OUTPUT | cufftXtSubFormat::CUFFT_XT_FORMAT_DISTRIBUTED_OUTPUT => {
            side(outl, out_mode, false)
        }
        cufftXtSubFormat::CUFFT_XT_FORMAT_INPLACE | cufftXtSubFormat::CUFFT_XT_FORMAT_INPLACE_SHUFFLED => {
            side(inl, in_mode, true).max(side(outl, out_mode, true))
        }
        _ => return Err(cufftError_t::INVALID_VALUE),
    };
    let es = if half != 0 { 2 } else { elem };
    Ok(scalars.max(0) as usize * es as usize)
}

/// A descriptor's buffer: (device address, bytes)
unsafe fn buffer(d: *const cudaLibXtDesc) -> Result<(u64, usize), cufftError_t> {
    let d = d.as_ref().ok_or(cufftError_t::INVALID_VALUE)?;
    let x = d.descriptor.as_ref().ok_or(cufftError_t::INVALID_VALUE)?;
    if x.nGPUs != 1 {
        return Err(cufftError_t::INVALID_VALUE);
    }
    Ok((x.data[0] as u64, x.size[0]))
}

/// The host address of `bytes` at device address `a`
unsafe fn host(a: u64, bytes: usize) -> Result<*mut u8, cufftError_t> {
    let (p, n) = agx::host_pointer(a).ok_or(cufftError_t::INVALID_VALUE)?;
    if (n as usize) < bytes {
        return Err(cufftError_t::INVALID_VALUE);
    }
    Ok(p as *mut u8)
}

fn props() -> &'static Mutex<HashMap<(cufftHandle, cufftProperty), i64>> {
    static P: OnceLock<Mutex<HashMap<(cufftHandle, cufftProperty), i64>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashMap::new()))
}

/// NVFFT_PLAN_PROPERTY_INT64_PATIENT_JIT 1, MAX_NUM_HOST_THREADS 2, BLUESTEIN_ONLY 3, DISABLE_FMA 4 (cuda_types
/// names the first two)
fn prop_ok(plan: cufftHandle, prop: cufftProperty) -> cufftResult {
    with_plan(plan, |_| ())?;
    if !(1..=4).contains(&prop.0) {
        return Err(cufftError_t::INVALID_VALUE);
    }
    Ok(())
}

pub(super) unsafe fn xt_set_g_p_us(plan: cufftHandle, n: c_int, which: *mut c_int) -> cufftResult {
    with_plan(plan, |_| ())?;
    if n < 1 || which.is_null() {
        return Err(cufftError_t::INVALID_VALUE);
    }
    // one device: ordinal 0
    if n != 1 || *which != 0 {
        return Err(cufftError_t::INVALID_DEVICE);
    }
    Ok(())
}

pub(super) unsafe fn xt_malloc(plan: cufftHandle, desc: &mut *mut cudaLibXtDesc, format: cufftXtSubFormat)
                               -> cufftResult {
    let bytes = desc_bytes(plan, format)?;
    let a = agx::alloc(bytes.max(16) as u64).map_err(|_| cufftError_t::ALLOC_FAILED)?;
    let mut x = Box::new(cudaXtDesc {
        version: 1,
        nGPUs: 1,
        GPUs: [0; 64],
        data: [std::ptr::null_mut(); 64],
        size: [0; 64],
        cudaXtState: std::ptr::null_mut(),
    });
    x.data[0] = a as *mut c_void;
    x.size[0] = bytes;
    *desc = Box::into_raw(Box::new(cudaLibXtDesc {
        version: 1,
        descriptor: Box::into_raw(x),
        library: libFormat::LIB_FORMAT_CUFFT,
        subFormat: format.0 as c_int,
        libDescriptor: std::ptr::null_mut(),
    }));
    Ok(())
}

pub(super) unsafe fn xt_free(desc: *mut cudaLibXtDesc) -> cufftResult {
    if desc.is_null() {
        return Err(cufftError_t::INVALID_VALUE);
    }
    let d = Box::from_raw(desc);
    if !d.descriptor.is_null() {
        let x = Box::from_raw(d.descriptor);
        for g in 0..(x.nGPUs.clamp(0, x.data.len() as c_int) as usize) {
            if !x.data[g].is_null() {
                agx::free(x.data[g] as u64);
            }
        }
    }
    Ok(())
}

pub(super) unsafe fn xt_memory_copy(plan: cufftHandle, dst: *mut c_void, src: *mut c_void, kind: cufftXtCopyType)
                               -> cufftResult {
    with_plan(plan, |_| ())?;
    if dst.is_null() || src.is_null() {
        return Err(cufftError_t::INVALID_VALUE);
    }
    match kind {
        cufftXtCopyType::CUFFT_COPY_HOST_TO_DEVICE => {
            let (a, n) = buffer(dst as *const cudaLibXtDesc)?;
            std::ptr::copy_nonoverlapping(src as *const u8, host(a, n)?, n);
        }
        cufftXtCopyType::CUFFT_COPY_DEVICE_TO_HOST => {
            let (a, n) = buffer(src as *const cudaLibXtDesc)?;
            std::ptr::copy_nonoverlapping(host(a, n)? as *const u8, dst as *mut u8, n);
        }
        cufftXtCopyType::CUFFT_COPY_DEVICE_TO_DEVICE => {
            let (s, ns) = buffer(src as *const cudaLibXtDesc)?;
            let (d, nd) = buffer(dst as *const cudaLibXtDesc)?;
            let n = ns.min(nd);
            std::ptr::copy(host(s, n)? as *const u8, host(d, n)?, n);
        }
        _ => return Err(cufftError_t::INVALID_VALUE),
    }
    Ok(())
}

pub(super) unsafe fn xt_exec_descriptor(plan: cufftHandle, input: *mut cudaLibXtDesc, output: *mut cudaLibXtDesc,
                                        dir: c_int) -> cufftResult {
    let (i, o) = (buffer(input)?.0, buffer(output)?.0);
    xt_exec(plan, i as _, o as _, dir)
}

pub(super) unsafe fn xt_exec_descriptor_c2_c(plan: cufftHandle, input: *mut cudaLibXtDesc,
                                             output: *mut cudaLibXtDesc, dir: c_int) -> cufftResult {
    exec_c2_c(plan, buffer(input)?.0 as _, buffer(output)?.0 as _, dir)
}

pub(super) unsafe fn xt_exec_descriptor_z2_z(plan: cufftHandle, input: *mut cudaLibXtDesc,
                                             output: *mut cudaLibXtDesc, dir: c_int) -> cufftResult {
    exec_z2_z(plan, buffer(input)?.0 as _, buffer(output)?.0 as _, dir)
}

pub(super) unsafe fn xt_exec_descriptor_r2_c(plan: cufftHandle, input: *mut cudaLibXtDesc,
                                             output: *mut cudaLibXtDesc) -> cufftResult {
    exec_r2_c(plan, buffer(input)?.0 as _, buffer(output)?.0 as _)
}

pub(super) unsafe fn xt_exec_descriptor_d2_z(plan: cufftHandle, input: *mut cudaLibXtDesc,
                                             output: *mut cudaLibXtDesc) -> cufftResult {
    exec_d2_z(plan, buffer(input)?.0 as _, buffer(output)?.0 as _)
}

pub(super) unsafe fn xt_exec_descriptor_c2_r(plan: cufftHandle, input: *mut cudaLibXtDesc,
                                             output: *mut cudaLibXtDesc) -> cufftResult {
    exec_c2_r(plan, buffer(input)?.0 as _, buffer(output)?.0 as _)
}

pub(super) unsafe fn xt_exec_descriptor_z_2d(plan: cufftHandle, input: *mut cudaLibXtDesc,
                                             output: *mut cudaLibXtDesc) -> cufftResult {
    exec_z_2d(plan, buffer(input)?.0 as _, buffer(output)?.0 as _)
}

pub(super) unsafe fn xt_set_work_area(plan: cufftHandle, areas: &mut *mut c_void) -> cufftResult {
    set_work_area(plan, *areas)
}

pub(super) fn xt_set_work_area_policy(plan: cufftHandle, policy: cufftXtWorkAreaPolicy, size: *mut usize)
                                      -> cufftResult {
    let _ = size;
    with_plan(plan, |_| ())?;
    if !(cufftXtWorkAreaPolicy::CUFFT_WORKAREA_MINIMAL.0..=cufftXtWorkAreaPolicy::CUFFT_WORKAREA_PERFORMANCE.0)
        .contains(&policy.0)
    {
        return Err(cufftError_t::INVALID_VALUE);
    }
    Ok(())
}

pub(super) fn xt_query_plan(plan: cufftHandle, query: *mut c_void, kind: cufftXtQueryType) -> cufftResult {
    let _ = (query, kind);
    with_plan(plan, |_| ())?;
    Err(cufftError_t::NOT_SUPPORTED)
}

pub(super) unsafe fn get_plan_property_int64(plan: cufftHandle, prop: cufftProperty, v: *mut c_longlong)
                                             -> cufftResult {
    prop_ok(plan, prop)?;
    if v.is_null() {
        return Err(cufftError_t::INVALID_VALUE);
    }
    *v = props().lock().unwrap().get(&(plan, prop)).copied().unwrap_or(0);
    Ok(())
}

pub(super) fn set_plan_property_int64(plan: cufftHandle, prop: cufftProperty, v: c_longlong) -> cufftResult {
    prop_ok(plan, prop)?;
    if v < 0 {
        return Err(cufftError_t::INVALID_VALUE);
    }
    props().lock().unwrap().insert((plan, prop), v);
    Ok(())
}

pub(super) fn reset_plan_property(plan: cufftHandle, prop: cufftProperty) -> cufftResult {
    prop_ok(plan, prop)?;
    props().lock().unwrap().remove(&(plan, prop));
    Ok(())
}

pub(super) fn xt_set_callback(plan: cufftHandle, routine: *mut *mut c_void, kind: cufftXtCallbackType,
                              info: *mut *mut c_void) -> cufftResult {
    let _ = (routine, kind, info);
    with_plan(plan, |_| ())?;
    Err(cufftError_t::NOT_SUPPORTED)
}

pub(super) fn xt_clear_callback(plan: cufftHandle, kind: cufftXtCallbackType) -> cufftResult {
    let _ = kind;
    with_plan(plan, |_| ())?;
    Ok(())
}

pub(super) fn xt_set_callback_shared_size(plan: cufftHandle, kind: cufftXtCallbackType, bytes: usize) -> cufftResult {
    let _ = (kind, bytes);
    with_plan(plan, |_| ())?;
    Err(cufftError_t::NOT_SUPPORTED)
}

pub(super) fn xt_set_j_i_t_callback(plan: cufftHandle, name: *const c_char, fatbin: *const c_void, size: usize,
                                    kind: cufftXtCallbackType, info: *mut *mut c_void) -> cufftResult {
    let _ = (name, fatbin, size, kind, info);
    with_plan(plan, |_| ())?;
    Err(cufftError_t::NOT_SUPPORTED)
}
