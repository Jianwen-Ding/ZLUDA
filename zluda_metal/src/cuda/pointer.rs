//! cuPointer*: attributes of device and host pointers
use super::*;
use super::memory::{allocs, lookup, pointer_info, write_attribute};

/// cuPointerGetAttribute: CUDA_ERROR_INVALID_VALUE for a pointer the driver does not know ("if ptr was not
/// allocated by, mapped by, or registered with a CUcontext which uses unified virtual addressing"), an unknown
/// attribute, or HOST_POINTER of memory the host cannot access
pub(crate) unsafe fn get_attribute(data: *mut c_void, attr: CUpointer_attribute, p: CUdeviceptr) -> CUresult {
    global()?;
    if data.is_null() {
        return Err(CUerror::INVALID_VALUE);
    }
    let p = p.0 as u64;
    let Some(info) = pointer_info(p) else { return Err(CUerror::INVALID_VALUE) };
    write_attribute(data, attr, p, Some(info))
}

/// cuPointerGetAttributes: "Unlike cuPointerGetAttribute, this function will not return an error when the ptr
/// encountered is not a valid CUDA pointer. Instead, the attributes are assigned default NULL values"; an
/// attribute the memory does not have (HOST_POINTER of device memory) is NULL too
pub(crate) unsafe fn get_attributes(
    n: c_uint,
    attrs: *mut CUpointer_attribute,
    data: *mut *mut c_void,
    p: CUdeviceptr,
) -> CUresult {
    global()?;
    if n > 0 && (attrs.is_null() || data.is_null()) {
        return Err(CUerror::INVALID_VALUE);
    }
    let p = p.0 as u64;
    let info = pointer_info(p);
    for i in 0..n as usize {
        let (a, d) = (*attrs.add(i), *data.add(i));
        if d.is_null() {
            return Err(CUerror::INVALID_VALUE);
        }
        match write_attribute(d, a, p, info) {
            Ok(()) => {}
            Err(_) if a == CUpointer_attribute::CU_POINTER_ATTRIBUTE_HOST_POINTER => *(d as *mut usize) = 0,
            e => return e,
        }
    }
    Ok(())
}

/// cuPointerSetAttribute: only CU_POINTER_ATTRIBUTE_SYNC_MEMOPS is settable
pub(crate) unsafe fn set_attribute(
    value: *const c_void,
    attr: CUpointer_attribute,
    p: CUdeviceptr,
) -> CUresult {
    context::current()?;
    if value.is_null() || attr.0 != 6 {
        return Err(CUerror::INVALID_VALUE);
    }
    let Some((b, _)) = lookup(p.0 as u64) else { return Err(CUerror::INVALID_VALUE) };
    if let Some(a) = allocs().get_mut(&b) {
        a.sync_memops = *(value as *const u32) != 0;
    }
    Ok(())
}
