//! cuLink*: the JIT linker, which takes one PTX input
use super::*;
use super::library::{LINKS, LinkState};

pub(crate) unsafe fn create_v2(
    num_options: c_uint,
    options: *mut CUjit_option,
    values: *mut *mut c_void,
    state: &mut CUlinkState,
) -> CUresult {
    context::current()?;
    if num_options > 0 && (options.is_null() || values.is_null()) {
        return Err(CUerror::INVALID_VALUE);
    }
    *state = LINKS.insert(Arc::new(LinkState { inputs: Mutex::new(vec![]), out: Mutex::new(vec![]) }));
    Ok(())
}

/// cuLinkAddData: PTX inputs; machine code inputs (cubin, fatbin, objects, libraries) are for NVIDIA GPUs only
/// (CUDA_ERROR_NO_BINARY_FOR_GPU), NVVM IR is not supported
pub(crate) unsafe fn add_data_v2(
    state: CUlinkState,
    ty: CUjitInputType,
    data: *mut c_void,
    size: usize,
    _name: *const c_char,
    num_options: c_uint,
    options: *mut CUjit_option,
    values: *mut *mut c_void,
) -> CUresult {
    global()?;
    let Some(l) = LINKS.get(state) else { return Err(CUerror::INVALID_HANDLE) };
    if data.is_null() || size == 0 || (num_options > 0 && (options.is_null() || values.is_null())) {
        return Err(CUerror::INVALID_VALUE);
    }
    match ty {
        CUjitInputType::CU_JIT_INPUT_PTX => {
            let b = std::slice::from_raw_parts(data as *const u8, size);
            let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
            l.inputs.lock().unwrap().push(b[..end].to_vec());
            Ok(())
        }
        CUjitInputType::CU_JIT_INPUT_NVVM => Err(CUerror::NOT_SUPPORTED),
        CUjitInputType(0..=4) => Err(CUerror::NO_BINARY_FOR_GPU),
        _ => Err(CUerror::INVALID_VALUE),
    }
}

pub(crate) unsafe fn add_file_v2(
    state: CUlinkState,
    ty: CUjitInputType,
    path: &CStr,
    num_options: c_uint,
    options: *mut CUjit_option,
    values: *mut *mut c_void,
) -> CUresult {
    global()?;
    let data = match std::fs::read(path.to_string_lossy().as_ref()) {
        Ok(d) => d,
        Err(_) => return Err(CUerror::FILE_NOT_FOUND),
    };
    add_data_v2(state, ty, data.as_ptr() as *mut c_void, data.len(), path.as_ptr(), num_options, options, values)
}

/// cuLinkComplete: the linked image, valid until cuLinkDestroy. Linking several PTX modules is not supported.
pub(crate) unsafe fn complete(state: CUlinkState, image: &mut *mut c_void, size: &mut usize) -> CUresult {
    global()?;
    let Some(l) = LINKS.get(state) else { return Err(CUerror::INVALID_HANDLE) };
    let inputs = l.inputs.lock().unwrap();
    match inputs.len() {
        0 => Err(CUerror::INVALID_VALUE),
        1 => {
            let mut out = l.out.lock().unwrap();
            *out = inputs[0].clone();
            out.push(0);
            *image = out.as_mut_ptr() as *mut c_void;
            *size = out.len();
            Ok(())
        }
        _ => Err(report("linking several PTX modules is not supported".into(), CUerror::NOT_SUPPORTED)),
    }
}

pub(crate) unsafe fn destroy(state: CUlinkState) -> CUresult {
    global()?;
    match LINKS.remove(state) {
        Some(_) => Ok(()),
        None => Err(CUerror::INVALID_HANDLE),
    }
}
