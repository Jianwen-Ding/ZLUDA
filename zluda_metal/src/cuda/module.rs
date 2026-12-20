//! cuModule*: loading PTX modules and looking up their functions and globals
use super::*;

pub(crate) unsafe fn load_data(module: &mut CUmodule, image: *const c_void) -> CUresult {
    ensure_current()?;
    let ptx = image_to_ptx(image)?;
    crate::device_rt::flush();
    *module = CUmodule(load_module_from_ptx(ptx)?.cast());
    Ok(())
}

pub(crate) unsafe fn load_data_ex(
    module: &mut CUmodule,
    image: *const c_void,
    num_options: c_uint,
    options: *mut CUjit_option,
    values: *mut *mut c_void,
) -> CUresult {
    if num_options > 0 && (options.is_null() || values.is_null()) {
        global()?;
        return Err(CUerror::INVALID_VALUE);
    }
    load_data(module, image)
}

/// cuModuleLoadFatBinary: a fat binary holds machine code for NVIDIA GPUs (CUDA_ERROR_NO_BINARY_FOR_GPU); PTX
/// text is accepted as by cuModuleLoadData
pub(crate) unsafe fn load_fat_binary(module: &mut CUmodule, image: *const c_void) -> CUresult {
    load_data(module, image)
}

pub(crate) unsafe fn load(module: &mut CUmodule, fname: &CStr) -> CUresult {
    ensure_current()?;
    let path = fname.to_string_lossy().into_owned();
    let mut data = match std::fs::read(&path) {
        Ok(d) => d,
        Err(_) => return Err(CUerror::FILE_NOT_FOUND),
    };
    data.push(0);
    load_data(module, data.as_ptr().cast())
}

pub(crate) unsafe fn unload(module: CUmodule) -> CUresult {
    global()?;
    if !unload_module(module.0.cast()) {
        return Err(CUerror::INVALID_HANDLE);
    }
    Ok(())
}

/// cuModuleGetFunction: CUDA_ERROR_INVALID_VALUE for a NULL output or name, CUDA_ERROR_INVALID_HANDLE for an
/// invalid module, CUDA_ERROR_NOT_FOUND for an unknown name
pub(crate) unsafe fn get_function(func: &mut CUfunction, module: CUmodule, name: &CStr) -> CUresult {
    global()?;
    if !module_valid(module.0.cast()) {
        return Err(CUerror::INVALID_HANDLE);
    }
    let name = name.to_string_lossy().into_owned();
    *func = CUfunction(module_function(module.0.cast(), &name)?.cast());
    Ok(())
}

/// cuModuleGetFunctionCount (CUDA 12.4)
pub(crate) unsafe fn get_function_count(count: &mut c_uint, module: CUmodule) -> CUresult {
    global()?;
    if !module_valid(module.0.cast()) {
        return Err(CUerror::INVALID_HANDLE);
    }
    *count = module_kernel_names(module.0.cast()).len() as c_uint;
    Ok(())
}

/// cuModuleEnumerateFunctions (CUDA 12.4): the first `n` functions
pub(crate) unsafe fn enumerate_functions(functions: *mut CUfunction, n: c_uint, module: CUmodule) -> CUresult {
    global()?;
    if functions.is_null() && n > 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    if !module_valid(module.0.cast()) {
        return Err(CUerror::INVALID_HANDLE);
    }
    let names = module_kernel_names(module.0.cast());
    if (n as usize) > names.len() {
        return Err(CUerror::INVALID_VALUE);
    }
    for (i, name) in names.iter().take(n as usize).enumerate() {
        *functions.add(i) = CUfunction(module_function(module.0.cast(), name)?.cast());
    }
    Ok(())
}

/// cuModuleGetLoadingMode (CUDA 11.7): modules are loaded eagerly
pub(crate) unsafe fn get_loading_mode(mode: &mut CUmoduleLoadingMode) -> CUresult {
    global()?;
    *mode = CUmoduleLoadingMode::CU_MODULE_EAGER_LOADING;
    Ok(())
}

pub(crate) unsafe fn get_global_v2(
    dptr: Option<&mut CUdeviceptr>,
    bytes: *mut usize,
    module: CUmodule,
    name: &CStr,
) -> CUresult {
    global()?;
    if !module_valid(module.0.cast()) {
        return Err(CUerror::INVALID_HANDLE);
    }
    let name = name.to_string_lossy();
    let (a, n) = module_global(&*module.0.cast(), &name)?;
    if let Some(d) = dptr {
        *d = devptr(a);
    }
    if !bytes.is_null() {
        *bytes = n;
    }
    Ok(())
}
