//! cuKernel*: the kernels of a library, which are its module's functions
use super::*;
use super::library::Library;

/// cuKernelGetFunction: the kernel's function in the current context (CUDA_ERROR_INVALID_CONTEXT without one)
pub(crate) unsafe fn get_function(func: &mut CUfunction, kernel: CUkernel) -> CUresult {
    context::current()?;
    function(kernel.cast())?;
    *func = CUfunction(kernel.cast());
    Ok(())
}

/// cuKernelGetAttribute: as cuFuncGetAttribute (one device)
pub(crate) unsafe fn get_attribute(
    value: &mut c_int,
    attrib: CUfunction_attribute,
    kernel: CUkernel,
    dev: CUdevice,
) -> CUresult {
    check_device(dev)?;
    function::get_attribute(value, attrib, CUfunction(kernel.cast()))
}

pub(crate) unsafe fn set_attribute(
    attrib: CUfunction_attribute,
    value: c_int,
    kernel: CUkernel,
    dev: CUdevice,
) -> CUresult {
    check_device(dev)?;
    function::set_attribute(CUfunction(kernel.cast()), attrib, value)
}

pub(crate) unsafe fn set_cache_config(kernel: CUkernel, config: CUfunc_cache, dev: CUdevice) -> CUresult {
    check_device(dev)?;
    function::set_cache_config(CUfunction(kernel.cast()), config)
}

pub(crate) unsafe fn get_name(name: &mut *const c_char, kernel: CUkernel) -> CUresult {
    function::get_name(name, CUfunction(kernel.cast()))
}

pub(crate) unsafe fn get_library(lib: &mut CUlibrary, kernel: CUkernel) -> CUresult {
    global()?;
    let f = function(kernel.cast())?;
    match f.library.load(Ordering::Relaxed) {
        0 => Err(CUerror::INVALID_HANDLE),
        l => {
            *lib = CUlibrary((l as *mut Library).cast());
            Ok(())
        }
    }
}

pub(crate) unsafe fn get_param_info(
    kernel: CUkernel,
    index: usize,
    offset: *mut usize,
    size: *mut usize,
) -> CUresult {
    function::get_param_info(CUfunction(kernel.cast()), index, offset, size)
}
