//! The context-independent library API of CUDA 12 (CUDA Driver API reference, "Library Management": cuLibrary*,
//! cuKernel*) and the JIT linker (cuLink*). A library holds one module that belongs to no context; its kernels
//! (CUkernel) are its functions, which cuLaunchKernel accepts directly, and cuKernelGetFunction returns the same
//! handle in every context.
use super::*;

pub struct Library {
    module: *mut Module,
}
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

static LIBRARIES: Handles<Library> = Handles::new();

fn library(l: CUlibrary) -> Result<Arc<Library>, CUerror> {
    LIBRARIES.get(l).ok_or(CUerror::INVALID_HANDLE)
}

// ---------------------------------------------------------------------------
// Linker: one PTX input is the "image" (cuModuleLoadData takes PTX)
// ---------------------------------------------------------------------------
pub struct LinkState {
    pub(crate) inputs: Mutex<Vec<Vec<u8>>>,
    pub(crate) out: Mutex<Vec<u8>>,
}

pub(crate) static LINKS: Handles<LinkState> = Handles::new();

/// cuLibraryLoadData: PTX text (as cuModuleLoadData); no context is needed
pub(crate) unsafe fn load_data(
    lib: &mut CUlibrary,
    code: *const c_void,
    jit_options: *mut CUjit_option,
    jit_values: *mut *mut c_void,
    num_jit: c_uint,
    lib_options: *mut CUlibraryOption,
    lib_values: *mut *mut c_void,
    num_lib: c_uint,
) -> CUresult {
    global()?;
    if (num_jit > 0 && (jit_options.is_null() || jit_values.is_null()))
        || (num_lib > 0 && (lib_options.is_null() || lib_values.is_null()))
    {
        return Err(CUerror::INVALID_VALUE);
    }
    let ptx = image_to_ptx(code)?;
    let module = load_module(ptx, 0)?;
    *lib = LIBRARIES.insert(Arc::new(Library { module }));
    Ok(())
}

pub(crate) unsafe fn load_from_file(
    lib: &mut CUlibrary,
    fname: &CStr,
    jit_options: *mut CUjit_option,
    jit_values: *mut *mut c_void,
    num_jit: c_uint,
    lib_options: *mut CUlibraryOption,
    lib_values: *mut *mut c_void,
    num_lib: c_uint,
) -> CUresult {
    global()?;
    let mut data = match std::fs::read(fname.to_string_lossy().as_ref()) {
        Ok(d) => d,
        Err(_) => return Err(CUerror::FILE_NOT_FOUND),
    };
    data.push(0);
    load_data(lib, data.as_ptr().cast(), jit_options, jit_values, num_jit, lib_options, lib_values, num_lib)
}

pub(crate) unsafe fn unload(lib: CUlibrary) -> CUresult {
    global()?;
    match LIBRARIES.remove(lib) {
        Some(l) => {
            unload_module(l.module);
            Ok(())
        }
        None => Err(CUerror::INVALID_HANDLE),
    }
}

/// cuLibraryGetKernel: CUDA_ERROR_NOT_FOUND for an unknown name
pub(crate) unsafe fn get_kernel(kernel: &mut CUkernel, lib: CUlibrary, name: &CStr) -> CUresult {
    global()?;
    let l = library(lib)?;
    let f = module_function(l.module, &name.to_string_lossy())?;
    (*f).library.store(lib.0 as u64, Ordering::Relaxed);
    *kernel = f.cast();
    Ok(())
}

pub(crate) unsafe fn get_module(module: &mut CUmodule, lib: CUlibrary) -> CUresult {
    context::current()?;
    *module = CUmodule((library(lib)?.module).cast());
    Ok(())
}

pub(crate) unsafe fn get_global(
    dptr: Option<&mut CUdeviceptr>,
    bytes: *mut usize,
    lib: CUlibrary,
    name: &CStr,
) -> CUresult {
    context::current()?;
    let l = library(lib)?;
    let (a, n) = module_global(&*l.module, &name.to_string_lossy())?;
    if let Some(d) = dptr {
        *d = devptr(a);
    }
    if !bytes.is_null() {
        *bytes = n;
    }
    Ok(())
}

/// cuLibraryGetManaged: no `__managed__` variables (CUDA_ERROR_NOT_FOUND)
pub(crate) unsafe fn get_managed(
    _dptr: Option<&mut CUdeviceptr>,
    _bytes: *mut usize,
    lib: CUlibrary,
    _name: &CStr,
) -> CUresult {
    global()?;
    library(lib)?;
    Err(CUerror::NOT_FOUND)
}

pub(crate) unsafe fn get_kernel_count(count: &mut c_uint, lib: CUlibrary) -> CUresult {
    global()?;
    *count = module_kernel_names(library(lib)?.module).len() as c_uint;
    Ok(())
}

pub(crate) unsafe fn enumerate_kernels(kernels: *mut CUkernel, n: c_uint, lib: CUlibrary) -> CUresult {
    global()?;
    let l = library(lib)?;
    let names = module_kernel_names(l.module);
    if (kernels.is_null() && n > 0) || n as usize > names.len() {
        return Err(CUerror::INVALID_VALUE);
    }
    for (i, name) in names.iter().take(n as usize).enumerate() {
        let f = module_function(l.module, name)?;
        (*f).library.store(lib.0 as u64, Ordering::Relaxed);
        *kernels.add(i) = f.cast();
    }
    Ok(())
}
