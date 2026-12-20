//! cuFunc*: kernel attributes, cache and shared memory configuration
use super::*;

/// cuFuncGetAttribute: every CUfunction_attribute (0 ..= 15); CUDA_ERROR_INVALID_VALUE for others
pub(crate) unsafe fn get_attribute(
    value: &mut c_int,
    attrib: CUfunction_attribute,
    func: CUfunction,
) -> CUresult {
    global()?;
    let f = function(func.0.cast())?;
    let a = *f.attrs.lock().unwrap();
    let record = f.kernel.agx().map(|k| k.record());
    *value = match attrib.0 {
        0 => f.max_threads() as c_int,                      // MAX_THREADS_PER_BLOCK
        1 => f.static_shared() as c_int,                    // SHARED_SIZE_BYTES
        2 => 0,                                             // CONST_SIZE_BYTES
        3 => record.map_or(0, |r| r.stack) as c_int,        // LOCAL_SIZE_BYTES
        4 => f.registers() as c_int,                        // NUM_REGS
        5 => (*f.module).target,                            // PTX_VERSION
        6 => CC_MAJOR * 10 + CC_MINOR,                      // BINARY_VERSION
        7 => 0,                                             // CACHE_MODE_CA
        8 => a.max_dynamic_shared as c_int,                 // MAX_DYNAMIC_SHARED_SIZE_BYTES
        9 => a.carveout,                                    // PREFERRED_SHARED_MEMORY_CARVEOUT
        10 => record.is_some_and(|r| r.cluster.is_some()) as c_int, // CLUSTER_SIZE_MUST_BE_SET
        11..=13 => {
            // REQUIRED_CLUSTER_WIDTH / HEIGHT / DEPTH
            let i = (attrib.0 - 11) as usize;
            record.and_then(|r| r.cluster).map_or(a.cluster[i], |c| c[i]) as c_int
        }
        14 => a.non_portable_cluster as c_int, // NON_PORTABLE_CLUSTER_SIZE_ALLOWED
        15 => a.cluster_policy as c_int,       // CLUSTER_SCHEDULING_POLICY_PREFERENCE
        _ => return Err(CUerror::INVALID_VALUE),
    };
    Ok(())
}

/// cuFuncSetAttribute: MAX_DYNAMIC_SHARED_SIZE_BYTES (up to the opt-in limit minus the static shared memory),
/// PREFERRED_SHARED_MEMORY_CARVEOUT (-1 ..= 100) and the cluster attributes are settable; the others are read-only
/// (CUDA_ERROR_INVALID_VALUE)
pub(crate) unsafe fn set_attribute(func: CUfunction, attrib: CUfunction_attribute, value: c_int) -> CUresult {
    global()?;
    let f = function(func.0.cast())?;
    let mut a = f.attrs.lock().unwrap();
    match attrib.0 {
        8 => {
            if value < 0 || value as u32 > device::SHARED_PER_BLOCK_OPTIN.saturating_sub(f.static_shared()) {
                return Err(CUerror::INVALID_VALUE);
            }
            a.max_dynamic_shared = value as u32;
        }
        9 => {
            if !(-1..=100).contains(&value) {
                return Err(CUerror::INVALID_VALUE);
            }
            a.carveout = value;
        }
        11..=13 if value >= 0 => a.cluster[(attrib.0 - 11) as usize] = value as u32,
        14 if value == 0 || value == 1 => a.non_portable_cluster = value as u32,
        15 if (0..=2).contains(&value) => a.cluster_policy = value as u32,
        _ => return Err(CUerror::INVALID_VALUE),
    }
    Ok(())
}

/// cuFuncSetCacheConfig: CU_FUNC_CACHE_PREFER_NONE / SHARED / L1 / EQUAL (a hint)
pub(crate) unsafe fn set_cache_config(func: CUfunction, config: CUfunc_cache) -> CUresult {
    global()?;
    let f = function(func.0.cast())?;
    if !(0..=3).contains(&config.0) {
        return Err(CUerror::INVALID_VALUE);
    }
    f.attrs.lock().unwrap().cache_config = config.0 as u32;
    Ok(())
}

/// cuFuncSetSharedMemConfig (deprecated): a hint
pub(crate) unsafe fn set_shared_memory_config(func: CUfunction, config: CUsharedconfig) -> CUresult {
    global()?;
    function(func.0.cast())?;
    if !(0..=2).contains(&config.0) {
        return Err(CUerror::INVALID_VALUE);
    }
    Ok(())
}

/// cuFuncGetModule (CUDA 11.0)
pub(crate) unsafe fn get_module(module: &mut CUmodule, func: CUfunction) -> CUresult {
    global()?;
    *module = CUmodule((function(func.0.cast())?.module).cast());
    Ok(())
}

/// cuFuncGetName (CUDA 12.3): the kernel's (mangled) name, valid as long as the function
pub(crate) unsafe fn get_name(name: &mut *const c_char, func: CUfunction) -> CUresult {
    global()?;
    *name = function(func.0.cast())?.name.as_ptr();
    Ok(())
}

/// cuFuncGetParamInfo (CUDA 12.4): offset and size of parameter `index`; CUDA_ERROR_INVALID_VALUE past the last
pub(crate) unsafe fn get_param_info(
    func: CUfunction,
    index: usize,
    offset: *mut usize,
    size: *mut usize,
) -> CUresult {
    global()?;
    let f = function(func.0.cast())?;
    let explicit = f.explicit_params.unwrap_or(f.info.params.len());
    if index >= explicit {
        return Err(CUerror::INVALID_VALUE);
    }
    let p = &f.info.params[index];
    if !offset.is_null() {
        *offset = p.offset as usize;
    }
    if !size.is_null() {
        *size = p.size as usize;
    }
    Ok(())
}

/// cuFuncIsLoaded / cuFuncLoad (CUDA 12.4): functions are loaded with their module
pub(crate) unsafe fn is_loaded(state: &mut CUfunctionLoadingState, func: CUfunction) -> CUresult {
    global()?;
    function(func.0.cast())?;
    *state = CUfunctionLoadingState::CU_FUNCTION_LOADING_STATE_LOADED; // CU_FUNCTION_LOADING_STATE_LOADED
    Ok(())
}

pub(crate) unsafe fn load(func: CUfunction) -> CUresult {
    global()?;
    function(func.0.cast())?;
    Ok(())
}
