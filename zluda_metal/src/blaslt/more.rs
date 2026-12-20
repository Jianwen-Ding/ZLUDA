//! The rest of cuBLASLt's helper API: descriptors built in the caller's opaque storage (the *Init functions),
//! the library-wide settings, cublasLtMatmulAlgoGetHeuristicForStream, and the emulation descriptor.
//!
//! The *Init functions write our descriptor into the caller's cublasLt*Opaque_t (cuda_types' sizes: MatmulDesc 256
//! bytes, MatrixLayout 64, MatmulPreference 64, MatrixTransformDesc 64; EmulationDesc, which cuda_types does not
//! declare, 64); our structures hold no allocations, so such a descriptor needs no Destroy (and must not be passed
//! to one).

use super::*;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// cublasLtEmulationDesc: the attributes as set. Matmul computes in the compute type itself and never emulates, so
/// none has an effect.
pub struct EmulationDesc {
    attrs: [i64; 6],
}
pub type cublasLtEmulationDesc_t = *mut EmulationDesc;

opaque! {
    EmulationDesc => EmulationDesc,
}

/// An emulation descriptor attribute's width in bytes: strategy, special values mask, mantissa control, the two
/// bit counts and the offset (32-bit), the device pointer for the bit count used (64-bit)
fn emulation_width(attr: u32) -> Result<usize, cublasError_t> {
    match attr {
        0..=4 => Ok(4),
        5 => Ok(8),
        _ => Err(cublasError_t::INVALID_VALUE),
    }
}

/// Writes `v` into the caller's storage of `size` bytes, if it fits
unsafe fn init_in_place<T: Opaque>(p: *mut T, size: usize, v: T::Data) -> R {
    let p = p as *mut T::Data;
    if p.is_null() || size < std::mem::size_of::<T::Data>() || (p as usize) % std::mem::align_of::<T::Data>() != 0 {
        return Err(cublasError_t::INVALID_VALUE);
    }
    std::ptr::write(p, v);
    Ok(())
}

/// The heuristics cache's capacity as set (nothing is cached: there is one algorithm)
static CACHE_CAPACITY: AtomicUsize = AtomicUsize::new(8192);
/// The CPU instruction mask as set (the host code has no instruction-set dispatch)
static CPU_MASK: AtomicU32 = AtomicU32::new(0);

// the opaque descriptor sizes (bytes)
const MATMUL_DESC_OPAQUE: usize = std::mem::size_of::<cublasLtMatmulDescOpaque_t>();
const LAYOUT_OPAQUE: usize = std::mem::size_of::<cublasLtMatrixLayoutOpaque_t>();
const PREFERENCE_OPAQUE: usize = std::mem::size_of::<cublasLtMatmulPreferenceOpaque_t>();
const TRANSFORM_OPAQUE: usize = std::mem::size_of::<cublasLtMatrixTransformDescOpaque_t>();
// (cublasLtEmulationDescOpaque_t, as CUDA.jl's open-source bindings (MIT) declare it; see zluda_metal/PROVENANCE.md)
const EMULATION_OPAQUE: usize = 64;

// the descriptors fit the storage the *Init functions are given
const _: () = assert!(std::mem::size_of::<MatmulDesc>() <= MATMUL_DESC_OPAQUE);
const _: () = assert!(std::mem::size_of::<Layout>() <= LAYOUT_OPAQUE);
const _: () = assert!(std::mem::size_of::<Preference>() <= PREFERENCE_OPAQUE);
const _: () = assert!(std::mem::size_of::<TransformDesc>() <= TRANSFORM_OPAQUE);
const _: () = assert!(std::mem::size_of::<EmulationDesc>() <= EMULATION_OPAQUE);


// libraryPropertyType: major, minor, patch of the version cublasLtGetVersion reports
pub(crate) unsafe fn get_property(kind: libraryPropertyType, value: &mut c_int) -> R {
    *value = match kind {
        libraryPropertyType::MAJOR_VERSION => VERSION.0,
        libraryPropertyType::MINOR_VERSION => VERSION.1,
        libraryPropertyType::PATCH_LEVEL => VERSION.2,
        _ => return Err(cublasError_t::INVALID_VALUE),
    };
    Ok(())
}

pub(crate) unsafe fn heuristics_cache_get_capacity(capacity: &mut usize) -> R {
    *capacity = CACHE_CAPACITY.load(Ordering::Relaxed);
    Ok(())
}

pub(crate) unsafe fn heuristics_cache_set_capacity(capacity: usize) -> R {
    CACHE_CAPACITY.store(capacity, Ordering::Relaxed);
    Ok(())
}

/// Sets the instruction sets the host code must not use and returns the previous mask (the host code uses none
/// selectively, so the mask has no effect)
pub(crate) unsafe fn disable_cpu_instructions_set_mask(mask: c_uint) -> c_uint {
    CPU_MASK.swap(mask, Ordering::Relaxed)
}

pub(crate) unsafe fn matmul_desc_init_internal(d: cublasLtMatmulDesc_t, size: usize, compute: cublasComputeType_t,
                                               scale: cudaDataType) -> R {
    init_in_place(d, size, new_matmul_desc(compute, scale))
}

pub(crate) unsafe fn matrix_layout_init_internal(l: cublasLtMatrixLayout_t, size: usize, ty: cudaDataType, rows: u64,
                                                 cols: u64, ld: i64) -> R {
    init_in_place(l, size, new_layout(ty, rows, cols, ld)?)
}

pub(crate) unsafe fn matmul_preference_init_internal(p: cublasLtMatmulPreference_t, size: usize) -> R {
    init_in_place(p, size, Preference::default())
}

undeclared! {
    fn cublasLtMatmulAlgoGetHeuristicForStream(h: cublasLtHandle_t, desc: cublasLtMatmulDesc_t,
                                               a: cublasLtMatrixLayout_t, b: cublasLtMatrixLayout_t,
                                               c: cublasLtMatrixLayout_t, d: cublasLtMatrixLayout_t,
                                               _pref: cublasLtMatmulPreference_t, requested: c_int,
                                               results: *mut cublasLtMatmulHeuristicResult_t, count: *mut c_int,
                                               _stream: cudaStream_t) {
        heuristic(h, desc, [a, b, c, d], requested, results, count)
    }

    fn cublasLtMatmulDescInit(d: cublasLtMatmulDesc_t, compute: cublasComputeType_t, scale: cudaDataType) {
        init_in_place(d, MATMUL_DESC_OPAQUE, new_matmul_desc(compute, scale))
    }
    fn cublasLtMatrixLayoutInit(l: cublasLtMatrixLayout_t, ty: cudaDataType, rows: u64, cols: u64, ld: i64) {
        init_in_place(l, LAYOUT_OPAQUE, new_layout(ty, rows, cols, ld)?)
    }
    fn cublasLtMatmulPreferenceInit(p: cublasLtMatmulPreference_t) {
        init_in_place(p, PREFERENCE_OPAQUE, Preference::default())
    }
    fn cublasLtMatrixTransformDescInit(d: cublasLtMatrixTransformDesc_t, scale: cudaDataType) {
        init_in_place(d, TRANSFORM_OPAQUE, new_transform_desc(scale))
    }

    // grouped layouts (a different shape per group) are not supported by Matmul
    fn cublasLtGroupedMatrixLayoutCreate(_l: *mut cublasLtMatrixLayout_t, _ty: cudaDataType, _groups: c_int,
                                         _rows: *const c_void, _cols: *const c_void, _ld: *const c_void) {
        Err(cublasError_t::NOT_SUPPORTED)
    }
    fn cublasLtGroupedMatrixLayoutInit_internal(_l: cublasLtMatrixLayout_t, _size: usize, _ty: cudaDataType,
                                                _groups: c_int, _rows: *const c_void, _cols: *const c_void,
                                                _ld: *const c_void) {
        Err(cublasError_t::NOT_SUPPORTED)
    }
    fn cublasLtGroupedMatrixLayoutInit(_l: cublasLtMatrixLayout_t, _ty: cudaDataType, _groups: c_int,
                                       _rows: *const c_void, _cols: *const c_void, _ld: *const c_void) {
        Err(cublasError_t::NOT_SUPPORTED)
    }

    fn cublasLtEmulationDescCreate(d: *mut cublasLtEmulationDesc_t) {
        if d.is_null() {
            return Err(cublasError_t::INVALID_VALUE);
        }
        *d = wrap(EmulationDesc { attrs: [0; 6] });
        Ok(())
    }
    fn cublasLtEmulationDescInit_internal(d: cublasLtEmulationDesc_t, size: usize) {
        init_in_place(d, size, EmulationDesc { attrs: [0; 6] })
    }
    fn cublasLtEmulationDescInit(d: cublasLtEmulationDesc_t) {
        init_in_place(d, EMULATION_OPAQUE, EmulationDesc { attrs: [0; 6] })
    }
    fn cublasLtEmulationDescDestroy(d: cublasLtEmulationDesc_t) {
        free(d);
        Ok(())
    }
    fn cublasLtEmulationDescSetAttribute(desc: cublasLtEmulationDesc_t, attr: u32, buf: *const c_void, size: usize) {
        let desc = d_mut(desc)?;
        let w = emulation_width(attr)?;
        if size != w {
            return Err(cublasError_t::INVALID_VALUE);
        }
        desc.attrs[attr as usize] = read_attr(buf, size)?;
        Ok(())
    }
    fn cublasLtEmulationDescGetAttribute(desc: cublasLtEmulationDesc_t, attr: u32, buf: *mut c_void, size: usize,
                                         written: *mut usize) {
        let desc = d(desc)?;
        let w = emulation_width(attr)?;
        write_attr(buf, size, written, desc.attrs[attr as usize], w)
    }
}
