//! CUDA arrays, mipmapped arrays, texture objects and surface objects (CUDA Driver API reference, "Array
//! Management", "Mipmapped Array Management", "Texture Object Management", "Surface Object Management").
//!
//! The device side samples in software (ptx/lib/metal_impl/texture.inc): a texture, sampler or surface handle is
//! the device address of a 16-word descriptor (the layout is documented in zluda_metal/tests/ptxconf/ptxconf.py,
//! `object_words`). An array is device memory with its texels packed: level after level, each level layer after
//! layer, z, y, x (texel bytes = channels * channel bytes); its handle is the driver's description of that memory.
//! A texture over pitched linear memory records the row pitch in the high half of descriptor word 13.
use super::memory::End;
use super::*;

use CUarray_format as F;

const LAYERED_OR_CUBEMAP: c_uint = CUDA_ARRAY3D_LAYERED | CUDA_ARRAY3D_CUBEMAP;

pub(crate) const TX_MAGIC: u64 = 1415075924;
pub(crate) const SF_MAGIC: u64 = 1398035526;

/// The channel bytes of a CUarray_format, or None for a format the sampler does not read
fn format_bytes(f: CUarray_format) -> Option<usize> {
    Some(match f {
        F::CU_AD_FORMAT_UNSIGNED_INT8 | F::CU_AD_FORMAT_SIGNED_INT8 => 1,
        F::CU_AD_FORMAT_UNSIGNED_INT16 | F::CU_AD_FORMAT_SIGNED_INT16 | F::CU_AD_FORMAT_HALF => 2,
        F::CU_AD_FORMAT_UNSIGNED_INT32 | F::CU_AD_FORMAT_SIGNED_INT32 | F::CU_AD_FORMAT_FLOAT => 4,
        _ => return None,
    })
}

/// Whether texels of this format are read as integers (or normalized to float)
pub(crate) fn is_integer(f: CUarray_format) -> bool {
    !matches!(f, F::CU_AD_FORMAT_HALF | F::CU_AD_FORMAT_FLOAT)
}

/// The sampler's texel type code (texture.inc txEbOf / convF)
pub(crate) fn format_code(f: CUarray_format) -> u64 {
    match f {
        F::CU_AD_FORMAT_UNSIGNED_INT8 => 0,
        F::CU_AD_FORMAT_UNSIGNED_INT16 => 1,
        F::CU_AD_FORMAT_UNSIGNED_INT32 => 2,
        F::CU_AD_FORMAT_SIGNED_INT32 => 3,
        F::CU_AD_FORMAT_HALF => 6,
        F::CU_AD_FORMAT_FLOAT => 7,
        F::CU_AD_FORMAT_SIGNED_INT8 => 20,
        F::CU_AD_FORMAT_SIGNED_INT16 => 21,
        _ => 7,
    }
}

/// The surface channel format code (texture.inc fmtConv): formatted stores convert to it
pub(crate) fn surface_format(f: CUarray_format) -> u64 {
    match f {
        F::CU_AD_FORMAT_UNSIGNED_INT8 => 2,
        F::CU_AD_FORMAT_SIGNED_INT8 => 3,
        F::CU_AD_FORMAT_UNSIGNED_INT16 => 6,
        F::CU_AD_FORMAT_SIGNED_INT16 => 7,
        F::CU_AD_FORMAT_HALF => 8,
        F::CU_AD_FORMAT_UNSIGNED_INT32 => 9,
        F::CU_AD_FORMAT_SIGNED_INT32 => 10,
        _ => 11,
    }
}

/// A CUDA array (or one level of a mipmapped array): `base` is the device address of its first texel
pub struct Array {
    pub(crate) base: u64,
    /// the allocation holding it (freed with it unless it is a level of a mipmapped array)
    pub(crate) owner: Option<u64>,
    pub(crate) desc: CUDA_ARRAY3D_DESCRIPTOR,
    /// layers (1 unless layered or a cubemap)
    pub(crate) layers: usize,
}

impl Array {
    pub(crate) fn texel_bytes(&self) -> usize {
        self.desc.NumChannels as usize * format_bytes(self.desc.Format).unwrap_or(4)
    }
    pub(crate) fn w(&self) -> usize {
        self.desc.Width.max(1)
    }
    pub(crate) fn h(&self) -> usize {
        self.desc.Height.max(1)
    }
    /// depth of one layer (a layered array's Depth is its layer count)
    pub(crate) fn d(&self) -> usize {
        if self.desc.Flags & LAYERED_OR_CUBEMAP != 0 {
            1
        } else {
            self.desc.Depth.max(1)
        }
    }
    fn pitch(&self) -> usize {
        self.w() * self.texel_bytes()
    }
    /// The array's bytes: rows of `pitch()`, slices of `h()` rows, d() * layers slices
    pub(crate) fn bytes_level(&self, lv: usize) -> usize {
        let (w, h, d) = ((self.w() >> lv).max(1), (self.h() >> lv).max(1), (self.d() >> lv).max(1));
        w * h * d * self.layers * self.texel_bytes()
    }
}

pub struct MipmappedArray {
    pub(crate) base: u64,
    pub(crate) desc: CUDA_ARRAY3D_DESCRIPTOR,
    pub(crate) layers: usize,
    pub(crate) levels: usize,
    pub(crate) level_arrays: Vec<CUarray>,
}
unsafe impl Send for MipmappedArray {}
unsafe impl Sync for MipmappedArray {}

pub(crate) static ARRAYS: Handles<Array> = Handles::new();
pub(crate) static MIPMAPS: Handles<MipmappedArray> = Handles::new();

pub(crate) fn layers_of(d: &CUDA_ARRAY3D_DESCRIPTOR) -> usize {
    let n = if d.Flags & CUDA_ARRAY3D_LAYERED != 0 { d.Depth.max(1) } else { 1 };
    if d.Flags & CUDA_ARRAY3D_CUBEMAP != 0 {
        n.max(6)
    } else {
        n
    }
}

pub(crate) fn validate_desc(d: &CUDA_ARRAY3D_DESCRIPTOR) -> Result<(), CUerror> {
    if d.Width == 0 || format_bytes(d.Format).is_none() || !matches!(d.NumChannels, 1 | 2 | 4) {
        return Err(CUerror::INVALID_VALUE);
    }
    if d.Height == 0 && d.Depth != 0 && d.Flags & CUDA_ARRAY3D_LAYERED == 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    if d.Flags & CUDA_ARRAY3D_CUBEMAP != 0 && (d.Width != d.Height || (d.Flags & CUDA_ARRAY3D_LAYERED == 0 && d.Depth != 6)) {
        return Err(CUerror::INVALID_VALUE);
    }
    Ok(())
}

pub(crate) unsafe fn alloc_zeroed(n: usize) -> Result<u64, CUerror> {
    let mut p = devptr(0);
    memory::alloc_v2(&mut p, n.max(1))?;
    let p = p.0 as u64;
    if let Some((h, _)) = backend::host_pointer(p) {
        ptr::write_bytes(h, 0, n.max(1));
    }
    Ok(p)
}

pub(crate) unsafe fn create_array(out: &mut CUarray, d: CUDA_ARRAY3D_DESCRIPTOR) -> CUresult {
    context::current()?;
    validate_desc(&d)?;
    let mut a = Array { base: 0, owner: None, desc: d, layers: layers_of(&d) };
    let base = alloc_zeroed(a.bytes_level(0))?;
    a.base = base;
    a.owner = Some(base);
    *out = ARRAYS.insert(Arc::new(a));
    Ok(())
}

pub(crate) fn array(a: CUarray) -> Result<Arc<Array>, CUerror> {
    ARRAYS.get(a).ok_or(CUerror::INVALID_HANDLE)
}

/// One side of a 2D / 3D copy that is an array: the device address of texel byte (x, y, z), the row pitch and
/// slice height
pub(crate) fn array_end(a: CUarray, x: usize, y: usize, z: usize) -> Result<(End, usize, usize), CUerror> {
    let arr = array(a)?;
    let (pitch, h) = (arr.pitch(), arr.h());
    let off = (z * h + y) * pitch + x;
    if off > arr.bytes_level(0) {
        return Err(CUerror::INVALID_VALUE);
    }
    Ok((End { addr: arr.base + off as u64, device: true }, pitch, h))
}

// ---------------------------------------------------------------------------
// cuMemcpy between arrays and linear memory
// ---------------------------------------------------------------------------
pub(crate) unsafe fn copy_array_linear(
    a: CUarray,
    a_off: usize,
    other: End,
    n: usize,
    to_array: bool,
    stream: Option<*mut Stream>,
) -> CUresult {
    let (ae, _, _) = array_end(a, a_off, 0, 0)?;
    let c = if to_array { memory::Copy3D::linear(ae, other, n) } else { memory::Copy3D::linear(other, ae, n) };
    memory::run_copy(c, stream)
}

// ---------------------------------------------------------------------------
// Texture and surface objects
// ---------------------------------------------------------------------------
pub(crate) struct Object {
    pub(crate) res: CUDA_RESOURCE_DESC,
    pub(crate) tex: Option<CUDA_TEXTURE_DESC>,
    pub(crate) view: Option<CUDA_RESOURCE_VIEW_DESC>,
}
// the descriptors' handles are only compared and looked up
unsafe impl Send for Object {}

static OBJECTS: Mutex<Option<HashMap<u64, Object>>> = Mutex::new(None);

fn objects() -> std::sync::MutexGuard<'static, Option<HashMap<u64, Object>>> {
    OBJECTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// CUaddress_mode (WRAP 0, CLAMP 1, MIRROR 2, BORDER 3) -> the sampler's code (wrap 0, clamp 1, border 2, mirror 3)
pub(crate) fn address_code(m: CUaddress_mode) -> u64 {
    match m {
        CUaddress_mode::CU_TR_ADDRESS_MODE_WRAP => 0,
        CUaddress_mode::CU_TR_ADDRESS_MODE_MIRROR => 3,
        CUaddress_mode::CU_TR_ADDRESS_MODE_BORDER => 2,
        _ => 1,
    }
}

/// The resource's texels: (base, format, channels, w, h, d, layers, levels, flags word, cubemap)
pub(crate) struct Texels {
    pub(crate) base: u64,
    pub(crate) format: CUarray_format,
    pub(crate) channels: u64,
    pub(crate) dims: [u64; 3],
    pub(crate) layers: u64,
    pub(crate) levels: u64,
    pub(crate) pitch: u64,
    pub(crate) cubemap: bool,
}

pub(crate) unsafe fn texels(r: &CUDA_RESOURCE_DESC) -> Result<Texels, CUerror> {
    let from = |a: &Array, levels: usize| Texels {
        base: a.base,
        format: a.desc.Format,
        channels: a.desc.NumChannels as u64,
        dims: [a.desc.Width as u64, a.desc.Height as u64, if a.d() > 1 { a.d() as u64 } else { 0 }],
        layers: if a.desc.Flags & LAYERED_OR_CUBEMAP != 0 { a.layers as u64 } else { 0 },
        levels: levels as u64,
        pitch: 0,
        cubemap: a.desc.Flags & CUDA_ARRAY3D_CUBEMAP != 0,
    };
    use CUresourcetype as R;
    match r.resType {
        R::CU_RESOURCE_TYPE_ARRAY => Ok(from(&*array(r.res.array.hArray)?, 1)),
        R::CU_RESOURCE_TYPE_MIPMAPPED_ARRAY => {
            let mm = MIPMAPS.get(r.res.mipmap.hMipmappedArray).ok_or(CUerror::INVALID_HANDLE)?;
            let a = Array { base: mm.base, owner: None, desc: mm.desc, layers: mm.layers };
            Ok(from(&a, mm.levels))
        }
        R::CU_RESOURCE_TYPE_LINEAR | R::CU_RESOURCE_TYPE_PITCH2D => {
            // linear and pitch2D share their first three fields
            let l = r.res.linear;
            let tb = format_bytes(l.format).ok_or(CUerror::INVALID_VALUE)? as u64 * l.numChannels as u64;
            if l.devPtr.0.is_null() || !matches!(l.numChannels, 1 | 2 | 4) {
                return Err(CUerror::INVALID_VALUE);
            }
            let (dims, pitch) = if r.resType == R::CU_RESOURCE_TYPE_LINEAR {
                ([l.sizeInBytes as u64 / tb, 0, 0], 0)
            } else {
                let p = r.res.pitch2D;
                let (w, h, pitch) = (p.width as u64, p.height as u64, p.pitchInBytes as u64);
                if pitch < w * tb || w == 0 || h == 0 {
                    return Err(CUerror::INVALID_VALUE);
                }
                ([w, h, 0], if pitch == w * tb { 0 } else { pitch })
            };
            let base = l.devPtr.0 as u64;
            Ok(Texels { base, format: l.format, channels: l.numChannels as u64, dims, layers: 0, levels: 1, pitch, cubemap: false })
        }
        _ => Err(CUerror::INVALID_VALUE),
    }
}

/// Write a descriptor to new device memory; its address is the handle
pub(crate) unsafe fn publish(words: [u64; 16], o: Object) -> Result<u64, CUerror> {
    let p = alloc_zeroed(128)?;
    let Some((h, _)) = backend::host_pointer(p) else { return Err(CUerror::OUT_OF_MEMORY) };
    ptr::copy_nonoverlapping(words.as_ptr() as *const u8, h, 128);
    objects().get_or_insert_with(HashMap::new).insert(p, o);
    Ok(p)
}

pub(crate) unsafe fn destroy(h: u64, texture: bool) -> CUresult {
    let gone = {
        let mut o = objects();
        match o.as_mut().and_then(|m| m.get(&h)) {
            Some(obj) if obj.tex.is_some() == texture => o.as_mut().unwrap().remove(&h),
            _ => None,
        }
    };
    match gone {
        Some(_) => memory::free_v2(devptr(h)),
        None => Err(CUerror::INVALID_VALUE),
    }
}

pub(crate) unsafe fn with_object<T>(h: u64, out: &mut T, f: impl FnOnce(&Object) -> Option<T>) -> CUresult {
    match objects().as_ref().and_then(|m| m.get(&h)).and_then(f) {
        Some(v) => {
            *out = v;
            Ok(())
        }
        None => Err(CUerror::INVALID_VALUE),
    }
}

