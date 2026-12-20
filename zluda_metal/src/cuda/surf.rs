//! cuSurfObject*: surface objects (the descriptors are in texture.rs)
use super::*;
use super::texture::{Object, SF_MAGIC, array, destroy, publish, surface_format, with_object};

pub(crate) unsafe fn object_create(out: &mut CUsurfObject, res: &CUDA_RESOURCE_DESC) -> CUresult {
    context::current()?;
    let r = *res;
    if r.resType != CUresourcetype::CU_RESOURCE_TYPE_ARRAY {
        return Err(CUerror::INVALID_VALUE);
    }
    let a = array(r.res.array.hArray)?;
    let layered = a.desc.Flags & (CUDA_ARRAY3D_LAYERED | CUDA_ARRAY3D_CUBEMAP) != 0;
    let words = [
        SF_MAGIC,
        a.base,
        a.texel_bytes() as u64,
        if layered { a.layers as u64 } else { 1 },
        a.w() as u64,
        a.h() as u64,
        a.d() as u64,
        surface_format(a.desc.Format),
        a.desc.NumChannels as u64,
        0,
        0,
        1,
        layered as u64,
        0,
        0,
        0,
    ];
    *out = publish(words, Object { res: r, tex: None, view: None })?;
    Ok(())
}

pub(crate) unsafe fn object_destroy(h: CUsurfObject) -> CUresult {
    destroy(h, false)
}

pub(crate) unsafe fn object_get_resource_desc(out: &mut CUDA_RESOURCE_DESC, h: CUsurfObject) -> CUresult {
    with_object(h, out, |o| o.tex.is_none().then_some(o.res))
}
