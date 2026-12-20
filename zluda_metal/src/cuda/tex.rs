//! cuTexObject*: texture objects (the descriptors are in texture.rs)
use super::*;
use super::texture::{Object, TX_MAGIC, address_code, destroy, format_code, is_integer, publish, texels, with_object};

pub(crate) unsafe fn object_create(
    out: &mut CUtexObject,
    res: &CUDA_RESOURCE_DESC,
    tex: &CUDA_TEXTURE_DESC,
    view: *const CUDA_RESOURCE_VIEW_DESC,
) -> CUresult {
    context::current()?;
    let (r, t) = (*res, *tex);
    let x = texels(&r)?;
    let int_format = is_integer(x.format);
    let read_norm = int_format && t.flags & CU_TRSF_READ_AS_INTEGER == 0;
    if t.filterMode == CUfilter_mode::CU_TR_FILTER_MODE_LINEAR && int_format && !read_norm {
        // linear filtering needs a float result
        return Err(CUerror::INVALID_VALUE);
    }
    let flags = (if x.cubemap { 2 } else { 0 }) | (x.pitch << 32);
    let words = [
        TX_MAGIC,
        x.base,
        format_code(x.format),
        x.channels,
        (t.filterMode == CUfilter_mode::CU_TR_FILTER_MODE_LINEAR) as u64,
        address_code(t.addressMode[0]),
        (t.flags & CU_TRSF_NORMALIZED_COORDINATES != 0) as u64,
        read_norm as u64,
        x.layers,
        x.dims[0],
        x.dims[1],
        x.dims[2],
        x.levels,
        flags,
        0,
        (t.mipmapFilterMode == CUfilter_mode::CU_TR_FILTER_MODE_LINEAR) as u64,
    ];
    let o = Object { res: r, tex: Some(t), view: view.as_ref().copied() };
    *out = publish(words, o)?;
    Ok(())
}

pub(crate) unsafe fn object_destroy(h: CUtexObject) -> CUresult {
    destroy(h, true)
}

pub(crate) unsafe fn object_get_resource_desc(out: &mut CUDA_RESOURCE_DESC, h: CUtexObject) -> CUresult {
    with_object(h, out, |o| o.tex.is_some().then_some(o.res))
}

pub(crate) unsafe fn object_get_texture_desc(out: &mut CUDA_TEXTURE_DESC, h: CUtexObject) -> CUresult {
    with_object(h, out, |o| o.tex)
}

pub(crate) unsafe fn object_get_resource_view_desc(
    out: &mut CUDA_RESOURCE_VIEW_DESC,
    h: CUtexObject,
) -> CUresult {
    with_object(h, out, |o| o.view)
}
