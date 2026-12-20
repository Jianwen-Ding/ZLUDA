//! cuArray*: CUDA arrays (their storage is in texture.rs)
use super::*;
use super::texture::{ARRAYS, array, create_array};

pub(crate) unsafe fn create_v2(out: &mut CUarray, p: &CUDA_ARRAY_DESCRIPTOR) -> CUresult {
    create_array(out, CUDA_ARRAY3D_DESCRIPTOR {
        Width: p.Width,
        Height: p.Height,
        Depth: 0,
        Format: p.Format,
        NumChannels: p.NumChannels,
        Flags: 0,
    })
}

pub(crate) unsafe fn _3d_create_v2(out: &mut CUarray, p: &CUDA_ARRAY3D_DESCRIPTOR) -> CUresult {
    create_array(out, *p)
}

pub(crate) unsafe fn destroy(a: CUarray) -> CUresult {
    let arr = array(a)?;
    let Some(owner) = arr.owner else {
        // a level of a mipmapped array goes with it
        return Err(CUerror::INVALID_HANDLE);
    };
    ARRAYS.remove(a);
    memory::free_v2(devptr(owner))
}

pub(crate) unsafe fn get_descriptor_v2(out: &mut CUDA_ARRAY_DESCRIPTOR, a: CUarray) -> CUresult {
    let arr = array(a)?;
    *out = CUDA_ARRAY_DESCRIPTOR {
        Width: arr.desc.Width,
        Height: arr.desc.Height,
        Format: arr.desc.Format,
        NumChannels: arr.desc.NumChannels,
    };
    Ok(())
}

pub(crate) unsafe fn _3d_get_descriptor_v2(out: &mut CUDA_ARRAY3D_DESCRIPTOR, a: CUarray) -> CUresult {
    let arr = array(a)?;
    *out = arr.desc;
    Ok(())
}
