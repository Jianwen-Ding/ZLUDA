//! Safe-ish wrapper over the metal-cpp backend (cpp/metal_backend.h)
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;

#[repr(C)]
pub struct ZmtlDeviceInfo {
    pub name: [c_char; 256],
    pub total_memory: u64,
    pub max_threads_per_threadgroup: u64,
    pub max_threadgroup_memory: u64,
    pub unified_memory: c_int,
}

#[repr(C)]
pub struct ZmtlLibrary {
    _private: [u8; 0],
}
#[repr(C)]
pub struct ZmtlKernel {
    _private: [u8; 0],
}

extern "C" {
    fn zmtl_init(info: *mut ZmtlDeviceInfo, error: *mut *mut c_char) -> c_int;
    fn zmtl_free_string(s: *mut c_char);
    fn zmtl_mem_alloc(size: u64, gpu_address: *mut u64, error: *mut *mut c_char) -> c_int;
    fn zmtl_mem_free(gpu_address: u64) -> c_int;
    fn zmtl_register_host(host: *mut c_void, size: u64, gpu_address: *mut u64, error: *mut *mut c_char) -> c_int;
    fn zmtl_unregister_host(gpu_address: u64) -> c_int;
    fn zmtl_host_pointer(gpu_address: u64, bytes_left: *mut u64) -> *mut c_void;
    fn zmtl_mem_range(gpu_address: u64, base: *mut u64, size: *mut u64) -> c_int;
    fn zmtl_synchronize(error: *mut *mut c_char) -> c_int;
    fn zmtl_library_create(
        metallib: *const u8,
        len: usize,
        lib: *mut *mut ZmtlLibrary,
        error: *mut *mut c_char,
    ) -> c_int;
    fn zmtl_library_destroy(lib: *mut ZmtlLibrary);
    fn zmtl_kernel_create(
        lib: *mut ZmtlLibrary,
        name: *const c_char,
        kernel: *mut *mut ZmtlKernel,
        max_threads: *mut u64,
        static_shared: *mut u64,
        error: *mut *mut c_char,
    ) -> c_int;
    fn zmtl_kernel_destroy(kernel: *mut ZmtlKernel);
    fn zmtl_launch(
        kernel: *mut ZmtlKernel,
        grid: *const u32,
        block: *const u32,
        params: *const c_void,
        params_size: usize,
        dynamic_shared: u32,
        error: *mut *mut c_char,
    ) -> c_int;
}

/// Runs a backend call that reports failure as nonzero with an error string to free.
fn ffi(f: impl FnOnce(*mut *mut c_char) -> c_int) -> Result<(), String> {
    let mut e = ptr::null_mut();
    if f(&mut e) == 0 {
        return Ok(());
    }
    if e.is_null() {
        return Err("unknown Metal backend error".to_string());
    }
    let s = unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned();
    unsafe { zmtl_free_string(e) };
    Err(s)
}

/// Where kernels run, from `ZLUDA_METAL_BACKEND`: `agx` the AGX simulator (src/agx.rs), `air` a real Apple GPU
/// through the AIR service (src/remote.rs), otherwise the metal-cpp device.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Metal,
    Agx,
    Remote,
}

pub fn backend() -> Backend {
    static B: std::sync::OnceLock<Backend> = std::sync::OnceLock::new();
    *B.get_or_init(|| match std::env::var("ZLUDA_METAL_BACKEND").as_deref() {
        Ok("agx") => Backend::Agx,
        Ok("air") => Backend::Remote,
        _ => Backend::Metal,
    })
}

pub fn use_agx() -> bool {
    backend() == Backend::Agx
}

pub fn use_remote() -> bool {
    backend() == Backend::Remote
}

/// Calls the selected backend's module function of the same name.
macro_rules! dispatch {
    ($f:ident($($a:expr),*)) => {
        match backend() {
            Backend::Metal => metal::$f($($a),*),
            Backend::Agx => crate::agx::$f($($a),*),
            Backend::Remote => crate::remote::$f($($a),*),
        }
    };
}

pub fn init() -> Result<DeviceInfo, String> {
    let (name, total_memory, max_threadgroup_memory) = match backend() {
        Backend::Metal => return metal::init(),
        Backend::Remote => (crate::remote::device_name()?, 16 << 30, 32768),
        Backend::Agx => (format!("Apple AGX {} (AGX Performance Simulator)", crate::agx::mcpu()), 32 << 30, 65536),
    };
    Ok(DeviceInfo {
        name,
        total_memory,
        max_threads_per_threadgroup: 1024,
        max_threadgroup_memory,
        unified_memory: true,
    })
}

/// The entry of an address map whose bytes hold `addr`: (base, size). An empty entry holds its base.
pub(crate) fn containing<V>(m: &std::collections::BTreeMap<u64, V>, addr: u64, size: impl Fn(&V) -> u64) -> Option<(u64, u64)> {
    let (b, v) = m.range(..=addr).next_back()?;
    (addr - b < size(v).max(1)).then(|| (*b, size(v)))
}

pub fn alloc(size: u64) -> Result<u64, String> {
    dispatch!(alloc(size))
}

pub fn free(addr: u64) -> bool {
    dispatch!(free(addr))
}

/// Host view of device memory: (pointer, bytes until the end of the allocation)
pub fn host_pointer(addr: u64) -> Option<(*mut u8, u64)> {
    dispatch!(host_pointer(addr))
}

/// Allocation containing `addr`: (base address, size)
pub fn range(addr: u64) -> Option<(u64, u64)> {
    dispatch!(range(addr))
}

/// Host memory the device reaches: its device address. The AGX simulator and the AIR service see it at the host
/// address; Metal through a no-copy buffer over its pages, at that buffer's GPU address.
pub fn register_host(p: *mut u8, len: u64) -> Result<u64, String> {
    dispatch!(register_host(p, len))
}

/// `dev`: the device address register_host returned
pub fn unregister_host(dev: u64) -> bool {
    dispatch!(unregister_host(dev))
}

pub fn synchronize() -> Result<(), String> {
    match backend() {
        Backend::Metal => ffi(|e| unsafe { zmtl_synchronize(e) }),
        Backend::Agx | Backend::Remote => Ok(()),
    }
}

pub enum Library {
    Remote(crate::remote::Library),
    Metal(metal::Library),
    Agx(crate::agx::Library),
}
impl Library {
    pub fn new(metallib: &[u8], kernels: &[crate::compile::Kernel]) -> Result<Self, String> {
        match backend() {
            Backend::Metal => metal::Library::new(metallib).map(Library::Metal),
            Backend::Agx => crate::agx::Library::new(metallib).map(Library::Agx),
            Backend::Remote => crate::remote::Library::new(kernels).map(Library::Remote),
        }
    }
    pub fn kernel(&self, name: &str) -> Result<Kernel, String> {
        let k = |max_threads, static_shared, imp| Kernel { imp, max_threads, static_shared };
        match self {
            Library::Metal(l) => l.kernel(name).map(|m| k(m.max_threads, m.static_shared, KernelImpl::Metal(m))),
            Library::Remote(l) => l.kernel(name).map(|r| k(1024, r.static_shared, KernelImpl::Remote(r))),
            Library::Agx(l) => l.kernel(name).map(|a| k(1024, a.static_shared(), KernelImpl::Agx(a))),
        }
    }
}
enum KernelImpl {
    Remote(crate::remote::Kernel),
    Metal(metal::Kernel),
    Agx(crate::agx::Kernel),
}
pub struct Kernel {
    imp: KernelImpl,
    pub max_threads: u64,
    pub static_shared: u64,
}
impl Kernel {
    /// The AGX kernel (its record: registers, stack), on the AGX backend
    pub fn agx(&self) -> Option<&crate::agx::Kernel> {
        match &self.imp {
            KernelImpl::Agx(k) => Some(k),
            _ => None,
        }
    }
    pub fn launch(&self, grid: [u32; 3], block: [u32; 3], params: &[u8], dynamic_shared: u32) -> Result<(), String> {
        match &self.imp {
            KernelImpl::Remote(k) => k.launch(grid, block, params, dynamic_shared),
            KernelImpl::Metal(k) => k.launch(grid, block, params, dynamic_shared),
            KernelImpl::Agx(k) => k.launch(grid, block, params, dynamic_shared),
        }
    }
}

pub struct DeviceInfo {
    pub name: String,
    pub total_memory: u64,
    pub max_threads_per_threadgroup: u64,
    pub max_threadgroup_memory: u64,
    pub unified_memory: bool,
}

/// The metal-cpp device (cpp/metal_backend.cpp)
mod metal {
    use super::*;

    pub fn init() -> Result<DeviceInfo, String> {
        let mut info: ZmtlDeviceInfo = unsafe { std::mem::zeroed() };
        ffi(|e| unsafe { zmtl_init(&mut info, e) })?;
        Ok(DeviceInfo {
            name: unsafe { CStr::from_ptr(info.name.as_ptr()) }.to_string_lossy().into_owned(),
            total_memory: info.total_memory,
            max_threads_per_threadgroup: info.max_threads_per_threadgroup,
            max_threadgroup_memory: info.max_threadgroup_memory,
            unified_memory: info.unified_memory != 0,
        })
    }

    pub fn alloc(size: u64) -> Result<u64, String> {
        let mut addr = 0;
        ffi(|e| unsafe { zmtl_mem_alloc(size, &mut addr, e) })?;
        Ok(addr)
    }

    pub fn free(addr: u64) -> bool {
        unsafe { zmtl_mem_free(addr) == 0 }
    }

    pub fn host_pointer(addr: u64) -> Option<(*mut u8, u64)> {
        let mut left = 0;
        let p = unsafe { zmtl_host_pointer(addr, &mut left) };
        (!p.is_null()).then_some((p as *mut u8, left))
    }

    pub fn range(addr: u64) -> Option<(u64, u64)> {
        let (mut base, mut size) = (0, 0);
        (unsafe { zmtl_mem_range(addr, &mut base, &mut size) } == 0).then_some((base, size))
    }

    pub fn register_host(p: *mut u8, len: u64) -> Result<u64, String> {
        let mut addr = 0;
        ffi(|e| unsafe { zmtl_register_host(p as *mut c_void, len, &mut addr, e) })?;
        Ok(addr)
    }

    pub fn unregister_host(dev: u64) -> bool {
        unsafe { zmtl_unregister_host(dev) == 0 }
    }

    pub struct Library(*mut ZmtlLibrary);
    unsafe impl Send for Library {}
    unsafe impl Sync for Library {}

    impl Library {
        pub fn new(metallib: &[u8]) -> Result<Self, String> {
            let mut lib = ptr::null_mut();
            ffi(|e| unsafe { zmtl_library_create(metallib.as_ptr(), metallib.len(), &mut lib, e) })?;
            Ok(Library(lib))
        }

        pub fn kernel(&self, name: &str) -> Result<Kernel, String> {
            let cname = CString::new(name).map_err(|_| "invalid kernel name".to_string())?;
            let (mut raw, mut max_threads, mut static_shared) = (ptr::null_mut(), 0, 0);
            ffi(|e| unsafe {
                zmtl_kernel_create(self.0, cname.as_ptr(), &mut raw, &mut max_threads, &mut static_shared, e)
            })?;
            Ok(Kernel { raw, max_threads, static_shared })
        }
    }

    impl Drop for Library {
        fn drop(&mut self) {
            unsafe { zmtl_library_destroy(self.0) }
        }
    }

    pub struct Kernel {
        raw: *mut ZmtlKernel,
        pub max_threads: u64,
        pub static_shared: u64,
    }
    unsafe impl Send for Kernel {}
    unsafe impl Sync for Kernel {}

    impl Kernel {
        pub fn launch(&self, grid: [u32; 3], block: [u32; 3], params: &[u8], dynamic_shared: u32) -> Result<(), String> {
            ffi(|e| unsafe {
                zmtl_launch(self.raw, grid.as_ptr(), block.as_ptr(), params.as_ptr().cast(), params.len(), dynamic_shared, e)
            })
        }
    }

    impl Drop for Kernel {
        fn drop(&mut self) {
            unsafe { zmtl_kernel_destroy(self.raw) }
        }
    }
}
