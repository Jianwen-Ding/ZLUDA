//! CUDA driver API (the libcuda.so surface) implemented on Metal / the AGX simulator.
//!
//! One device. Contexts form a per-thread stack (`cuda/context.rs`), allocations, modules, streams and events
//! belong to the context that made them and go away with it. Device work of a stream runs in the calling thread
//! when the stream is idle and otherwise on that stream's worker thread, in stream order (`cuda/stream.rs`), so
//! host callbacks, events and cross-stream waits behave as in CUDA. Device pointers are Metal GPU addresses of
//! shared-storage buffers (or the AGX simulator's heap), so kernels dereference them directly.
//!
//! Every declaration here is written from the CUDA Driver API reference's documented semantics; the numeric
//! values of enums and error codes are the documented ABI.
#![allow(non_snake_case, non_camel_case_types, clippy::missing_safety_doc)]

use crate::backend;
use crate::compile;
use std::collections::{HashMap, HashSet};
use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_int, c_uint};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

// the entry points, by upstream ZLUDA's names (src/lib.rs: cuda_macros::cuda_normalize_fn)
pub(crate) mod array;
pub(crate) mod context;
pub(crate) mod device;
pub(crate) mod driver;
pub(crate) mod event;
pub(crate) mod function;
pub(crate) mod graph;
pub(crate) mod kernel;
pub(crate) mod library;
pub(crate) mod link;
pub(crate) mod memory;
pub(crate) mod module;
pub(crate) mod pointer;
pub(crate) mod stream;
pub(crate) mod surf;
pub(crate) mod tex;
mod errors;
mod occupancy;
mod texture;

pub use context::Context;
pub use stream::{Event, Stream};
pub(crate) use stream::library_sync;

pub use cuda_types::cuda::*;
pub(crate) use device::{CLOCK_KHZ, MEMORY_CLOCK_KHZ, UUID};

/// Compute capability reported to applications
const CC_MAJOR: c_int = 8;
const CC_MINOR: c_int = 0;
const DRIVER_VERSION: c_int = 12080;

// ---------------------------------------------------------------------------
// Handle registries: a handle is valid while it is registered (CUDA_ERROR_INVALID_HANDLE otherwise)
// ---------------------------------------------------------------------------
pub(crate) struct Handles<T> {
    map: OnceLock<Mutex<HashMap<usize, Arc<T>>>>,
}

/// A handle as the API passes it (CUstream, CUgraph, ...): the object's address
pub(crate) trait Handle: Copy {
    fn addr(self) -> usize;
    fn from_addr(a: usize) -> Self;
}
impl<T> Handle for *mut T {
    fn addr(self) -> usize {
        self as usize
    }
    fn from_addr(a: usize) -> Self {
        a as *mut T
    }
}
impl<T> Handle for *const T {
    fn addr(self) -> usize {
        self as usize
    }
    fn from_addr(a: usize) -> Self {
        a as *const T
    }
}

/// cuda_types' newtype handles
macro_rules! newtype_handles {
    ($($t:ty),*) => {$(
        impl Handle for $t {
            fn addr(self) -> usize {
                self.0 as usize
            }
            fn from_addr(a: usize) -> Self {
                Self(a as _)
            }
        }
    )*};
}
newtype_handles!(CUcontext, CUmodule, CUfunction, CUstream, CUlibrary);

impl<T> Handles<T> {
    pub(crate) const fn new() -> Self {
        Handles { map: OnceLock::new() }
    }
    fn m(&self) -> std::sync::MutexGuard<'_, HashMap<usize, Arc<T>>> {
        self.map.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(|e| e.into_inner())
    }
    pub(crate) fn insert<H: Handle>(&self, v: Arc<T>) -> H {
        let p = Arc::as_ptr(&v) as usize;
        self.m().insert(p, v);
        H::from_addr(p)
    }
    pub(crate) fn get(&self, h: impl Handle) -> Option<Arc<T>> {
        self.m().get(&h.addr()).cloned()
    }
    pub(crate) fn remove(&self, h: impl Handle) -> Option<Arc<T>> {
        self.m().remove(&h.addr())
    }
    pub(crate) fn all(&self) -> Vec<Arc<T>> {
        self.m().values().cloned().collect()
    }
}

// ---------------------------------------------------------------------------
// Global state
// ---------------------------------------------------------------------------
pub struct Module {
    /// `.address_size 32`: each module variable's allocation (name, address, size)
    globals32: Vec<(String, u64, usize)>,
    compiled: compile::CompiledModule,
    /// device-globals buffer (0 if the module has no writable device variables)
    globals: u64,
    library: backend::Library,
    functions: Mutex<HashMap<String, Box<Function>>>,
    /// the context that loaded it (0: a context-independent library's module, `cuda/library.rs`)
    #[allow(dead_code)]
    ctx: usize,
    /// `.target sm_XY`: XY (CU_FUNC_ATTRIBUTE_PTX_VERSION)
    target: c_int,
    /// the PTX (recompiled for launches whose shared memory exceeds the threadgroup memory)
    source: String,
}

pub struct Function {
    /// `.address_size 32`: the source parameters and the hidden arguments' values
    /// (64-bit base, then each module variable's 32-bit address)
    explicit_params: Option<usize>,
    hidden32: Vec<u64>,
    info: compile::Kernel,
    kernel: backend::Kernel,
    globals: u64,
    /// the module's trap / assert record (__zluda_fault), if a kernel can trap
    fault: Option<u64>,
    module: *mut Module,
    name: CString,
    /// the library it came from (CUkernel), 0 for a module's function
    library: AtomicU64,
    attrs: Mutex<FuncAttrs>,
    /// the module's device-runtime variables (printf, heap, clocks: src/device_rt.rs)
    devrt: crate::device_rt::Bindings,
    /// per-CTA global memory (wgmma / tcgen05 scratch): the current buffer and its size, and the smaller ones it
    /// replaced (a launch in flight may use them), freed with the function
    percta: Mutex<(u64, u64, Vec<u64>)>,
    /// this function compiled with its shared memory in device memory, by dynamic shared memory bytes (launches
    /// whose shared memory exceeds the threadgroup memory), with its library
    spills: Mutex<HashMap<u32, (Box<Function>, backend::Library)>>,
    /// a variant of `spills`
    spill_variant: bool,
}
impl Drop for Function {
    fn drop(&mut self) {
        if let Ok(p) = self.percta.get_mut() {
            for a in p.2.iter().copied().chain((p.0 != 0).then_some(p.0)) {
                backend::free(a);
            }
        }
    }
}
unsafe impl Send for Function {}
unsafe impl Sync for Function {}

/// The settable function attributes (cuFuncSetAttribute)
#[derive(Clone, Copy)]
pub(crate) struct FuncAttrs {
    max_dynamic_shared: u32,
    carveout: i32,
    cache_config: u32,
    cluster: [u32; 3],
    non_portable_cluster: u32,
    cluster_policy: u32,
}

/// live modules (pointer -> owning context) and functions
static MODULES: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);
static FUNCTIONS: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

pub(crate) fn module_valid(m: *mut Module) -> bool {
    MODULES.lock().unwrap().as_ref().is_some_and(|s| s.contains_key(&(m as usize)))
}
pub(crate) fn function_valid(f: *mut Function) -> bool {
    !f.is_null() && FUNCTIONS.lock().unwrap().as_ref().is_some_and(|s| s.contains(&(f as usize)))
}

struct Global {
    device: backend::DeviceInfo,
    primary: Box<Context>,
    last_error: Mutex<String>,
}

static GLOBAL: OnceLock<Result<Global, String>> = OnceLock::new();
/// set by an atexit handler: calls during process teardown return CUDA_ERROR_DEINITIALIZED
static DEINITIALIZED: AtomicBool = AtomicBool::new(false);

fn global() -> Result<&'static Global, CUerror> {
    if DEINITIALIZED.load(Ordering::Relaxed) {
        return Err(CUerror::DEINITIALIZED);
    }
    match GLOBAL.get() {
        Some(Ok(g)) => Ok(g),
        Some(Err(_)) => Err(CUerror::NO_DEVICE),
        None => Err(CUerror::NOT_INITIALIZED),
    }
}

fn report(err: String, code: CUerror) -> CUerror {
    if std::env::var_os("ZLUDA_METAL_LOG").is_some() {
        eprintln!("[zluda metal] {err}");
    }
    if let Ok(g) = global() {
        *g.last_error.lock().unwrap() = err;
    }
    code
}

/// A device address as the API passes it
pub(crate) fn devptr(a: u64) -> CUdeviceptr {
    CUdeviceptr_v2(a as _)
}

/// A stored error code (a context's sticky error: 0 for none) as a CUresult
pub(crate) fn code_result(code: u32) -> CUresult {
    std::num::NonZeroU32::new(code).map_or(Ok(()), |c| Err(CUerror(c)))
}

/// The current context (src/device_rt.rs keys its state by it), the primary one if none is current
pub(crate) fn current_context_key() -> usize {
    match context::top() {
        Some(c) => c.key(),
        None => global().map(|g| g.primary.key()).unwrap_or(0),
    }
}

/// [`ensure_current`] for src/device_rt.rs's entry points
pub(crate) fn check_current() -> Result<(), CUerror> {
    ensure_current().map(|_| ())
}

/// What NVML (src/nvml.rs) reports of the device: name, total memory, memory in use, compute capability,
/// multiprocessors, clock (kHz) and memory clock (kHz); initializes the driver (cuInit) if needed
pub(crate) fn device_summary() -> Result<(String, u64, u64, (c_int, c_int), u32), CUerror> {
    unsafe { driver::init(0) }?;
    let g = global()?;
    Ok((g.device.name.clone(), g.device.total_memory, memory::device_used(), (CC_MAJOR, CC_MINOR),
        device::multiprocessors()))
}

/// The current context must exist and be usable (no sticky fault): CUDA_ERROR_INVALID_CONTEXT without one
fn ensure_current() -> Result<&'static Global, CUerror> {
    context::current()?;
    global()
}

fn check_device(dev: CUdevice) -> Result<&'static Global, CUerror> {
    let g = global()?;
    if dev != 0 {
        return Err(CUerror::INVALID_DEVICE);
    }
    Ok(g)
}

/// A fault of a kernel: the current context's sticky error (the first fault's code stays), and the message
fn device_fault(msg: String, code: CUerror) {
    if let Some(ctx) = context::top() {
        let _ = ctx.sticky.compare_exchange(0, code.0.get(), Ordering::AcqRel, Ordering::Acquire);
    }
    eprintln!("[zluda metal] {msg}");
    report(msg, code);
}

/// The CUDA error of a fault message of the functional model (agx::DEVICE_FAULT)
fn fault_code(msg: &str) -> CUerror {
    if msg.contains("unmapped") || msg.contains("outside the declared memory") || msg.contains("wraps the address") {
        CUerror::ILLEGAL_ADDRESS
    } else if msg.contains("step limit") {
        CUerror::LAUNCH_TIMEOUT
    } else if msg.contains("stack access beyond") {
        CUerror::HARDWARE_STACK_ERROR
    } else if msg.contains("outside the program") || msg.contains("unaligned instruction") {
        CUerror::INVALID_PC
    } else if msg.contains("misaligned") {
        CUerror::MISALIGNED_ADDRESS
    } else {
        CUerror::LAUNCH_FAILED
    }
}

/// A launch's result: a fault of the kernel becomes the context's sticky error (the launch itself succeeds, as an
/// asynchronous CUDA launch does), any other error is the launch's own
pub(crate) fn launch_result(r: Result<(), String>) -> CUresult {
    match r {
        Ok(()) => Ok(()),
        Err(e) => match e.strip_prefix(crate::agx::DEVICE_FAULT) {
            Some(f) => {
                device_fault(format!("kernel fault: {f}"), fault_code(f));
                Ok(())
            }
            None => Err(report(e, CUerror::LAUNCH_FAILED)),
        },
    }
}

/// The current context's sticky error code, 0 for none (cuBLAS fails its calls then)
pub(crate) fn current_sticky() -> u32 {
    context::top().map_or(0, |c| c.sticky.load(Ordering::Acquire))
}

/// A NUL-terminated string at a device (generic) address, at most 512 bytes
fn device_string(addr: u64) -> String {
    match backend::host_pointer(addr) {
        Some((p, n)) => {
            let b = unsafe { std::slice::from_raw_parts(p, (n as usize).min(512)) };
            let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
            String::from_utf8_lossy(&b[..end]).into_owned()
        }
        None => format!("<0x{addr:x}>"),
    }
}

/// After a launch: the kernel's trap / assert record (__zluda_fault, air_lower.cpp faultReporting), read and cleared
fn check_fault_record(addr: Option<u64>, kernel: &str) {
    let Some(a) = addr else { return };
    let Some((p, n)) = backend::host_pointer(a) else { return };
    if n < 32 {
        return;
    }
    let w = unsafe { std::slice::from_raw_parts_mut(p as *mut u32, 8) };
    let flags = w[0];
    if flags == 0 {
        return;
    }
    let q = |i: usize| w[i] as u64 | (w[i + 1] as u64) << 32;
    let (line, msg, file, func) = (w[1], q(2), q(4), q(6));
    w.fill(0);
    if flags & 2 != 0 {
        // as CUDA's device assert prints it
        device_fault(format!("{}:{}: {}: Assertion `{}` failed. (kernel {kernel})", device_string(file), line,
                             device_string(func), device_string(msg)), CUerror::ASSERT);
    } else {
        device_fault(format!("kernel {kernel} executed trap"), CUerror::LAUNCH_FAILED);
    }
}

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------
extern "C" {
    fn atexit(cb: extern "C" fn()) -> c_int;
}

extern "C" fn mark_deinitialized() {
    DEINITIALIZED.store(true, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// Modules and functions
// ---------------------------------------------------------------------------
fn dump(name: &str, data: &[u8]) {
    if let Some(dir) = std::env::var_os("ZLUDA_METAL_DUMP_DIR") {
        let dir = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(dir.join(name), data);
    }
}

/// `.target sm_XY[a|f], ...` -> XY
fn ptx_target(ptx: &str) -> c_int {
    ptx.lines()
        .find_map(|l| l.trim().strip_prefix(".target"))
        .and_then(|t| t.split(|c: char| c == ',' || c.is_whitespace()).find_map(|w| w.strip_prefix("sm_")))
        .and_then(|v| v.trim_end_matches(|c: char| !c.is_ascii_digit()).parse().ok())
        .unwrap_or(CC_MAJOR * 10 + CC_MINOR)
}

pub(crate) unsafe fn load_module_from_ptx(ptx: &str) -> Result<*mut Module, CUerror> {
    let ctx = context::current()? as *const Context as usize;
    load_module(ptx, ctx)
}

/// Load a module owned by context `ctx` (0: a library's, context independent)
pub(crate) unsafe fn load_module(ptx: &str, ctx: usize) -> Result<*mut Module, CUerror> {
    static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    dump(&format!("module{id}.ptx"), ptx.as_bytes());
    let compiled = match compile::compile_ptx(
        ptx,
        compile::FpMode::from_env().apply(compile::Options {
            portable_air: backend::use_agx(),
            ..Default::default()
        }),
    ) {
        Ok(c) => c,
        Err(e) => {
            return Err(report(
                format!("PTX compilation failed: {e}"),
                CUerror::INVALID_PTX,
            ))
        }
    };
    dump(&format!("module{id}.metallib"), &compiled.metallib);
    for k in &compiled.kernels {
        dump(&format!("module{id}.{}.air", k.name), &k.air);
    }
    let library = match backend::Library::new(&compiled.metallib, &compiled.kernels) {
        Ok(l) => l,
        Err(e) => return Err(report(e, CUerror::INVALID_IMAGE)),
    };
    let mut globals = 0;
    if !compiled.globals.is_empty() {
        globals = match backend::alloc(compiled.globals_init.len() as u64) {
            Ok(a) => a,
            Err(e) => return Err(report(e, CUerror::OUT_OF_MEMORY)),
        };
        let (host, _) = backend::host_pointer(globals).unwrap();
        ptr::copy_nonoverlapping(
            compiled.globals_init.as_ptr(),
            host,
            compiled.globals_init.len(),
        );
        // addresses of variables in initializers (PTX ISA 5.4.4)
        for r in &compiled.globals_relocs {
            let mut v = globals.wrapping_add(r.addend);
            if r.mask != 0 {
                v = (v & r.mask) >> r.mask.trailing_zeros();
            }
            let bytes = v.to_le_bytes();
            ptr::copy_nonoverlapping(bytes.as_ptr(), host.add(r.at as usize), (r.size as usize).min(8));
        }
    }
    let mut globals32 = vec![];
    if let Some(m32) = &compiled.module32 {
        for (name, init, _align) in &m32.globals {
            let a = match backend::alloc(init.len().max(1) as u64) {
                Ok(a) => a,
                Err(e) => return Err(report(e, CUerror::OUT_OF_MEMORY)),
            };
            if a + init.len() as u64 > u32::MAX as u64 {
                return Err(report(
                    "a .address_size 32 module needs its memory below 4 GiB".into(),
                    CUerror::OUT_OF_MEMORY,
                ));
            }
            if let Some((host, _)) = backend::host_pointer(a) {
                ptr::copy_nonoverlapping(init.as_ptr(), host, init.len());
            }
            globals32.push((name.clone(), a, init.len()));
        }
    }
    let m = Box::into_raw(Box::new(Module {
        globals32,
        compiled,
        globals,
        library,
        functions: Mutex::new(HashMap::new()),
        ctx,
        target: ptx_target(ptx),
        source: ptx.to_string(),
    }));
    MODULES.lock().unwrap().get_or_insert_with(HashMap::new).insert(m as usize, ctx);
    Ok(m)
}

unsafe fn image_to_ptx<'a>(image: *const c_void) -> Result<&'a str, CUerror> {
    if image.is_null() {
        return Err(CUerror::INVALID_VALUE);
    }
    let bytes = image as *const u8;
    // ELF cubins and fatbins carry machine code for NVIDIA GPUs only
    let head = std::slice::from_raw_parts(bytes, 4);
    if head == b"\x7fELF" || head == [0x50, 0xed, 0x55, 0xba] || head == [0x46, 0x62, 0x31, 0x45] {
        return Err(report(
            "binary (cubin/fatbin) modules are not supported, pass PTX text".to_string(),
            CUerror::NO_BINARY_FOR_GPU,
        ));
    }
    CStr::from_ptr(image as *const c_char)
        .to_str()
        .map_err(|_| CUerror::INVALID_IMAGE)
}

/// Free a module and its functions (cuModuleUnload, a context's or library's teardown)
pub(crate) unsafe fn unload_module(module: *mut Module) -> bool {
    if MODULES.lock().unwrap().as_mut().and_then(|s| s.remove(&(module as usize))).is_none() {
        return false;
    }
    stream::wait_all_idle();
    // the output of its kernels (their formats are in its memory)
    crate::device_rt::flush();
    let m = Box::from_raw(module);
    if let Some(fs) = FUNCTIONS.lock().unwrap().as_mut() {
        for f in m.functions.lock().unwrap().values() {
            fs.remove(&(&**f as *const Function as usize));
        }
    }
    if m.globals != 0 {
        backend::free(m.globals);
    }
    for g in &m.globals32 {
        backend::free(g.1);
    }
    drop(m);
    true
}

/// the modules a context loaded
pub(crate) fn modules_of(ctx: usize) -> Vec<*mut Module> {
    MODULES.lock().unwrap().as_ref().map_or(vec![], |s| {
        s.iter().filter(|(_, &c)| c == ctx).map(|(&m, _)| m as *mut Module).collect()
    })
}

/// The function named `name` of module `m`, created on first use
pub(crate) unsafe fn module_function(m: *mut Module, name: &str) -> Result<*mut Function, CUerror> {
    let mp = m;
    let m = &*m;
    let mut functions = m.functions.lock().unwrap();
    if let Some(f) = functions.get(name) {
        return Ok(&**f as *const Function as *mut Function);
    }
    let Some(info) = m.compiled.kernels.iter().find(|k| k.name == name) else {
        return Err(CUerror::NOT_FOUND);
    };
    let kernel = match m.library.kernel(name) {
        Ok(k) => k,
        Err(e) => return Err(report(e, CUerror::INVALID_IMAGE)),
    };
    let explicit_params = m
        .compiled
        .module32
        .as_ref()
        .and_then(|m32| m32.explicit_params.get(name).copied());
    // 32-bit addresses are the allocations' own (the AGX backend allocates below 4 GiB): base 0
    let hidden32 = if explicit_params.is_some() {
        std::iter::once(0u64).chain(m.globals32.iter().map(|g| g.1)).collect()
    } else {
        vec![]
    };
    let f = build_function(mp, info, kernel, explicit_params, hidden32, name, false);
    let p = &*f as *const Function as *mut Function;
    FUNCTIONS.lock().unwrap().get_or_insert_with(HashSet::new).insert(p as usize);
    functions.insert(name.to_string(), f);
    Ok(p)
}

unsafe fn build_function(
    mp: *mut Module,
    info: &compile::Kernel,
    kernel: backend::Kernel,
    explicit_params: Option<usize>,
    hidden32: Vec<u64>,
    name: &str,
    spill_variant: bool,
) -> Box<Function> {
    let m = &*mp;
    let static_shared = kernel.static_shared.max(info.static_shared) as u32;
    Box::new(Function {
        explicit_params,
        hidden32,
        info: info.clone(),
        kernel,
        globals: m.globals,
        fault: m.compiled.globals.iter().find(|g| g.name == "__zluda_fault").map(|g| m.globals + g.offset),
        devrt: crate::device_rt::Bindings::new(|n| {
            m.compiled.globals.iter().find(|g| g.name == n).map(|g| m.globals + g.offset)
        }),
        module: mp,
        percta: Mutex::new((0, 0, vec![])),
        name: CString::new(name).unwrap_or_default(),
        library: AtomicU64::new(0),
        attrs: Mutex::new(FuncAttrs {
            max_dynamic_shared: device::SHARED_PER_BLOCK.saturating_sub(static_shared),
            carveout: -1,
            cache_config: 0,
            cluster: [0; 3],
            non_portable_cluster: 0,
            cluster_policy: 0,
        }),
        spills: Mutex::new(HashMap::new()),
        spill_variant,
    })
}

/// `f` compiled with its shared memory in per-CTA device memory, for `dynamic` bytes of dynamic shared memory
/// (rounded up to 1 KiB): the module recompiled with compile::Options::spill_shared, the variant sharing the
/// module's device-globals buffer (the same layout)
unsafe fn spill_variant(func: *mut Function, dynamic: u32) -> Result<*mut Function, CUerror> {
    let f = &*func;
    let dynamic = dynamic.div_ceil(1024) * 1024;
    let mut spills = f.spills.lock().map_err(|_| CUerror::UNKNOWN)?;
    if let Some((v, _)) = spills.get(&dynamic) {
        return Ok(&**v as *const Function as *mut Function);
    }
    let m = &*f.module;
    if m.compiled.module32.is_some() {
        return Err(report("shared memory beyond the threadgroup memory in a .address_size 32 module".into(),
                          CUerror::LAUNCH_OUT_OF_RESOURCES));
    }
    let name = f.name.to_str().unwrap_or_default();
    let compiled = compile::compile_ptx(
        &m.source,
        compile::FpMode::from_env().apply(compile::Options {
            portable_air: backend::use_agx(),
            spill_shared: Some(dynamic),
            ..Default::default()
        }),
    )
    .map_err(|e| report(format!("compiling {name} with its shared memory in device memory: {e}"), CUerror::LAUNCH_OUT_OF_RESOURCES))?;
    let same = compiled.globals.len() == m.compiled.globals.len()
        && compiled.globals.iter().zip(&m.compiled.globals).all(|(a, b)| a.name == b.name && a.offset == b.offset && a.size == b.size);
    if !same {
        return Err(report(format!("{name} with its shared memory in device memory: another device-globals layout"),
                          CUerror::LAUNCH_OUT_OF_RESOURCES));
    }
    let Some(info) = compiled.kernels.iter().find(|k| k.name == name) else { return Err(CUerror::NOT_FOUND) };
    dump(&format!("{name}.spill{dynamic}.air"), &info.air);
    let library = backend::Library::new(&compiled.metallib, &compiled.kernels).map_err(|e| report(e, CUerror::INVALID_IMAGE))?;
    let kernel = library.kernel(name).map_err(|e| report(e, CUerror::INVALID_IMAGE))?;
    let v = build_function(f.module, info, kernel, None, vec![], name, true);
    *v.attrs.lock().unwrap() = f.attrs.lock().unwrap().clone();
    let p = &*v as *const Function as *mut Function;
    FUNCTIONS.lock().unwrap().get_or_insert_with(HashSet::new).insert(p as usize);
    spills.insert(dynamic, (v, library));
    Ok(p)
}

/// The kernels of a module, in PTX order
pub(crate) unsafe fn module_kernel_names(m: *mut Module) -> Vec<String> {
    (*m).compiled.kernels.iter().map(|k| k.name.clone()).collect()
}

pub(crate) unsafe fn module_global(
    m: &Module,
    name: &str,
) -> Result<(u64, usize), CUerror> {
    if let Some(g) = m.globals32.iter().find(|g| g.0 == name) {
        return Ok((g.1, g.2));
    }
    match m.compiled.globals.iter().find(|g| g.name == name) {
        Some(g) => Ok((m.globals + g.offset, g.size as usize)),
        None => Err(report(
            format!("no writable device variable named {name} (constant data is not addressable on Metal)"),
            CUerror::NOT_FOUND,
        )),
    }
}

/// A function handle (CUfunction, or a CUkernel, which cuLaunchKernel accepts too)
pub(crate) unsafe fn function<'a>(f: *mut Function) -> Result<&'a Function, CUerror> {
    if function_valid(f) {
        Ok(&*f)
    } else {
        Err(CUerror::INVALID_HANDLE)
    }
}

impl Function {
    pub(crate) fn static_shared(&self) -> u32 {
        self.kernel.static_shared.max(self.info.static_shared) as u32
    }
    /// registers (32-bit) per thread
    pub(crate) fn registers(&self) -> u32 {
        self.kernel.agx().map_or(32, |k| k.record().gprs.max(1))
    }
    /// the largest block the kernel can be launched with
    pub(crate) fn max_threads(&self) -> u32 {
        let lim = self.kernel.max_threads.min(1024) as u32;
        let mut t = lim;
        while t > 32 && occupancy::blocks_per_sm(self, t, 0) == 0 {
            t -= 32;
        }
        t
    }
}

// ---------------------------------------------------------------------------
// Launches
// ---------------------------------------------------------------------------
const CU_LAUNCH_PARAM_END: usize = 0;
const CU_LAUNCH_PARAM_BUFFER_POINTER: usize = 1;
const CU_LAUNCH_PARAM_BUFFER_SIZE: usize = 2;

/// A validated launch, its parameter buffer filled: what a stream (or a graph node) runs
#[derive(Clone)]
pub(crate) struct KernelLaunch {
    f: usize,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    params: Vec<u8>,
}

/// Validate a launch configuration and pack its arguments (cuLaunchKernel's rules): CUDA_ERROR_INVALID_VALUE for
/// a zero or too large grid / block dimension, more dynamic shared memory than the function's
/// MAX_DYNAMIC_SHARED_SIZE_BYTES, or missing arguments; CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES when the block does not
/// fit a multiprocessor (registers)
pub(crate) unsafe fn prepare_launch(
    func: *mut Function,
    grid: [c_uint; 3],
    block: [c_uint; 3],
    shared_mem_bytes: c_uint,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
    launch_cluster: Option<[c_uint; 3]>,
) -> Result<KernelLaunch, CUerror> {
    let g = global()?;
    let f = function(func)?;
    let threads = block[0] as u64 * block[1] as u64 * block[2] as u64;
    if threads == 0 || grid.contains(&0) {
        return Err(CUerror::INVALID_VALUE);
    }
    // the kernel's launch directives (PTX ISA chapter 11)
    let ld = &f.info.launch;
    if let Some(r) = ld.reqntid {
        if block != r {
            return Err(report(format!("block {block:?} differs from the kernel's .reqntid {r:?}"), CUerror::INVALID_VALUE));
        }
    }
    if let Some(m) = ld.maxntid {
        if threads > m {
            return Err(report(format!("block of {threads} threads exceeds the kernel's .maxntid ({m} threads)"),
                              CUerror::INVALID_VALUE));
        }
    }
    if ld.explicitcluster && ld.reqnctapercluster.is_none() && launch_cluster.is_none()
        && f.attrs.lock().unwrap().cluster.iter().all(|&c| c == 0)
    {
        return Err(report("the kernel's .explicitcluster needs cluster dimensions at launch".into(),
                          CUerror::INVALID_CLUSTER_SIZE));
    }
    // .blocksareclusters: the grid counts clusters of .reqnctapercluster CTAs
    let grid = match (ld.blocksareclusters, ld.reqnctapercluster) {
        (true, Some(c)) => {
            let mut g2 = [0; 3];
            for d in 0..3 {
                g2[d] = grid[d].checked_mul(c[d]).ok_or(CUerror::INVALID_VALUE)?;
            }
            g2
        }
        _ => grid,
    };
    if block[0] > device::MAX_BLOCK[0] || block[1] > device::MAX_BLOCK[1] || block[2] > device::MAX_BLOCK[2]
        || grid[0] > device::MAX_GRID[0] || grid[1] > device::MAX_GRID[1] || grid[2] > device::MAX_GRID[2]
    {
        return Err(report(format!("grid {grid:?} / block {block:?} beyond the device limits"), CUerror::INVALID_VALUE));
    }
    if threads > f.kernel.max_threads || threads > g.device.max_threads_per_threadgroup {
        return Err(report(
            format!(
                "block of {threads} threads exceeds the kernel limit {}",
                f.kernel.max_threads
            ),
            CUerror::INVALID_VALUE,
        ));
    }
    if shared_mem_bytes > f.attrs.lock().unwrap().max_dynamic_shared {
        return Err(report(
            format!("{shared_mem_bytes} bytes of dynamic shared memory exceed the function's \
                     CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES"),
            CUerror::INVALID_VALUE,
        ));
    }
    // (beyond the threadgroup memory: the function with its shared memory in device memory)
    if !f.spill_variant && f.info.static_shared + shared_mem_bytes as u64 > g.device.max_threadgroup_memory
        && std::env::var_os("ZLUDA_NO_SHARED_SPILL").is_none()
        && shared_mem_bytes as u64 + f.info.static_shared <= device::SHARED_PER_BLOCK_OPTIN as u64 * 4
    {
        let v = spill_variant(func, shared_mem_bytes)?;
        return prepare_launch(v, grid, block, shared_mem_bytes, kernel_params, extra, launch_cluster);
    }
    if !f.spill_variant && f.info.static_shared + shared_mem_bytes as u64 > g.device.max_threadgroup_memory {
        let cluster: u32 = f.info.cluster.iter().product();
        return Err(report(
            format!("{} bytes of shared memory{} exceed the device's {} bytes of threadgroup memory",
                    f.info.static_shared + shared_mem_bytes as u64,
                    if cluster > 1 { format!(" (the {cluster} CTAs of a cluster run as one threadgroup)") } else { String::new() },
                    g.device.max_threadgroup_memory),
            CUerror::LAUNCH_OUT_OF_RESOURCES,
        ));
    }
    if f.kernel.agx().is_some() && occupancy::blocks_per_sm(f, threads as u32, shared_mem_bytes) == 0 {
        return Err(report(format!("a block of {threads} threads needs more registers than a core has"),
                          CUerror::LAUNCH_OUT_OF_RESOURCES));
    }
    let mut params = vec![0u8; f.info.params_size as usize];
    let explicit = f.explicit_params.unwrap_or(f.info.params.len());
    for (k, v) in f.hidden32.iter().enumerate() {
        if let Some(p) = f.info.params.get(explicit + k) {
            let b = v.to_le_bytes();
            params[p.offset as usize..p.offset as usize + p.size as usize]
                .copy_from_slice(&b[..p.size as usize]);
        }
    }
    if !kernel_params.is_null() {
        for (i, p) in f.info.params.iter().enumerate().take(explicit) {
            let src = *kernel_params.add(i) as *const u8;
            if src.is_null() {
                return Err(CUerror::INVALID_VALUE);
            }
            ptr::copy_nonoverlapping(
                src,
                params.as_mut_ptr().add(p.offset as usize),
                p.size as usize,
            );
        }
    } else if !extra.is_null() {
        let mut buffer: *const u8 = ptr::null();
        let mut size: usize = 0;
        let mut i = 0;
        loop {
            let key = *extra.add(i) as usize;
            if key == CU_LAUNCH_PARAM_END {
                break;
            }
            let val = *extra.add(i + 1);
            match key {
                CU_LAUNCH_PARAM_BUFFER_POINTER => buffer = val as *const u8,
                CU_LAUNCH_PARAM_BUFFER_SIZE => size = *(val as *const usize),
                _ => return Err(CUerror::INVALID_VALUE),
            }
            i += 2;
        }
        if buffer.is_null() || size < params.len() {
            return Err(CUerror::INVALID_VALUE);
        }
        ptr::copy_nonoverlapping(buffer, params.as_mut_ptr(), params.len());
    } else if explicit > 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    if let Some(off) = f.info.globals_param_offset {
        params[off as usize..off as usize + 8].copy_from_slice(&f.globals.to_ne_bytes());
    }
    if let Some(off) = f.info.dyn_smem_param_offset {
        params[off as usize..off as usize + 4].copy_from_slice(&shared_mem_bytes.to_ne_bytes());
    }
    if let Some((off, bytes)) = f.info.percta {
        let need = bytes * grid.iter().map(|&g| g as u64).product::<u64>();
        let mut p = f.percta.lock().map_err(|_| CUerror::UNKNOWN)?;
        if p.1 < need {
            let a = backend::alloc(need).map_err(|_| CUerror::OUT_OF_MEMORY)?;
            if p.0 != 0 {
                let old = p.0;
                p.2.push(old);
            }
            p.0 = a;
            p.1 = need;
        }
        params[off as usize..off as usize + 8].copy_from_slice(&p.0.to_ne_bytes());
    }
    Ok(KernelLaunch { f: func as usize, grid, block, shared: shared_mem_bytes, params })
}

/// The tensor-memory helpers' state in the per-CTA memory starts zeroed at every launch (their allocation table
/// and locks; ptx/lib/metal_impl/tensor.inc: a 4 KiB page at TN_STATE_OFF in each TN_PERCTA region of a CTA's
/// cluster). The rest of the region (wgmma scratch, tensor memory) is undefined at launch, as in CUDA. A kernel with
/// wgmma alone has a scratch area only (not a multiple of TN_PERCTA).
const TN_STATE_OFF: u64 = 1024 * 4 * 128;
const TN_STATE_BYTES: u64 = 4096;
const TN_PERCTA: u64 = TN_STATE_OFF + 4096 + 512 * 1024 * 4 + 512 * 256 * 4 + 256 * 512 * 4 + 8192 * 4;
/// Spilled shared memory: each region's slice zeroed (the helper library's state, its mbarrier tables among them,
/// starts zeroed; the program's .shared is undefined, so the whole slice may be)
unsafe fn clear_spilled_shared(f: &Function, l: &KernelLaunch) {
    let (Some((off, bytes)), Some((spill_off, spill_bytes))) = (f.info.percta, f.info.spill) else { return };
    let mut a = [0u8; 8];
    a.copy_from_slice(&l.params[off as usize..off as usize + 8]);
    let base = u64::from_ne_bytes(a);
    let ctas: u64 = l.grid.iter().map(|&g| g as u64).product();
    let Some((host, len)) = backend::host_pointer(base) else { return };
    for r in 0..ctas {
        let at = r * bytes + spill_off;
        if at + spill_bytes <= len {
            ptr::write_bytes(host.add(at as usize), 0, spill_bytes as usize);
        }
    }
}

unsafe fn clear_percta_state(f: &Function, l: &KernelLaunch) {
    let Some((off, bytes)) = f.info.percta else { return };
    if bytes == 0 || bytes % TN_PERCTA != 0 {
        return;
    }
    let mut a = [0u8; 8];
    a.copy_from_slice(&l.params[off as usize..off as usize + 8]);
    let base = u64::from_ne_bytes(a);
    let ctas: u64 = l.grid.iter().map(|&g| g as u64).product();
    let Some((host, len)) = backend::host_pointer(base) else { return };
    for region in 0..ctas * (bytes / TN_PERCTA) {
        let at = region * TN_PERCTA + TN_STATE_OFF;
        if at + TN_STATE_BYTES <= len {
            ptr::write_bytes(host.add(at as usize), 0, TN_STATE_BYTES as usize);
        }
    }
}

/// Run a prepared launch on the device (in stream order, `cuda/stream.rs`): a fault of the kernel becomes the
/// context's sticky error
pub(crate) unsafe fn run_kernel(l: &KernelLaunch) -> CUresult {
    let f = &*(l.f as *const Function);
    let dynamic_shared = if f.info.dynamic_shared {
        l.shared.max(16)
    } else {
        0
    };
    // a kernel with .reqnctapercluster runs a cluster of C CTAs as one threadgroup: the grid divided by the cluster
    // dims, the threadgroup's z (and its dynamic shared memory) multiplied by C (the AGX backend does it itself)
    let (grid, block, dynamic_shared) = match f.info.cluster {
        cd if cd.iter().product::<u32>() > 1 && f.kernel.agx().is_none() => {
            if (0..3).any(|d| l.grid[d] % cd[d] != 0) {
                return Err(report(format!("grid {:?} is not a multiple of the cluster dims {:?}", l.grid, cd),
                              CUerror::INVALID_VALUE));
            }
            let n: u32 = cd.iter().product();
            ([0, 1, 2].map(|d| l.grid[d] / cd[d]), [l.block[0], l.block[1], l.block[2] * n], dynamic_shared * n)
        }
        _ => (l.grid, l.block, dynamic_shared),
    };
    let token = match crate::device_rt::before_launch(&f.devrt) {
        Ok(t) => t,
        Err(e) => return Err(report(e, CUerror::OUT_OF_MEMORY)),
    };
    clear_percta_state(f, l);
    clear_spilled_shared(f, l);
    let r = launch_result(f.kernel.launch(grid, block, &l.params, dynamic_shared));
    crate::device_rt::after_launch(&f.devrt, token);
    check_fault_record(f.fault, &f.info.name);
    r
}

// ---------------------------------------------------------------------------
// Profiler (no-ops)
// ---------------------------------------------------------------------------
/// Last detailed error message of the Metal backend (ZLUDA extension)
#[no_mangle]
pub unsafe extern "system" fn zludaMetalGetLastError(buf: *mut c_char, len: usize) -> usize {
    let Some(Ok(g)) = GLOBAL.get() else { return 0 };
    let msg = g.last_error.lock().unwrap().clone();
    if !buf.is_null() && len > 0 {
        let n = msg.len().min(len - 1);
        ptr::copy_nonoverlapping(msg.as_ptr(), buf as *mut u8, n);
        *buf.add(n) = 0;
    }
    msg.len()
}

