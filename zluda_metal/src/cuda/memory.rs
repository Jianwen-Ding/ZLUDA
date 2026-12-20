//! Memory management (CUDA Driver API reference, "Memory Management", "Unified Addressing", "Stream Ordered
//! Memory Allocator"): device, pinned, registered and managed allocations, tracked per context; copies and sets in
//! 1, 2 and 3 dimensions; pointer attributes.
//!
//! Host allocations the driver knows (cuMemAllocHost / cuMemHostAlloc, cuMemHostRegister) are visible to the
//! device: on the AGX simulator and the AIR service at their host address (UVA), on Metal through a no-copy buffer
//! at that buffer's GPU address (cuMemHostGetDevicePointer). Managed memory needs one address for both: AGX only.
use super::stream::{self, Op};
use super::*;
use super::texture::{array_end, copy_array_linear};
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Device,
    /// cuMemAllocHost / cuMemHostAlloc
    Pinned,
    /// cuMemHostRegister
    Registered,
    Managed,
}

#[derive(Clone, Copy)]
pub(crate) struct Alloc {
    pub size: u64,
    pub kind: Kind,
    pub flags: u32,
    pub ctx: usize,
    pub id: u64,
    pub sync_memops: bool,
    /// the host allocation's size (pinned / managed memory the driver allocated)
    host_layout: usize,
    /// made by cuMemAllocAsync / cuMemAllocFromPoolAsync
    pooled: bool,
    /// the device address of `base` (pinned / registered memory on Metal: its no-copy buffer's; else `base`)
    pub dev: u64,
}

static ALLOCS: Mutex<BTreeMap<u64, Alloc>> = Mutex::new(BTreeMap::new());

pub(crate) fn allocs() -> std::sync::MutexGuard<'static, BTreeMap<u64, Alloc>> {
    ALLOCS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The allocation containing `addr`: (base, allocation)
pub(crate) fn lookup(addr: u64) -> Option<(u64, Alloc)> {
    let a = allocs();
    let (b, al) = a.range(..=addr).next_back()?;
    (addr < b + al.size.max(1)).then_some((*b, *al))
}

fn insert(base: u64, size: u64, kind: Kind, flags: u32, ctx: usize, host_layout: usize, pooled: bool) {
    static IDS: AtomicU64 = AtomicU64::new(1);
    allocs().insert(base, Alloc {
        size,
        kind,
        flags,
        ctx,
        id: IDS.fetch_add(1, Ordering::Relaxed),
        sync_memops: false,
        host_layout,
        pooled,
        dev: base,
    });
}
fn set_dev(base: u64, dev: u64) {
    if let Some(a) = allocs().get_mut(&base) {
        a.dev = dev;
    }
}

fn host_layout(size: usize) -> std::alloc::Layout {
    std::alloc::Layout::from_size_align((size.max(1) + 4095) & !4095, 4096).unwrap()
}

/// Page-aligned, zeroed host memory
unsafe fn alloc_host(size: usize) -> Option<(*mut u8, usize)> {
    let l = host_layout(size);
    let p = std::alloc::alloc_zeroed(l);
    (!p.is_null()).then_some((p, l.size()))
}

/// Release an allocation (its registry entry is already removed)
unsafe fn release(base: u64, a: &Alloc) {
    match a.kind {
        Kind::Device => {
            backend::free(base);
        }
        Kind::Registered => {
            backend::unregister_host(base, a.dev);
        }
        Kind::Pinned | Kind::Managed => {
            if a.dev != 0 {
                backend::unregister_host(base, a.dev);
            }
            std::alloc::dealloc(base as *mut u8, std::alloc::Layout::from_size_align(a.host_layout, 4096).unwrap());
        }
    }
}

/// A context's teardown: its device and managed allocations are freed (pinned and registered host memory stays
/// the application's, unmapped from the device)
pub(crate) unsafe fn free_context(ctx: usize) {
    let gone: Vec<(u64, Alloc)> = {
        let mut a = allocs();
        let keys: Vec<u64> = a.iter().filter(|(_, v)| v.ctx == ctx).map(|(k, _)| *k).collect();
        keys.into_iter().map(|k| (k, a.remove(&k).unwrap())).collect()
    };
    for (b, a) in gone {
        match a.kind {
            Kind::Device | Kind::Managed => release(b, &a),
            Kind::Pinned | Kind::Registered => {
                if a.dev != 0 {
                    backend::unregister_host(b, a.dev);
                }
                // the host memory stays valid; the driver forgets it
                if a.kind == Kind::Pinned {
                    LEAKED_PINNED.lock().unwrap().push(b);
                }
            }
        }
    }
}

/// pinned allocations of destroyed contexts (still the application's memory)
static LEAKED_PINNED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

pub(crate) fn device_used() -> u64 {
    allocs().values().filter(|a| matches!(a.kind, Kind::Device | Kind::Managed)).map(|a| a.size).sum()
}

// ---------------------------------------------------------------------------
// Device memory
// ---------------------------------------------------------------------------
unsafe fn alloc_device(dptr: &mut CUdeviceptr, size: usize, pooled: bool) -> CUresult {
    let c = context::current()?;
    if size == 0 {
        // "If bytesize is 0, cuMemAlloc() returns CUDA_ERROR_INVALID_VALUE"
        return Err(CUerror::INVALID_VALUE);
    }
    let total = global().map(|g| g.device.total_memory).unwrap_or(0);
    if device_used() + size as u64 > total {
        return Err(CUerror::OUT_OF_MEMORY);
    }
    match backend::alloc(size as u64) {
        Ok(a) => {
            insert(a, size as u64, Kind::Device, 0, c.key(), 0, pooled);
            *dptr = devptr(a);
            Ok(())
        }
        Err(e) => Err(report(e, CUerror::OUT_OF_MEMORY)),
    }
}

/// Free a device or managed allocation now (cuMemFree, a stream-ordered free when it runs)
pub(crate) unsafe fn free_now(dptr: u64) -> CUresult {
    let a = {
        let mut m = allocs();
        match m.get(&dptr) {
            Some(a) if matches!(a.kind, Kind::Device | Kind::Managed) => m.remove(&dptr).unwrap(),
            _ => return Err(CUerror::INVALID_VALUE),
        }
    };
    release(dptr, &a);
    Ok(())
}

/// pitch alignment of cuMemAllocPitch
const PITCH_ALIGN: usize = 512;

// ---------------------------------------------------------------------------
// Host memory: pinned, registered
// ---------------------------------------------------------------------------
/// CU_MEMHOSTALLOC_PORTABLE 1, DEVICEMAP 2, WRITECOMBINED 4
const HOSTALLOC_FLAGS: c_uint = 7;
/// CU_MEMHOSTREGISTER_PORTABLE 1, DEVICEMAP 2, IOMEMORY 4, READ_ONLY 8
const HOSTREGISTER_FLAGS: c_uint = 15;

unsafe fn alloc_pinned(pp: *mut *mut c_void, size: usize, flags: c_uint) -> CUresult {
    let c = context::current()?;
    if pp.is_null() || flags & !HOSTALLOC_FLAGS != 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    let Some((p, layout)) = alloc_host(size) else { return Err(CUerror::OUT_OF_MEMORY) };
    // visible to the device (UVA on AGX; on Metal at its no-copy buffer's address)
    let dev = if backend::use_remote() {
        p as u64
    } else {
        match backend::register_host(p, size.max(1) as u64) {
            Ok(d) => d,
            // (Metal: host only then, without a device address)
            Err(_) if !backend::use_agx() => 0,
            Err(e) => {
                std::alloc::dealloc(p, std::alloc::Layout::from_size_align(layout, 4096).unwrap());
                return Err(report(e, CUerror::OUT_OF_MEMORY));
            }
        }
    };
    insert(p as u64, size.max(1) as u64, Kind::Pinned, flags, c.key(), layout, false);
    set_dev(p as u64, dev);
    *pp = p as *mut c_void;
    Ok(())
}

// ---------------------------------------------------------------------------
// Managed memory
// ---------------------------------------------------------------------------
fn managed_range(p: u64, n: usize) -> bool {
    matches!(lookup(p), Some((b, a)) if a.kind == Kind::Managed && p + n as u64 <= b + a.size)
}

// ---------------------------------------------------------------------------
// Stream ordered allocator: the device's default pool
// ---------------------------------------------------------------------------
pub struct MemPool {
    /// CU_MEMPOOL_ATTR_*: REUSE_FOLLOW_EVENT_DEPENDENCIES 1, REUSE_ALLOW_OPPORTUNISTIC 2,
    /// REUSE_ALLOW_INTERNAL_DEPENDENCIES 3, RELEASE_THRESHOLD 4 (u64), RESERVED_MEM_CURRENT 5, RESERVED_MEM_HIGH 6,
    /// USED_MEM_CURRENT 7, USED_MEM_HIGH 8
    attrs: Mutex<[u64; 9]>,
}

pub(crate) fn default_pool() -> &'static MemPool {
    static P: OnceLock<MemPool> = OnceLock::new();
    P.get_or_init(|| MemPool { attrs: Mutex::new([0, 1, 1, 1, 0, 0, 0, 0, 0]) })
}

fn pool_used() -> u64 {
    allocs().values().filter(|a| a.pooled).map(|a| a.size).sum()
}

fn check_pool(pool: *mut MemPool) -> Result<&'static MemPool, CUerror> {
    if pool as *const MemPool == default_pool() {
        Ok(default_pool())
    } else {
        Err(CUerror::INVALID_VALUE)
    }
}

// ---------------------------------------------------------------------------
// Pointer attributes
// ---------------------------------------------------------------------------
/// CUmemorytype

/// What the driver knows about a pointer: the registry, or other device memory (module variables) as device
/// memory of the current context
pub(crate) fn pointer_info(p: u64) -> Option<(u64, Alloc)> {
    lookup(p).or_else(|| {
        backend::range(p).map(|(b, n)| {
            (b, Alloc {
                size: n,
                kind: Kind::Device,
                flags: 0,
                ctx: context::top().map_or(0, |c| c.key()),
                id: b,
                sync_memops: false,
                host_layout: 0,
                pooled: false,
                dev: b,
            })
        })
    })
}

/// One attribute of a known pointer (or the default of an unknown one, `info` None); the size written follows
/// the attribute's documented type
pub(crate) unsafe fn write_attribute(data: *mut c_void, attr: CUpointer_attribute, p: u64, info: Option<(u64, Alloc)>) -> CUresult {
    let u32_ = |v: u32| *(data as *mut u32) = v;
    let u64_ = |v: u64| *(data as *mut u64) = v;
    let host = info.is_some_and(|(_, a)| a.kind != Kind::Device);
    use CUpointer_attribute as A;
    match attr {
        A::CU_POINTER_ATTRIBUTE_CONTEXT => *(data as *mut usize) = info.map_or(0, |(_, a)| a.ctx),
        A::CU_POINTER_ATTRIBUTE_MEMORY_TYPE => u32_(match info {
            None => 0,
            Some((_, a)) if matches!(a.kind, Kind::Pinned | Kind::Registered) => CUmemorytype::CU_MEMORYTYPE_HOST.0,
            Some(_) => CUmemorytype::CU_MEMORYTYPE_DEVICE.0,
        }),
        A::CU_POINTER_ATTRIBUTE_DEVICE_POINTER => u64_(info.map_or(0, |_| p)),
        A::CU_POINTER_ATTRIBUTE_HOST_POINTER => {
            // CUDA_ERROR_INVALID_VALUE for memory the host cannot access
            if info.is_some() && !host {
                return Err(CUerror::INVALID_VALUE);
            }
            *(data as *mut usize) = if host { p as usize } else { 0 };
        }
        A::CU_POINTER_ATTRIBUTE_SYNC_MEMOPS => u32_(info.is_some_and(|(_, a)| a.sync_memops) as u32),
        A::CU_POINTER_ATTRIBUTE_BUFFER_ID => u64_(info.map_or(0, |(_, a)| a.id)),
        A::CU_POINTER_ATTRIBUTE_IS_MANAGED => u32_(info.is_some_and(|(_, a)| a.kind == Kind::Managed) as u32),
        A::CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL => *(data as *mut c_int) = if info.is_some() { 0 } else { -2 },
        A::CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE => u32_(0),
        A::CU_POINTER_ATTRIBUTE_RANGE_START_ADDR => u64_(info.map_or(0, |(b, _)| b)),
        A::CU_POINTER_ATTRIBUTE_RANGE_SIZE => *(data as *mut usize) = info.map_or(0, |(_, a)| a.size as usize),
        A::CU_POINTER_ATTRIBUTE_MAPPED => u32_(info.is_some() as u32),
        A::CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES => u64_(0),
        A::CU_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE => u32_(0),
        A::CU_POINTER_ATTRIBUTE_ACCESS_FLAGS => u32_(match info {
            // NONE 0, READ 1, READWRITE 3
            None => 0,
            Some((_, a)) if a.kind == Kind::Registered && a.flags & 8 != 0 => 1,
            Some(_) => 3,
        }),
        A::CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE => {
            let pooled = info.is_some_and(|(_, a)| a.pooled);
            *(data as *mut usize) = if pooled { default_pool() as *const MemPool as usize } else { 0 };
        }
        A::CU_POINTER_ATTRIBUTE_MAPPING_SIZE => *(data as *mut usize) = info.map_or(0, |(_, a)| a.size as usize),
        A::CU_POINTER_ATTRIBUTE_MAPPING_BASE_ADDR => u64_(info.map_or(0, |(b, _)| b)),
        A::CU_POINTER_ATTRIBUTE_MEMORY_BLOCK_ID => u64_(info.map_or(0, |(_, a)| a.id)),
        A::CU_POINTER_ATTRIBUTE_IS_HW_DECOMPRESS_CAPABLE => u32_(0),
        _ => return Err(CUerror::INVALID_VALUE),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Copies and sets
// ---------------------------------------------------------------------------
/// One side of a copy: a device address, or host memory
#[derive(Clone, Copy, Debug)]
pub(crate) struct End {
    pub addr: u64,
    pub device: bool,
}

/// A copy of `depth` slices of `height` rows of `width` bytes (pitches in bytes, slice heights in rows)
#[derive(Clone, Debug)]
pub(crate) struct Copy3D {
    pub dst: End,
    pub src: End,
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub src_pitch: usize,
    pub src_height: usize,
    pub dst_pitch: usize,
    pub dst_height: usize,
}

/// A memset of `height` rows of `width` elements of `size` bytes
#[derive(Clone, Debug)]
pub(crate) struct Set2D {
    pub dst: u64,
    pub pitch: usize,
    pub value: u32,
    pub size: usize,
    pub width: usize,
    pub height: usize,
}

fn extent(width: usize, height: usize, depth: usize, pitch: usize, slice_rows: usize) -> usize {
    if width == 0 || height == 0 || depth == 0 {
        return 0;
    }
    ((depth - 1) * slice_rows + (height - 1)) * pitch + width
}

/// A unified address: device memory the driver knows, host memory otherwise
pub(crate) fn unified(addr: u64) -> End {
    End { addr, device: backend::host_pointer(addr).is_some() }
}

/// Check that `n` bytes at a device address are one allocation
fn check_device_range(addr: u64, n: usize) -> Result<(), CUerror> {
    if n == 0 {
        return Ok(());
    }
    match backend::host_pointer(addr) {
        Some((_, left)) if left as usize >= n => Ok(()),
        _ => Err(report(format!("invalid device range 0x{addr:x} + {n}"), CUerror::INVALID_VALUE)),
    }
}

fn check_end(e: End, n: usize) -> Result<(), CUerror> {
    if n == 0 {
        return Ok(());
    }
    if e.device {
        check_device_range(e.addr, n)
    } else if e.addr == 0 {
        Err(CUerror::INVALID_VALUE)
    } else {
        Ok(())
    }
}

impl Copy3D {
    pub(crate) fn linear(dst: End, src: End, n: usize) -> Copy3D {
        Copy3D { dst, src, width: n, height: 1, depth: 1, src_pitch: n, src_height: 1, dst_pitch: n, dst_height: 1 }
    }
    fn validate(&self) -> Result<(), CUerror> {
        if (self.height > 1 || self.depth > 1) && (self.src_pitch < self.width || self.dst_pitch < self.width) {
            return Err(CUerror::INVALID_VALUE);
        }
        if self.depth > 1 && (self.src_height < self.height || self.dst_height < self.height) {
            return Err(CUerror::INVALID_VALUE);
        }
        if self.src_pitch > i32::MAX as usize || self.dst_pitch > i32::MAX as usize {
            return Err(CUerror::INVALID_VALUE);
        }
        check_end(self.src, extent(self.width, self.height, self.depth, self.src_pitch, self.src_height))?;
        check_end(self.dst, extent(self.width, self.height, self.depth, self.dst_pitch, self.dst_height))
    }
    /// Run it (stream order, the device idle)
    pub(crate) unsafe fn run(&self) -> CUresult {
        let resolve = |e: End| -> Option<*mut u8> {
            if e.device {
                backend::host_pointer(e.addr).map(|(p, _)| p)
            } else {
                Some(e.addr as *mut u8)
            }
        };
        let (Some(s), Some(d)) = (resolve(self.src), resolve(self.dst)) else {
            return Err(CUerror::INVALID_VALUE);
        };
        if self.width == 0 {
            return Ok(());
        }
        let _device = crate::agx::device_lock();
        for z in 0..self.depth {
            for y in 0..self.height {
                let so = (z * self.src_height + y) * self.src_pitch;
                let dof = (z * self.dst_height + y) * self.dst_pitch;
                ptr::copy(s.add(so), d.add(dof), self.width);
            }
        }
        Ok(())
    }
}

impl Set2D {
    fn validate(&self) -> Result<(), CUerror> {
        if self.height > 1 && self.pitch < self.width * self.size {
            return Err(CUerror::INVALID_VALUE);
        }
        if self.dst % self.size as u64 != 0 {
            // cuMemsetD16 / D32: "dstDevice must be 2 / 4 byte aligned"
            return Err(CUerror::INVALID_VALUE);
        }
        check_device_range(self.dst, extent(self.width * self.size, self.height, 1, self.pitch, 1))
    }
    pub(crate) unsafe fn run(&self) -> CUresult {
        let Some((d, _)) = backend::host_pointer(self.dst) else { return Err(CUerror::INVALID_VALUE) };
        let bytes = self.value.to_ne_bytes();
        let _device = crate::agx::device_lock();
        for y in 0..self.height {
            let row = d.add(y * self.pitch);
            match self.size {
                1 => ptr::write_bytes(row, bytes[0], self.width),
                _ => {
                    for i in 0..self.width {
                        ptr::copy_nonoverlapping(bytes.as_ptr(), row.add(i * self.size), self.size);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Submit a copy: on `stream` (async), or on the legacy stream, waiting for it (the synchronous forms)
pub(crate) unsafe fn run_copy(c: Copy3D, stream: Option<*mut Stream>) -> CUresult {
    submit_copy(c, stream)
}

unsafe fn submit_copy(c: Copy3D, stream: Option<*mut Stream>) -> CUresult {
    context::current()?;
    c.validate()?;
    match stream {
        Some(s) => stream::submit_to(s, Op::Copy(c)),
        None => stream::submit_sync(Op::Copy(c)),
    }
}

unsafe fn set(m: Set2D, stream: Option<*mut Stream>) -> CUresult {
    context::current()?;
    m.validate()?;
    match stream {
        Some(s) => stream::submit_to(s, Op::Set(m)),
        None => stream::submit_sync(Op::Set(m)),
    }
}

const DEV: bool = true;
const HOST: bool = false;
fn end(addr: u64, device: bool) -> End {
    End { addr, device }
}

/// One side of a 2D / 3D copy: its memory type selects the host pointer, the device pointer (UNIFIED: the
/// pointer's own kind) or a CUDA array; (end, pitch, slice height), the array's own pitch and height for an array
#[allow(clippy::too_many_arguments)]
fn copy_end(
    ty: CUmemorytype,
    host: u64,
    device: CUdeviceptr,
    array: CUarray,
    (x, y, z): (usize, usize, usize),
    pitch: usize,
    height: usize,
) -> Result<(End, usize, usize), CUerror> {
    let offset = (z * height + y) * pitch + x;
    let device = device.0 as u64;
    match ty {
        CUmemorytype::CU_MEMORYTYPE_HOST => Ok((end(host + offset as u64, HOST), pitch, height)),
        CUmemorytype::CU_MEMORYTYPE_DEVICE => Ok((end(device + offset as u64, DEV), pitch, height)),
        CUmemorytype::CU_MEMORYTYPE_UNIFIED => Ok((unified(device + offset as u64), pitch, height)),
        CUmemorytype::CU_MEMORYTYPE_ARRAY => super::texture::array_end(array, x, y, z),
        _ => Err(CUerror::INVALID_VALUE),
    }
}

pub(crate) unsafe fn copy3d_from(p: &CUDA_MEMCPY3D) -> Result<Copy3D, CUerror> {
    if p.srcLOD != 0 || p.dstLOD != 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    let multi = p.Height > 1 || p.Depth > 1;
    let (src, sp, sh) = copy_end(p.srcMemoryType, p.srcHost as u64, p.srcDevice, p.srcArray,
                                 (p.srcXInBytes, p.srcY, p.srcZ), p.srcPitch, p.srcHeight)?;
    let (dst, dp, dh) = copy_end(p.dstMemoryType, p.dstHost as u64, p.dstDevice, p.dstArray,
                                 (p.dstXInBytes, p.dstY, p.dstZ), p.dstPitch, p.dstHeight)?;
    let arr = |t| t == CUmemorytype::CU_MEMORYTYPE_ARRAY;
    Ok(Copy3D {
        src,
        dst,
        width: p.WidthInBytes,
        height: p.Height,
        depth: p.Depth,
        src_pitch: if multi || arr(p.srcMemoryType) { sp } else { p.WidthInBytes },
        src_height: sh.max(1),
        dst_pitch: if multi || arr(p.dstMemoryType) { dp } else { p.WidthInBytes },
        dst_height: dh.max(1),
    })
}

unsafe fn copy2d_from(p: &CUDA_MEMCPY2D) -> Result<Copy3D, CUerror> {
    let (src, sp, _) = copy_end(p.srcMemoryType, p.srcHost as u64, p.srcDevice, p.srcArray, (p.srcXInBytes, p.srcY, 0),
                                p.srcPitch, 0)?;
    let (dst, dp, _) = copy_end(p.dstMemoryType, p.dstHost as u64, p.dstDevice, p.dstArray, (p.dstXInBytes, p.dstY, 0),
                                p.dstPitch, 0)?;
    let arr = |t| t == CUmemorytype::CU_MEMORYTYPE_ARRAY;
    Ok(Copy3D {
        src,
        dst,
        width: p.WidthInBytes,
        height: p.Height,
        depth: 1,
        src_pitch: if p.Height > 1 || arr(p.srcMemoryType) { sp } else { p.WidthInBytes },
        src_height: p.Height,
        dst_pitch: if p.Height > 1 || arr(p.dstMemoryType) { dp } else { p.WidthInBytes },
        dst_height: p.Height,
    })
}

fn set1(dst: u64, value: u32, size: usize, n: usize) -> Set2D {
    Set2D { dst, pitch: n * size, value, size, width: n, height: 1 }
}
fn set2(dst: u64, pitch: usize, value: u32, size: usize, width: usize, height: usize) -> Set2D {
    Set2D { dst, pitch, value, size, width, height }
}

pub(crate) fn set_from(p: &CUDA_MEMSET_NODE_PARAMS) -> Result<Set2D, CUerror> {
    if ![1, 2, 4].contains(&p.elementSize) {
        return Err(CUerror::INVALID_VALUE);
    }
    let m = Set2D {
        dst: p.dst.0 as u64,
        pitch: if p.height > 1 { p.pitch } else { p.width * p.elementSize as usize },
        value: p.value,
        size: p.elementSize as usize,
        width: p.width,
        height: p.height,
    };
    m.validate()?;
    Ok(m)
}

pub(crate) fn validate_copy(c: &Copy3D) -> Result<(), CUerror> {
    c.validate()
}

pub(crate) unsafe fn alloc_v2(dptr: &mut CUdeviceptr, size: usize) -> CUresult {
    graph::unsafe_during_capture()?;
    alloc_device(dptr, size, false)
}

/// cuMemFree: the base of a device (or managed) allocation; any other pointer: CUDA_ERROR_INVALID_VALUE. Freeing
/// waits for the device to finish its work.
pub(crate) unsafe fn free_v2(dptr: CUdeviceptr) -> CUresult {
    context::current()?;
    graph::unsafe_during_capture()?;
    let dptr = dptr.0 as u64;
    if dptr == 0 {
        return Ok(());
    }
    if !matches!(lookup(dptr), Some((b, a)) if b == dptr && matches!(a.kind, Kind::Device | Kind::Managed)) {
        return Err(CUerror::INVALID_VALUE);
    }
    stream::wait_all_idle();
    free_now(dptr)
}

/// cuMemGetInfo: free and total device memory (free decreases with the allocations made)
pub(crate) unsafe fn get_info_v2(free: &mut usize, total: &mut usize) -> CUresult {
    let g = ensure_current()?;
    let t = g.device.total_memory;
    *free = t.saturating_sub(device_used()) as usize;
    *total = t as usize;
    Ok(())
}

/// cuMemGetAddressRange: base and size of the allocation containing dptr (either output may be NULL);
/// CUDA_ERROR_NOT_FOUND for an address no allocation contains
pub(crate) unsafe fn get_address_range_v2(
    base: Option<&mut CUdeviceptr>,
    size: Option<&mut usize>,
    dptr: CUdeviceptr,
) -> CUresult {
    ensure_current()?;
    let dptr = dptr.0 as u64;
    let r = lookup(dptr).map(|(b, a)| (b, a.size)).or_else(|| backend::range(dptr));
    match r {
        Some((b, len)) => {
            if let Some(base) = base {
                *base = devptr(b);
            }
            if let Some(size) = size {
                *size = len as usize;
            }
            Ok(())
        }
        None => Err(CUerror::NOT_FOUND),
    }
}

/// cuMemAllocPitch: rows of WidthInBytes padded to a pitch (a multiple of 512 bytes); ElementSizeBytes must be
/// 4, 8 or 16 (CUDA_ERROR_INVALID_VALUE otherwise), as must a non-zero width and height
pub(crate) unsafe fn alloc_pitch_v2(
    dptr: &mut CUdeviceptr,
    pitch: &mut usize,
    width: usize,
    height: usize,
    element_size: c_uint,
) -> CUresult {
    context::current()?;
    if width == 0 || height == 0 || ![4, 8, 16].contains(&element_size) {
        return Err(CUerror::INVALID_VALUE);
    }
    let p = width.div_ceil(PITCH_ALIGN) * PITCH_ALIGN;
    let Some(total) = p.checked_mul(height) else { return Err(CUerror::OUT_OF_MEMORY) };
    alloc_device(dptr, total, false)?;
    *pitch = p;
    Ok(())
}

pub(crate) unsafe fn alloc_host_v2(pp: *mut *mut c_void, size: usize) -> CUresult {
    alloc_pinned(pp, size, 0)
}

/// cuMemHostAlloc: flags PORTABLE, DEVICEMAP, WRITECOMBINED; others CUDA_ERROR_INVALID_VALUE
pub(crate) unsafe fn host_alloc(pp: *mut *mut c_void, size: usize, flags: c_uint) -> CUresult {
    alloc_pinned(pp, size, flags)
}

/// cuMemFreeHost: memory from cuMemAllocHost / cuMemHostAlloc only (CUDA_ERROR_INVALID_VALUE otherwise)
pub(crate) unsafe fn free_host(p: *mut c_void) -> CUresult {
    global()?;
    let b = p as u64;
    let a = {
        let mut m = allocs();
        match m.get(&b) {
            Some(a) if a.kind == Kind::Pinned => m.remove(&b).unwrap(),
            _ => {
                drop(m);
                // pinned memory of a destroyed context
                let mut l = LEAKED_PINNED.lock().unwrap();
                return match l.iter().position(|&x| x == b) {
                    Some(i) => {
                        l.remove(i);
                        Ok(())
                    }
                    None => Err(CUerror::INVALID_VALUE),
                };
            }
        }
    };
    stream::wait_all_idle();
    release(b, &a);
    Ok(())
}

/// cuMemHostGetDevicePointer: the device address of pinned / registered / managed memory (the same address, UVA;
/// a pointer inside the range maps to the same offset). Flags must be 0; other memory: CUDA_ERROR_INVALID_VALUE.
pub(crate) unsafe fn host_get_device_pointer_v2(
    dptr: &mut CUdeviceptr,
    p: *mut c_void,
    flags: c_uint,
) -> CUresult {
    context::current()?;
    if flags != 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    match lookup(p as u64) {
        Some((_, a)) if a.kind != Kind::Device && a.dev == 0 => {
            Err(report("this pinned memory could not be mapped for the device".into(), CUerror::NOT_SUPPORTED))
        }
        Some((b, a)) if a.kind != Kind::Device => {
            *dptr = devptr(a.dev + (p as u64 - b));
            Ok(())
        }
        _ => Err(CUerror::INVALID_VALUE),
    }
}

/// cuMemHostGetFlags: the flags pinned memory was allocated with
pub(crate) unsafe fn host_get_flags(flags: &mut c_uint, p: *mut c_void) -> CUresult {
    context::current()?;
    match lookup(p as u64) {
        Some((_, a)) if matches!(a.kind, Kind::Pinned | Kind::Registered) => {
            *flags = a.flags;
            Ok(())
        }
        _ => Err(CUerror::INVALID_VALUE),
    }
}

/// cuMemHostRegister: page-locks (and maps for the device, at the same address) an existing host range.
/// CUDA_ERROR_INVALID_VALUE for NULL / size 0 / unknown flags, CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED if any
/// part of the range already is, CUDA_ERROR_NOT_SUPPORTED where the device cannot map host memory (Metal backend).
pub(crate) unsafe fn host_register_v2(p: *mut c_void, size: usize, flags: c_uint) -> CUresult {
    let c = context::current()?;
    if p.is_null() || size == 0 || flags & !HOSTREGISTER_FLAGS != 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    let b = p as u64;
    {
        let m = allocs();
        let before = m.range(..=b).next_back().is_some_and(|(k, a)| b < k + a.size);
        if before || m.range(b..b + size as u64).next().is_some() {
            return Err(CUerror::HOST_MEMORY_ALREADY_REGISTERED);
        }
    }
    let dev = match backend::register_host(p as *mut u8, size as u64) {
        Ok(d) => d,
        Err(e) => {
            let code = if backend::use_agx() { CUerror::HOST_MEMORY_ALREADY_REGISTERED } else { CUerror::NOT_SUPPORTED };
            return Err(report(e, code));
        }
    };
    insert(b, size as u64, Kind::Registered, flags, c.key(), 0, false);
    set_dev(b, dev);
    Ok(())
}

pub(crate) unsafe fn host_register(p: *mut c_void, size: usize, flags: c_uint) -> CUresult {
    host_register_v2(p, size, flags)
}

/// cuMemHostUnregister: the base address of a registered range; otherwise CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED
pub(crate) unsafe fn host_unregister(p: *mut c_void) -> CUresult {
    context::current()?;
    if p.is_null() {
        return Err(CUerror::INVALID_VALUE);
    }
    let b = p as u64;
    let a = {
        let mut m = allocs();
        match m.get(&b) {
            Some(a) if a.kind == Kind::Registered => m.remove(&b).unwrap(),
            _ => return Err(CUerror::HOST_MEMORY_NOT_REGISTERED),
        }
    };
    stream::wait_all_idle();
    release(b, &a);
    Ok(())
}

/// cuMemAllocManaged: memory the host and the device access at the same address. Flags must be
/// CU_MEM_ATTACH_GLOBAL (1) or CU_MEM_ATTACH_HOST (2), the size non-zero (CUDA_ERROR_INVALID_VALUE otherwise);
/// CUDA_ERROR_NOT_SUPPORTED on the Metal backend (CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY 0).
pub(crate) unsafe fn alloc_managed(dptr: &mut CUdeviceptr, size: usize, flags: c_uint) -> CUresult {
    let c = context::current()?;
    if size == 0 || (flags != 1 && flags != 2) {
        return Err(CUerror::INVALID_VALUE);
    }
    if !backend::use_agx() {
        return Err(report("managed memory needs ZLUDA_METAL_BACKEND=agx".into(), CUerror::NOT_SUPPORTED));
    }
    let total = global().map(|g| g.device.total_memory).unwrap_or(0);
    if device_used() + size as u64 > total {
        return Err(CUerror::OUT_OF_MEMORY);
    }
    let Some((p, layout)) = alloc_host(size) else { return Err(CUerror::OUT_OF_MEMORY) };
    if let Err(e) = backend::register_host(p, size as u64) {
        std::alloc::dealloc(p, std::alloc::Layout::from_size_align(layout, 4096).unwrap());
        return Err(report(e, CUerror::OUT_OF_MEMORY));
    }
    insert(p as u64, size as u64, Kind::Managed, flags, c.key(), layout, false);
    *dptr = devptr(p as u64);
    Ok(())
}

/// cuMemPrefetchAsync: a managed range (CUDA_ERROR_INVALID_VALUE otherwise) to the device or the host
/// (CU_DEVICE_CPU = -1); the memory is already where both see it
pub(crate) unsafe fn prefetch_async(p: CUdeviceptr, n: usize, dst: CUdevice, s: CUstream) -> CUresult {
    context::current()?;
    if dst != 0 && dst != -1 {
        return Err(CUerror::INVALID_DEVICE);
    }
    if !managed_range(p.0 as u64, n) {
        return Err(CUerror::INVALID_VALUE);
    }
    stream::submit_to(s.0.cast(), Op::Empty)
}

pub(crate) unsafe fn prefetch_async_v2(
    p: CUdeviceptr,
    n: usize,
    loc: CUmemLocation,
    flags: c_uint,
    s: CUstream,
) -> CUresult {
    context::current()?;
    if flags != 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    // CU_MEM_LOCATION_TYPE_DEVICE 1, HOST 2, HOST_NUMA 3, HOST_NUMA_CURRENT 4
    match loc.type_.0 {
        1 => prefetch_async(p, n, loc.id, s),
        2..=4 => prefetch_async(p, n, -1, s),
        _ => Err(CUerror::INVALID_VALUE),
    }
}

/// cuMemAdvise: CU_MEM_ADVISE_SET/UNSET_READ_MOSTLY, PREFERRED_LOCATION, ACCESSED_BY (1 ..= 6) on a managed range:
/// hints
pub(crate) unsafe fn advise(p: CUdeviceptr, n: usize, advice: CUmem_advise, dev: CUdevice) -> CUresult {
    context::current()?;
    if !(1..=6).contains(&advice.0) || !managed_range(p.0 as u64, n) {
        return Err(CUerror::INVALID_VALUE);
    }
    if dev != 0 && dev != -1 && advice.0 != 1 && advice.0 != 2 {
        return Err(CUerror::INVALID_DEVICE);
    }
    Ok(())
}

pub(crate) unsafe fn advise_v2(
    p: CUdeviceptr,
    n: usize,
    advice: CUmem_advise,
    loc: CUmemLocation,
) -> CUresult {
    advise(p, n, advice, if loc.type_ == CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE { loc.id } else { -1 })
}

/// cuMemPoolGetAttribute: the reuse flags (int), the release threshold and the memory counters (cuuint64_t)
pub(crate) unsafe fn pool_get_attribute(
    pool: CUmemoryPool,
    attr: CUmemPool_attribute,
    value: *mut c_void,
) -> CUresult {
    global()?;
    let p = check_pool(pool.cast())?;
    if value.is_null() {
        return Err(CUerror::INVALID_VALUE);
    }
    let mut a = p.attrs.lock().unwrap();
    let used = pool_used();
    a[5] = used;
    a[7] = used;
    a[6] = a[6].max(used);
    a[8] = a[8].max(used);
    match attr.0 {
        1..=3 => *(value as *mut c_int) = a[attr.0 as usize] as c_int,
        4..=8 => *(value as *mut u64) = a[attr.0 as usize],
        _ => return Err(CUerror::INVALID_VALUE),
    }
    Ok(())
}

/// cuMemPoolSetAttribute: the reuse flags and the release threshold; the high watermarks only reset to 0
pub(crate) unsafe fn pool_set_attribute(
    pool: CUmemoryPool,
    attr: CUmemPool_attribute,
    value: *mut c_void,
) -> CUresult {
    global()?;
    let p = check_pool(pool.cast())?;
    if value.is_null() {
        return Err(CUerror::INVALID_VALUE);
    }
    let mut a = p.attrs.lock().unwrap();
    match attr.0 {
        1..=3 => a[attr.0 as usize] = (*(value as *const c_int) != 0) as u64,
        4 => a[4] = *(value as *const u64),
        6 | 8 => {
            if *(value as *const u64) != 0 {
                return Err(CUerror::INVALID_VALUE);
            }
            a[attr.0 as usize] = 0;
        }
        _ => return Err(CUerror::INVALID_VALUE),
    }
    Ok(())
}

pub(crate) unsafe fn pool_trim_to(pool: CUmemoryPool, _keep: usize) -> CUresult {
    global()?;
    check_pool(pool.cast())?;
    Ok(())
}

/// cuMemAllocAsync: allocated at once (in stream order trivially), usable by the stream's later work
pub(crate) unsafe fn alloc_async(dptr: &mut CUdeviceptr, size: usize, s: CUstream) -> CUresult {
    context::current()?;
    stream::resolve(s.0.cast())?;
    alloc_device(dptr, size, true)
}

pub(crate) unsafe fn alloc_from_pool_async(
    dptr: &mut CUdeviceptr,
    size: usize,
    pool: CUmemoryPool,
    s: CUstream,
) -> CUresult {
    global()?;
    check_pool(pool.cast())?;
    alloc_async(dptr, size, s)
}

/// cuMemFreeAsync: freed when the stream's earlier work is done
pub(crate) unsafe fn free_async(dptr: CUdeviceptr, s: CUstream) -> CUresult {
    context::current()?;
    let dptr = dptr.0 as u64;
    if !matches!(lookup(dptr), Some((b, a)) if b == dptr && a.kind == Kind::Device) {
        return Err(CUerror::INVALID_VALUE);
    }
    stream::submit_to(s.0.cast(), Op::Free(dptr))
}

pub(crate) unsafe fn copy_hto_d_v2(dst: CUdeviceptr, src: *const c_void, n: usize) -> CUresult {
    submit_copy(Copy3D::linear(end(dst.0 as u64, DEV), end(src as u64, HOST), n), None)
}

pub(crate) unsafe fn copy_dto_h_v2(dst: *mut c_void, src: CUdeviceptr, n: usize) -> CUresult {
    submit_copy(Copy3D::linear(end(dst as u64, HOST), end(src.0 as u64, DEV), n), None)
}

pub(crate) unsafe fn copy_dto_d_v2(dst: CUdeviceptr, src: CUdeviceptr, n: usize) -> CUresult {
    submit_copy(Copy3D::linear(end(dst.0 as u64, DEV), end(src.0 as u64, DEV), n), None)
}

/// cuMemcpy: unified addressing, either side may be host or device memory
pub(crate) unsafe fn copy(dst: CUdeviceptr, src: CUdeviceptr, n: usize) -> CUresult {
    submit_copy(Copy3D::linear(unified(dst.0 as u64), unified(src.0 as u64), n), None)
}

pub(crate) unsafe fn copy_hto_d_async_v2(
    dst: CUdeviceptr,
    src: *const c_void,
    n: usize,
    s: CUstream,
) -> CUresult {
    submit_copy(Copy3D::linear(end(dst.0 as u64, DEV), end(src as u64, HOST), n), Some(s.0.cast()))
}

pub(crate) unsafe fn copy_dto_h_async_v2(
    dst: *mut c_void,
    src: CUdeviceptr,
    n: usize,
    s: CUstream,
) -> CUresult {
    submit_copy(Copy3D::linear(end(dst as u64, HOST), end(src.0 as u64, DEV), n), Some(s.0.cast()))
}

pub(crate) unsafe fn copy_dto_d_async_v2(
    dst: CUdeviceptr,
    src: CUdeviceptr,
    n: usize,
    s: CUstream,
) -> CUresult {
    submit_copy(Copy3D::linear(end(dst.0 as u64, DEV), end(src.0 as u64, DEV), n), Some(s.0.cast()))
}

pub(crate) unsafe fn copy_async(dst: CUdeviceptr, src: CUdeviceptr, n: usize, s: CUstream) -> CUresult {
    submit_copy(Copy3D::linear(unified(dst.0 as u64), unified(src.0 as u64), n), Some(s.0.cast()))
}

/// cuMemcpyPeer: one device, so a copy between its contexts' memory
pub(crate) unsafe fn copy_peer(
    dst: CUdeviceptr,
    _dst_ctx: CUcontext,
    src: CUdeviceptr,
    _src_ctx: CUcontext,
    n: usize,
) -> CUresult {
    submit_copy(Copy3D::linear(end(dst.0 as u64, DEV), end(src.0 as u64, DEV), n), None)
}

pub(crate) unsafe fn copy_peer_async(
    dst: CUdeviceptr,
    _dst_ctx: CUcontext,
    src: CUdeviceptr,
    _src_ctx: CUcontext,
    n: usize,
    s: CUstream,
) -> CUresult {
    submit_copy(Copy3D::linear(end(dst.0 as u64, DEV), end(src.0 as u64, DEV), n), Some(s.0.cast()))
}

/// cuMemcpy2D: CUDA_ERROR_INVALID_VALUE for a NULL description, a pitch below WidthInBytes, or a range outside
/// the memory
pub(crate) unsafe fn copy_2d_v2(p: &CUDA_MEMCPY2D) -> CUresult {
    context::current()?;
    submit_copy(copy2d_from(&*p)?, None)
}

pub(crate) unsafe fn copy_2d_unaligned_v2(p: &CUDA_MEMCPY2D) -> CUresult {
    copy_2d_v2(p)
}

pub(crate) unsafe fn copy_2d_async_v2(p: &CUDA_MEMCPY2D, s: CUstream) -> CUresult {
    context::current()?;
    submit_copy(copy2d_from(&*p)?, Some(s.0.cast()))
}

pub(crate) unsafe fn copy_3d_v2(p: &CUDA_MEMCPY3D) -> CUresult {
    context::current()?;
    submit_copy(copy3d_from(&*p)?, None)
}

pub(crate) unsafe fn copy_3d_async_v2(p: &CUDA_MEMCPY3D, s: CUstream) -> CUresult {
    context::current()?;
    submit_copy(copy3d_from(&*p)?, Some(s.0.cast()))
}

pub(crate) unsafe fn set_d8_v2(dst: CUdeviceptr, v: u8, n: usize) -> CUresult {
    set(set1(dst.0 as u64, v as u32, 1, n), None)
}

pub(crate) unsafe fn set_d16_v2(dst: CUdeviceptr, v: u16, n: usize) -> CUresult {
    set(set1(dst.0 as u64, v as u32, 2, n), None)
}

pub(crate) unsafe fn set_d32_v2(dst: CUdeviceptr, v: c_uint, n: usize) -> CUresult {
    set(set1(dst.0 as u64, v, 4, n), None)
}

pub(crate) unsafe fn set_d8_async(dst: CUdeviceptr, v: u8, n: usize, s: CUstream) -> CUresult {
    set(set1(dst.0 as u64, v as u32, 1, n), Some(s.0.cast()))
}

pub(crate) unsafe fn set_d16_async(dst: CUdeviceptr, v: u16, n: usize, s: CUstream) -> CUresult {
    set(set1(dst.0 as u64, v as u32, 2, n), Some(s.0.cast()))
}

pub(crate) unsafe fn set_d32_async(dst: CUdeviceptr, v: c_uint, n: usize, s: CUstream) -> CUresult {
    set(set1(dst.0 as u64, v, 4, n), Some(s.0.cast()))
}

pub(crate) unsafe fn set_d2d8_v2(dst: CUdeviceptr, pitch: usize, v: u8, w: usize, h: usize) -> CUresult {
    set(set2(dst.0 as u64, pitch, v as u32, 1, w, h), None)
}

pub(crate) unsafe fn set_d2d16_v2(dst: CUdeviceptr, pitch: usize, v: u16, w: usize, h: usize) -> CUresult {
    set(set2(dst.0 as u64, pitch, v as u32, 2, w, h), None)
}

pub(crate) unsafe fn set_d2d32_v2(dst: CUdeviceptr, pitch: usize, v: c_uint, w: usize, h: usize) -> CUresult {
    set(set2(dst.0 as u64, pitch, v, 4, w, h), None)
}

pub(crate) unsafe fn set_d2d8_async(
    dst: CUdeviceptr,
    pitch: usize,
    v: u8,
    w: usize,
    h: usize,
    s: CUstream,
) -> CUresult {
    set(set2(dst.0 as u64, pitch, v as u32, 1, w, h), Some(s.0.cast()))
}

pub(crate) unsafe fn set_d2d16_async(
    dst: CUdeviceptr,
    pitch: usize,
    v: u16,
    w: usize,
    h: usize,
    s: CUstream,
) -> CUresult {
    set(set2(dst.0 as u64, pitch, v as u32, 2, w, h), Some(s.0.cast()))
}

pub(crate) unsafe fn set_d2d32_async(
    dst: CUdeviceptr,
    pitch: usize,
    v: c_uint,
    w: usize,
    h: usize,
    s: CUstream,
) -> CUresult {
    set(set2(dst.0 as u64, pitch, v, 4, w, h), Some(s.0.cast()))
}

pub(crate) unsafe fn copy_hto_a_v2(a: CUarray, off: usize, src: *const c_void, n: usize) -> CUresult {
    copy_array_linear(a, off, End { addr: src as u64, device: false }, n, true, None)
}

pub(crate) unsafe fn copy_ato_h_v2(dst: *mut c_void, a: CUarray, off: usize, n: usize) -> CUresult {
    copy_array_linear(a, off, End { addr: dst as u64, device: false }, n, false, None)
}

pub(crate) unsafe fn copy_hto_a_async_v2(
    a: CUarray,
    off: usize,
    src: *const c_void,
    n: usize,
    s: CUstream,
) -> CUresult {
    copy_array_linear(a, off, End { addr: src as u64, device: false }, n, true, Some(s.0.cast()))
}

pub(crate) unsafe fn copy_ato_h_async_v2(
    dst: *mut c_void,
    a: CUarray,
    off: usize,
    n: usize,
    s: CUstream,
) -> CUresult {
    copy_array_linear(a, off, End { addr: dst as u64, device: false }, n, false, Some(s.0.cast()))
}

pub(crate) unsafe fn copy_dto_a_v2(a: CUarray, off: usize, src: CUdeviceptr, n: usize) -> CUresult {
    copy_array_linear(a, off, memory::unified(src.0 as u64), n, true, None)
}

pub(crate) unsafe fn copy_ato_d_v2(dst: CUdeviceptr, a: CUarray, off: usize, n: usize) -> CUresult {
    copy_array_linear(a, off, memory::unified(dst.0 as u64), n, false, None)
}

pub(crate) unsafe fn copy_ato_a_v2(
    dst: CUarray,
    doff: usize,
    src: CUarray,
    soff: usize,
    n: usize,
) -> CUresult {
    let (se, _, _) = array_end(src, soff, 0, 0)?;
    copy_array_linear(dst, doff, se, n, true, None)
}
