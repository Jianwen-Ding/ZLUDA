//! Contexts (CUDA Driver API reference, "Context Management" and "Primary Context Management"):
//! a per-thread stack of current contexts, primary context reference counting, limits and configuration.
//! A context owns the allocations, modules, streams and events made in it; destroying it (or releasing / resetting
//! the primary context) frees them.
use super::*;
use std::cell::RefCell;

/// cuCtxGetApiVersion of every context
const API_VERSION: c_uint = 3020;

pub struct Context {
    pub(crate) sticky: AtomicU32,
    pub(crate) primary: bool,
    pub(crate) id: u64,
    pub(crate) flags: AtomicU32,
    pub(crate) state: Mutex<CtxState>,
    /// the legacy default stream (NULL, CU_STREAM_LEGACY, CU_STREAM_PER_THREAD)
    pub(crate) null_stream: OnceLock<Arc<Stream>>,
}

pub(crate) struct CtxState {
    /// cuCtxDestroy'd (never for the primary context)
    pub destroyed: bool,
    /// primary context: cuDevicePrimaryCtxRetain count, and whether it is initialized (retained and used since
    /// its last reset)
    pub refs: u32,
    pub active: bool,
    pub cache_config: u32,
    pub shmem_config: u32,
}

impl Context {
    pub(crate) fn new(primary: bool, flags: u32) -> Context {
        static IDS: AtomicU64 = AtomicU64::new(1);
        Context {
            sticky: AtomicU32::new(0),
            primary,
            id: IDS.fetch_add(1, Ordering::Relaxed),
            flags: AtomicU32::new(flags),
            state: Mutex::new(CtxState {
                destroyed: false,
                refs: 0,
                active: false,
                cache_config: 0,
                shmem_config: 0,
            }),
            null_stream: OnceLock::new(),
        }
    }
    pub(crate) fn key(&self) -> usize {
        self as *const Context as usize
    }
}

/// Context structures are never freed (a destroyed context's handle stays recognizable: other threads that still
/// have it current get CUDA_ERROR_CONTEXT_IS_DESTROYED); `LIVE` holds the usable ones
static LIVE: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

pub(crate) fn register(c: *const Context) {
    LIVE.lock().unwrap().get_or_insert_with(HashSet::new).insert(c as usize);
}

fn live(c: *mut Context) -> Option<&'static Context> {
    let ok = !c.is_null() && LIVE.lock().unwrap().as_ref().is_some_and(|s| s.contains(&(c as usize)));
    ok.then(|| unsafe { &*c })
}

thread_local! {
    static STACK: RefCell<Vec<*mut Context>> = const { RefCell::new(Vec::new()) };
}

/// The top of this thread's context stack, whatever its state
pub(crate) fn top() -> Option<&'static Context> {
    STACK.with(|s| s.borrow().last().map(|&c| unsafe { &*c }))
}

/// A stream worker thread runs its jobs with the stream's context current
pub(crate) fn set_thread_context(c: *const Context) {
    STACK.with(|s| *s.borrow_mut() = vec![c as *mut Context]);
}

/// The current context, usable: CUDA_ERROR_INVALID_CONTEXT without one, CUDA_ERROR_CONTEXT_IS_DESTROYED for a
/// destroyed context or a primary context that is not retained ("a primary context which has not yet been
/// initialized"), the context's sticky error after a kernel fault
pub(crate) fn current() -> Result<&'static Context, CUerror> {
    current_unchecked().and_then(|c| code_result(c.sticky.load(Ordering::Acquire)).map(|()| c))
}

/// The current context, without its sticky error
pub(crate) fn current_unchecked() -> Result<&'static Context, CUerror> {
    global()?;
    let c = top().ok_or(CUerror::INVALID_CONTEXT)?;
    let mut st = c.state.lock().unwrap();
    if st.destroyed || (c.primary && st.refs == 0) {
        return Err(CUerror::CONTEXT_IS_DESTROYED);
    }
    // a retained primary context that was reset is initialized again by its next use
    st.active = true;
    Ok(c)
}

/// CU_CTX_SCHED_* (one of AUTO 0, SPIN 1, YIELD 2, BLOCKING_SYNC 4), MAP_HOST 8, LMEM_RESIZE_TO_MAX 0x10,
/// COREDUMP_ENABLE 0x20, USER_COREDUMP_ENABLE 0x40, SYNC_MEMOPS 0x80
pub(crate) fn valid_flags(flags: c_uint) -> bool {
    flags & !0xFF == 0 && matches!(flags & 7, 0 | 1 | 2 | 4)
}

/// Free everything a context owns: wait for its streams, then its streams, events, modules and allocations
pub(crate) unsafe fn teardown(c: &Context) {
    stream::destroy_context_streams(c);
    // printf output, the device heap and FIFO, the limits (src/device_rt.rs)
    crate::device_rt::context_destroyed(c.key());
    for m in modules_of(c.key()) {
        unload_module(m);
    }
    memory::free_context(c.key());
    c.sticky.store(0, Ordering::Release);
}

// ---------------------------------------------------------------------------
// Primary context
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Context creation and the context stack
// ---------------------------------------------------------------------------
/// The context `ctx` names, or the current one for NULL
fn ctx_or_current(ctx: *mut Context) -> Result<&'static Context, CUerror> {
    global()?;
    if ctx.is_null() {
        current_unchecked()
    } else {
        live(ctx).ok_or(CUerror::INVALID_CONTEXT)
    }
}

// cuCtxGetLimit / cuCtxSetLimit: src/device_rt.rs (the limits are the device runtime's)

// ---------------------------------------------------------------------------
// Peer access: one device, so no peer is ever accessible
// ---------------------------------------------------------------------------

/// cuCtxCreate: a new context, pushed onto the calling thread's stack. CUDA_ERROR_INVALID_VALUE for a NULL output
/// or invalid flags, CUDA_ERROR_INVALID_DEVICE for an invalid device.
pub(crate) unsafe fn create_v2(ctx: &mut CUcontext, flags: c_uint, dev: CUdevice) -> CUresult {
    check_device(dev)?;
    if !valid_flags(flags) {
        return Err(CUerror::INVALID_VALUE);
    }
    let c = Box::into_raw(Box::new(Context::new(false, flags)));
    register(c);
    STACK.with(|s| s.borrow_mut().push(c));
    *ctx = CUcontext(c.cast());
    Ok(())
}

/// cuCtxCreate_v3 (CUDA 11.4): execution affinity (SM count partitions) is not supported:
/// CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY when given
pub(crate) unsafe fn create_v3(
    ctx: &mut CUcontext,
    params: *mut CUexecAffinityParam,
    num_params: c_int,
    flags: c_uint,
    dev: CUdevice,
) -> CUresult {
    check_device(dev)?;
    if num_params < 0 || (num_params > 0 && params.is_null()) {
        return Err(CUerror::INVALID_VALUE);
    }
    if num_params > 0 {
        return Err(CUerror::UNSUPPORTED_EXEC_AFFINITY);
    }
    create_v2(ctx, flags, dev)
}

pub(crate) unsafe fn create_v4(
    ctx: &mut CUcontext,
    params: Option<&mut CUctxCreateParams>,
    flags: c_uint,
    dev: CUdevice,
) -> CUresult {
    check_device(dev)?;
    if let Some(p) = params {
        if !p.cigParams.is_null() {
            return Err(CUerror::NOT_SUPPORTED);
        }
        return create_v3(ctx, p.execAffinityParams, p.numExecAffinityParams, flags, dev);
    }
    create_v2(ctx, flags, dev)
}

/// cuCtxDestroy: frees the context's resources; "If ctx is current to the calling thread then ctx will also be
/// popped from the current thread's context stack"; other threads that have it current get
/// CUDA_ERROR_CONTEXT_IS_DESTROYED. An invalid (or already destroyed) context: CUDA_ERROR_INVALID_CONTEXT. A
/// primary context is released with cuDevicePrimaryCtxRelease, not destroyed: CUDA_ERROR_INVALID_CONTEXT.
pub(crate) unsafe fn destroy_v2(ctx: CUcontext) -> CUresult {
    global()?;
    let Some(c) = live(ctx.0.cast()) else { return Err(CUerror::INVALID_CONTEXT) };
    if c.primary {
        return Err(CUerror::INVALID_CONTEXT);
    }
    LIVE.lock().unwrap().as_mut().unwrap().remove(&(ctx.0 as usize));
    STACK.with(|s| {
        let mut s = s.borrow_mut();
        if s.last() == Some(&ctx.0.cast()) {
            s.pop();
        }
    });
    teardown(c);
    c.state.lock().unwrap().destroyed = true;
    Ok(())
}

/// cuCtxPushCurrent: pushes a valid context (CUDA_ERROR_INVALID_CONTEXT otherwise)
pub(crate) unsafe fn push_current_v2(ctx: CUcontext) -> CUresult {
    global()?;
    if live(ctx.0.cast()).is_none() {
        return Err(CUerror::INVALID_CONTEXT);
    }
    STACK.with(|s| s.borrow_mut().push(ctx.0.cast()));
    Ok(())
}

/// cuCtxPopCurrent: pops the current context and returns it (pctx may be NULL); an empty stack:
/// CUDA_ERROR_INVALID_CONTEXT
pub(crate) unsafe fn pop_current_v2(pctx: Option<&mut CUcontext>) -> CUresult {
    global()?;
    match STACK.with(|s| s.borrow_mut().pop()) {
        Some(c) => {
            if let Some(p) = pctx {
                *p = CUcontext(c.cast());
            }
            Ok(())
        }
        None => Err(CUerror::INVALID_CONTEXT),
    }
}

/// cuCtxSetCurrent: replaces the top of the stack (pushes onto an empty one); NULL pops the top ("or a no-op if
/// the calling CPU thread's CUDA context stack is empty")
pub(crate) unsafe fn set_current(ctx: CUcontext) -> CUresult {
    global()?;
    if ctx.0.is_null() {
        STACK.with(|s| s.borrow_mut().pop());
        return Ok(());
    }
    if live(ctx.0.cast()).is_none() {
        return Err(CUerror::INVALID_CONTEXT);
    }
    STACK.with(|s| {
        let mut s = s.borrow_mut();
        s.pop();
        s.push(ctx.0.cast());
    });
    Ok(())
}

/// cuCtxGetCurrent: the top of the stack, NULL when there is none
pub(crate) unsafe fn get_current(ctx: &mut CUcontext) -> CUresult {
    global()?;
    *ctx = CUcontext((STACK.with(|s| s.borrow().last().copied().unwrap_or(ptr::null_mut()))).cast());
    Ok(())
}

pub(crate) unsafe fn get_device(dev: &mut CUdevice) -> CUresult {
    current()?;
    *dev = 0;
    Ok(())
}

/// cuCtxGetApiVersion: 3020 for every context (NULL: the current one)
pub(crate) unsafe fn get_api_version(ctx: CUcontext, version: &mut c_uint) -> CUresult {
    ctx_or_current(ctx.0.cast())?;
    *version = API_VERSION;
    Ok(())
}

/// cuCtxGetId (CUDA 12.0): a unique id of the context (NULL: the current one)
pub(crate) unsafe fn get_id(ctx: CUcontext, id: &mut u64) -> CUresult {
    let c = ctx_or_current(ctx.0.cast())?;
    *id = c.id;
    Ok(())
}

pub(crate) unsafe fn get_flags(flags: &mut c_uint) -> CUresult {
    let c = current_unchecked()?;
    *flags = c.flags.load(Ordering::Relaxed);
    Ok(())
}

/// cuCtxSetFlags (CUDA 12.1)
pub(crate) unsafe fn set_flags(flags: c_uint) -> CUresult {
    let c = current_unchecked()?;
    if !valid_flags(flags) {
        return Err(CUerror::INVALID_VALUE);
    }
    c.flags.store(flags, Ordering::Relaxed);
    Ok(())
}

/// cuCtxSynchronize: waits for all work of the current context; returns its sticky error after a kernel fault
pub(crate) unsafe fn synchronize() -> CUresult {
    let c = current()?;
    stream::synchronize_context(c)
}

/// cuCtxGetCacheConfig / cuCtxSetCacheConfig: CU_FUNC_CACHE_PREFER_NONE / SHARED / L1 / EQUAL (a hint)
pub(crate) unsafe fn get_cache_config(config: &mut CUfunc_cache) -> CUresult {
    let c = current()?;
    *config = CUfunc_cache(c.state.lock().unwrap().cache_config);
    Ok(())
}

pub(crate) unsafe fn set_cache_config(config: CUfunc_cache) -> CUresult {
    let c = current()?;
    if !(0..=3).contains(&config.0) {
        return Err(CUerror::INVALID_VALUE);
    }
    c.state.lock().unwrap().cache_config = config.0 as u32;
    Ok(())
}

/// cuCtxGetSharedMemConfig / cuCtxSetSharedMemConfig (deprecated): bank size DEFAULT / FOUR / EIGHT_BYTE
pub(crate) unsafe fn get_shared_memory_config(config: &mut CUsharedconfig) -> CUresult {
    let c = current()?;
    *config = CUsharedconfig(c.state.lock().unwrap().shmem_config);
    Ok(())
}

pub(crate) unsafe fn set_shared_memory_config(config: CUsharedconfig) -> CUresult {
    let c = current()?;
    if !(0..=2).contains(&config.0) {
        return Err(CUerror::INVALID_VALUE);
    }
    c.state.lock().unwrap().shmem_config = config.0 as u32;
    Ok(())
}

/// cuCtxGetStreamPriorityRange: least 0, greatest -5 (lower numbers are higher priorities); either pointer may
/// be NULL
pub(crate) unsafe fn get_stream_priority_range(least: *mut c_int, greatest: *mut c_int) -> CUresult {
    current()?;
    if !least.is_null() {
        *least = stream::PRIORITY_LEAST;
    }
    if !greatest.is_null() {
        *greatest = stream::PRIORITY_GREATEST;
    }
    Ok(())
}

pub(crate) unsafe fn reset_persisting_l2_cache() -> CUresult {
    current()?;
    Ok(())
}

/// cuCtxGetExecAffinity: execution affinity is not supported
pub(crate) unsafe fn get_exec_affinity(
    _affinity: &mut CUexecAffinityParam,
    _type: CUexecAffinityType,
) -> CUresult {
    current()?;
    Err(CUerror::UNSUPPORTED_EXEC_AFFINITY)
}

/// cuCtxEnablePeerAccess: CUDA_ERROR_INVALID_VALUE for flags != 0, CUDA_ERROR_INVALID_CONTEXT for an invalid peer,
/// and CUDA_ERROR_INVALID_DEVICE since cuDeviceCanAccessPeer reports that the device cannot access the peer's
/// (it is the same device: its memory is already accessible)
pub(crate) unsafe fn enable_peer_access(peer: CUcontext, flags: c_uint) -> CUresult {
    current()?;
    if flags != 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    if live(peer.0.cast()).is_none() {
        return Err(CUerror::INVALID_CONTEXT);
    }
    Err(CUerror::INVALID_DEVICE)
}

/// cuCtxDisablePeerAccess: "CUDA_ERROR_PEER_ACCESS_NOT_ENABLED if direct peer access has not yet been enabled"
pub(crate) unsafe fn disable_peer_access(peer: CUcontext) -> CUresult {
    current()?;
    if live(peer.0.cast()).is_none() {
        return Err(CUerror::INVALID_CONTEXT);
    }
    Err(CUerror::PEER_ACCESS_NOT_ENABLED)
}

pub(crate) unsafe fn set_limit(limit: CUlimit, value: usize) -> CUresult {
    check_current()?;
    crate::device_rt::set_limit(limit, value as u64)
}

pub(crate) unsafe fn get_limit(value: &mut usize, limit: CUlimit) -> CUresult {
    check_current()?;
    *value = crate::device_rt::get_limit(limit)? as usize;
    Ok(())
}
