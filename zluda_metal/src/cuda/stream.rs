//! Streams and events (CUDA Driver API reference, "Stream Management", "Event Management", and the stream
//! synchronization behavior notes).
//!
//! Each stream runs its work in order. Work submitted to an idle stream whose dependencies are complete runs at
//! once in the calling thread (kernels are simulated synchronously, so this is the common path); otherwise it is
//! queued for the stream's worker thread, which runs it after the stream's earlier work and its dependencies.
//! Host functions (cuLaunchHostFunc, cuStreamAddCallback) always run on the worker, never in the caller's thread.
//! The legacy default stream (NULL / CU_STREAM_LEGACY; CU_STREAM_PER_THREAD is treated as it) waits for all
//! blocking streams of its context, and blocking streams wait for it; CU_STREAM_NON_BLOCKING streams do not.
//! cuStreamQuery / cuEventQuery therefore return CUDA_ERROR_NOT_READY while work is queued behind a host function
//! or an event that has not completed.
//!
//! Event times: on the AGX backend an event records the simulated GPU clock (the AGX Performance Simulator's
//! predicted time of every kernel; kernels are timed once a timing event exists), so cuEventElapsedTime measures
//! simulated device time. `ZLUDA_EVENT_TIMING=wall` (and the Metal backend) use the host clock.
use super::memory::{Copy3D, Set2D};
use super::*;
use super::graph::{GRAPHS, MODE_GLOBAL, MODE_RELAXED, SESSIONS, capture_info, capture_status, invalidate};
use std::collections::VecDeque;
use std::sync::Condvar;
use std::time::Instant;

pub(crate) const PRIORITY_LEAST: c_int = 0;
pub(crate) const PRIORITY_GREATEST: c_int = -5;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_STREAM_LEGACY: usize = 1;
const CU_STREAM_PER_THREAD: usize = 2;

/// A host function of cuLaunchHostFunc / a graph host node
pub(crate) type HostFn = unsafe extern "system" fn(*mut c_void);
/// cuStreamAddCallback's callback: (stream, status, user data)

/// One unit of stream work (also a graph node's work)
#[derive(Clone)]
pub(crate) enum Op {
    Kernel(KernelLaunch),
    Copy(Copy3D),
    Set(Set2D),
    Host(HostFn, usize),
    Callback(unsafe extern "system" fn(CUstream, CUresult, *mut c_void), usize, usize),
    /// an event record: the event's generation
    Record(Arc<Event>, u64),
    /// wait for (stream, sequence number)
    Wait(Arc<Stream>, u64),
    Free(u64),
    Empty,
    /// graph nodes recording / waiting for an event (turned into Record / Wait when submitted)
    RecordNode(Arc<Event>),
    WaitNode(Arc<Event>),
}

impl Op {
    /// always run on the stream's worker: host functions, and waits (which would block the submitting thread)
    fn deferred(&self) -> bool {
        matches!(self, Op::Host(..) | Op::Callback(..) | Op::Wait(..))
    }
}

pub struct Stream {
    pub(crate) ctx: usize,
    pub(crate) flags: c_uint,
    pub(crate) priority: c_int,
    pub(crate) id: u64,
    pub(crate) legacy: bool,
    q: Mutex<Queue>,
    cv: Condvar,
    /// stream capture (`cuda/graph.rs`)
    pub(crate) capture: Mutex<Option<graph::StreamCapture>>,
}
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

struct Queue {
    jobs: VecDeque<Job>,
    submitted: u64,
    done: u64,
    worker: bool,
}

struct Job {
    seq: u64,
    deps: Vec<(Arc<Stream>, u64)>,
    op: Op,
}

static STREAMS: Handles<Stream> = Handles::new();

impl Stream {
    fn new(ctx: usize, flags: c_uint, priority: c_int, legacy: bool) -> Stream {
        static IDS: AtomicU64 = AtomicU64::new(1);
        Stream {
            ctx,
            flags,
            priority,
            id: IDS.fetch_add(1, Ordering::Relaxed),
            legacy,
            q: Mutex::new(Queue { jobs: VecDeque::new(), submitted: 0, done: 0, worker: false }),
            cv: Condvar::new(),
            capture: Mutex::new(None),
        }
    }
    fn lock(&self) -> std::sync::MutexGuard<'_, Queue> {
        self.q.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub(crate) fn submitted(&self) -> u64 {
        self.lock().submitted
    }
    pub(crate) fn done(&self) -> u64 {
        self.lock().done
    }
    pub(crate) fn idle(&self) -> bool {
        let q = self.lock();
        q.done == q.submitted
    }
    pub(crate) fn wait(&self, seq: u64) {
        let mut q = self.lock();
        while q.done < seq {
            q = self.cv.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }
    pub(crate) fn complete(&self, seq: u64) {
        let mut q = self.lock();
        q.done = q.done.max(seq);
        self.cv.notify_all();
    }
    pub(crate) fn blocking(&self) -> bool {
        !self.legacy && self.flags & CU_STREAM_NON_BLOCKING == 0
    }
    pub(crate) fn context(&self) -> &'static Context {
        unsafe { &*(self.ctx as *const Context) }
    }
    /// The handle an application sees (NULL for the legacy stream)
    pub(crate) fn handle(self: &Arc<Self>) -> *mut Stream {
        if self.legacy {
            ptr::null_mut()
        } else {
            Arc::as_ptr(self) as *mut Stream
        }
    }
}

/// A context's legacy default stream
pub(crate) fn legacy(c: &Context) -> Arc<Stream> {
    c.null_stream.get_or_init(|| Arc::new(Stream::new(c.key(), 0, 0, true))).clone()
}

/// The streams of a context (the legacy one included)
fn context_streams(c: &Context) -> Vec<Arc<Stream>> {
    let mut v: Vec<Arc<Stream>> = STREAMS.all().into_iter().filter(|s| s.ctx == c.key()).collect();
    v.push(legacy(c));
    v
}

/// A stream handle: NULL / CU_STREAM_LEGACY / CU_STREAM_PER_THREAD name the current context's legacy stream;
/// others must be live streams (CUDA_ERROR_INVALID_HANDLE)
pub(crate) fn resolve(h: *mut Stream) -> Result<Arc<Stream>, CUerror> {
    match h as usize {
        0 | CU_STREAM_LEGACY | CU_STREAM_PER_THREAD => Ok(legacy(context::current_unchecked()?)),
        _ => {
            global()?;
            STREAMS.get(h).ok_or(CUerror::INVALID_HANDLE)
        }
    }
}

/// What work submitted to `s` now must wait for (the legacy stream's implicit synchronization)
fn implicit_deps(s: &Arc<Stream>) -> Vec<(Arc<Stream>, u64)> {
    let c = s.context();
    let mut deps = vec![];
    if s.legacy {
        for o in STREAMS.all() {
            if o.ctx == s.ctx && o.blocking() {
                let n = o.submitted();
                if o.done() < n {
                    deps.push((o, n));
                }
            }
        }
    } else if s.blocking() {
        let l = legacy(c);
        let n = l.submitted();
        if l.done() < n {
            deps.push((l, n));
        }
    }
    deps
}

/// Submit work to a stream handle of the current context: (result, sequence number of the work in its stream)
pub(crate) unsafe fn submit_to(h: *mut Stream, op: Op) -> CUresult {
    let c = context::current()?;
    let s = resolve(h)?;
    if s.ctx != c.key() {
        return Err(CUerror::INVALID_HANDLE);
    }
    submit(&s, op).0
}

/// A synchronous operation: on the legacy stream, waited for
pub(crate) unsafe fn submit_sync(op: Op) -> CUresult {
    let c = context::current()?;
    let s = legacy(c);
    let (r, seq) = submit(&s, op);
    r?;
    s.wait(seq);
    code_result(c.sticky.load(Ordering::Acquire))
}

pub(crate) unsafe fn submit(s: &Arc<Stream>, op: Op) -> (CUresult, u64) {
    // graph nodes that act on events
    let op = match op {
        Op::RecordNode(e) => return (record_event(&e, s), s.submitted()),
        Op::WaitNode(e) => return (wait_for_event(s, &e), s.submitted()),
        op => op,
    };
    if let Some(r) = graph::capture_op(s, &op) {
        return (r, 0);
    }
    if s.legacy {
        if let Err(e) = graph::legacy_use(s.ctx) {
            return (Err(e), 0);
        }
    }
    let deps = implicit_deps(s);
    let deps_done = deps.iter().all(|(d, n)| d.done() >= *n);
    let mut q = s.lock();
    q.submitted += 1;
    let seq = q.submitted;
    if !op.deferred() && deps_done && q.jobs.is_empty() && q.done + 1 == seq {
        drop(q);
        let r = exec(s, &op);
        s.complete(seq);
        return (r, seq);
    }
    q.jobs.push_back(Job { seq, deps, op });
    if !q.worker {
        q.worker = true;
        let s2 = s.clone();
        std::thread::Builder::new()
            .name("zluda-stream".into())
            .spawn(move || worker(s2))
            .expect("stream worker thread");
    }
    (Ok(()), seq)
}

fn worker(s: Arc<Stream>) {
    context::set_thread_context(s.ctx as *const Context);
    loop {
        let job = {
            let mut q = s.lock();
            match q.jobs.pop_front() {
                Some(j) => j,
                None => {
                    q.worker = false;
                    return;
                }
            }
        };
        // in order: an earlier piece of work may still run in the thread that submitted it
        s.wait(job.seq - 1);
        for (d, n) in &job.deps {
            d.wait(*n);
        }
        let r = unsafe { exec(&s, &job.op) };
        if let (Err(e), Some(_)) = (r, std::env::var_os("ZLUDA_METAL_LOG")) {
            eprintln!("[zluda metal] asynchronous stream work failed: {}", e.0);
        }
        s.complete(job.seq);
    }
}

/// Run one piece of work. A context with a sticky error runs no more device work; callbacks get the error.
unsafe fn exec(s: &Arc<Stream>, op: &Op) -> CUresult {
    let sticky = s.context().sticky.load(Ordering::Acquire);
    match op {
        Op::Callback(f, h, data) => {
            f(CUstream(*h as _), code_result(sticky), *data as *mut c_void);
            return Ok(());
        }
        Op::Host(f, data) => {
            if sticky == 0 {
                f(*data as *mut c_void);
            }
            return Ok(());
        }
        Op::Record(e, gen) => {
            e.stamp(*gen);
            return Ok(());
        }
        Op::Wait(o, seq) => {
            o.wait(*seq);
            return Ok(());
        }
        _ => {}
    }
    code_result(sticky)?;
    match op {
        Op::Kernel(l) => run_kernel(l),
        Op::Copy(c) => {
            host_access()?;
            crate::device_rt::flush();
            c.run()
        }
        Op::Set(m) => {
            host_access()?;
            m.run()
        }
        Op::Free(p) => memory::free_now(*p),
        _ => Ok(()),
    }
}

/// The Metal backend runs kernels asynchronously: host access to device memory waits for them
fn host_access() -> Result<(), CUerror> {
    backend::synchronize().map_err(|e| {
        device_fault(e, CUerror::LAUNCH_FAILED);
        CUerror::LAUNCH_FAILED
    })
}

/// Wait for every stream of a context; its sticky error afterwards
pub(crate) fn synchronize_context(c: &Context) -> CUresult {
    graph::sync_during_capture(c.key(), None)?;
    for s in context_streams(c) {
        s.wait(s.submitted());
    }
    crate::device_rt::flush();
    host_access()?;
    code_result(c.sticky.load(Ordering::Acquire))
}

/// At the start of a library call (cuBLAS, cuFFT, cuRAND, cuSPARSE, cuSOLVER: they run on the calling thread,
/// launching and reading memory directly): the work already submitted to the current context's streams, which an
/// idle stream runs at once but a busy one queues, so that the call sees it in stream order.
///
/// Returns false when the call must not run: `name` works on device data and a stream capture is active (see
/// `graph::library_during_capture`).
pub(crate) fn library_sync(name: &str) -> bool {
    // a host function on a stream may not call CUDA; it must not wait for its own stream either
    if std::thread::current().name() == Some("zluda-stream") {
        return true;
    }
    if let Some(c) = context::top() {
        if library_device_work(name) && graph::library_during_capture(c.key()) {
            eprintln!("[zluda] {name} during stream capture: library calls are not captured into graphs");
            return false;
        }
        for s in context_streams(c) {
            let n = s.submitted();
            if s.done() < n {
                s.wait(n);
            }
        }
    }
    true
}

/// Whether a library entry point reads or writes device data in stream order (not handle, plan, descriptor or
/// size management)
pub(crate) fn library_device_work(name: &str) -> bool {
    if (name.starts_with("cublasSet") || name.starts_with("cublasGet")) && (name.contains("Vector") || name.contains("Matrix")) {
        return true;
    }
    const MANAGEMENT: &[&str] = &[
        "Create", "Destroy", "Version", "Property", "Stream", "PointerMode", "MathMode", "AtomicsMode", "Workspace",
        "SmCount", "Logger", "Plan", "Estimate", "GetSize", "WorkArea", "AutoAllocation", "Seed", "Offset",
        "Ordering", "Dimensions", "SetMat", "Get", "SetValues", "SetPointers", "SetAttribute", "bufferSize", "Params",
        "AdvOptions",
    ];
    !MANAGEMENT.iter().any(|m| name.contains(m))
}

/// Wait until all streams of all contexts are idle (before freeing memory or unloading modules)
pub(crate) fn wait_all_idle() {
    // a host function waiting here for its own stream would never return
    if std::thread::current().name() == Some("zluda-stream") {
        return;
    }
    for s in STREAMS.all() {
        s.wait(s.submitted());
    }
    if let Some(c) = context::top() {
        let l = legacy(c);
        l.wait(l.submitted());
    }
    let _ = backend::synchronize();
}

/// A context's teardown: wait for its streams and forget them and its events
pub(crate) fn destroy_context_streams(c: &Context) {
    for s in context_streams(c) {
        s.wait(s.submitted());
        STREAMS.remove(Arc::as_ptr(&s));
        *s.capture.lock().unwrap() = None;
    }
    for e in EVENTS.all() {
        if e.ctx == c.key() {
            EVENTS.remove(Arc::as_ptr(&e));
        }
    }
    let _ = backend::synchronize();
}

// ---------------------------------------------------------------------------
// Stream API
// ---------------------------------------------------------------------------
pub(crate) unsafe fn wait_for_event(s: &Arc<Stream>, e: &Arc<Event>) -> CUresult {
    if let Some(r) = graph::capture_wait_event(s, e) {
        return r;
    }
    let rec = e.st.lock().unwrap().rec.clone();
    match rec {
        Some((o, seq)) if !Arc::ptr_eq(&o, s) && o.done() < seq => submit(s, Op::Wait(o, seq)).0,
        _ => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// Stream memory operations (cuStreamWaitValue32 / 64, cuStreamWriteValue32 / 64, cuStreamBatchMemOp): run on the
// stream's worker in order, a wait blocking the stream until the condition holds
// ---------------------------------------------------------------------------
struct MemOp {
    p: *mut u8,
    value: u64,
    wide: bool,
    /// write, or the wait condition: CU_STREAM_WAIT_VALUE_GEQ 0, EQ 1, AND 2, NOR 3
    write: bool,
    cond: u32,
}
unsafe impl Send for MemOp {}

/// the host view of a device address (device memory, mapped host memory, or host memory itself)
fn mem_op_pointer(addr: u64, wide: bool) -> Option<*mut u8> {
    let n = if wide { 8 } else { 4 };
    if let Some((b, a)) = memory::lookup(addr) {
        if a.kind != memory::Kind::Device && addr + n <= b + a.size {
            return Some(addr as *mut u8);
        }
    }
    match backend::host_pointer(addr) {
        Some((p, left)) if left >= n => Some(p),
        _ => None,
    }
}

unsafe extern "system" fn run_mem_op(data: *mut c_void) {
    let op = Box::from_raw(data as *mut MemOp);
    let read = || -> u64 {
        if op.wide {
            std::sync::atomic::AtomicU64::from_ptr(op.p as *mut u64).load(std::sync::atomic::Ordering::Acquire)
        } else {
            std::sync::atomic::AtomicU32::from_ptr(op.p as *mut u32).load(std::sync::atomic::Ordering::Acquire) as u64
        }
    };
    if op.write {
        if op.wide {
            std::sync::atomic::AtomicU64::from_ptr(op.p as *mut u64).store(op.value, std::sync::atomic::Ordering::Release);
        } else {
            std::sync::atomic::AtomicU32::from_ptr(op.p as *mut u32)
                .store(op.value as u32, std::sync::atomic::Ordering::Release);
        }
        return;
    }
    let mask = if op.wide { u64::MAX } else { u32::MAX as u64 };
    let done = |v: u64| match op.cond {
        0 => {
            // GEQ: (int32)(*addr - value) >= 0, wrapping as CUDA defines it
            if op.wide { (v.wrapping_sub(op.value) as i64) >= 0 } else { ((v as u32).wrapping_sub(op.value as u32) as i32) >= 0 }
        }
        1 => v == op.value & mask,
        2 => v & op.value != 0,
        _ => !(v | op.value) & mask != 0,
    };
    let mut spins = 0u32;
    while !done(read()) {
        spins += 1;
        if spins < 64 {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(std::time::Duration::from_micros(20));
        }
    }
}

unsafe fn submit_mem_op(stream: *mut Stream, addr: u64, value: u64, wide: bool, write: bool, flags: c_uint) -> CUresult {
    context::current()?;
    let cond = flags & 0xF;
    if (!write && cond > 3) || addr % if wide { 8 } else { 4 } != 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    let Some(p) = mem_op_pointer(addr, wide) else { return Err(CUerror::INVALID_VALUE) };
    let op = Box::into_raw(Box::new(MemOp { p, value, wide, write, cond }));
    let r = submit_to(stream, Op::Host(run_mem_op, op as usize));
    if r.is_err() {
        drop(Box::from_raw(op));
    }
    r
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------
/// CU_EVENT_BLOCKING_SYNC 1, DISABLE_TIMING 2, INTERPROCESS 4
pub(crate) const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub(crate) const CU_EVENT_INTERPROCESS: c_uint = 4;

pub struct Event {
    pub(crate) ctx: usize,
    pub(crate) flags: c_uint,
    pub(crate) st: Mutex<EventState>,
}
unsafe impl Send for Event {}
unsafe impl Sync for Event {}

pub(crate) struct EventState {
    /// incremented by every record
    pub gen: u64,
    /// the last record: (stream, sequence number), None before the first and for a record during capture
    pub rec: Option<(Arc<Stream>, u64)>,
    /// when the last record ran: host time, simulated GPU time (ns)
    pub(crate) time: Option<(Instant, f64)>,
    /// the last record was captured: the capture and the nodes it depends on
    pub captured: Option<(Arc<graph::Session>, Vec<usize>)>,
}

pub(crate) static EVENTS: Handles<Event> = Handles::new();

pub(crate) fn sim_timing() -> bool {
    backend::use_agx() && std::env::var("ZLUDA_EVENT_TIMING").map_or(true, |v| v != "wall")
}

impl Event {
    fn stamp(&self, gen: u64) {
        let mut st = self.st.lock().unwrap();
        if st.gen == gen {
            st.time = Some((Instant::now(), if sim_timing() { crate::agx::sim_clock_ns() } else { 0.0 }));
        }
    }
    /// complete: never recorded, or its last record ran
    pub(crate) fn complete(&self) -> bool {
        let st = self.st.lock().unwrap();
        match &st.rec {
            None => true,
            Some((s, seq)) => s.done() >= *seq,
        }
    }
}

pub(crate) unsafe fn record_event(e: &Arc<Event>, s: &Arc<Stream>) -> CUresult {
    if let Some(r) = graph::capture_record(s, e) {
        return r;
    }
    let gen = {
        let mut st = e.st.lock().unwrap();
        st.gen += 1;
        st.captured = None;
        st.gen
    };
    // the record is its stream's next piece of work
    let (r, seq) = submit(s, Op::Record(e.clone(), gen));
    let mut st = e.st.lock().unwrap();
    if st.gen == gen && r.is_ok() {
        st.rec = Some((s.clone(), seq));
    }
    r
}

pub(crate) fn event(h: *mut Event) -> Option<Arc<Event>> {
    EVENTS.get(h)
}

/// cuStreamBeginCapture_v2: begins capturing a (non-legacy) stream in a CUstreamCaptureMode; a stream already
/// capturing: CUDA_ERROR_ILLEGAL_STATE
pub(crate) unsafe fn begin_capture_v2(stream: CUstream, mode: CUstreamCaptureMode) -> CUresult {
    graph::start_capture(stream.0.cast(), mode)
}

/// cuStreamBeginCapture (CUDA 10.0): global mode
pub(crate) unsafe fn begin_capture(stream: CUstream) -> CUresult {
    graph::start_capture(stream.0.cast(), MODE_GLOBAL)
}

/// cuStreamEndCapture: ends the capture begun on this stream and returns its graph. CUDA_ERROR_ILLEGAL_STATE if
/// the stream is not capturing, CUDA_ERROR_STREAM_CAPTURE_UNMATCHED if the capture began on another stream,
/// CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD for a non-relaxed capture of another thread,
/// CUDA_ERROR_STREAM_CAPTURE_UNJOINED if a forked stream did not join back, CUDA_ERROR_STREAM_CAPTURE_INVALIDATED
/// (and a NULL graph) if the capture was invalidated.
pub(crate) unsafe fn end_capture(stream: CUstream, graph: &mut CUgraph) -> CUresult {
    context::current_unchecked()?;
    let s = stream::resolve(stream.0.cast())?;
    let (sess, frontier) = match s.capture.lock().unwrap().as_ref() {
        None => return Err(CUerror::ILLEGAL_STATE),
        Some(c) => (c.session.clone(), c.frontier.clone()),
    };
    if sess.origin != Arc::as_ptr(&s) as usize {
        invalidate(&sess);
        return Err(CUerror::STREAM_CAPTURE_UNMATCHED);
    }
    if sess.mode != MODE_RELAXED && sess.thread != std::thread::current().id() {
        return Err(CUerror::STREAM_CAPTURE_WRONG_THREAD);
    }
    // every other stream's last nodes must be ancestors of the origin's
    let mut ancestors: HashSet<usize> = HashSet::new();
    {
        let nodes = sess.graph.nodes.lock().unwrap();
        let mut todo = frontier.clone();
        while let Some(i) = todo.pop() {
            if ancestors.insert(i) {
                todo.extend(nodes[i].deps.iter().copied());
            }
        }
    }
    let mut unjoined = false;
    for o in sess.streams.lock().unwrap().iter() {
        if let Some(c) = o.capture.lock().unwrap().take() {
            if !Arc::ptr_eq(o, &s) && c.frontier.iter().any(|n| !ancestors.contains(n)) {
                unjoined = true;
            }
        }
    }
    SESSIONS.lock().unwrap().retain(|x| !Arc::ptr_eq(x, &sess));
    *graph = ptr::null_mut();
    if unjoined {
        return Err(CUerror::STREAM_CAPTURE_UNJOINED);
    }
    if sess.invalid.load(Ordering::Acquire) {
        return Err(CUerror::STREAM_CAPTURE_INVALIDATED);
    }
    *graph = GRAPHS.insert(sess.graph.clone());
    Ok(())
}

pub(crate) unsafe fn is_capturing(stream: CUstream, status: &mut CUstreamCaptureStatus) -> CUresult {
    context::current_unchecked()?;
    let s = stream::resolve(stream.0.cast())?;
    *status = capture_status(&s)?.0;
    Ok(())
}

/// cuStreamGetCaptureInfo (CUDA 10.1): status and id
pub(crate) unsafe fn get_capture_info(
    stream: CUstream,
    status: &mut CUstreamCaptureStatus,
    id: *mut u64,
) -> CUresult {
    capture_info(stream, status, id, None, ptr::null_mut(), ptr::null_mut(), ptr::null_mut())
}

/// cuStreamGetCaptureInfo_v2: status, id, graph, the stream's current dependency nodes
pub(crate) unsafe fn get_capture_info_v2(
    stream: CUstream,
    status: &mut CUstreamCaptureStatus,
    id: *mut u64,
    graph: Option<&mut CUgraph>,
    deps: *mut *const CUgraphNode,
    ndeps: *mut usize,
) -> CUresult {
    capture_info(stream, status, id, graph, deps, ptr::null_mut(), ndeps)
}

/// cuStreamGetCaptureInfo_v3 (CUDA 12.3): with edge data (none: NULL)
pub(crate) unsafe fn get_capture_info_v3(
    stream: CUstream,
    status: &mut CUstreamCaptureStatus,
    id: *mut u64,
    graph: Option<&mut CUgraph>,
    deps: *mut *const CUgraphNode,
    edges: *mut *const CUgraphEdgeData,
    ndeps: *mut usize,
) -> CUresult {
    capture_info(stream, status, id, graph, deps, edges, ndeps)
}

/// cuStreamCreate: flags CU_STREAM_DEFAULT (0) or CU_STREAM_NON_BLOCKING (1); others CUDA_ERROR_INVALID_VALUE
pub(crate) unsafe fn create(stream: &mut CUstream, flags: c_uint) -> CUresult {
    create_with_priority(stream, flags, PRIORITY_LEAST)
}

/// cuStreamCreateWithPriority: "priorities outside the range [greatest, least] are clamped"
pub(crate) unsafe fn create_with_priority(stream: &mut CUstream, flags: c_uint, priority: c_int) -> CUresult {
    let c = context::current()?;
    if flags & !CU_STREAM_NON_BLOCKING != 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    let p = priority.clamp(PRIORITY_GREATEST, PRIORITY_LEAST);
    *stream = STREAMS.insert(Arc::new(Stream::new(c.key(), flags, p, false)));
    Ok(())
}

/// cuStreamDestroy: returns at once; work still queued completes first. The legacy stream cannot be destroyed
/// (CUDA_ERROR_INVALID_HANDLE).
pub(crate) unsafe fn destroy_v2(stream: CUstream) -> CUresult {
    global()?;
    match STREAMS.remove(stream) {
        Some(s) => {
            *s.capture.lock().unwrap() = None;
            Ok(())
        }
        None => Err(CUerror::INVALID_HANDLE),
    }
}

pub(crate) unsafe fn get_flags(stream: CUstream, flags: &mut c_uint) -> CUresult {
    let s = resolve(stream.0.cast())?;
    *flags = s.flags;
    Ok(())
}

pub(crate) unsafe fn get_priority(stream: CUstream, priority: &mut c_int) -> CUresult {
    let s = resolve(stream.0.cast())?;
    *priority = s.priority;
    Ok(())
}

/// cuStreamGetCtx: the stream's context (the current one for the legacy stream)
pub(crate) unsafe fn get_context(stream: CUstream, ctx: &mut CUcontext) -> CUresult {
    let s = resolve(stream.0.cast())?;
    *ctx = CUcontext((s.ctx as *mut Context).cast());
    Ok(())
}

/// cuStreamGetId (CUDA 12.0): a unique id per stream
pub(crate) unsafe fn get_id(stream: CUstream, id: &mut u64) -> CUresult {
    let s = resolve(stream.0.cast())?;
    *id = s.id;
    Ok(())
}

pub(crate) unsafe fn get_device(stream: CUstream, dev: &mut CUdevice) -> CUresult {
    resolve(stream.0.cast())?;
    *dev = 0;
    Ok(())
}

/// cuStreamSynchronize: waits for the stream's work (the legacy stream: also every blocking stream's); the
/// context's sticky error after a kernel fault. Not permitted on a capturing stream
/// (CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, which invalidates the capture).
pub(crate) unsafe fn synchronize(stream: CUstream) -> CUresult {
    context::current_unchecked()?;
    let s = resolve(stream.0.cast())?;
    graph::sync_during_capture(s.ctx, Some(&s))?;
    s.wait(s.submitted());
    if s.legacy {
        for o in STREAMS.all() {
            if o.ctx == s.ctx && o.blocking() {
                o.wait(o.submitted());
            }
        }
    }
    crate::device_rt::flush();
    host_access()?;
    code_result(s.context().sticky.load(Ordering::Acquire))
}

/// cuStreamQuery: CUDA_SUCCESS when all the stream's work is complete, CUDA_ERROR_NOT_READY otherwise
pub(crate) unsafe fn query(stream: CUstream) -> CUresult {
    context::current_unchecked()?;
    let s = resolve(stream.0.cast())?;
    graph::sync_during_capture(s.ctx, Some(&s))?;
    let mut ready = s.idle();
    if s.legacy {
        ready &= STREAMS.all().iter().all(|o| o.ctx != s.ctx || !o.blocking() || o.idle());
    }
    if !ready {
        return Err(CUerror::NOT_READY);
    }
    code_result(s.context().sticky.load(Ordering::Acquire))
}

/// cuStreamWaitEvent: the stream's later work waits for the event's last record (a no-op for an event that was
/// never recorded). Flags 0 or CU_EVENT_WAIT_EXTERNAL (1).
pub(crate) unsafe fn wait_event(stream: CUstream, event: CUevent, flags: c_uint) -> CUresult {
    context::current()?;
    let s = resolve(stream.0.cast())?;
    let Some(e) = EVENTS.get(event) else { return Err(CUerror::INVALID_HANDLE) };
    if flags & !1 != 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    wait_for_event(&s, &e)
}

/// cuStreamAddCallback: flags must be 0; the callback runs after the stream's earlier work, with its status
pub(crate) unsafe fn add_callback(
    stream: CUstream,
    cb: CUstreamCallback,
    data: *mut c_void,
    flags: c_uint,
) -> CUresult {
    context::current()?;
    let Some(cb) = cb else { return Err(CUerror::INVALID_VALUE) };
    if flags != 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    let s = resolve(stream.0.cast())?;
    let h = s.handle();
    submit(&s, Op::Callback(cb, h as usize, data as usize)).0
}

pub(crate) unsafe fn wait_value32_v2(
    stream: CUstream,
    addr: CUdeviceptr,
    value: u32,
    flags: c_uint,
) -> CUresult {
    submit_mem_op(stream.0.cast(), addr.0 as u64, value as u64, false, false, flags)
}

pub(crate) unsafe fn wait_value32(stream: CUstream, addr: CUdeviceptr, value: u32, flags: c_uint) -> CUresult {
    wait_value32_v2(stream, addr, value, flags)
}

pub(crate) unsafe fn wait_value64_v2(
    stream: CUstream,
    addr: CUdeviceptr,
    value: u64,
    flags: c_uint,
) -> CUresult {
    submit_mem_op(stream.0.cast(), addr.0 as u64, value, true, false, flags)
}

pub(crate) unsafe fn wait_value64(stream: CUstream, addr: CUdeviceptr, value: u64, flags: c_uint) -> CUresult {
    wait_value64_v2(stream, addr, value, flags)
}

pub(crate) unsafe fn write_value32_v2(
    stream: CUstream,
    addr: CUdeviceptr,
    value: u32,
    flags: c_uint,
) -> CUresult {
    submit_mem_op(stream.0.cast(), addr.0 as u64, value as u64, false, true, flags)
}

pub(crate) unsafe fn write_value32(
    stream: CUstream,
    addr: CUdeviceptr,
    value: u32,
    flags: c_uint,
) -> CUresult {
    write_value32_v2(stream, addr, value, flags)
}

pub(crate) unsafe fn write_value64_v2(
    stream: CUstream,
    addr: CUdeviceptr,
    value: u64,
    flags: c_uint,
) -> CUresult {
    submit_mem_op(stream.0.cast(), addr.0 as u64, value, true, true, flags)
}

pub(crate) unsafe fn write_value64(
    stream: CUstream,
    addr: CUdeviceptr,
    value: u64,
    flags: c_uint,
) -> CUresult {
    write_value64_v2(stream, addr, value, flags)
}

/// cuStreamBatchMemOp: the operations run in order
pub(crate) unsafe fn batch_memory_op_v2(
    stream: CUstream,
    count: c_uint,
    params: *mut CUstreamBatchMemOpParams,
    _flags: c_uint,
) -> CUresult {
    context::current()?;
    if count > 0 && params.is_null() {
        return Err(CUerror::INVALID_VALUE);
    }
    use CUstreamBatchMemOpType as T;
    let s = stream.0.cast();
    for q in (0..count as usize).map(|i| *params.add(i)) {
        // waits and writes share their layout
        let w = q.waitValue;
        let (addr, v, flags) = (w.address.0 as u64, w.__bindgen_anon_1, w.flags);
        match q.operation {
            T::CU_STREAM_MEM_OP_WAIT_VALUE_32 => submit_mem_op(s, addr, v.value as u64, false, false, flags),
            T::CU_STREAM_MEM_OP_WRITE_VALUE_32 => submit_mem_op(s, addr, v.value as u64, false, true, flags),
            T::CU_STREAM_MEM_OP_WAIT_VALUE_64 => submit_mem_op(s, addr, v.value64, true, false, flags),
            T::CU_STREAM_MEM_OP_WRITE_VALUE_64 => submit_mem_op(s, addr, v.value64, true, true, flags),
            T::CU_STREAM_MEM_OP_BARRIER | T::CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES => Ok(()),
            _ => Err(CUerror::INVALID_VALUE),
        }?;
    }
    Ok(())
}

pub(crate) unsafe fn batch_memory_op(
    stream: CUstream,
    count: c_uint,
    params: *mut CUstreamBatchMemOpParams,
    flags: c_uint,
) -> CUresult {
    batch_memory_op_v2(stream, count, params, flags)
}

/// cuStreamAttachMemAsync: managed memory is visible to every stream already
pub(crate) unsafe fn attach_memory_async(
    stream: CUstream,
    p: CUdeviceptr,
    _len: usize,
    flags: c_uint,
) -> CUresult {
    context::current()?;
    resolve(stream.0.cast())?;
    // CU_MEM_ATTACH_GLOBAL 1, HOST 2, SINGLE 4
    if ![1, 2, 4].contains(&flags) || !matches!(memory::lookup(p.0 as u64), Some((_, a)) if a.kind == memory::Kind::Managed) {
        return Err(CUerror::INVALID_VALUE);
    }
    submit_to(stream.0.cast(), Op::Empty)
}
