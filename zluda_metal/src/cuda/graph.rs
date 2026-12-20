//! CUDA graphs (CUDA Driver API reference, "Graph Management", "Stream Management" capture functions): explicit
//! graph construction with kernel, memcpy, memset, host, empty and event nodes, stream capture (with fork / join
//! through events across streams), instantiation and launch. An executable graph runs its nodes in a topological
//! order on the launch stream.
use super::stream::{self, Event, Op};
use super::*;
use std::cell::Cell;


pub(crate) const MODE_GLOBAL: CUstreamCaptureMode = CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL;
const MODE_THREAD_LOCAL: CUstreamCaptureMode = CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
pub(crate) const MODE_RELAXED: CUstreamCaptureMode = CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED;
/// a capture mode cuStreamBeginCapture and cuThreadExchangeStreamCaptureMode accept
pub(crate) fn valid_mode(m: CUstreamCaptureMode) -> bool {
    m.0 <= MODE_RELAXED.0
}

pub struct GraphNode {
    graph: *const Graph,
    idx: usize,
}

pub(crate) struct NodeData {
    op: Op,
    kind: CUgraphNodeType,
    pub(crate) deps: Vec<usize>,
    handle: Box<GraphNode>,
}

pub struct Graph {
    pub(crate) nodes: Mutex<Vec<NodeData>>,
}
unsafe impl Send for Graph {}
unsafe impl Sync for Graph {}

pub struct GraphExec {
    ops: Vec<Op>,
}
unsafe impl Send for GraphExec {}
unsafe impl Sync for GraphExec {}

pub(crate) static GRAPHS: Handles<Graph> = Handles::new();
/// live node handles (a node is checked before it is dereferenced)
static NODES: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

fn node_valid(n: *const GraphNode) -> bool {
    NODES.lock().unwrap().as_ref().is_some_and(|s| s.contains(&(n as usize)))
}

impl Drop for Graph {
    fn drop(&mut self) {
        if let Some(s) = NODES.lock().unwrap().as_mut() {
            for d in self.nodes.get_mut().unwrap().iter() {
                s.remove(&(&*d.handle as *const GraphNode as usize));
            }
        }
    }
}
static EXECS: Handles<GraphExec> = Handles::new();

impl Graph {
    fn new() -> Arc<Graph> {
        Arc::new(Graph { nodes: Mutex::new(vec![]) })
    }
    /// add a node depending on nodes `deps` (indices), its handle
    fn add(&self, op: Op, kind: CUgraphNodeType, deps: Vec<usize>) -> CUgraphNode {
        let mut n = self.nodes.lock().unwrap();
        let idx = n.len();
        let mut handle = Box::new(GraphNode { graph: self, idx });
        let h = &mut *handle as *mut GraphNode;
        NODES.lock().unwrap().get_or_insert_with(HashSet::new).insert(h as usize);
        n.push(NodeData { op, kind, deps, handle });
        h.cast()
    }
    fn node_handle(&self, i: usize) -> CUgraphNode {
        (&*self.nodes.lock().unwrap()[i].handle as *const GraphNode).cast_mut().cast()
    }
    /// nodes in a topological order (Kahn's algorithm, ties in creation order)
    fn order(&self) -> Vec<usize> {
        let n = self.nodes.lock().unwrap();
        let mut indeg: Vec<usize> = n.iter().map(|d| d.deps.len()).collect();
        let mut out = vec![];
        let mut ready: Vec<usize> = (0..n.len()).filter(|&i| indeg[i] == 0).rev().collect();
        while let Some(i) = ready.pop() {
            out.push(i);
            for (j, d) in n.iter().enumerate() {
                for &x in &d.deps {
                    if x == i {
                        indeg[j] -= 1;
                        if indeg[j] == 0 {
                            ready.insert(0, j);
                            ready.sort_unstable_by(|a, b| b.cmp(a));
                        }
                    }
                }
            }
        }
        out
    }
}

fn kind_of(op: &Op) -> CUgraphNodeType {
    match op {
        Op::Kernel(_) => CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL,
        Op::Copy(_) => CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEMCPY,
        Op::Set(_) => CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEMSET,
        Op::Host(..) | Op::Callback(..) => CUgraphNodeType::CU_GRAPH_NODE_TYPE_HOST,
        Op::RecordNode(_) | Op::Record(..) => CUgraphNodeType::CU_GRAPH_NODE_TYPE_EVENT_RECORD,
        Op::WaitNode(_) | Op::Wait(..) => CUgraphNodeType::CU_GRAPH_NODE_TYPE_WAIT_EVENT,
        _ => CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY,
    }
}

// ---------------------------------------------------------------------------
// Stream capture
// ---------------------------------------------------------------------------
/// One capture sequence: the graph being built, the streams taking part
pub(crate) struct Session {
    pub(crate) graph: Arc<Graph>,
    id: u64,
    pub(crate) mode: CUstreamCaptureMode,
    pub(crate) thread: std::thread::ThreadId,
    ctx: usize,
    pub(crate) invalid: AtomicBool,
    pub(crate) origin: usize,
    pub(crate) streams: Mutex<Vec<Arc<Stream>>>,
}

/// A capturing stream's state: its session and the nodes its next work depends on
pub(crate) struct StreamCapture {
    pub(crate) session: Arc<Session>,
    pub(crate) frontier: Vec<usize>,
    /// cuStreamGetCaptureInfo's dependency array, kept until the next call
    deps_out: Vec<CUgraphNode>,
}
unsafe impl Send for StreamCapture {}

pub(crate) static SESSIONS: Mutex<Vec<Arc<Session>>> = Mutex::new(Vec::new());

thread_local! {
    pub(crate) static THREAD_MODE: Cell<CUstreamCaptureMode> = const { Cell::new(MODE_GLOBAL) };
}

pub(crate) fn invalidate(s: &Session) {
    s.invalid.store(true, Ordering::Release);
}

/// work submitted to a capturing stream becomes a node of its graph
pub(crate) fn capture_op(s: &Arc<Stream>, op: &Op) -> Option<CUresult> {
    let mut c = s.capture.lock().unwrap();
    let c = c.as_mut()?;
    if c.session.invalid.load(Ordering::Acquire) {
        return Some(Err(CUerror::STREAM_CAPTURE_INVALIDATED));
    }
    let h = c.session.graph.add(op.clone(), kind_of(op), std::mem::take(&mut c.frontier));
    c.frontier = vec![unsafe { (*h.cast::<GraphNode>()).idx }];
    Some(Ok(()))
}

/// cuEventRecord on a capturing stream: the event marks the stream's current nodes (for cuStreamWaitEvent forks
/// and joins)
pub(crate) fn capture_record(s: &Arc<Stream>, e: &Arc<Event>) -> Option<CUresult> {
    let c = s.capture.lock().unwrap();
    let c = c.as_ref()?;
    let mut st = e.st.lock().unwrap();
    st.gen += 1;
    st.rec = None;
    st.captured = Some((c.session.clone(), c.frontier.clone()));
    Some(Ok(()))
}

/// cuStreamWaitEvent with a captured event joins the stream into that capture (a fork) or merges the event's
/// nodes into its dependencies (a join). A capturing stream may not wait for work outside its capture
/// (CUDA_ERROR_STREAM_CAPTURE_ISOLATION).
pub(crate) fn capture_wait_event(s: &Arc<Stream>, e: &Arc<Event>) -> Option<CUresult> {
    let captured = e.st.lock().unwrap().captured.clone();
    let mut c = s.capture.lock().unwrap();
    match (captured, c.as_mut()) {
        (None, None) => None,
        (None, Some(cs)) => {
            if e.st.lock().unwrap().rec.is_none() {
                return Some(Ok(()));
            }
            invalidate(&cs.session);
            Some(Err(CUerror::STREAM_CAPTURE_ISOLATION))
        }
        (Some((sess, nodes)), Some(cs)) => {
            if !Arc::ptr_eq(&sess, &cs.session) {
                invalidate(&cs.session);
                return Some(Err(CUerror::STREAM_CAPTURE_ISOLATION));
            }
            for n in nodes {
                if !cs.frontier.contains(&n) {
                    cs.frontier.push(n);
                }
            }
            Some(Ok(()))
        }
        (Some((sess, nodes)), None) => {
            if s.legacy || sess.invalid.load(Ordering::Acquire) {
                invalidate(&sess);
                return Some(Err(CUerror::STREAM_CAPTURE_INVALIDATED));
            }
            sess.streams.lock().unwrap().push(s.clone());
            *c = Some(StreamCapture { session: sess, frontier: nodes, deps_out: vec![] });
            Some(Ok(()))
        }
    }
}

fn active_sessions() -> Vec<Arc<Session>> {
    SESSIONS.lock().unwrap().clone()
}

/// Work on the legacy stream while a blocking stream of its context captures (in a mode other than relaxed):
/// that would make the legacy stream depend on captured work (CUDA_ERROR_STREAM_CAPTURE_IMPLICIT, the capture is
/// invalidated)
pub(crate) fn legacy_use(ctx: usize) -> Result<(), CUerror> {
    let mut r = Ok(());
    for sess in active_sessions() {
        if sess.ctx == ctx && sess.mode != MODE_RELAXED {
            let blocking = sess.streams.lock().unwrap().iter().any(|s| s.blocking());
            if blocking {
                invalidate(&sess);
                r = Err(CUerror::STREAM_CAPTURE_IMPLICIT);
            }
        }
    }
    r
}

/// Synchronizing or querying a capturing stream (or the context, while any of its streams captures) is not
/// permitted: CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, and the capture is invalidated
pub(crate) fn sync_during_capture(ctx: usize, s: Option<&Arc<Stream>>) -> Result<(), CUerror> {
    if let Some(s) = s {
        if let Some(c) = s.capture.lock().unwrap().as_ref() {
            invalidate(&c.session);
            return Err(CUerror::STREAM_CAPTURE_UNSUPPORTED);
        }
        if !s.legacy {
            return Ok(());
        }
    }
    let mut r = Ok(());
    for sess in active_sessions() {
        if sess.ctx == ctx && (s.is_none() || sess.mode != MODE_RELAXED) {
            invalidate(&sess);
            r = Err(if s.is_none() { CUerror::STREAM_CAPTURE_UNSUPPORTED } else { CUerror::STREAM_CAPTURE_IMPLICIT });
        }
    }
    r
}

/// A "potentially unsafe" call (cuMemAlloc, cuMemFree) during a global capture, or a thread-local capture of
/// this thread, unless this thread's mode is relaxed (cuThreadExchangeStreamCaptureMode):
/// CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, and the capture is invalidated
pub(crate) fn unsafe_during_capture() -> Result<(), CUerror> {
    if THREAD_MODE.with(|m| m.get()) == MODE_RELAXED {
        return Ok(());
    }
    let me = std::thread::current().id();
    let mut r = Ok(());
    for sess in active_sessions() {
        if sess.mode == MODE_GLOBAL || (sess.mode == MODE_THREAD_LOCAL && sess.thread == me) {
            invalidate(&sess);
            r = Err(CUerror::STREAM_CAPTURE_UNSUPPORTED);
        }
    }
    r
}

/// A library call that works on device data (cuBLAS, cuFFT, ...) while a capture by this thread (or a global
/// capture, unless this thread's mode is relaxed) is active in context `ctx`: the libraries run their kernels at
/// once on the calling thread, so the call would be missing from the graph. It is refused instead, and the
/// capture is invalidated (cuStreamEndCapture then fails).
pub(crate) fn library_during_capture(ctx: usize) -> bool {
    let relaxed = THREAD_MODE.with(|m| m.get()) == MODE_RELAXED;
    let me = std::thread::current().id();
    let mut r = false;
    for sess in active_sessions() {
        if sess.ctx == ctx && (sess.thread == me || (sess.mode == MODE_GLOBAL && !relaxed)) {
            invalidate(&sess);
            r = true;
        }
    }
    r
}

pub(crate) unsafe fn start_capture(stream: *mut Stream, mode: CUstreamCaptureMode) -> CUresult {
    let c = context::current()?;
    if !valid_mode(mode) {
        return Err(CUerror::INVALID_VALUE);
    }
    let s = stream::resolve(stream)?;
    // "capture may not be initiated in the legacy stream"
    if s.legacy {
        return Err(CUerror::STREAM_CAPTURE_UNSUPPORTED);
    }
    let mut cap = s.capture.lock().unwrap();
    if cap.is_some() {
        return Err(CUerror::ILLEGAL_STATE);
    }
    static IDS: AtomicU64 = AtomicU64::new(1);
    let sess = Arc::new(Session {
        graph: Graph::new(),
        id: IDS.fetch_add(1, Ordering::Relaxed),
        mode,
        thread: std::thread::current().id(),
        ctx: c.key(),
        invalid: AtomicBool::new(false),
        origin: Arc::as_ptr(&s) as usize,
        streams: Mutex::new(vec![s.clone()]),
    });
    SESSIONS.lock().unwrap().push(sess.clone());
    *cap = Some(StreamCapture { session: sess, frontier: vec![], deps_out: vec![] });
    Ok(())
}

pub(crate) fn capture_status(s: &Arc<Stream>) -> Result<(CUstreamCaptureStatus, Option<Arc<Session>>), CUerror> {
    use CUstreamCaptureStatus as S;
    if s.legacy {
        legacy_use_query(s.ctx)?;
        return Ok((S::CU_STREAM_CAPTURE_STATUS_NONE, None));
    }
    Ok(match s.capture.lock().unwrap().as_ref() {
        None => (S::CU_STREAM_CAPTURE_STATUS_NONE, None),
        Some(c) if c.session.invalid.load(Ordering::Acquire) => {
            (S::CU_STREAM_CAPTURE_STATUS_INVALIDATED, Some(c.session.clone()))
        }
        Some(c) => (S::CU_STREAM_CAPTURE_STATUS_ACTIVE, Some(c.session.clone())),
    })
}

/// Querying the legacy stream while a blocking stream captures: CUDA_ERROR_STREAM_CAPTURE_IMPLICIT
fn legacy_use_query(ctx: usize) -> Result<(), CUerror> {
    for sess in active_sessions() {
        if sess.ctx == ctx && sess.mode != MODE_RELAXED && sess.streams.lock().unwrap().iter().any(|s| s.blocking()) {
            return Err(CUerror::STREAM_CAPTURE_IMPLICIT);
        }
    }
    Ok(())
}

/// cuStreamGetCaptureInfo (_v2, _v3): the outputs other than the status may be NULL; there is no edge data
pub(crate) unsafe fn capture_info(
    stream: CUstream,
    status: &mut CUstreamCaptureStatus,
    id: *mut u64,
    graph: Option<&mut CUgraph>,
    deps: *mut *const CUgraphNode,
    edges: *mut *const CUgraphEdgeData,
    ndeps: *mut usize,
) -> CUresult {
    context::current_unchecked()?;
    let s = stream::resolve(stream.0.cast())?;
    let (st, sess) = capture_status(&s)?;
    *status = st;
    if let Some(sess) = sess.filter(|_| st == CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE) {
        if !id.is_null() {
            *id = sess.id;
        }
        if let Some(g) = graph {
            *g = Arc::as_ptr(&sess.graph).cast_mut().cast();
        }
        let mut cap = s.capture.lock().unwrap();
        let c = cap.as_mut().unwrap();
        c.deps_out = c.frontier.iter().map(|&i| sess.graph.node_handle(i)).collect();
        if !deps.is_null() {
            *deps = c.deps_out.as_ptr();
        }
        if !ndeps.is_null() {
            *ndeps = c.deps_out.len();
        }
    } else if !ndeps.is_null() {
        *ndeps = 0;
    }
    if !edges.is_null() {
        *edges = ptr::null();
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Graph construction
// ---------------------------------------------------------------------------
fn graph(g: CUgraph) -> Result<Arc<Graph>, CUerror> {
    GRAPHS.get(g).ok_or(CUerror::INVALID_VALUE)
}

/// The dependency array of a node to add: nodes of the same graph (CUDA_ERROR_INVALID_VALUE otherwise)
unsafe fn deps_of(g: &Arc<Graph>, deps: *const CUgraphNode, n: usize) -> Result<Vec<usize>, CUerror> {
    if n > 0 && deps.is_null() {
        return Err(CUerror::INVALID_VALUE);
    }
    let count = g.nodes.lock().unwrap().len();
    let mut v = vec![];
    for i in 0..n {
        let d = (*deps.add(i)).cast::<GraphNode>();
        if !node_valid(d) || (*d).graph != Arc::as_ptr(g) || (*d).idx >= count || v.contains(&(*d).idx) {
            return Err(CUerror::INVALID_VALUE);
        }
        v.push((*d).idx);
    }
    Ok(v)
}

unsafe fn add_node(
    node: &mut CUgraphNode,
    g: CUgraph,
    deps: *const CUgraphNode,
    n: usize,
    op: Result<Op, CUerror>,
) -> CUresult {
    global()?;
    let g = graph(g)?;
    let d = deps_of(&g, deps, n)?;
    let op = op?;
    *node = g.add(op.clone(), kind_of(&op), d);
    Ok(())
}

/// A kernel node's launch: the function, or the CUkernel of CUDA_KERNEL_NODE_PARAMS_v2 (whose prefix is v1)
unsafe fn kernel_op(p: &CUDA_KERNEL_NODE_PARAMS_v1, kern: CUkernel) -> Result<Op, CUerror> {
    let f = if p.func.0.is_null() { kern.cast() } else { p.func.0.cast() };
    let (grid, block) = ([p.gridDimX, p.gridDimY, p.gridDimZ], [p.blockDimX, p.blockDimY, p.blockDimZ]);
    prepare_launch(f, grid, block, p.sharedMemBytes, p.kernelParams, p.extra, None).map(Op::Kernel)
}

/// Return a node list: "nodes may be NULL, in which case this function will return the number of nodes in
/// numNodes. Otherwise, numNodes entries will be filled in. If numNodes is higher than the actual number of nodes,
/// the remaining entries in nodes will be set to NULL, and the number of nodes actually obtained will be returned
/// in numNodes."
unsafe fn node_list(list: Vec<CUgraphNode>, out: *mut CUgraphNode, n: &mut usize) -> CUresult {
    if out.is_null() {
        *n = list.len();
        return Ok(());
    }
    for i in 0..*n {
        *out.add(i) = list.get(i).copied().unwrap_or(ptr::null_mut());
    }
    *n = list.len().min(*n);
    Ok(())
}

unsafe fn node(n: CUgraphNode) -> Result<(Arc<Graph>, usize), CUerror> {
    let n = n.cast::<GraphNode>();
    if !node_valid(n) {
        return Err(CUerror::INVALID_VALUE);
    }
    let g = GRAPHS.get((*n).graph).ok_or(CUerror::INVALID_VALUE)?;
    Ok((g, (*n).idx))
}

// ---------------------------------------------------------------------------
// Executable graphs
// ---------------------------------------------------------------------------
/// CUgraphInstantiate_flags: AUTO_FREE_ON_LAUNCH 1, UPLOAD 2, DEVICE_LAUNCH 4, USE_NODE_PRIORITY 8
unsafe fn instantiate_graph(exec: &mut CUgraphExec, g: CUgraph, flags: u64) -> CUresult {
    context::current()?;
    if flags & !0xF != 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    let g = graph(g)?;
    let order = g.order();
    let nodes = g.nodes.lock().unwrap();
    let ops = order.into_iter().map(|i| nodes[i].op.clone()).collect();
    *exec = EXECS.insert(Arc::new(GraphExec { ops }));
    Ok(())
}

pub(crate) unsafe fn create(g: &mut CUgraph, flags: c_uint) -> CUresult {
    global()?;
    if flags != 0 {
        return Err(CUerror::INVALID_VALUE);
    }
    *g = GRAPHS.insert(Graph::new());
    Ok(())
}

pub(crate) unsafe fn destroy(g: CUgraph) -> CUresult {
    global()?;
    match GRAPHS.remove(g) {
        Some(_) => Ok(()),
        None => Err(CUerror::INVALID_VALUE),
    }
}

/// cuGraphAddKernelNode: the kernel's arguments are copied when the node is added
pub(crate) unsafe fn add_kernel_node(
    node: &mut CUgraphNode,
    g: CUgraph,
    deps: *const CUgraphNode,
    n: usize,
    params: &CUDA_KERNEL_NODE_PARAMS_v1,
) -> CUresult {
    add_node(node, g, deps, n, kernel_op(params, ptr::null_mut()))
}

pub(crate) unsafe fn add_kernel_node_v2(
    node: &mut CUgraphNode,
    g: CUgraph,
    deps: *const CUgraphNode,
    n: usize,
    params: &CUDA_KERNEL_NODE_PARAMS,
) -> CUresult {
    add_node(node, g, deps, n, kernel_op(&*(params as *const CUDA_KERNEL_NODE_PARAMS).cast(), params.kern))
}

pub(crate) unsafe fn add_memory_copy_node(
    node: &mut CUgraphNode,
    g: CUgraph,
    deps: *const CUgraphNode,
    n: usize,
    params: &CUDA_MEMCPY3D,
    _ctx: CUcontext,
) -> CUresult {
    let op = memory::copy3d_from(params).and_then(|c| memory::validate_copy(&c).map(|_| Op::Copy(c)));
    add_node(node, g, deps, n, op)
}

pub(crate) unsafe fn add_memory_set_node(
    node: &mut CUgraphNode,
    g: CUgraph,
    deps: *const CUgraphNode,
    n: usize,
    params: &CUDA_MEMSET_NODE_PARAMS,
    _ctx: CUcontext,
) -> CUresult {
    let op = memory::set_from(params).map(Op::Set);
    add_node(node, g, deps, n, op)
}

pub(crate) unsafe fn add_host_node(
    node: &mut CUgraphNode,
    g: CUgraph,
    deps: *const CUgraphNode,
    n: usize,
    params: &CUDA_HOST_NODE_PARAMS,
) -> CUresult {
    let op = match params.fn_ {
        Some(f) => Ok(Op::Host(f, params.userData as usize)),
        None => Err(CUerror::INVALID_VALUE),
    };
    add_node(node, g, deps, n, op)
}

pub(crate) unsafe fn add_empty_node(
    node: &mut CUgraphNode,
    g: CUgraph,
    deps: *const CUgraphNode,
    n: usize,
) -> CUresult {
    add_node(node, g, deps, n, Ok(Op::Empty))
}

pub(crate) unsafe fn add_event_record_node(
    node: &mut CUgraphNode,
    g: CUgraph,
    deps: *const CUgraphNode,
    n: usize,
    event: CUevent,
) -> CUresult {
    let op = stream::event(event.cast()).map(Op::RecordNode).ok_or(CUerror::INVALID_HANDLE);
    add_node(node, g, deps, n, op)
}

pub(crate) unsafe fn add_event_wait_node(
    node: &mut CUgraphNode,
    g: CUgraph,
    deps: *const CUgraphNode,
    n: usize,
    event: CUevent,
) -> CUresult {
    let op = stream::event(event.cast()).map(Op::WaitNode).ok_or(CUerror::INVALID_HANDLE);
    add_node(node, g, deps, n, op)
}

/// cuGraphAddDependencies: edges from[i] -> to[i]
pub(crate) unsafe fn add_dependencies(
    g: CUgraph,
    from: *const CUgraphNode,
    to: *const CUgraphNode,
    n: usize,
) -> CUresult {
    global()?;
    let g = graph(g)?;
    let a = deps_of(&g, from, n)?;
    let b = deps_of(&g, to, n)?;
    let mut nodes = g.nodes.lock().unwrap();
    for (x, y) in a.into_iter().zip(b) {
        if x == y {
            return Err(CUerror::INVALID_VALUE);
        }
        if !nodes[y].deps.contains(&x) {
            nodes[y].deps.push(x);
        }
    }
    Ok(())
}

pub(crate) unsafe fn get_nodes(g: CUgraph, nodes: *mut CUgraphNode, n: &mut usize) -> CUresult {
    global()?;
    let g = graph(g)?;
    let count = g.nodes.lock().unwrap().len();
    node_list((0..count).map(|i| g.node_handle(i)).collect(), nodes, n)
}

pub(crate) unsafe fn get_root_nodes(g: CUgraph, nodes: *mut CUgraphNode, n: &mut usize) -> CUresult {
    global()?;
    let g = graph(g)?;
    let roots: Vec<usize> = g.nodes.lock().unwrap().iter().enumerate().filter(|(_, d)| d.deps.is_empty()).map(|(i, _)| i).collect();
    node_list(roots.into_iter().map(|i| g.node_handle(i)).collect(), nodes, n)
}

/// cuGraphGetEdges: from[i] -> to[i] (NULL arrays: the count)
pub(crate) unsafe fn get_edges(
    g: CUgraph,
    from: *mut CUgraphNode,
    to: *mut CUgraphNode,
    n: &mut usize,
) -> CUresult {
    global()?;
    let g = graph(g)?;
    if from.is_null() != to.is_null() {
        return Err(CUerror::INVALID_VALUE);
    }
    let edges: Vec<(usize, usize)> = g.nodes.lock().unwrap().iter().enumerate()
        .flat_map(|(j, d)| d.deps.iter().map(move |&i| (i, j))).collect();
    if from.is_null() {
        *n = edges.len();
        return Ok(());
    }
    for k in 0..*n {
        let (a, b) = edges.get(k).map_or((ptr::null_mut(), ptr::null_mut()), |&(i, j)| (g.node_handle(i), g.node_handle(j)));
        *from.add(k) = a;
        *to.add(k) = b;
    }
    *n = edges.len().min(*n);
    Ok(())
}

pub(crate) unsafe fn node_get_type(n: CUgraphNode, ty: &mut CUgraphNodeType) -> CUresult {
    global()?;
    let (g, i) = node(n)?;
    *ty = g.nodes.lock().unwrap()[i].kind;
    Ok(())
}

pub(crate) unsafe fn node_get_dependencies(
    n: CUgraphNode,
    deps: *mut CUgraphNode,
    count: &mut usize,
) -> CUresult {
    global()?;
    let (g, i) = node(n)?;
    let d = g.nodes.lock().unwrap()[i].deps.clone();
    node_list(d.into_iter().map(|x| g.node_handle(x)).collect(), deps, count)
}

pub(crate) unsafe fn node_get_dependent_nodes(
    n: CUgraphNode,
    deps: *mut CUgraphNode,
    count: &mut usize,
) -> CUresult {
    global()?;
    let (g, i) = node(n)?;
    let d: Vec<usize> = g.nodes.lock().unwrap().iter().enumerate().filter(|(_, x)| x.deps.contains(&i)).map(|(j, _)| j).collect();
    node_list(d.into_iter().map(|x| g.node_handle(x)).collect(), deps, count)
}

/// cuGraphClone: a copy of the graph (its nodes' parameters copied)
pub(crate) unsafe fn clone(out: &mut CUgraph, g: CUgraph) -> CUresult {
    global()?;
    let g = graph(g)?;
    let c = Graph::new();
    for d in g.nodes.lock().unwrap().iter() {
        c.add(d.op.clone(), d.kind, d.deps.clone());
    }
    *out = GRAPHS.insert(c);
    Ok(())
}

pub(crate) unsafe fn instantiate_with_flags(exec: &mut CUgraphExec, g: CUgraph, flags: u64) -> CUresult {
    instantiate_graph(exec, g, flags)
}

/// cuGraphInstantiate / cuGraphInstantiate_v2 (the CUDA 10 / 11 form: error node and log buffer)
pub(crate) unsafe fn instantiate_v2(
    exec: &mut CUgraphExec,
    g: CUgraph,
    err_node: Option<&mut CUgraphNode>,
    log: *mut c_char,
    log_size: usize,
) -> CUresult {
    if let Some(e) = err_node {
        *e = ptr::null_mut();
    }
    if !log.is_null() && log_size > 0 {
        *log = 0;
    }
    instantiate_graph(exec, g, 0)
}

pub(crate) unsafe fn instantiate(
    exec: &mut CUgraphExec,
    g: CUgraph,
    err_node: Option<&mut CUgraphNode>,
    log: *mut c_char,
    log_size: usize,
) -> CUresult {
    instantiate_v2(exec, g, err_node, log, log_size)
}

pub(crate) unsafe fn instantiate_with_params(
    exec: &mut CUgraphExec,
    g: CUgraph,
    params: &mut CUDA_GRAPH_INSTANTIATE_PARAMS,
) -> CUresult {
    let r = instantiate_graph(exec, g, params.flags);
    params.hErrNode_out = ptr::null_mut();
    params.result_out = if r.is_ok() {
        CUgraphInstantiateResult::CUDA_GRAPH_INSTANTIATE_SUCCESS
    } else {
        CUgraphInstantiateResult::CUDA_GRAPH_INSTANTIATE_ERROR
    };
    r
}

/// cuGraphLaunch: the graph's nodes, in a topological order, as the stream's next work
pub(crate) unsafe fn launch(exec: CUgraphExec, s: CUstream) -> CUresult {
    let c = context::current()?;
    let Some(e) = EXECS.get(exec) else { return Err(CUerror::INVALID_VALUE) };
    let st = stream::resolve(s.0.cast())?;
    if st.ctx != c.key() {
        return Err(CUerror::INVALID_HANDLE);
    }
    for op in &e.ops {
        let (r, _) = stream::submit(&st, op.clone());
        r?;
    }
    Ok(())
}

pub(crate) unsafe fn upload(exec: CUgraphExec, s: CUstream) -> CUresult {
    context::current()?;
    if EXECS.get(exec).is_none() {
        return Err(CUerror::INVALID_VALUE);
    }
    stream::resolve(s.0.cast())?;
    Ok(())
}

pub(crate) unsafe fn exec_destroy(exec: CUgraphExec) -> CUresult {
    global()?;
    match EXECS.remove(exec) {
        Some(_) => Ok(()),
        None => Err(CUerror::INVALID_VALUE),
    }
}
