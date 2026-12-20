//! cuEvent*: events (their state is in stream.rs)
use super::*;
use super::stream::{CU_EVENT_DISABLE_TIMING, CU_EVENT_INTERPROCESS, EVENTS, EventState, resolve, sim_timing};

/// cuEventCreate: CUDA_ERROR_INVALID_VALUE for unknown flags or CU_EVENT_INTERPROCESS without
/// CU_EVENT_DISABLE_TIMING
pub(crate) unsafe fn create(event: &mut CUevent, flags: c_uint) -> CUresult {
    let c = context::current()?;
    if flags & !7 != 0 || (flags & CU_EVENT_INTERPROCESS != 0 && flags & CU_EVENT_DISABLE_TIMING == 0) {
        return Err(CUerror::INVALID_VALUE);
    }
    if flags & CU_EVENT_DISABLE_TIMING == 0 && sim_timing() {
        crate::agx::want_timing();
    }
    *event = EVENTS.insert(Arc::new(Event {
        ctx: c.key(),
        flags,
        st: Mutex::new(EventState { gen: 0, rec: None, time: None, captured: None }),
    }));
    Ok(())
}

pub(crate) unsafe fn destroy_v2(event: CUevent) -> CUresult {
    global()?;
    match EVENTS.remove(event) {
        Some(_) => Ok(()),
        None => Err(CUerror::INVALID_HANDLE),
    }
}

/// cuEventRecord: the event completes when the stream's work before it has completed
pub(crate) unsafe fn record(event: CUevent, stream: CUstream) -> CUresult {
    context::current()?;
    let Some(e) = EVENTS.get(event) else { return Err(CUerror::INVALID_HANDLE) };
    let s = resolve(stream.0.cast())?;
    if s.ctx != e.ctx {
        return Err(CUerror::INVALID_HANDLE);
    }
    super::stream::record_event(&e, &s)
}

/// cuEventRecordWithFlags: CU_EVENT_RECORD_DEFAULT 0 or CU_EVENT_RECORD_EXTERNAL 1
pub(crate) unsafe fn record_with_flags(event: CUevent, stream: CUstream, flags: c_uint) -> CUresult {
    if flags & !1 != 0 {
        global()?;
        return Err(CUerror::INVALID_VALUE);
    }
    record(event, stream)
}

/// cuEventQuery: CUDA_SUCCESS when the work before the last record has completed (or the event was never
/// recorded), CUDA_ERROR_NOT_READY otherwise; CUDA_ERROR_CAPTURED_EVENT for an event recorded in a capture
pub(crate) unsafe fn query(event: CUevent) -> CUresult {
    global()?;
    let Some(e) = EVENTS.get(event) else { return Err(CUerror::INVALID_HANDLE) };
    if e.st.lock().unwrap().captured.is_some() {
        return Err(CUerror::CAPTURED_EVENT);
    }
    if e.complete() {
        Ok(())
    } else {
        Err(CUerror::NOT_READY)
    }
}

/// cuEventSynchronize: waits for the event's last record (returns at once for a never recorded event)
pub(crate) unsafe fn synchronize(event: CUevent) -> CUresult {
    global()?;
    let Some(e) = EVENTS.get(event) else { return Err(CUerror::INVALID_HANDLE) };
    let rec = {
        let st = e.st.lock().unwrap();
        if st.captured.is_some() {
            return Err(CUerror::CAPTURED_EVENT);
        }
        st.rec.clone()
    };
    if let Some((s, seq)) = rec {
        s.wait(seq);
        crate::device_rt::flush();
        return code_result(s.context().sticky.load(Ordering::Acquire));
    }
    crate::device_rt::flush();
    Ok(())
}

/// cuEventElapsedTime: milliseconds between two completed records. CUDA_ERROR_INVALID_HANDLE if either event
/// was never recorded or was created with CU_EVENT_DISABLE_TIMING, CUDA_ERROR_NOT_READY if either has not
/// completed.
pub(crate) unsafe fn elapsed_time(ms: &mut f32, start: CUevent, end: CUevent) -> CUresult {
    global()?;
    let (Some(s), Some(e)) = (EVENTS.get(start), EVENTS.get(end)) else { return Err(CUerror::INVALID_HANDLE) };
    if (s.flags | e.flags) & CU_EVENT_DISABLE_TIMING != 0 {
        return Err(CUerror::INVALID_HANDLE);
    }
    for x in [&s, &e] {
        let st = x.st.lock().unwrap();
        if st.rec.is_none() && st.captured.is_none() {
            return Err(CUerror::INVALID_HANDLE);
        }
    }
    if !s.complete() || !e.complete() {
        return Err(CUerror::NOT_READY);
    }
    let (Some(t0), Some(t1)) = (s.st.lock().unwrap().time, e.st.lock().unwrap().time) else {
        return Err(CUerror::NOT_READY);
    };
    *ms = if sim_timing() {
        ((t1.1 - t0.1) / 1e6) as f32
    } else if t1.0 >= t0.0 {
        t1.0.duration_since(t0.0).as_secs_f32() * 1000.0
    } else {
        -(t0.0.duration_since(t1.0).as_secs_f32() * 1000.0)
    };
    Ok(())
}

/// cuEventElapsedTime_v2 (CUDA 12.8): the same
pub(crate) unsafe fn elapsed_time_v2(ms: &mut f32, start: CUevent, end: CUevent) -> CUresult {
    elapsed_time(ms, start, end)
}
