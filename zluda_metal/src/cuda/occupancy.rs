//! Occupancy (CUDA Driver API reference, "Occupancy"): from the AGX simulator's dispatch model
//! (`agx_sim::dispatch::occupancy`: resident SIMD groups per core by registers, workgroups by threadgroup memory).
use super::*;

/// Resident blocks of `threads` threads and `dynamic` bytes of dynamic shared memory per multiprocessor
pub(crate) fn blocks_per_sm(f: &Function, threads: u32, dynamic: u32) -> u32 {
    if threads == 0 || threads > 1024 || threads as u64 > f.kernel.max_threads {
        return 0;
    }
    let shared = f.static_shared() + dynamic;
    if shared > device::SHARED_PER_SM {
        return 0;
    }
    match f.kernel.agx() {
        Some(k) => crate::agx::occupancy(k, threads, shared).0,
        None => {
            // the Metal backend: threads and threadgroup memory only
            let by_threads = device::THREADS_PER_SM / threads.div_ceil(32).max(1) / 32;
            let by_shared = if shared > 0 { device::SHARED_PER_SM / shared } else { u32::MAX };
            by_threads.min(by_shared).min(device::BLOCKS_PER_SM)
        }
    }
}

/// A cooperative launch's grid must be resident at once (blocks guaranteed to run concurrently on every core)
pub(crate) unsafe fn check_cooperative(l: &KernelLaunch) -> Result<(), CUerror> {
    let f = &*(l.f as *const Function);
    let threads = l.block.iter().product::<u32>();
    let per_sm = match f.kernel.agx() {
        Some(k) => crate::agx::occupancy(k, threads, f.static_shared() + l.shared).1,
        None => blocks_per_sm(f, threads, l.shared),
    };
    let blocks = l.grid.iter().map(|&g| g as u64).product::<u64>();
    // a grid-wide barrier needs every block resident; the functional model runs the blocks one after another, so
    // only a one-block grid can synchronize (src/device_rt.rs MAX_COOPERATIVE_BLOCKS)
    let limit = (per_sm as u64 * device::multiprocessors() as u64).min(crate::device_rt::MAX_COOPERATIVE_BLOCKS);
    if blocks > limit {
        return Err(CUerror::COOPERATIVE_LAUNCH_TOO_LARGE);
    }
    Ok(())
}


