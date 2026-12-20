//! NVML (the management library: device queries), exported from this library: a `libnvidia-ml.so.1` link to
//! libzluda_metal.so serves applications and frameworks that enumerate devices through it. Declared with
//! upstream ZLUDA's cuda_macros::nvml_function_declarations! and cuda_types::nvml (as its zluda_ml does).
//!
//! One device, index 0: the device the driver API reports (cuDeviceGetName, cuDeviceTotalMem, memory in use as
//! cuMemGetInfo counts it, compute capability, clocks, UUID). There are no sensors, so temperature, power, fans and
//! utilization answer NVML_ERROR_NOT_SUPPORTED, as NVML does on boards without them; no process uses the device in
//! NVML's sense (the process lists are empty).
#![allow(clippy::missing_safety_doc)]

use cuda_types::nvml::*;
use std::ffi::{c_char, c_int, c_uint, CStr};
use std::sync::atomic::{AtomicU32, Ordering};

// Every entry point of cuda_types' NVML declarations is exported (as upstream ZLUDA's zluda_ml does); the ones
// listed below call `crate::nvml::<name>` (nvml_normalize_fn), the rest return NVML_ERROR_NOT_SUPPORTED.
macro_rules! unimplemented {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        $(
            #[cfg_attr(not(test), no_mangle)]
            #[allow(improper_ctypes_definitions, unused_variables)]
            pub unsafe extern $abi fn $fn_name ( $( $arg_id : $arg_type),* ) -> $ret_type {
                Err(nvmlError_t::NOT_SUPPORTED)
            }
        )*
    };
}

macro_rules! implemented {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        $(
            #[cfg_attr(not(test), no_mangle)]
            #[allow(improper_ctypes_definitions)]
            pub unsafe extern $abi fn $fn_name ( $( $arg_id : $arg_type),* ) -> $ret_type {
                cuda_macros::nvml_normalize_fn!( crate::nvml::$fn_name ) ($(zluda_common::FromCuda::<_, nvmlError_t>::from_cuda(&$arg_id)?),*)
            }
        )*
    };
}

macro_rules! implemented_unnormalized {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        $(
            #[cfg_attr(not(test), no_mangle)]
            #[allow(improper_ctypes_definitions)]
            pub extern $abi fn $fn_name ( $( $arg_id : $arg_type),* ) -> $ret_type {
                cuda_macros::nvml_normalize_fn!( crate::nvml::$fn_name ) ( $( $arg_id),*)
            }
        )*
    };
}

cuda_macros::nvml_function_declarations!(
    unimplemented,
    implemented
        <= [
            nvmlDeviceGetClockInfo,
            nvmlDeviceGetComputeMode,
            nvmlDeviceGetComputeRunningProcesses,
            nvmlDeviceGetComputeRunningProcesses_v2,
            nvmlDeviceGetComputeRunningProcesses_v3,
            nvmlDeviceGetCount,
            nvmlDeviceGetCount_v2,
            nvmlDeviceGetCudaComputeCapability,
            nvmlDeviceGetDisplayMode,
            nvmlDeviceGetEnforcedPowerLimit,
            nvmlDeviceGetFanSpeed,
            nvmlDeviceGetGraphicsRunningProcesses_v3,
            nvmlDeviceGetHandleByIndex,
            nvmlDeviceGetHandleByIndex_v2,
            nvmlDeviceGetHandleByPciBusId_v2,
            nvmlDeviceGetHandleByUUID,
            nvmlDeviceGetIndex,
            nvmlDeviceGetMaxClockInfo,
            nvmlDeviceGetMemoryBusWidth,
            nvmlDeviceGetMemoryInfo,
            nvmlDeviceGetMemoryInfo_v2,
            nvmlDeviceGetMinorNumber,
            nvmlDeviceGetMultiGpuBoard,
            nvmlDeviceGetName,
            nvmlDeviceGetNumGpuCores,
            nvmlDeviceGetP2PStatus,
            nvmlDeviceGetPciInfo,
            nvmlDeviceGetPciInfo_v2,
            nvmlDeviceGetPciInfo_v3,
            nvmlDeviceGetPersistenceMode,
            nvmlDeviceGetPowerManagementLimit,
            nvmlDeviceGetPowerUsage,
            nvmlDeviceGetSerial,
            nvmlDeviceGetTemperature,
            nvmlDeviceGetTotalEnergyConsumption,
            nvmlDeviceGetUUID,
            nvmlDeviceGetUtilizationRates,
            nvmlInit,
            nvmlInitWithFlags,
            nvmlInit_v2,
            nvmlShutdown,
            nvmlSystemGetCudaDriverVersion,
            nvmlSystemGetCudaDriverVersion_v2,
            nvmlSystemGetDriverVersion,
            nvmlSystemGetNVMLVersion,
        ],
    implemented_unnormalized <= [nvmlErrorString]
);

/// The device (its address is the nvmlDevice_t)
struct Device {
    _index: u32,
}
static DEVICE: Device = Device { _index: 0 };

fn handle() -> nvmlDevice_t {
    &DEVICE as *const Device as nvmlDevice_t
}

static INIT: AtomicU32 = AtomicU32::new(0);

/// The driver branch that matches the CUDA version the driver API reports (12.8), for parsers of the version string
const DRIVER_VERSION: &str = "570.00";
const NVML_VERSION: &str = "12.570.00";
const BUS_ID: &str = "00000000:00:00.0";

fn ready() -> nvmlReturn_t {
    if INIT.load(Ordering::Acquire) == 0 {
        Err(nvmlError_t::UNINITIALIZED)
    } else {
        Ok(())
    }
}

fn dev(d: nvmlDevice_t) -> nvmlReturn_t {
    ready()?;
    if std::ptr::eq(d as *const Device, &DEVICE) {
        Ok(())
    } else {
        Err(nvmlError_t::INVALID_ARGUMENT)
    }
}

fn summary() -> Result<(String, u64, u64, (c_int, c_int), u32), nvmlError_t> {
    crate::cuda::device_summary().map_err(|_| nvmlError_t::DRIVER_NOT_LOADED)
}

/// a string into a caller's buffer of `len` bytes (NVML_ERROR_INSUFFICIENT_SIZE if it does not fit)
unsafe fn put_str(s: &str, buf: *mut c_char, len: c_uint) -> nvmlReturn_t {
    if buf.is_null() {
        return Err(nvmlError_t::INVALID_ARGUMENT);
    }
    if s.len() + 1 > len as usize {
        return Err(nvmlError_t::INSUFFICIENT_SIZE);
    }
    std::ptr::copy_nonoverlapping(s.as_ptr(), buf as *mut u8, s.len());
    *buf.add(s.len()) = 0;
    Ok(())
}

fn uuid() -> String {
    let b = crate::cuda::UUID;
    let h: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!("GPU-{}-{}-{}-{}-{}", &h[0..8], &h[8..12], &h[12..16], &h[16..20], &h[20..32])
}

fn init() -> nvmlReturn_t {
    summary()?;
    INIT.fetch_add(1, Ordering::AcqRel);
    Ok(())
}

fn init_v2() -> nvmlReturn_t {
    init()
}

fn init_with_flags(_flags: c_uint) -> nvmlReturn_t {
    init()
}

fn shutdown() -> nvmlReturn_t {
    INIT.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
        .map(|_| ())
        .map_err(|_| nvmlError_t::UNINITIALIZED)
}

unsafe fn system_get_driver_version(version: *mut c_char, length: c_uint) -> nvmlReturn_t {
    ready()?;
    put_str(DRIVER_VERSION, version, length)
}

unsafe fn system_get_n_v_m_l_version(version: *mut c_char, length: c_uint) -> nvmlReturn_t {
    put_str(NVML_VERSION, version, length)
}

unsafe fn system_get_cuda_driver_version(version: &mut c_int) -> nvmlReturn_t {
    let mut v = 0;
    let _ = crate::cuDriverGetVersion(&mut v);
    *version = v;
    Ok(())
}

unsafe fn system_get_cuda_driver_version_v2(version: &mut c_int) -> nvmlReturn_t {
    system_get_cuda_driver_version(version)
}

fn device_get_count_v2(count: &mut c_uint) -> nvmlReturn_t {
    ready()?;
    *count = 1;
    Ok(())
}

fn device_get_count(count: &mut c_uint) -> nvmlReturn_t {
    device_get_count_v2(count)
}

fn device_get_handle_by_index_v2(index: c_uint, device: &mut nvmlDevice_t) -> nvmlReturn_t {
    ready()?;
    if index != 0 {
        return Err(nvmlError_t::INVALID_ARGUMENT);
    }
    *device = handle();
    Ok(())
}

fn device_get_handle_by_index(index: c_uint, device: &mut nvmlDevice_t) -> nvmlReturn_t {
    device_get_handle_by_index_v2(index, device)
}

fn device_get_handle_by_u_u_i_d(id: &CStr, device: &mut nvmlDevice_t) -> nvmlReturn_t {
    ready()?;
    if id.to_bytes() != uuid().as_bytes() {
        return Err(nvmlError_t::NOT_FOUND);
    }
    *device = handle();
    Ok(())
}

fn device_get_handle_by_pci_bus_id_v2(bus: &CStr, device: &mut nvmlDevice_t) -> nvmlReturn_t {
    ready()?;
    if pci_fields(&bus.to_string_lossy()) != pci_fields(BUS_ID) {
        return Err(nvmlError_t::NOT_FOUND);
    }
    *device = handle();
    Ok(())
}

fn device_get_index(device: nvmlDevice_t, index: &mut c_uint) -> nvmlReturn_t {
    dev(device)?;
    *index = 0;
    Ok(())
}

fn device_get_minor_number(device: nvmlDevice_t, minor: &mut c_uint) -> nvmlReturn_t {
    dev(device)?;
    *minor = 0;
    Ok(())
}

unsafe fn device_get_name(device: nvmlDevice_t, name: *mut c_char, length: c_uint) -> nvmlReturn_t {
    dev(device)?;
    put_str(&summary()?.0, name, length)
}

unsafe fn device_get_u_u_i_d(device: nvmlDevice_t, id: *mut c_char, length: c_uint) -> nvmlReturn_t {
    dev(device)?;
    put_str(&uuid(), id, length)
}

fn device_get_serial(device: nvmlDevice_t, _serial: *mut c_char, _length: c_uint) -> nvmlReturn_t {
    dev(device)?;
    Err(nvmlError_t::NOT_SUPPORTED)
}

fn device_get_memory_info(device: nvmlDevice_t, memory: &mut nvmlMemory_t) -> nvmlReturn_t {
    dev(device)?;
    let (_, total, used, _, _) = summary()?;
    let used = used.min(total);
    *memory = nvmlMemory_t { total, free: total - used, used };
    Ok(())
}

fn device_get_memory_info_v2(device: nvmlDevice_t, memory: &mut nvmlMemory_v2_t) -> nvmlReturn_t {
    dev(device)?;
    let (_, total, used, _, _) = summary()?;
    let used = used.min(total);
    *memory = nvmlMemory_v2_t { version: memory.version, total, reserved: 0, free: total - used, used };
    Ok(())
}

fn device_get_cuda_compute_capability(device: nvmlDevice_t, major: &mut c_int, minor: &mut c_int) -> nvmlReturn_t {
    dev(device)?;
    (*major, *minor) = summary()?.3;
    Ok(())
}

unsafe fn device_get_pci_info_v3(device: nvmlDevice_t, pci: &mut nvmlPciInfo_t) -> nvmlReturn_t {
    dev(device)?;
    let mut p: nvmlPciInfo_t = std::mem::zeroed();
    put_str("0000:00:00.0", p.busIdLegacy.as_mut_ptr(), 16)?;
    put_str(BUS_ID, p.busId.as_mut_ptr(), 32)?;
    *pci = p;
    Ok(())
}

// the older versions answer any failure as NVML_ERROR_INVALID_ARGUMENT
unsafe fn device_get_pci_info_v2(device: nvmlDevice_t, pci: &mut nvmlPciInfo_t) -> nvmlReturn_t {
    device_get_pci_info_v3(device, pci).map_err(|_| nvmlError_t::INVALID_ARGUMENT)
}

unsafe fn device_get_pci_info(device: nvmlDevice_t, pci: &mut nvmlPciInfo_t) -> nvmlReturn_t {
    device_get_pci_info_v3(device, pci).map_err(|_| nvmlError_t::INVALID_ARGUMENT)
}

/// a clock in MHz: graphics, SM, memory, video
fn clock(ty: nvmlClockType_t) -> Result<c_uint, nvmlError_t> {
    match ty {
        nvmlClockType_t::NVML_CLOCK_GRAPHICS | nvmlClockType_t::NVML_CLOCK_SM | nvmlClockType_t::NVML_CLOCK_VIDEO => {
            Ok(crate::cuda::CLOCK_KHZ as c_uint / 1000)
        }
        nvmlClockType_t::NVML_CLOCK_MEM => Ok(crate::cuda::MEMORY_CLOCK_KHZ as c_uint / 1000),
        _ => Err(nvmlError_t::INVALID_ARGUMENT),
    }
}

fn device_get_clock_info(device: nvmlDevice_t, ty: nvmlClockType_t, mhz: &mut c_uint) -> nvmlReturn_t {
    dev(device)?;
    *mhz = clock(ty)?;
    Ok(())
}

fn device_get_max_clock_info(device: nvmlDevice_t, ty: nvmlClockType_t, mhz: &mut c_uint) -> nvmlReturn_t {
    device_get_clock_info(device, ty, mhz)
}

fn device_get_memory_bus_width(device: nvmlDevice_t, bits: &mut c_uint) -> nvmlReturn_t {
    dev(device)?;
    *bits = 512;
    Ok(())
}

fn device_get_num_gpu_cores(device: nvmlDevice_t, cores: &mut c_uint) -> nvmlReturn_t {
    dev(device)?;
    // ALUs: 128 lanes per core
    *cores = summary()?.4 * 128;
    Ok(())
}

fn device_get_multi_gpu_board(device: nvmlDevice_t, multi: &mut c_uint) -> nvmlReturn_t {
    dev(device)?;
    *multi = 0;
    Ok(())
}

fn device_get_compute_mode(device: nvmlDevice_t, mode: &mut nvmlComputeMode_t) -> nvmlReturn_t {
    dev(device)?;
    *mode = nvmlComputeMode_t::NVML_COMPUTEMODE_DEFAULT;
    Ok(())
}

fn device_get_persistence_mode(device: nvmlDevice_t, mode: &mut nvmlEnableState_t) -> nvmlReturn_t {
    dev(device)?;
    *mode = nvmlEnableState_t::NVML_FEATURE_DISABLED;
    Ok(())
}

fn device_get_display_mode(device: nvmlDevice_t, mode: &mut nvmlEnableState_t) -> nvmlReturn_t {
    dev(device)?;
    *mode = nvmlEnableState_t::NVML_FEATURE_DISABLED;
    Ok(())
}

/// no process uses the device in NVML's sense
fn no_processes(device: nvmlDevice_t, count: &mut c_uint) -> nvmlReturn_t {
    dev(device)?;
    *count = 0;
    Ok(())
}

fn device_get_compute_running_processes_v3(
    device: nvmlDevice_t,
    count: &mut c_uint,
    _infos: Option<&mut nvmlProcessInfo_t>,
) -> nvmlReturn_t {
    no_processes(device, count)
}

fn device_get_compute_running_processes_v2(
    device: nvmlDevice_t,
    count: &mut c_uint,
    _infos: Option<&mut nvmlProcessInfo_v2_t>,
) -> nvmlReturn_t {
    no_processes(device, count)
}

fn device_get_compute_running_processes(
    device: nvmlDevice_t,
    count: &mut c_uint,
    _infos: Option<&mut nvmlProcessInfo_v1_t>,
) -> nvmlReturn_t {
    no_processes(device, count)
}

fn device_get_graphics_running_processes_v3(
    device: nvmlDevice_t,
    count: &mut c_uint,
    _infos: Option<&mut nvmlProcessInfo_t>,
) -> nvmlReturn_t {
    no_processes(device, count)
}

/// a sensor the device does not have: NVML_ERROR_NOT_SUPPORTED for a valid device
fn no_sensor(device: nvmlDevice_t) -> nvmlReturn_t {
    dev(device)?;
    Err(nvmlError_t::NOT_SUPPORTED)
}

fn device_get_temperature(
    device: nvmlDevice_t,
    _sensor: nvmlTemperatureSensors_t,
    _temp: Option<&mut c_uint>,
) -> nvmlReturn_t {
    no_sensor(device)
}

fn device_get_power_usage(device: nvmlDevice_t, _mw: Option<&mut c_uint>) -> nvmlReturn_t {
    no_sensor(device)
}

fn device_get_power_management_limit(device: nvmlDevice_t, _mw: Option<&mut c_uint>) -> nvmlReturn_t {
    no_sensor(device)
}

fn device_get_enforced_power_limit(device: nvmlDevice_t, _mw: Option<&mut c_uint>) -> nvmlReturn_t {
    no_sensor(device)
}

fn device_get_fan_speed(device: nvmlDevice_t, _speed: Option<&mut c_uint>) -> nvmlReturn_t {
    no_sensor(device)
}

fn device_get_utilization_rates(device: nvmlDevice_t, _util: Option<&mut nvmlUtilization_t>) -> nvmlReturn_t {
    no_sensor(device)
}

fn device_get_total_energy_consumption(device: nvmlDevice_t, _mj: Option<&mut u64>) -> nvmlReturn_t {
    no_sensor(device)
}

fn device_get_p2_p_status(
    a: nvmlDevice_t,
    b: nvmlDevice_t,
    _index: nvmlGpuP2PCapsIndex_t,
    status: &mut nvmlGpuP2PStatus_t,
) -> nvmlReturn_t {
    dev(a)?;
    dev(b)?;
    // 4, as this has always answered (cuda_types names 4 NVML_P2P_STATUS_DISABLED_BY_REGKEY)
    *status = nvmlGpuP2PStatus_t::NVML_P2P_STATUS_DISABLED_BY_REGKEY;
    Ok(())
}

/// nvmlErrorString: a static description of a status
fn error_string(result: nvmlReturn_t) -> *const c_char {
    let s: &'static CStr = match result {
        Ok(()) => c"Success",
        Err(nvmlError_t::UNINITIALIZED) => c"Uninitialized",
        Err(nvmlError_t::INVALID_ARGUMENT) => c"Invalid Argument",
        Err(nvmlError_t::NOT_SUPPORTED) => c"Not Supported",
        Err(nvmlError_t::NO_PERMISSION) => c"Insufficient Permissions",
        Err(nvmlError_t::ALREADY_INITIALIZED) => c"Already Initialized",
        Err(nvmlError_t::NOT_FOUND) => c"Not Found",
        Err(nvmlError_t::INSUFFICIENT_SIZE) => c"Insufficient Size",
        Err(nvmlError_t::DRIVER_NOT_LOADED) => c"Driver Not Loaded",
        Err(_) => c"Unknown Error",
    };
    s.as_ptr()
}

/// (domain, bus, device, function) of a PCI bus id, "[domain:]bus:device.function" in hex, any zero padding
fn pci_fields(s: &str) -> Option<[u32; 4]> {
    let (head, func) = s.trim().rsplit_once('.')?;
    let parts: Vec<&str> = head.split(':').collect();
    let hex = |t: &str| (!t.is_empty() && t.len() <= 8).then(|| u32::from_str_radix(t, 16).ok()).flatten();
    let (d, b, v) = match parts[..] {
        [b, v] => (0, hex(b)?, hex(v)?),
        [d, b, v] => (hex(d)?, hex(b)?, hex(v)?),
        _ => return None,
    };
    Some([d, b, v, hex(func)?])
}

#[cfg(test)]
mod tests {
    use super::pci_fields;

    #[test]
    fn pci_bus_ids() {
        assert_eq!(pci_fields("00000000:00:00.0"), Some([0; 4]));
        assert_eq!(pci_fields("0000:00:00.0"), Some([0; 4]));
        assert_eq!(pci_fields("00:00.0"), Some([0; 4]));
        assert_eq!(pci_fields("0001:0A:1f.3"), Some([1, 10, 31, 3]));
        for bad in ["", "0", "00.0", ":00.0", "00:00", "x:00.0", "0:0:0:0.0"] {
            assert_eq!(pci_fields(bad), None, "{bad:?}");
        }
    }
}
