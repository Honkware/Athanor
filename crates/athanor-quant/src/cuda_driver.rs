use crate::checkpoint::QuantError;
use core::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ffi::CString;
use std::ptr;
use std::sync::{Arc, OnceLock};

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuDevicePtr = u64;
pub type CuContext = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuGraph = *mut c_void;
pub type CuGraphExec = *mut c_void;

pub const CUDA_SUCCESS: CuResult = 0;

pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;
pub const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_PERSISTING_L2_CACHE_MAX_SIZE: c_int = 108;

pub const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 0x06;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x01;
pub const CU_EVENT_DEFAULT: c_uint = 0x0;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x02;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH: u64 = 0x01;

pub const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;
pub const CU_ACCESS_PROPERTY_NORMAL: c_int = 0;
pub const CU_ACCESS_PROPERTY_STREAMING: c_int = 1;
pub const CU_ACCESS_PROPERTY_PERSISTING: c_int = 2;

pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: c_int = 6;

const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
const CU_JIT_OPTIMIZATION_LEVEL: c_int = 7;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CuAccessPolicyWindow {
    pub base_ptr: *mut c_void,
    pub num_bytes: usize,
    pub hit_ratio: f32,
    pub hit_prop: c_int,
    pub miss_prop: c_int,
    pub _pad: [u32; 9],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CuLaunchAttribute {
    pub id: c_int,
    pub _pad: u32,
    pub value: [u64; 8],
}

#[repr(C)]
pub struct CuLaunchConfig {
    pub grid_dim_x: u32,
    pub grid_dim_y: u32,
    pub grid_dim_z: u32,
    pub block_dim_x: u32,
    pub block_dim_y: u32,
    pub block_dim_z: u32,
    pub shared_mem_bytes: u32,
    pub _pad0: u32,
    pub h_stream: CuStream,
    pub attrs: *mut CuLaunchAttribute,
    pub num_attrs: u32,
    pub _pad1: u32,
}

type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
type FnCuDriverGetVersion = unsafe extern "C" fn(*mut c_int) -> CuResult;
type FnCuGetErrorString = unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult;
type FnCuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> CuResult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
type FnCuDeviceGetAttr = unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult;
type FnCuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult;
type FnCuDevicePrimaryCtxRelease = unsafe extern "C" fn(CuDevice) -> CuResult;
type FnCuCtxSetCurrent = unsafe extern "C" fn(CuContext) -> CuResult;
type FnCuCtxSetLimit = unsafe extern "C" fn(c_int, usize) -> CuResult;
type FnCuMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult;
type FnCuDeviceTotalMem = unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult;
type FnCuMemAlloc = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
type FnCuMemFree = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
type FnCuMemAllocHost = unsafe extern "C" fn(*mut *mut c_void, usize) -> CuResult;
type FnCuMemFreeHost = unsafe extern "C" fn(*mut c_void) -> CuResult;
type FnCuMemsetD8Async = unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> CuResult;
type FnCuMemcpyHtoDAsync = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoHAsync = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoDAsync = unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult;
type FnCuStreamDestroy = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuStreamSynchronize = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuStreamWaitEvent = unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult;
type FnCuStreamSetAttribute = unsafe extern "C" fn(CuStream, c_int, *const c_void) -> CuResult;
type FnCuEventCreate = unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult;
type FnCuEventDestroy = unsafe extern "C" fn(CuEvent) -> CuResult;
type FnCuEventRecord = unsafe extern "C" fn(CuEvent, CuStream) -> CuResult;
type FnCuEventSynchronize = unsafe extern "C" fn(CuEvent) -> CuResult;
type FnCuEventElapsedTime = unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult;
type FnCuModuleLoadDataEx = unsafe extern "C" fn(
    *mut CuModule,
    *const c_void,
    c_uint,
    *mut c_int,
    *mut *mut c_void,
) -> CuResult;
type FnCuModuleUnload = unsafe extern "C" fn(CuModule) -> CuResult;
type FnCuModuleGetFunction = unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type FnCuFuncSetAttribute = unsafe extern "C" fn(CuFunction, c_int, c_int) -> CuResult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type FnCuLaunchKernelEx =
    unsafe extern "C" fn(*const CuLaunchConfig, CuFunction, *mut *mut c_void, *mut *mut c_void) -> CuResult;
type FnCuStreamBeginCapture = unsafe extern "C" fn(CuStream, c_int) -> CuResult;
type FnCuStreamEndCapture = unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult;
type FnCuGraphInstantiate = unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult;
type FnCuGraphLaunch = unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult;
type FnCuGraphDestroy = unsafe extern "C" fn(CuGraph) -> CuResult;
type FnCuGraphExecDestroy = unsafe extern "C" fn(CuGraphExec) -> CuResult;

struct RawCudaApi {
    cu_driver_get_version: Option<FnCuDriverGetVersion>,
    cu_get_error_string: Option<FnCuGetErrorString>,
    cu_device_get_count: FnCuDeviceGetCount,
    cu_device_get: FnCuDeviceGet,
    cu_device_get_name: FnCuDeviceGetName,
    cu_device_get_attr: FnCuDeviceGetAttr,
    cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    cu_device_primary_ctx_release: FnCuDevicePrimaryCtxRelease,
    cu_ctx_set_current: FnCuCtxSetCurrent,
    cu_ctx_set_limit: Option<FnCuCtxSetLimit>,
    cu_mem_get_info: FnCuMemGetInfo,
    cu_device_total_mem: Option<FnCuDeviceTotalMem>,
    cu_mem_alloc: FnCuMemAlloc,
    cu_mem_free: FnCuMemFree,
    cu_mem_alloc_host: FnCuMemAllocHost,
    cu_mem_free_host: FnCuMemFreeHost,
    cu_memset_d8_async: FnCuMemsetD8Async,
    cu_memcpy_htod_async: FnCuMemcpyHtoDAsync,
    cu_memcpy_dtoh_async: FnCuMemcpyDtoHAsync,
    cu_memcpy_dtod_async: FnCuMemcpyDtoDAsync,
    cu_stream_create: FnCuStreamCreate,
    cu_stream_destroy: FnCuStreamDestroy,
    cu_stream_synchronize: FnCuStreamSynchronize,
    cu_stream_wait_event: FnCuStreamWaitEvent,
    cu_stream_set_attribute: Option<FnCuStreamSetAttribute>,
    cu_event_create: FnCuEventCreate,
    cu_event_destroy: FnCuEventDestroy,
    cu_event_record: FnCuEventRecord,
    cu_event_synchronize: FnCuEventSynchronize,
    cu_event_elapsed_time: FnCuEventElapsedTime,
    cu_module_load_data_ex: FnCuModuleLoadDataEx,
    cu_module_unload: FnCuModuleUnload,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_func_set_attribute: Option<FnCuFuncSetAttribute>,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_launch_kernel_ex: Option<FnCuLaunchKernelEx>,
    cu_stream_begin_capture: FnCuStreamBeginCapture,
    cu_stream_end_capture: FnCuStreamEndCapture,
    cu_graph_instantiate: FnCuGraphInstantiate,
    cu_graph_launch: FnCuGraphLaunch,
    cu_graph_destroy: FnCuGraphDestroy,
    cu_graph_exec_destroy: FnCuGraphExecDestroy,
}

// SAFETY: CUDA Driver API entrypoints loaded from libcuda.so.1 are process-wide and thread-safe.
unsafe impl Send for RawCudaApi {}
// SAFETY: CUDA Driver API entrypoints loaded from libcuda.so.1 are process-wide and thread-safe.
unsafe impl Sync for RawCudaApi {}

static CUDA_API: OnceLock<Result<RawCudaApi, String>> = OnceLock::new();

unsafe fn load_sym<T>(handle: *mut c_void, name: &[u8]) -> Result<T, String> {
    // SAFETY: Caller guarantees `handle` is from `dlopen` and `name` is NUL-terminated.
    let ptr = unsafe { libc::dlsym(handle, name.as_ptr().cast::<c_char>()) };
    if ptr.is_null() {
        let s = CStr::from_bytes_with_nul(name)
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_default();
        return Err(format!("missing libcuda symbol {s}"));
    }
    // SAFETY: Function pointer size matches target `fn` type T on x86_64/aarch64 Linux.
    Ok(unsafe { core::mem::transmute_copy(&ptr) })
}

unsafe fn load_opt_sym<T>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    // SAFETY: Caller guarantees `handle` is from `dlopen` and `name` is NUL-terminated.
    let ptr = unsafe { libc::dlsym(handle, name.as_ptr().cast::<c_char>()) };
    if ptr.is_null() {
        None
    } else {
        // SAFETY: Symbol pointer matches function pointer type T.
        Some(unsafe { core::mem::transmute_copy(&ptr) })
    }
}

fn init_raw_api() -> Result<RawCudaApi, String> {
    let lib_names: [&[u8]; 2] = [b"libcuda.so.1\0", b"libcuda.so\0"];
    let mut handle: *mut c_void = ptr::null_mut();
    for name in lib_names {
        // SAFETY: NUL-terminated shared library name passed to POSIX dlopen.
        let h = unsafe { libc::dlopen(name.as_ptr().cast::<c_char>(), libc::RTLD_LAZY) };
        if !h.is_null() {
            handle = h;
            break;
        }
    }
    if handle.is_null() {
        return Err("libcuda.so.1 not found".into());
    }

    // SAFETY: Symbols verified against libcuda.so.1 ABI.
    unsafe {
        let cu_init: FnCuInit = load_sym(handle, b"cuInit\0")?;
        let rc = cu_init(0);
        if rc != CUDA_SUCCESS {
            return Err(format!("cuInit(0) failed with code {rc}"));
        }
        Ok(RawCudaApi {
            cu_driver_get_version: load_opt_sym(handle, b"cuDriverGetVersion\0"),
            cu_get_error_string: load_opt_sym(handle, b"cuGetErrorString\0"),
            cu_device_get_count: load_sym(handle, b"cuDeviceGetCount\0")?,
            cu_device_get: load_sym(handle, b"cuDeviceGet\0")?,
            cu_device_get_name: load_sym(handle, b"cuDeviceGetName\0")?,
            cu_device_get_attr: load_sym(handle, b"cuDeviceGetAttribute\0")?,
            cu_device_primary_ctx_retain: load_sym(handle, b"cuDevicePrimaryCtxRetain\0")?,
            cu_device_primary_ctx_release: load_sym(handle, b"cuDevicePrimaryCtxRelease\0")?,
            cu_ctx_set_current: load_sym(handle, b"cuCtxSetCurrent\0")?,
            cu_ctx_set_limit: load_opt_sym(handle, b"cuCtxSetLimit\0"),
            cu_mem_get_info: load_sym(handle, b"cuMemGetInfo_v2\0")
                .or_else(|_| load_sym(handle, b"cuMemGetInfo\0"))?,
            cu_device_total_mem: load_opt_sym(handle, b"cuDeviceTotalMem_v2\0")
                .or_else(|| load_opt_sym(handle, b"cuDeviceTotalMem\0")),
            cu_mem_alloc: load_sym(handle, b"cuMemAlloc_v2\0")
                .or_else(|_| load_sym(handle, b"cuMemAlloc\0"))?,
            cu_mem_free: load_sym(handle, b"cuMemFree_v2\0")
                .or_else(|_| load_sym(handle, b"cuMemFree\0"))?,
            cu_mem_alloc_host: load_sym(handle, b"cuMemAllocHost_v2\0")
                .or_else(|_| load_sym(handle, b"cuMemAllocHost\0"))?,
            cu_mem_free_host: load_sym(handle, b"cuMemFreeHost\0")?,
            cu_memset_d8_async: load_sym(handle, b"cuMemsetD8Async\0")?,
            cu_memcpy_htod_async: load_sym(handle, b"cuMemcpyHtoDAsync_v2\0")
                .or_else(|_| load_sym(handle, b"cuMemcpyHtoDAsync\0"))?,
            cu_memcpy_dtoh_async: load_sym(handle, b"cuMemcpyDtoHAsync_v2\0")
                .or_else(|_| load_sym(handle, b"cuMemcpyDtoHAsync\0"))?,
            cu_memcpy_dtod_async: load_sym(handle, b"cuMemcpyDtoDAsync_v2\0")
                .or_else(|_| load_sym(handle, b"cuMemcpyDtoDAsync\0"))?,
            cu_stream_create: load_sym(handle, b"cuStreamCreate\0")?,
            cu_stream_destroy: load_sym(handle, b"cuStreamDestroy_v2\0")
                .or_else(|_| load_sym(handle, b"cuStreamDestroy\0"))?,
            cu_stream_synchronize: load_sym(handle, b"cuStreamSynchronize\0")?,
            cu_stream_wait_event: load_sym(handle, b"cuStreamWaitEvent\0")?,
            cu_stream_set_attribute: load_opt_sym(handle, b"cuStreamSetAttribute\0"),
            cu_event_create: load_sym(handle, b"cuEventCreate\0")?,
            cu_event_destroy: load_sym(handle, b"cuEventDestroy_v2\0")
                .or_else(|_| load_sym(handle, b"cuEventDestroy\0"))?,
            cu_event_record: load_sym(handle, b"cuEventRecord\0")?,
            cu_event_synchronize: load_sym(handle, b"cuEventSynchronize\0")?,
            cu_event_elapsed_time: load_sym(handle, b"cuEventElapsedTime\0")?,
            cu_module_load_data_ex: load_sym(handle, b"cuModuleLoadDataEx\0")?,
            cu_module_unload: load_sym(handle, b"cuModuleUnload\0")?,
            cu_module_get_function: load_sym(handle, b"cuModuleGetFunction\0")?,
            cu_func_set_attribute: load_opt_sym(handle, b"cuFuncSetAttribute\0"),
            cu_launch_kernel: load_sym(handle, b"cuLaunchKernel\0")?,
            cu_launch_kernel_ex: load_opt_sym(handle, b"cuLaunchKernelEx\0"),
            cu_stream_begin_capture: load_sym(handle, b"cuStreamBeginCapture_v2\0")
                .or_else(|_| load_sym(handle, b"cuStreamBeginCapture\0"))?,
            cu_stream_end_capture: load_sym(handle, b"cuStreamEndCapture\0")?,
            cu_graph_instantiate: load_sym(handle, b"cuGraphInstantiateWithFlags\0")?,
            cu_graph_launch: load_sym(handle, b"cuGraphLaunch\0")?,
            cu_graph_destroy: load_sym(handle, b"cuGraphDestroy\0")?,
            cu_graph_exec_destroy: load_sym(handle, b"cuGraphExecDestroy\0")?,
        })
    }
}

fn api() -> Result<&'static RawCudaApi, QuantError> {
    match CUDA_API.get_or_init(init_raw_api) {
        Ok(a) => Ok(a),
        Err(msg) => Err(QuantError::CodecError(msg.clone())),
    }
}

fn check(rc: CuResult, what: &str) -> Result<(), QuantError> {
    if rc == CUDA_SUCCESS {
        return Ok(());
    }
    if let Ok(a) = api()
        && let Some(get_err) = a.cu_get_error_string
    {
        let mut s: *const c_char = ptr::null();
        // SAFETY: `get_err` sets `s` to a static NUL-terminated error string on success.
        let r2 = unsafe { get_err(rc, &mut s) };
        if r2 == CUDA_SUCCESS && !s.is_null() {
            // SAFETY: `s` is guaranteed NUL-terminated static CUDA string.
            let txt = unsafe { CStr::from_ptr(s) }.to_string_lossy();
            return Err(QuantError::CodecError(format!("{what}: CUDA error {rc} ({txt})")));
        }
    }
    Err(QuantError::CodecError(format!("{what}: CUDA error {rc}")))
}

#[derive(Clone, Debug)]
pub struct CudaDriverDeviceInfo {
    pub ordinal: i32,
    pub driver_version: i32,
    pub name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
    pub l2_bytes: usize,
    pub persisting_l2_max_bytes: usize,
    pub mem_bus_width_bits: i32,
    pub mem_clock_khz: i32,
    pub free_vram_bytes: usize,
    pub total_vram_bytes: usize,
}

impl CudaDriverDeviceInfo {
    pub fn theoretical_bw_gb_s(&self) -> f64 {
        (self.mem_clock_khz as f64) * 1000.0 * 2.0 * (self.mem_bus_width_bits as f64) / 8.0 / 1e9
    }

    pub fn is_blackwell(&self) -> bool {
        self.cc_major >= 12 || (self.cc_major == 10 && self.cc_minor >= 0)
    }
}

pub fn cuda_device_count() -> i32 {
    let Ok(a) = api() else {
        return 0;
    };
    let mut count = 0i32;
    // SAFETY: `count` is a valid stack out pointer.
    let rc = unsafe { (a.cu_device_get_count)(&mut count) };
    if rc == CUDA_SUCCESS {
        count.max(0)
    } else {
        0
    }
}

pub fn probe_cuda_device(device_ordinal: i32) -> Option<CudaDriverDeviceInfo> {
    let a = api().ok()?;
    let mut driver_version = 0i32;
    if let Some(f) = a.cu_driver_get_version {
        // SAFETY: `driver_version` is a valid stack pointer.
        let _ = unsafe { f(&mut driver_version) }; // ignore: older drivers default 0
    }
    let mut count = 0i32;
    // SAFETY: `count` is a valid stack pointer.
    if unsafe { (a.cu_device_get_count)(&mut count) } != CUDA_SUCCESS
        || device_ordinal < 0
        || device_ordinal >= count
    {
        return None;
    }
    let mut dev = 0;
    // SAFETY: `dev` is a valid stack pointer.
    if unsafe { (a.cu_device_get)(&mut dev, device_ordinal) } != CUDA_SUCCESS {
        return None;
    }
    let mut name_buf = [0u8; 128];
    // SAFETY: `name_buf` points to 128 writable bytes.
    if unsafe { (a.cu_device_get_name)(name_buf.as_mut_ptr().cast(), 128, dev) } != CUDA_SUCCESS {
        return None;
    }
    let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(128);
    let name = String::from_utf8_lossy(&name_buf[..nul]).into_owned();

    let attr = |id: c_int| -> i32 {
        let mut v = 0i32;
        // SAFETY: `v` is a valid stack out pointer.
        let _ = unsafe { (a.cu_device_get_attr)(&mut v, id, dev) }; // ignore: unsupported attrs default 0
        v
    };
    let cc_major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
    let cc_minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
    let sm_count = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
    let l2_bytes = attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE).max(0) as usize;
    let persisting_l2_max_bytes = attr(CU_DEVICE_ATTRIBUTE_PERSISTING_L2_CACHE_MAX_SIZE).max(0) as usize;
    let mem_bus_width_bits = attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH);
    let mem_clock_khz = attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE);

    let mut total_vram_bytes = 0usize;
    if let Some(f) = a.cu_device_total_mem {
        // SAFETY: `total_vram_bytes` is a valid stack out pointer.
        let _ = unsafe { f(&mut total_vram_bytes, dev) }; // ignore: fallback 0 if unavailable
    }

    Some(CudaDriverDeviceInfo {
        ordinal: device_ordinal,
        driver_version,
        name,
        cc_major,
        cc_minor,
        sm_count,
        l2_bytes,
        persisting_l2_max_bytes,
        mem_bus_width_bits,
        mem_clock_khz,
        free_vram_bytes: total_vram_bytes,
        total_vram_bytes,
    })
}

struct RawCudaContext {
    api: &'static RawCudaApi,
    device: CuDevice,
    ctx: CuContext,
}

// SAFETY: CUDA primary contexts are thread-safe when bound via cuCtxSetCurrent.
unsafe impl Send for RawCudaContext {}
// SAFETY: CUDA primary contexts are thread-safe when bound via cuCtxSetCurrent.
unsafe impl Sync for RawCudaContext {}

impl Drop for RawCudaContext {
    fn drop(&mut self) {
        // SAFETY: Releases primary context retained at `open` only after all dependent handles drop.
        let _ = unsafe { (self.api.cu_device_primary_ctx_release)(self.device) }; // ignore: best-effort Drop cleanup
    }
}

pub struct CudaDriverContext {
    inner: Arc<RawCudaContext>,
    pub info: CudaDriverDeviceInfo,
}

// SAFETY: CUDA primary contexts are thread-safe when bound via cuCtxSetCurrent.
unsafe impl Send for CudaDriverContext {}
// SAFETY: CUDA primary contexts are thread-safe when bound via cuCtxSetCurrent.
unsafe impl Sync for CudaDriverContext {}

impl CudaDriverContext {
    pub fn open(device_ordinal: i32) -> Result<Arc<Self>, QuantError> {
        let a = api()?;
        let mut driver_version = 0i32;
        if let Some(f) = a.cu_driver_get_version {
            // SAFETY: driver_version is a valid stack pointer.
            let _ = unsafe { f(&mut driver_version) }; // ignore: older drivers default 0
        }
        let mut count = 0i32;
        // SAFETY: count is a valid stack pointer.
        check(unsafe { (a.cu_device_get_count)(&mut count) }, "cuDeviceGetCount")?;
        if device_ordinal < 0 || device_ordinal >= count {
            return Err(QuantError::CodecError(format!(
                "invalid CUDA device {device_ordinal} (count={count})"
            )));
        }
        let mut dev = 0;
        // SAFETY: dev is a valid stack pointer.
        check(unsafe { (a.cu_device_get)(&mut dev, device_ordinal) }, "cuDeviceGet")?;

        let mut name_buf = [0u8; 128];
        // SAFETY: name_buf points to 128 writable bytes.
        check(
            unsafe { (a.cu_device_get_name)(name_buf.as_mut_ptr().cast(), 128, dev) },
            "cuDeviceGetName",
        )?;
        let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(128);
        let name = String::from_utf8_lossy(&name_buf[..nul]).into_owned();

        let attr = |id: c_int| -> i32 {
            let mut v = 0i32;
            // SAFETY: v is a valid out pointer.
            let _ = unsafe { (a.cu_device_get_attr)(&mut v, id, dev) }; // ignore: unsupported attrs default 0
            v
        };
        let cc_major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
        let cc_minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        let sm_count = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
        let l2_bytes = attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE).max(0) as usize;
        let persisting_l2_max_bytes = attr(CU_DEVICE_ATTRIBUTE_PERSISTING_L2_CACHE_MAX_SIZE).max(0) as usize;
        let mem_bus_width_bits = attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH);
        let mem_clock_khz = attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE);

        let mut ctx: CuContext = ptr::null_mut();
        // SAFETY: ctx is a valid out pointer.
        check(
            unsafe { (a.cu_device_primary_ctx_retain)(&mut ctx, dev) },
            "cuDevicePrimaryCtxRetain",
        )?;
        // SAFETY: ctx was just retained on `dev`.
        check(unsafe { (a.cu_ctx_set_current)(ctx) }, "cuCtxSetCurrent")?;

        let mut free_b = 0usize;
        let mut total_b = 0usize;
        // SAFETY: free_b and total_b are valid out pointers on active context.
        check(unsafe { (a.cu_mem_get_info)(&mut free_b, &mut total_b) }, "cuMemGetInfo")?;

        Ok(Arc::new(Self {
            inner: Arc::new(RawCudaContext {
                api: a,
                device: dev,
                ctx,
            }),
            info: CudaDriverDeviceInfo {
                ordinal: device_ordinal,
                driver_version,
                name,
                cc_major,
                cc_minor,
                sm_count,
                l2_bytes,
                persisting_l2_max_bytes,
                mem_bus_width_bits,
                mem_clock_khz,
                free_vram_bytes: free_b,
                total_vram_bytes: total_b,
            },
        }))
    }

    pub fn make_current(&self) -> Result<(), QuantError> {
        // SAFETY: `self.inner.ctx` stays valid until `RawCudaContext::drop` releases primary context.
        check(
            unsafe { (self.inner.api.cu_ctx_set_current)(self.inner.ctx) },
            "cuCtxSetCurrent",
        )
    }

    pub fn mem_free_total(&self) -> Result<(usize, usize), QuantError> {
        self.make_current()?;
        let (mut f, mut t) = (0usize, 0usize);
        // SAFETY: f and t are valid stack out pointers.
        check(unsafe { (self.inner.api.cu_mem_get_info)(&mut f, &mut t) }, "cuMemGetInfo")?;
        Ok((f, t))
    }

    pub fn set_persisting_l2_cache_size(&self, bytes: usize) -> Result<(), QuantError> {
        self.make_current()?;
        if let Some(f) = self.inner.api.cu_ctx_set_limit {
            let cap = self.info.persisting_l2_max_bytes.min(bytes);
            if cap > 0 {
                // SAFETY: `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` with capped byte budget.
                check(unsafe { f(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, cap) }, "cuCtxSetLimit")?;
            }
        }
        Ok(())
    }

    pub fn alloc(&self, bytes: usize) -> Result<CudaBuffer, QuantError> {
        self.make_current()?;
        let sz = bytes.max(16);
        let mut ptr: CuDevicePtr = 0;
        // SAFETY: ptr is a valid out pointer for device allocation.
        check(unsafe { (self.inner.api.cu_mem_alloc)(&mut ptr, sz) }, "cuMemAlloc")?;
        Ok(CudaBuffer {
            api: self.inner.api,
            ptr,
            bytes: sz,
            _ctx: Arc::clone(&self.inner),
        })
    }

    pub fn alloc_pinned(&self, bytes: usize) -> Result<CudaPinnedBuf, QuantError> {
        self.make_current()?;
        let sz = bytes.max(16);
        let mut ptr: *mut c_void = ptr::null_mut();
        // SAFETY: ptr is a valid out pointer for page-locked host allocation.
        check(unsafe { (self.inner.api.cu_mem_alloc_host)(&mut ptr, sz) }, "cuMemAllocHost")?;
        Ok(CudaPinnedBuf {
            api: self.inner.api,
            ptr: ptr.cast(),
            bytes: sz,
            _ctx: Arc::clone(&self.inner),
        })
    }

    pub fn new_stream(&self) -> Result<CudaStream, QuantError> {
        self.make_current()?;
        let mut raw: CuStream = ptr::null_mut();
        // SAFETY: raw is a valid out pointer.
        check(
            unsafe { (self.inner.api.cu_stream_create)(&mut raw, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate",
        )?;
        Ok(CudaStream {
            api: self.inner.api,
            raw,
            _ctx: Arc::clone(&self.inner),
        })
    }

    pub fn new_event(&self, disable_timing: bool) -> Result<CudaEvent, QuantError> {
        self.make_current()?;
        let mut raw: CuEvent = ptr::null_mut();
        let flags = if disable_timing { CU_EVENT_DISABLE_TIMING } else { CU_EVENT_DEFAULT };
        // SAFETY: raw is a valid out pointer.
        check(unsafe { (self.inner.api.cu_event_create)(&mut raw, flags) }, "cuEventCreate")?;
        Ok(CudaEvent {
            api: self.inner.api,
            raw,
            _ctx: Arc::clone(&self.inner),
        })
    }

    pub fn load_ptx(&self, ptx_source: &str) -> Result<CudaModule, QuantError> {
        self.make_current()?;
        let c_ptx = CString::new(ptx_source)
            .map_err(|_| QuantError::CodecError("PTX source contains interior NUL".into()))?;
        let mut err_buf = vec![0u8; 8192];
        let mut info_buf = vec![0u8; 4096];
        let mut opts = [
            CU_JIT_OPTIMIZATION_LEVEL,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
        ];
        let mut vals: [*mut c_void; 5] = [
            4usize as *mut c_void,
            err_buf.as_mut_ptr().cast(),
            err_buf.len() as *mut c_void,
            info_buf.as_mut_ptr().cast(),
            info_buf.len() as *mut c_void,
        ];
        let mut module: CuModule = ptr::null_mut();
        // SAFETY: PTX string is NUL-terminated and JIT option arrays match lengths.
        let rc = unsafe {
            (self.inner.api.cu_module_load_data_ex)(
                &mut module,
                c_ptx.as_ptr().cast(),
                opts.len() as c_uint,
                opts.as_mut_ptr(),
                vals.as_mut_ptr(),
            )
        };
        if rc != CUDA_SUCCESS {
            let e_nul = err_buf.iter().position(|&b| b == 0).unwrap_or(err_buf.len());
            let err_msg = String::from_utf8_lossy(&err_buf[..e_nul]).into_owned();
            return Err(QuantError::CodecError(format!(
                "cuModuleLoadDataEx failed ({rc}): {err_msg}"
            )));
        }
        Ok(CudaModule {
            api: self.inner.api,
            raw: module,
            _ctx: Arc::clone(&self.inner),
        })
    }

    pub fn measure_d2d_bandwidth_gb_s(&self, bytes: usize, iters: usize) -> Result<f64, QuantError> {
        let a = self.alloc(bytes)?;
        let b = self.alloc(bytes)?;
        let s = self.new_stream()?;
        let t0 = self.new_event(false)?;
        let t1 = self.new_event(false)?;
        a.memset_zero_async(bytes, &s)?;
        s.dtod_copy_async(&b, &a, bytes)?;
        s.sync()?;
        t0.record(&s)?;
        for _ in 0..iters {
            s.dtod_copy_async(&b, &a, bytes)?;
        }
        t1.record(&s)?;
        t1.sync()?;
        let ms = t0.elapsed_ms(&t1)? as f64;
        // D2D read + write = 2 * bytes transferred.
        let total_gb = (2.0 * (bytes as f64) * (iters as f64)) / 1e9;
        Ok(total_gb / (ms * 1e-3).max(1e-9))
    }
}

pub struct CudaBuffer {
    api: &'static RawCudaApi,
    pub ptr: CuDevicePtr,
    pub bytes: usize,
    _ctx: Arc<RawCudaContext>,
}

// SAFETY: Device pointer allocation is safe across host threads.
unsafe impl Send for CudaBuffer {}

impl CudaBuffer {
    pub fn dev_ptr(&self) -> u64 {
        self.ptr
    }

    pub fn slice_ptr(&self, byte_offset: usize) -> u64 {
        self.ptr + (byte_offset as u64)
    }

    pub fn memset_zero_async(&self, bytes: usize, stream: &CudaStream) -> Result<(), QuantError> {
        let n = bytes.min(self.bytes);
        // SAFETY: Allocation holds `self.bytes >= n` valid bytes.
        check(unsafe { (self.api.cu_memset_d8_async)(self.ptr, 0, n, stream.raw) }, "cuMemsetD8Async")
    }

    pub fn htod_async<T>(&self, src: &[T], stream: &CudaStream) -> Result<(), QuantError> {
        let n = core::mem::size_of_val(src);
        if n > self.bytes {
            return Err(QuantError::InvalidShape(format!("H2D {n} > alloc {}", self.bytes)));
        }
        if n == 0 {
            return Ok(());
        }
        // SAFETY: `src` outlives call or stream is synced before caller reuses `src`.
        check(
            unsafe { (self.api.cu_memcpy_htod_async)(self.ptr, src.as_ptr().cast(), n, stream.raw) },
            "cuMemcpyHtoDAsync",
        )
    }

    pub fn slice_htod_async<T>(
        &self,
        byte_offset: usize,
        src: &[T],
        stream: &CudaStream,
    ) -> Result<(), QuantError> {
        let n = core::mem::size_of_val(src);
        let end = byte_offset
            .checked_add(n)
            .ok_or_else(|| QuantError::InvalidShape("H2D offset overflow".into()))?;
        if end > self.bytes {
            return Err(QuantError::InvalidShape(format!(
                "H2D slice [{byte_offset}, {end}) > alloc {}",
                self.bytes
            )));
        }
        if n == 0 {
            return Ok(());
        }
        // SAFETY: `src` outlives call or stream is synced before caller reuses `src`.
        check(
            unsafe {
                (self.api.cu_memcpy_htod_async)(
                    self.ptr + byte_offset as u64,
                    src.as_ptr().cast(),
                    n,
                    stream.raw,
                )
            },
            "cuMemcpyHtoDAsync",
        )
    }

    pub fn dtoh_async<T>(&self, dst: &mut [T], stream: &CudaStream) -> Result<(), QuantError> {
        let n = core::mem::size_of_val(dst);
        if n > self.bytes {
            return Err(QuantError::InvalidShape(format!("D2H {n} > alloc {}", self.bytes)));
        }
        if n == 0 {
            return Ok(());
        }
        // SAFETY: `dst` has `n <= self.bytes` writable bytes.
        check(
            unsafe { (self.api.cu_memcpy_dtoh_async)(dst.as_mut_ptr().cast(), self.ptr, n, stream.raw) },
            "cuMemcpyDtoHAsync",
        )
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // SAFETY: Allocated by `cuMemAlloc_v2`.
            let _ = unsafe { (self.api.cu_mem_free)(self.ptr) }; // ignore: best-effort Drop cleanup
            self.ptr = 0;
        }
    }
}

pub struct CudaPinnedBuf {
    api: &'static RawCudaApi,
    ptr: *mut u8,
    pub bytes: usize,
    _ctx: Arc<RawCudaContext>,
}

// SAFETY: Pinned host memory is valid for transfer across threads.
unsafe impl Send for CudaPinnedBuf {}

impl CudaPinnedBuf {
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to `self.bytes` page-locked host bytes.
        unsafe { core::slice::from_raw_parts(self.ptr, self.bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: Exclusive `&mut self` guarantees unique mutable slice access.
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }

    pub fn as_ptr(&self) -> *const c_void {
        self.ptr.cast()
    }
}

impl Drop for CudaPinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: Allocated by `cuMemAllocHost_v2`.
            let _ = unsafe { (self.api.cu_mem_free_host)(self.ptr.cast()) }; // ignore: best-effort Drop cleanup
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct CudaStream {
    api: &'static RawCudaApi,
    pub raw: CuStream,
    _ctx: Arc<RawCudaContext>,
}

// SAFETY: Stream handles can move across threads.
unsafe impl Send for CudaStream {}

impl CudaStream {
    pub fn sync(&self) -> Result<(), QuantError> {
        // SAFETY: `self.raw` is a live CUstream.
        check(unsafe { (self.api.cu_stream_synchronize)(self.raw) }, "cuStreamSynchronize")
    }

    pub fn wait_event(&self, ev: &CudaEvent) -> Result<(), QuantError> {
        // SAFETY: Both `self.raw` and `ev.raw` are live CUDA handles.
        check(unsafe { (self.api.cu_stream_wait_event)(self.raw, ev.raw, 0) }, "cuStreamWaitEvent")
    }

    pub fn dtod_copy_async(&self, dst: &CudaBuffer, src: &CudaBuffer, bytes: usize) -> Result<(), QuantError> {
        // SAFETY: `dst` and `src` hold at least `bytes`.
        check(
            unsafe { (self.api.cu_memcpy_dtod_async)(dst.ptr, src.ptr, bytes, self.raw) },
            "cuMemcpyDtoDAsync",
        )
    }

    /// # Safety
    /// Caller guarantees `dst_ptr` points to valid device allocation and `src` stays valid until sync.
    pub unsafe fn htod_ptr_async(&self, dst_ptr: u64, src: *const c_void, bytes: usize) -> Result<(), QuantError> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees valid device pointer and readable host slice.
        check(
            unsafe { (self.api.cu_memcpy_htod_async)(dst_ptr, src, bytes, self.raw) },
            "cuMemcpyHtoDAsync",
        )
    }

    /// # Safety
    /// Caller guarantees `src_ptr` points to valid device allocation and `dst` stays valid until sync.
    pub unsafe fn dtoh_ptr_async(&self, dst: *mut c_void, src_ptr: u64, bytes: usize) -> Result<(), QuantError> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees writable host buffer and valid device pointer.
        check(
            unsafe { (self.api.cu_memcpy_dtoh_async)(dst, src_ptr, bytes, self.raw) },
            "cuMemcpyDtoHAsync",
        )
    }

    pub fn set_l2_persisting_window(
        &self,
        base_ptr: u64,
        num_bytes: usize,
        hit_ratio: f32,
    ) -> Result<(), QuantError> {
        let Some(f) = self.api.cu_stream_set_attribute else {
            return Ok(());
        };
        let win = CuAccessPolicyWindow {
            base_ptr: base_ptr as *mut c_void,
            num_bytes,
            hit_ratio,
            hit_prop: CU_ACCESS_PROPERTY_PERSISTING,
            miss_prop: CU_ACCESS_PROPERTY_STREAMING,
            _pad: [0; 9],
        };
        // SAFETY: `win` matches `CUstreamAttrValue` layout for attribute `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`.
        check(
            unsafe { f(self.raw, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, (&win as *const CuAccessPolicyWindow).cast()) },
            "cuStreamSetAttribute(ACCESS_POLICY_WINDOW)",
        )
    }

    pub fn begin_capture(&self) -> Result<(), QuantError> {
        // SAFETY: Captures work submitted to `self.raw`.
        check(
            unsafe { (self.api.cu_stream_begin_capture)(self.raw, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "cuStreamBeginCapture",
        )
    }

    pub fn end_capture_instantiate(&self) -> Result<CudaGraphExec, QuantError> {
        let mut graph: CuGraph = ptr::null_mut();
        // SAFETY: Ends active capture on `self.raw`.
        check(unsafe { (self.api.cu_stream_end_capture)(self.raw, &mut graph) }, "cuStreamEndCapture")?;
        let mut exec: CuGraphExec = ptr::null_mut();
        // SAFETY: Instantiates captured `graph`.
        let rc = unsafe { (self.api.cu_graph_instantiate)(&mut exec, graph, 0) };
        // SAFETY: Destroy uninstantiated template graph handle immediately.
        let _ = unsafe { (self.api.cu_graph_destroy)(graph) }; // ignore: template graph released either way
        check(rc, "cuGraphInstantiateWithFlags")?;
        Ok(CudaGraphExec {
            api: self.api,
            raw: exec,
            _ctx: Arc::clone(&self._ctx),
        })
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Created via `cuStreamCreate`.
            let _ = unsafe { (self.api.cu_stream_destroy)(self.raw) }; // ignore: best-effort Drop cleanup
            self.raw = ptr::null_mut();
        }
    }
}

pub struct CudaEvent {
    api: &'static RawCudaApi,
    pub raw: CuEvent,
    _ctx: Arc<RawCudaContext>,
}

// SAFETY: Event handles can move across threads.
unsafe impl Send for CudaEvent {}

impl CudaEvent {
    pub fn record(&self, stream: &CudaStream) -> Result<(), QuantError> {
        // SAFETY: Both event and stream handles are live.
        check(unsafe { (self.api.cu_event_record)(self.raw, stream.raw) }, "cuEventRecord")
    }

    pub fn sync(&self) -> Result<(), QuantError> {
        // SAFETY: Event handle is live.
        check(unsafe { (self.api.cu_event_synchronize)(self.raw) }, "cuEventSynchronize")
    }

    pub fn elapsed_ms(&self, end: &CudaEvent) -> Result<f32, QuantError> {
        let mut ms = 0.0f32;
        // SAFETY: Both events have completed.
        check(unsafe { (self.api.cu_event_elapsed_time)(&mut ms, self.raw, end.raw) }, "cuEventElapsedTime")?;
        Ok(ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Created via `cuEventCreate`.
            let _ = unsafe { (self.api.cu_event_destroy)(self.raw) }; // ignore: best-effort Drop cleanup
            self.raw = ptr::null_mut();
        }
    }
}

pub struct CudaGraphExec {
    api: &'static RawCudaApi,
    raw: CuGraphExec,
    _ctx: Arc<RawCudaContext>,
}

// SAFETY: CUDA GraphExec instances are safe to hold on host structs.
unsafe impl Send for CudaGraphExec {}

impl CudaGraphExec {
    pub fn launch(&self, stream: &CudaStream) -> Result<(), QuantError> {
        // SAFETY: `self.raw` and `stream.raw` are valid live CUDA handles.
        check(unsafe { (self.api.cu_graph_launch)(self.raw, stream.raw) }, "cuGraphLaunch")
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Created via `cuGraphInstantiateWithFlags`.
            let _ = unsafe { (self.api.cu_graph_exec_destroy)(self.raw) }; // ignore: best-effort Drop cleanup
            self.raw = ptr::null_mut();
        }
    }
}

pub struct CudaModule {
    api: &'static RawCudaApi,
    raw: CuModule,
    _ctx: Arc<RawCudaContext>,
}

// SAFETY: CUmodule handle is safe across threads within same primary context.
unsafe impl Send for CudaModule {}
// SAFETY: CUmodule handle lookup (`cuModuleGetFunction`) is thread-safe.
unsafe impl Sync for CudaModule {}

impl CudaModule {
    pub fn function(&self, name: &str) -> Result<CudaFunction, QuantError> {
        let c_name = CString::new(name)
            .map_err(|_| QuantError::CodecError("kernel name has NUL".into()))?;
        let mut func: CuFunction = ptr::null_mut();
        // SAFETY: `self.raw` is loaded module and `c_name` is NUL-terminated.
        check(
            unsafe { (self.api.cu_module_get_function)(&mut func, self.raw, c_name.as_ptr()) },
            &format!("cuModuleGetFunction({name})"),
        )?;
        Ok(CudaFunction {
            api: self.api,
            raw: func,
        })
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Module loaded via `cuModuleLoadDataEx`.
            let _ = unsafe { (self.api.cu_module_unload)(self.raw) }; // ignore: best-effort Drop cleanup
            self.raw = ptr::null_mut();
        }
    }
}

#[derive(Clone, Copy)]
pub struct CudaFunction {
    api: &'static RawCudaApi,
    raw: CuFunction,
}

// SAFETY: CUfunction handle is valid while parent module is alive.
unsafe impl Send for CudaFunction {}
// SAFETY: CUfunction handle is immutable and launchable across threads.
unsafe impl Sync for CudaFunction {}

impl CudaFunction {
    pub fn set_max_dynamic_smem_bytes(&self, bytes: usize) -> Result<(), QuantError> {
        const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
        if let Some(f) = self.api.cu_func_set_attribute {
            // SAFETY: `self.raw` is a live CUfunction handle.
            check(
                unsafe { f(self.raw, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes as c_int) },
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
            )?;
        }
        Ok(())
    }

    /// Launches kernel with explicit parameter pointers array.
    ///
    /// # Safety
    /// Caller must ensure `params` pointers match the exact kernel signature and outlive launch if host-read.
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        stream: &CudaStream,
        pdl: bool,
        params: &mut [*mut c_void],
    ) -> Result<(), QuantError> {
        if pdl && let Some(launch_ex) = self.api.cu_launch_kernel_ex {
            let mut attr = CuLaunchAttribute {
                id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                _pad: 0,
                value: [1, 0, 0, 0, 0, 0, 0, 0],
            };
            let cfg = CuLaunchConfig {
                grid_dim_x: grid.0,
                grid_dim_y: grid.1,
                grid_dim_z: grid.2,
                block_dim_x: block.0,
                block_dim_y: block.1,
                block_dim_z: block.2,
                shared_mem_bytes: smem_bytes,
                _pad0: 0,
                h_stream: stream.raw,
                attrs: &mut attr,
                num_attrs: 1,
                _pad1: 0,
            };
            // SAFETY: Valid `CuLaunchConfig` and parameter pointer array.
            let rc = unsafe { launch_ex(&cfg, self.raw, params.as_mut_ptr(), ptr::null_mut()) };
            if rc == CUDA_SUCCESS {
                return Ok(());
            }
        }
        // SAFETY: Valid kernel parameter pointers matching kernel ABI.
        let rc = unsafe {
            (self.api.cu_launch_kernel)(
                self.raw,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                smem_bytes,
                stream.raw,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if rc != CUDA_SUCCESS {
            return check(
                rc,
                &format!(
                    "cuLaunchKernel(grid={grid:?} block={block:?} smem={smem_bytes} pdl={pdl})"
                ),
            );
        }
        Ok(())
    }
}
