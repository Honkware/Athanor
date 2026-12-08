use crate::checkpoint::QuantError;
use bytemuck::Pod;
use core::ffi::{CStr, c_char, c_void};
use std::ffi::CString;
use std::ptr;
use std::sync::{Arc, OnceLock};

const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;
const MTL_COMMAND_BUFFER_STATUS_COMPLETED: usize = 4;

type Id = *mut c_void;
type Sel = *mut c_void;

type FnObjcGetClass = unsafe extern "C" fn(*const c_char) -> Id;
type FnSelRegisterName = unsafe extern "C" fn(*const c_char) -> Sel;
type FnObjcAutoreleasePoolPush = unsafe extern "C" fn() -> Id;
type FnObjcAutoreleasePoolPop = unsafe extern "C" fn(Id);
type FnMtlCreateSystemDefaultDevice = unsafe extern "C" fn() -> Id;
type FnMtlCopyAllDevices = unsafe extern "C" fn() -> Id;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtlSize {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

impl MtlSize {
    pub const fn new(width: usize, height: usize, depth: usize) -> Self {
        Self {
            width,
            height,
            depth,
        }
    }

    pub const fn grid_1d(width: usize) -> Self {
        Self::new(width, 1, 1)
    }

    pub const fn grid_2d(width: usize, height: usize) -> Self {
        Self::new(width, height, 1)
    }

    pub const fn grid_3d(width: usize, height: usize, depth: usize) -> Self {
        Self::new(width, height, depth)
    }
}

struct RawMetalApi {
    _objc_lib: *mut c_void,
    _foundation_lib: *mut c_void,
    _metal_lib: *mut c_void,
    objc_msg_send: *const c_void,
    objc_autorelease_pool_push: FnObjcAutoreleasePoolPush,
    objc_autorelease_pool_pop: FnObjcAutoreleasePoolPop,
    mtl_create_system_default_device: Option<FnMtlCreateSystemDefaultDevice>,
    mtl_copy_all_devices: Option<FnMtlCopyAllDevices>,
    cls_ns_string: Id,
    sel_retain: Sel,
    sel_release: Sel,
    sel_string_with_utf8: Sel,
    sel_utf8_string: Sel,
    sel_count: Sel,
    sel_object_at_index: Sel,
    sel_name: Sel,
    sel_registry_id: Sel,
    sel_has_unified_memory: Sel,
    sel_recommended_max_working_set_size: Sel,
    sel_max_buffer_length: Sel,
    sel_max_threadgroup_memory_length: Sel,
    sel_new_command_queue: Sel,
    sel_new_buffer_with_length_options: Sel,
    sel_contents: Sel,
    sel_new_library_with_source_options_error: Sel,
    sel_new_function_with_name: Sel,
    sel_new_compute_pipeline_with_function_error: Sel,
    sel_max_total_threads_per_threadgroup: Sel,
    sel_thread_execution_width: Sel,
    sel_command_buffer: Sel,
    sel_compute_command_encoder: Sel,
    sel_commit: Sel,
    sel_wait_until_completed: Sel,
    sel_status: Sel,
    sel_error: Sel,
    sel_set_compute_pipeline_state: Sel,
    sel_set_buffer_offset_at_index: Sel,
    sel_set_bytes_length_at_index: Sel,
    sel_set_threadgroup_memory_length_at_index: Sel,
    sel_dispatch_threadgroups_threads_per_threadgroup: Sel,
    sel_end_encoding: Sel,
    sel_localized_description: Sel,
}

// SAFETY: Metal Objective-C runtime symbols, class pointers, and selectors are
// process-global immutable entries resolved once in `OnceLock`.
unsafe impl Send for RawMetalApi {}
// SAFETY: Methods are stateless dynamic dispatch stubs to Apple system frameworks.
unsafe impl Sync for RawMetalApi {}

static METAL_API: OnceLock<Result<RawMetalApi, String>> = OnceLock::new();

unsafe fn load_sym<T>(handle: *mut c_void, name: &[u8]) -> Result<T, String> {
    // SAFETY: Caller guarantees `handle` is valid from `dlopen` and `name` is NUL-terminated.
    let ptr = unsafe { libc::dlsym(handle, name.as_ptr().cast()) };
    if ptr.is_null() {
        let label = CStr::from_bytes_with_nul(name)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| String::from("unknown"));
        return Err(format!("missing symbol {label}"));
    }
    // SAFETY: `T` is a C function pointer matching the resolved ABI symbol.
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

unsafe fn load_opt_sym<T>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    // SAFETY: Caller guarantees `handle` is valid and `name` is NUL-terminated.
    let ptr = unsafe { libc::dlsym(handle, name.as_ptr().cast()) };
    if ptr.is_null() {
        None
    } else {
        // SAFETY: `T` matches the optional symbol ABI when present.
        Some(unsafe { std::mem::transmute_copy(&ptr) })
    }
}

fn open_dylib(path: &[u8]) -> Option<*mut c_void> {
    // SAFETY: `path` is static NUL-terminated ASCII; flags match POSIX `dlopen`.
    let h = unsafe { libc::dlopen(path.as_ptr().cast(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if h.is_null() { None } else { Some(h) }
}

fn init_raw_api() -> Result<RawMetalApi, String> {
    let objc_lib = open_dylib(b"/usr/lib/libobjc.A.dylib\0")
        .ok_or_else(|| String::from("libobjc.A.dylib not found"))?;
    let foundation_lib =
        open_dylib(b"/System/Library/Frameworks/Foundation.framework/Foundation\0")
            .ok_or_else(|| String::from("Foundation.framework not found"))?;
    let metal_lib = open_dylib(b"/System/Library/Frameworks/Metal.framework/Metal\0")
        .ok_or_else(|| String::from("Metal.framework not found"))?;

    // SAFETY: Symbols verified against Apple libobjc.A.dylib and Metal.framework ABIs.
    unsafe {
        let objc_get_class: FnObjcGetClass = load_sym(objc_lib, b"objc_getClass\0")?;
        let sel_reg: FnSelRegisterName = load_sym(objc_lib, b"sel_registerName\0")?;
        let objc_msg_send = libc::dlsym(objc_lib, b"objc_msgSend\0".as_ptr().cast());
        if objc_msg_send.is_null() {
            return Err("missing symbol objc_msgSend".into());
        }
        let objc_autorelease_pool_push: FnObjcAutoreleasePoolPush =
            load_sym(objc_lib, b"objc_autoreleasePoolPush\0")?;
        let objc_autorelease_pool_pop: FnObjcAutoreleasePoolPop =
            load_sym(objc_lib, b"objc_autoreleasePoolPop\0")?;

        let mtl_create_system_default_device: Option<FnMtlCreateSystemDefaultDevice> =
            load_opt_sym(metal_lib, b"MTLCreateSystemDefaultDevice\0");
        let mtl_copy_all_devices: Option<FnMtlCopyAllDevices> =
            load_opt_sym(metal_lib, b"MTLCopyAllDevices\0");
        if mtl_create_system_default_device.is_none() && mtl_copy_all_devices.is_none() {
            return Err("Metal device enumeration functions unavailable".into());
        }

        let cls_ns_string = objc_get_class(b"NSString\0".as_ptr().cast());
        if cls_ns_string.is_null() {
            return Err("Foundation NSString class unavailable".into());
        }

        let sel = |name: &[u8]| sel_reg(name.as_ptr().cast());

        Ok(RawMetalApi {
            _objc_lib: objc_lib,
            _foundation_lib: foundation_lib,
            _metal_lib: metal_lib,
            objc_msg_send: objc_msg_send.cast_const(),
            objc_autorelease_pool_push,
            objc_autorelease_pool_pop,
            mtl_create_system_default_device,
            mtl_copy_all_devices,
            cls_ns_string,
            sel_retain: sel(b"retain\0"),
            sel_release: sel(b"release\0"),
            sel_string_with_utf8: sel(b"stringWithUTF8String:\0"),
            sel_utf8_string: sel(b"UTF8String\0"),
            sel_count: sel(b"count\0"),
            sel_object_at_index: sel(b"objectAtIndex:\0"),
            sel_name: sel(b"name\0"),
            sel_registry_id: sel(b"registryID\0"),
            sel_has_unified_memory: sel(b"hasUnifiedMemory\0"),
            sel_recommended_max_working_set_size: sel(b"recommendedMaxWorkingSetSize\0"),
            sel_max_buffer_length: sel(b"maxBufferLength\0"),
            sel_max_threadgroup_memory_length: sel(b"maxThreadgroupMemoryLength\0"),
            sel_new_command_queue: sel(b"newCommandQueue\0"),
            sel_new_buffer_with_length_options: sel(b"newBufferWithLength:options:\0"),
            sel_contents: sel(b"contents\0"),
            sel_new_library_with_source_options_error: sel(
                b"newLibraryWithSource:options:error:\0",
            ),
            sel_new_function_with_name: sel(b"newFunctionWithName:\0"),
            sel_new_compute_pipeline_with_function_error: sel(
                b"newComputePipelineStateWithFunction:error:\0",
            ),
            sel_max_total_threads_per_threadgroup: sel(b"maxTotalThreadsPerThreadgroup\0"),
            sel_thread_execution_width: sel(b"threadExecutionWidth\0"),
            sel_command_buffer: sel(b"commandBuffer\0"),
            sel_compute_command_encoder: sel(b"computeCommandEncoder\0"),
            sel_commit: sel(b"commit\0"),
            sel_wait_until_completed: sel(b"waitUntilCompleted\0"),
            sel_status: sel(b"status\0"),
            sel_error: sel(b"error\0"),
            sel_set_compute_pipeline_state: sel(b"setComputePipelineState:\0"),
            sel_set_buffer_offset_at_index: sel(b"setBuffer:offset:atIndex:\0"),
            sel_set_bytes_length_at_index: sel(b"setBytes:length:atIndex:\0"),
            sel_set_threadgroup_memory_length_at_index: sel(
                b"setThreadgroupMemoryLength:atIndex:\0",
            ),
            sel_dispatch_threadgroups_threads_per_threadgroup: sel(
                b"dispatchThreadgroups:threadsPerThreadgroup:\0",
            ),
            sel_end_encoding: sel(b"endEncoding\0"),
            sel_localized_description: sel(b"localizedDescription\0"),
        })
    }
}

fn api() -> Result<&'static RawMetalApi, QuantError> {
    match METAL_API.get_or_init(init_raw_api) {
        Ok(a) => Ok(a),
        Err(msg) => Err(QuantError::CodecError(msg.clone())),
    }
}

struct AutoreleasePool {
    api: &'static RawMetalApi,
    token: Id,
}

impl AutoreleasePool {
    fn new(api: &'static RawMetalApi) -> Self {
        // SAFETY: `objc_autoreleasePoolPush` returns an opaque pool frame token.
        let token = unsafe { (api.objc_autorelease_pool_push)() };
        Self { api, token }
    }
}

impl Drop for AutoreleasePool {
    fn drop(&mut self) {
        // SAFETY: `token` matches the paired push frame on the current thread.
        unsafe { (self.api.objc_autorelease_pool_pop)(self.token) };
    }
}

#[inline]
unsafe fn msg_id(api: &RawMetalApi, obj: Id, sel: Sel) -> Id {
    let f: unsafe extern "C" fn(Id, Sel) -> Id =
        // SAFETY: `objc_msgSend` cast to exact fixed-arity ObjC ABI signature.
        unsafe { std::mem::transmute(api.objc_msg_send) };
    // SAFETY: Caller guarantees valid receiver `obj` and selector `sel`.
    unsafe { f(obj, sel) }
}

#[inline]
unsafe fn msg_void(api: &RawMetalApi, obj: Id, sel: Sel) {
    let f: unsafe extern "C" fn(Id, Sel) =
        // SAFETY: `objc_msgSend` cast to exact fixed-arity ObjC ABI signature.
        unsafe { std::mem::transmute(api.objc_msg_send) };
    // SAFETY: Caller guarantees valid receiver `obj` and selector `sel`.
    unsafe { f(obj, sel) }
}

#[inline]
unsafe fn msg_usize(api: &RawMetalApi, obj: Id, sel: Sel) -> usize {
    let f: unsafe extern "C" fn(Id, Sel) -> usize =
        // SAFETY: `objc_msgSend` cast to exact fixed-arity ObjC ABI signature.
        unsafe { std::mem::transmute(api.objc_msg_send) };
    // SAFETY: Caller guarantees valid receiver `obj` and selector `sel`.
    unsafe { f(obj, sel) }
}

#[inline]
unsafe fn msg_u64(api: &RawMetalApi, obj: Id, sel: Sel) -> u64 {
    let f: unsafe extern "C" fn(Id, Sel) -> u64 =
        // SAFETY: `objc_msgSend` cast to exact fixed-arity ObjC ABI signature.
        unsafe { std::mem::transmute(api.objc_msg_send) };
    // SAFETY: Caller guarantees valid receiver `obj` and selector `sel`.
    unsafe { f(obj, sel) }
}

unsafe fn nsstring_from_str(api: &RawMetalApi, s: &str) -> Result<Id, QuantError> {
    let cstr = CString::new(s).map_err(|_| {
        QuantError::CodecError("Metal source or symbol contains interior NUL byte".into())
    })?;
    let mk_ns_fn: unsafe extern "C" fn(Id, Sel, *const c_char) -> Id =
        // SAFETY: `objc_msgSend` cast to `+[NSString stringWithUTF8String:]` ABI.
        unsafe { std::mem::transmute(api.objc_msg_send) };
    // SAFETY: `AutoreleasePool` is active in caller; `cstr` is NUL-terminated UTF-8.
    let ns = unsafe { mk_ns_fn(api.cls_ns_string, api.sel_string_with_utf8, cstr.as_ptr()) };
    if ns.is_null() {
        return Err(QuantError::CodecError("failed to allocate NSString".into()));
    }
    Ok(ns)
}

unsafe fn str_from_nsstring(api: &RawMetalApi, ns: Id) -> String {
    if ns.is_null() {
        return String::new();
    }
    let utf8_fn: unsafe extern "C" fn(Id, Sel) -> *const c_char =
        // SAFETY: `objc_msgSend` cast to `-[NSString UTF8String]` ABI.
        unsafe { std::mem::transmute(api.objc_msg_send) };
    // SAFETY: `ns` is a valid NSString* within an active autorelease pool.
    let cptr = unsafe { utf8_fn(ns, api.sel_utf8_string) };
    if cptr.is_null() {
        return String::new();
    }
    // SAFETY: `UTF8String` returns a NUL-terminated C string valid for the autorelease pool scope.
    unsafe { CStr::from_ptr(cptr) }
        .to_string_lossy()
        .into_owned()
}

unsafe fn nserror_description(api: &RawMetalApi, err: Id) -> String {
    if err.is_null() {
        return String::from("unknown Metal error");
    }
    // SAFETY: `err` is an autoreleased NSError* pointer.
    let desc = unsafe { msg_id(api, err, api.sel_localized_description) };
    // SAFETY: `desc` is an autoreleased NSString* from `[NSError localizedDescription]`.
    let txt = unsafe { str_from_nsstring(api, desc) };
    if txt.is_empty() {
        String::from("unknown Metal error")
    } else {
        txt
    }
}

unsafe fn acquire_retained_device(api: &RawMetalApi, ordinal: usize) -> Result<Id, QuantError> {
    if let Some(copy_all) = api.mtl_copy_all_devices {
        // SAFETY: `MTLCopyAllDevices` returns a +1 retained `NSArray<MTLDevice>*`.
        let arr = unsafe { copy_all() };
        if !arr.is_null() {
            // SAFETY: `arr` is a valid NSArray*.
            let count = unsafe { msg_usize(api, arr, api.sel_count) };
            if ordinal < count {
                // SAFETY: `ordinal < count`, so objectAtIndex is in bounds.
                let obj_at_fn: unsafe extern "C" fn(Id, Sel, usize) -> Id =
                    // SAFETY: `objc_msgSend` cast to `-[NSArray objectAtIndex:]` ABI.
                    unsafe { std::mem::transmute(api.objc_msg_send) };
                // SAFETY: Bounds `ordinal < count` checked immediately above.
                let dev = unsafe { obj_at_fn(arr, api.sel_object_at_index, ordinal) };
                if !dev.is_null() {
                    // SAFETY: Retain selected device before releasing `arr`.
                    unsafe { msg_id(api, dev, api.sel_retain) };
                    // SAFETY: Release owned NSArray from `MTLCopyAllDevices`.
                    unsafe { msg_void(api, arr, api.sel_release) };
                    return Ok(dev);
                }
            }
            // SAFETY: Release owned NSArray before returning error.
            unsafe { msg_void(api, arr, api.sel_release) };
            return Err(QuantError::CodecError(format!(
                "Metal device ordinal {ordinal} out of range (count={count})"
            )));
        }
    }

    if ordinal == 0
        && let Some(create_def) = api.mtl_create_system_default_device
    {
        // SAFETY: `MTLCreateSystemDefaultDevice` returns a +1 retained MTLDevice*.
        let dev = unsafe { create_def() };
        if !dev.is_null() {
            return Ok(dev);
        }
    }

    Err(QuantError::CodecError(format!(
        "no Metal device available at ordinal {ordinal}"
    )))
}

#[derive(Clone, Debug)]
pub struct MetalDeviceInfo {
    pub ordinal: usize,
    pub registry_id: u64,
    pub name: String,
    pub has_unified_memory: bool,
    pub recommended_max_working_set_bytes: u64,
    pub max_buffer_length: u64,
    pub max_threadgroup_memory_bytes: u64,
}

unsafe fn query_device_info(
    api: &RawMetalApi,
    ordinal: usize,
    dev: Id,
) -> MetalDeviceInfo {
    // SAFETY: Caller holds an active `AutoreleasePool` and retained `dev`.
    let name_ns = unsafe { msg_id(api, dev, api.sel_name) };
    // SAFETY: `name_ns` is autoreleased `NSString*`.
    let name = unsafe { str_from_nsstring(api, name_ns) };
    // SAFETY: Scalar property getters on `id<MTLDevice>`.
    let registry_id = unsafe { msg_u64(api, dev, api.sel_registry_id) };
    // SAFETY: BOOL getter on `id<MTLDevice>`.
    let bool_fn: unsafe extern "C" fn(Id, Sel) -> u8 =
        // SAFETY: Apple ObjC BOOL is 1-byte unsigned/signed integer.
        unsafe { std::mem::transmute(api.objc_msg_send) };
    // SAFETY: Caller passes valid `MTLDevice` and `hasUnifiedMemory` selector.
    let has_unified_memory = unsafe { bool_fn(dev, api.sel_has_unified_memory) != 0 };
    // SAFETY: Scalar uint64 getters on `id<MTLDevice>`.
    let recommended_max_working_set_bytes =
        unsafe { msg_u64(api, dev, api.sel_recommended_max_working_set_size) };
    // SAFETY: Scalar uint64 getter on `id<MTLDevice>`.
    let max_buffer_length = unsafe { msg_u64(api, dev, api.sel_max_buffer_length) };
    // SAFETY: Scalar uint64 getter on `id<MTLDevice>`.
    let max_threadgroup_memory_bytes =
        unsafe { msg_u64(api, dev, api.sel_max_threadgroup_memory_length) };
    MetalDeviceInfo {
        ordinal,
        registry_id,
        name,
        has_unified_memory,
        recommended_max_working_set_bytes,
        max_buffer_length,
        max_threadgroup_memory_bytes,
    }
}

pub fn metal_device_count() -> usize {
    let Ok(a) = api() else {
        return 0;
    };
    let _pool = AutoreleasePool::new(a);
    if let Some(copy_all) = a.mtl_copy_all_devices {
        // SAFETY: Returns +1 retained NSArray of MTLDevice objects.
        let arr = unsafe { copy_all() };
        if !arr.is_null() {
            // SAFETY: Valid NSArray receiver.
            let count = unsafe { msg_usize(a, arr, a.sel_count) };
            // SAFETY: Release owned NSArray.
            unsafe { msg_void(a, arr, a.sel_release) };
            return count;
        }
    }
    if let Some(create_def) = a.mtl_create_system_default_device {
        // SAFETY: Returns +1 retained MTLDevice or null.
        let dev = unsafe { create_def() };
        if !dev.is_null() {
            // SAFETY: Release owned MTLDevice.
            unsafe { msg_void(a, dev, a.sel_release) };
            return 1;
        }
    }
    0
}

pub fn probe_metal_device(ordinal: usize) -> Option<MetalDeviceInfo> {
    let a = api().ok()?;
    let _pool = AutoreleasePool::new(a);
    // SAFETY: `_pool` is active and `a` holds initialized Metal runtime symbols.
    let dev = unsafe { acquire_retained_device(a, ordinal) }.ok()?;
    // SAFETY: `dev` is retained and `_pool` is active.
    let info = unsafe { query_device_info(a, ordinal, dev) };
    // SAFETY: Balance retain from `acquire_retained_device`.
    unsafe { msg_void(a, dev, a.sel_release) };
    Some(info)
}

pub struct MetalContext {
    api: &'static RawMetalApi,
    device: Id,
    queue: Id,
    pub info: MetalDeviceInfo,
}

// SAFETY: Apple `MTLDevice` and `MTLCommandQueue` are thread-safe per Metal specification.
unsafe impl Send for MetalContext {}
// SAFETY: Apple `MTLDevice` and `MTLCommandQueue` support concurrent buffer/command creation.
unsafe impl Sync for MetalContext {}

impl Drop for MetalContext {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::new(self.api);
        if !self.queue.is_null() {
            // SAFETY: `self.queue` is +1 owned from `newCommandQueue`.
            unsafe { msg_void(self.api, self.queue, self.api.sel_release) };
        }
        if !self.device.is_null() {
            // SAFETY: `self.device` is +1 owned from `acquire_retained_device`.
            unsafe { msg_void(self.api, self.device, self.api.sel_release) };
        }
    }
}

impl MetalContext {
    pub fn open(ordinal: usize) -> Result<Arc<Self>, QuantError> {
        let a = api()?;
        let _pool = AutoreleasePool::new(a);
        // SAFETY: `_pool` is active and returned device is +1 retained.
        let device = unsafe { acquire_retained_device(a, ordinal)? };
        // SAFETY: `newCommandQueue` returns +1 retained `id<MTLCommandQueue>`.
        let queue = unsafe { msg_id(a, device, a.sel_new_command_queue) };
        if queue.is_null() {
            // SAFETY: Balance retained `device` on error.
            unsafe { msg_void(a, device, a.sel_release) };
            return Err(QuantError::CodecError(
                "MTLDevice::newCommandQueue returned nil".into(),
            ));
        }
        // SAFETY: `device` is valid and `_pool` is active.
        let info = unsafe { query_device_info(a, ordinal, device) };
        Ok(Arc::new(Self {
            api: a,
            device,
            queue,
            info,
        }))
    }

    pub fn device_info(&self) -> &MetalDeviceInfo {
        &self.info
    }

    pub fn alloc(&self, bytes: usize) -> Result<MetalBuffer, QuantError> {
        if self.info.max_buffer_length > 0 && bytes as u64 > self.info.max_buffer_length {
            return Err(QuantError::CodecError(format!(
                "requested Metal buffer ({bytes} bytes) exceeds device maxBufferLength ({})",
                self.info.max_buffer_length
            )));
        }
        let alloc_bytes = bytes.max(16);
        let _pool = AutoreleasePool::new(self.api);
        let f: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id =
            // SAFETY: `objc_msgSend` cast to `newBufferWithLength:options:` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: `self.device` is valid; `alloc_bytes >= 16` avoids Metal nil zero-size buffers.
        let handle = unsafe {
            f(
                self.device,
                self.api.sel_new_buffer_with_length_options,
                alloc_bytes,
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            )
        };
        if handle.is_null() {
            return Err(QuantError::CodecError(format!(
                "Metal buffer allocation failed for {bytes} bytes"
            )));
        }
        // SAFETY: Shared MTLBuffer returns a persistent CPU-accessible base pointer.
        let contents_fn: unsafe extern "C" fn(Id, Sel) -> *mut c_void =
            // SAFETY: `objc_msgSend` cast to `-[MTLBuffer contents]` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: `handle` is a valid shared MTLBuffer allocation.
        let contents = unsafe { contents_fn(handle, self.api.sel_contents) }.cast::<u8>();
        if contents.is_null() {
            // SAFETY: Release owned buffer before returning error.
            unsafe { msg_void(self.api, handle, self.api.sel_release) };
            return Err(QuantError::CodecError(
                "Metal shared buffer contents() returned null".into(),
            ));
        }
        Ok(MetalBuffer {
            api: self.api,
            handle,
            bytes,
            alloc_bytes,
            contents,
        })
    }

    pub fn alloc_zeroed(&self, bytes: usize) -> Result<MetalBuffer, QuantError> {
        let buf = self.alloc(bytes)?;
        buf.zero_fill();
        Ok(buf)
    }

    pub fn upload_bytes(&self, src: &[u8]) -> Result<MetalBuffer, QuantError> {
        let buf = self.alloc(src.len())?;
        if !src.is_empty() {
            buf.write_bytes(0, src)?;
        }
        Ok(buf)
    }

    pub fn upload_pod<T: Pod>(&self, src: &[T]) -> Result<MetalBuffer, QuantError> {
        self.upload_bytes(bytemuck::cast_slice(src))
    }

    pub fn compile_library(self: &Arc<Self>, source: &str) -> Result<Arc<MetalLibrary>, QuantError> {
        let _pool = AutoreleasePool::new(self.api);
        // SAFETY: `_pool` is active.
        let ns_src = unsafe { nsstring_from_str(self.api, source)? };
        let mut err: Id = ptr::null_mut();
        let f: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
            // SAFETY: `objc_msgSend` cast to `newLibraryWithSource:options:error:` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: `self.device` is retained; `ns_src` is valid NSString*; `&mut err` is stack local.
        let lib = unsafe {
            f(
                self.device,
                self.api.sel_new_library_with_source_options_error,
                ns_src,
                ptr::null_mut(),
                &mut err,
            )
        };
        if lib.is_null() {
            // SAFETY: `err` is an autoreleased NSError* within `_pool`.
            let msg = unsafe { nserror_description(self.api, err) };
            return Err(QuantError::CodecError(format!(
                "Metal shader compile failed: {msg}"
            )));
        }
        Ok(Arc::new(MetalLibrary {
            ctx: Arc::clone(self),
            handle: lib,
        }))
    }

    pub fn command_buffer(&self) -> Result<MetalCommandBuffer, QuantError> {
        let _pool = AutoreleasePool::new(self.api);
        // SAFETY: `[queue commandBuffer]` returns an autoreleased `MTLCommandBuffer*`.
        let cmd = unsafe { msg_id(self.api, self.queue, self.api.sel_command_buffer) };
        if cmd.is_null() {
            return Err(QuantError::CodecError(
                "MTLCommandQueue::commandBuffer returned nil".into(),
            ));
        }
        // SAFETY: Retain command buffer so ownership outlives `_pool`.
        unsafe { msg_id(self.api, cmd, self.api.sel_retain) };
        Ok(MetalCommandBuffer {
            api: self.api,
            handle: cmd,
            committed: false,
        })
    }

    pub fn synchronize(&self) -> Result<(), QuantError> {
        let cmd = self.command_buffer()?;
        cmd.commit_and_wait()
    }
}

pub struct MetalBuffer {
    api: &'static RawMetalApi,
    handle: Id,
    pub bytes: usize,
    alloc_bytes: usize,
    contents: *mut u8,
}

// SAFETY: Apple `MTLBuffer` with StorageModeShared has stable GPU/CPU mapping when callers
// serialize CPU writes/reads against active GPU command buffers.
unsafe impl Send for MetalBuffer {}
// SAFETY: Shared references only read metadata or coordinate synchronized slice access.
unsafe impl Sync for MetalBuffer {}

impl Drop for MetalBuffer {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::new(self.api);
        if !self.handle.is_null() {
            // SAFETY: `self.handle` is +1 owned from `newBufferWithLength:options:`.
            unsafe { msg_void(self.api, self.handle, self.api.sel_release) };
        }
    }
}

impl MetalBuffer {
    pub fn raw_handle(&self) -> *mut c_void {
        self.handle
    }

    pub fn zero_fill(&self) {
        // SAFETY: `self.contents` spans `self.alloc_bytes >= 16` writable bytes.
        unsafe { ptr::write_bytes(self.contents, 0, self.alloc_bytes) };
    }

    pub fn write_bytes(&self, offset: usize, src: &[u8]) -> Result<(), QuantError> {
        let end = offset.checked_add(src.len()).ok_or_else(|| {
            QuantError::OutOfBounds(format!(
                "MetalBuffer write overflow: offset={offset}, len={}",
                src.len()
            ))
        })?;
        if end > self.bytes {
            return Err(QuantError::OutOfBounds(format!(
                "MetalBuffer write out of bounds: end={end} > bytes={}",
                self.bytes
            )));
        }
        if !src.is_empty() {
            // SAFETY: `end <= self.bytes <= self.alloc_bytes` and `src` does not alias shared buffer.
            unsafe { ptr::copy_nonoverlapping(src.as_ptr(), self.contents.add(offset), src.len()) };
        }
        Ok(())
    }

    pub fn read_bytes(&self, offset: usize, dst: &mut [u8]) -> Result<(), QuantError> {
        let end = offset.checked_add(dst.len()).ok_or_else(|| {
            QuantError::OutOfBounds(format!(
                "MetalBuffer read overflow: offset={offset}, len={}",
                dst.len()
            ))
        })?;
        if end > self.bytes {
            return Err(QuantError::OutOfBounds(format!(
                "MetalBuffer read out of bounds: end={end} > bytes={}",
                self.bytes
            )));
        }
        if !dst.is_empty() {
            // SAFETY: `end <= self.bytes <= self.alloc_bytes` and `dst` does not alias shared buffer.
            unsafe {
                ptr::copy_nonoverlapping(self.contents.add(offset), dst.as_mut_ptr(), dst.len())
            };
        }
        Ok(())
    }

    pub fn write_pod<T: Pod>(&self, offset_bytes: usize, src: &[T]) -> Result<(), QuantError> {
        self.write_bytes(offset_bytes, bytemuck::cast_slice(src))
    }

    pub fn read_pod<T: Pod>(&self, offset_bytes: usize, dst: &mut [T]) -> Result<(), QuantError> {
        self.read_bytes(offset_bytes, bytemuck::cast_slice_mut(dst))
    }
}

pub struct MetalLibrary {
    ctx: Arc<MetalContext>,
    handle: Id,
}

// SAFETY: `MTLLibrary` is immutable once compiled.
unsafe impl Send for MetalLibrary {}
// SAFETY: Concurrent pipeline lookup from compiled `MTLLibrary` is thread-safe.
unsafe impl Sync for MetalLibrary {}

impl Drop for MetalLibrary {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::new(self.ctx.api);
        if !self.handle.is_null() {
            // SAFETY: `self.handle` is +1 owned from `newLibraryWithSource:options:error:`.
            unsafe { msg_void(self.ctx.api, self.handle, self.ctx.api.sel_release) };
        }
    }
}

impl MetalLibrary {
    pub fn pipeline(&self, kernel_name: &str) -> Result<MetalPipeline, QuantError> {
        let a = self.ctx.api;
        let _pool = AutoreleasePool::new(a);
        // SAFETY: `_pool` is active.
        let ns_name = unsafe { nsstring_from_str(a, kernel_name)? };
        // SAFETY: `[library newFunctionWithName:]` returns +1 retained `id<MTLFunction>`.
        let new_fn: unsafe extern "C" fn(Id, Sel, Id) -> Id =
            // SAFETY: `objc_msgSend` cast to `newFunctionWithName:` ABI.
            unsafe { std::mem::transmute(a.objc_msg_send) };
        // SAFETY: `self.handle` is a valid MTLLibrary and `ns_name` is an autoreleased NSString.
        let func = unsafe { new_fn(self.handle, a.sel_new_function_with_name, ns_name) };
        if func.is_null() {
            return Err(QuantError::CodecError(format!(
                "Metal kernel '{kernel_name}' not found in compiled library"
            )));
        }

        let mut err: Id = ptr::null_mut();
        let f: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
            // SAFETY: `objc_msgSend` cast to `newComputePipelineStateWithFunction:error:` ABI.
            unsafe { std::mem::transmute(a.objc_msg_send) };
        // SAFETY: `self.ctx.device` and `func` are valid; `&mut err` is stack local.
        let pso = unsafe {
            f(
                self.ctx.device,
                a.sel_new_compute_pipeline_with_function_error,
                func,
                &mut err,
            )
        };
        // SAFETY: Release temporary +1 `MTLFunction` reference regardless of PSO outcome.
        unsafe { msg_void(a, func, a.sel_release) };

        if pso.is_null() {
            // SAFETY: `err` is an autoreleased NSError* within `_pool`.
            let msg = unsafe { nserror_description(a, err) };
            return Err(QuantError::CodecError(format!(
                "Metal compute pipeline creation failed for '{kernel_name}': {msg}"
            )));
        }

        // SAFETY: Scalar property getters on valid +1 `MTLComputePipelineState`.
        let max_total_threads_per_threadgroup =
            unsafe { msg_usize(a, pso, a.sel_max_total_threads_per_threadgroup) };
        // SAFETY: Scalar property getter on valid +1 `MTLComputePipelineState`.
        let thread_execution_width = unsafe { msg_usize(a, pso, a.sel_thread_execution_width) };

        Ok(MetalPipeline {
            ctx: Arc::clone(&self.ctx),
            handle: pso,
            max_total_threads_per_threadgroup,
            thread_execution_width,
        })
    }
}

pub struct MetalPipeline {
    ctx: Arc<MetalContext>,
    handle: Id,
    pub max_total_threads_per_threadgroup: usize,
    pub thread_execution_width: usize,
}

// SAFETY: `MTLComputePipelineState` is immutable compiled ISA state.
unsafe impl Send for MetalPipeline {}
// SAFETY: Concurrent encoding using shared `MTLComputePipelineState` is thread-safe.
unsafe impl Sync for MetalPipeline {}

impl Drop for MetalPipeline {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::new(self.ctx.api);
        if !self.handle.is_null() {
            // SAFETY: `self.handle` is +1 owned from `newComputePipelineStateWithFunction:error:`.
            unsafe { msg_void(self.ctx.api, self.handle, self.ctx.api.sel_release) };
        }
    }
}

pub struct MetalCommandBuffer {
    api: &'static RawMetalApi,
    handle: Id,
    committed: bool,
}

// SAFETY: Exclusive `&mut self` encoding and consuming `commit*` prevent concurrent mutation.
unsafe impl Send for MetalCommandBuffer {}

impl Drop for MetalCommandBuffer {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::new(self.api);
        if !self.handle.is_null() {
            // SAFETY: `self.handle` is +1 retained from `MetalContext::command_buffer`.
            unsafe { msg_void(self.api, self.handle, self.api.sel_release) };
        }
    }
}

impl MetalCommandBuffer {
    pub fn compute_encoder(&mut self) -> Result<MetalComputeEncoder<'_>, QuantError> {
        if self.committed {
            return Err(QuantError::CodecError(
                "cannot encode after Metal command buffer commit".into(),
            ));
        }
        let api = self.api;
        let _pool = AutoreleasePool::new(api);
        // SAFETY: `[cmd computeCommandEncoder]` returns an autoreleased encoder.
        let enc = unsafe { msg_id(api, self.handle, api.sel_compute_command_encoder) };
        if enc.is_null() {
            return Err(QuantError::CodecError(
                "MTLCommandBuffer::computeCommandEncoder returned nil".into(),
            ));
        }
        // SAFETY: Retain encoder so lifetime outlives `_pool`.
        unsafe { msg_id(api, enc, api.sel_retain) };
        Ok(MetalComputeEncoder {
            _parent: self,
            api,
            handle: enc,
            ended: false,
        })
    }

    pub fn commit_and_wait(mut self) -> Result<(), QuantError> {
        let _pool = AutoreleasePool::new(self.api);
        // SAFETY: `self.handle` is a valid uncommitted `MTLCommandBuffer*`.
        unsafe { msg_void(self.api, self.handle, self.api.sel_commit) };
        self.committed = true;
        // SAFETY: Block until GPU completes execution of committed work.
        unsafe { msg_void(self.api, self.handle, self.api.sel_wait_until_completed) };
        // SAFETY: Scalar enum getter on completed command buffer.
        let status = unsafe { msg_usize(self.api, self.handle, self.api.sel_status) };
        if status != MTL_COMMAND_BUFFER_STATUS_COMPLETED {
            // SAFETY: Autoreleased `NSError*` valid inside `_pool`.
            let err = unsafe { msg_id(self.api, self.handle, self.api.sel_error) };
            // SAFETY: Reads error text within `_pool`.
            let msg = unsafe { nserror_description(self.api, err) };
            return Err(QuantError::CodecError(format!(
                "Metal command buffer failed (status={status}): {msg}"
            )));
        }
        Ok(())
    }
}

pub struct MetalComputeEncoder<'a> {
    _parent: &'a mut MetalCommandBuffer,
    api: &'static RawMetalApi,
    handle: Id,
    ended: bool,
}

impl Drop for MetalComputeEncoder<'_> {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::new(self.api);
        if !self.handle.is_null() {
            if !self.ended {
                // SAFETY: Every `MTLComputeCommandEncoder` must end encoding before command buffer commit.
                unsafe { msg_void(self.api, self.handle, self.api.sel_end_encoding) };
                self.ended = true;
            }
            // SAFETY: Balance `retain` taken in `MetalCommandBuffer::compute_encoder`.
            unsafe { msg_void(self.api, self.handle, self.api.sel_release) };
        }
    }
}

impl MetalComputeEncoder<'_> {
    pub fn set_pipeline(&mut self, pipeline: &MetalPipeline) {
        let f: unsafe extern "C" fn(Id, Sel, Id) =
            // SAFETY: `objc_msgSend` cast to `setComputePipelineState:` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: `self.handle` is an active compute encoder and `pipeline.handle` is a valid PSO.
        unsafe { f(self.handle, self.api.sel_set_compute_pipeline_state, pipeline.handle) };
    }

    pub fn set_buffer(&mut self, index: usize, buf: &MetalBuffer, offset: usize) {
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
            // SAFETY: `objc_msgSend` cast to `setBuffer:offset:atIndex:` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: `buf.handle` is a retained `MTLBuffer*` bound at `index` with byte offset `offset`.
        unsafe {
            f(
                self.handle,
                self.api.sel_set_buffer_offset_at_index,
                buf.handle,
                offset,
                index,
            )
        };
    }

    pub fn set_null_buffer(&mut self, index: usize) {
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
            // SAFETY: `objc_msgSend` cast to `setBuffer:offset:atIndex:` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: Binding `nil` at `index` is valid for optional shader buffers in Metal.
        unsafe {
            f(
                self.handle,
                self.api.sel_set_buffer_offset_at_index,
                ptr::null_mut(),
                0,
                index,
            )
        };
    }

    pub fn set_bytes<T: Pod>(&mut self, index: usize, value: &T) {
        let bytes = bytemuck::bytes_of(value);
        let f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) =
            // SAFETY: `objc_msgSend` cast to `setBytes:length:atIndex:` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: `setBytes` synchronously copies `bytes.len()` bytes (`<= 4 KB` Metal limit).
        unsafe {
            f(
                self.handle,
                self.api.sel_set_bytes_length_at_index,
                bytes.as_ptr().cast(),
                bytes.len(),
                index,
            )
        };
    }

    pub fn set_threadgroup_memory(&mut self, index: usize, length_bytes: usize) {
        let f: unsafe extern "C" fn(Id, Sel, usize, usize) =
            // SAFETY: `objc_msgSend` cast to `setThreadgroupMemoryLength:atIndex:` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: Assigns dynamic threadgroup shared memory byte size for `threadgroup` arg `index`.
        unsafe {
            f(
                self.handle,
                self.api.sel_set_threadgroup_memory_length_at_index,
                length_bytes,
                index,
            )
        };
    }

    pub fn dispatch_threadgroups(&mut self, grid: MtlSize, threads_per_group: MtlSize) {
        let f: unsafe extern "C" fn(Id, Sel, MtlSize, MtlSize) =
            // SAFETY: `objc_msgSend` cast to `dispatchThreadgroups:threadsPerThreadgroup:` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: Active compute encoder dispatches threadgroups cleanly via `MtlSize`.
        unsafe {
            f(
                self.handle,
                self.api.sel_dispatch_threadgroups_threads_per_threadgroup,
                grid,
                threads_per_group,
            )
        };
    }

    pub fn end(mut self) {
        if !self.ended {
            // SAFETY: Active compute encoder ends encoding once.
            unsafe { msg_void(self.api, self.handle, self.api.sel_end_encoding) };
            self.ended = true;
        }
    }
}
